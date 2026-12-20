# -*- coding: utf-8 -*-
"""
ConvMixer trained from scratch (ConvMixer-TC): UCM, CIFAR100, FOOD101, DTD, SUN397.

Architecture
  ConvMixer, dim = 512, depth = 16, kernel 5, patch 2, random initialization (no pretraining);
  optional gradient checkpointing to fit 224-px inputs in GPU memory.

Recipe
  - AdamW, peak lr = 0.01, weight decay = 0.01; per-iteration schedule with 5 warm-up epochs
    and cosine decay to 1e-6; 20 epochs; gradient accumulation 2; gradient clipping 1.0
  - cross-entropy with label smoothing 0.1; mixup (alpha = 0.2); mixed precision on GPU
  - augmentation: RandomResizedCrop (scale 0.75-1), horizontal flip, RandAugment (1 op,
    magnitude 8), ColorJitter 0.1, RandomErasing p = 0.25; UCM also vertical flip p = 0.3 and
    rotation +-20 deg; SUN397 also rotation +-15 deg
  - the checkpoint with the best validation macro-F1 is evaluated on the test set

Data partitions (the same ones used by every other pipeline of the paper)
  UCM, SUN397 : split files in --splits_dir (`data/splits/` folder of this repository):
                <prefix>_split_indices_seed<S>.npz, or <prefix>_split_indices.npz for seed 42.
                UCM seeds other than 42 without a split file: stratified 70/15/15 re-split of
                the full dataset with that seed (scikit-learn), as in the original runs.
  CIFAR100    : official test set; stratified 10% of the official training set as validation.
  FOOD101     : official test set; seed 42 -> train/val indices of <prefix>_split_indices.npz,
                other seeds -> stratified 10% of the official training set as validation.
  DTD         : seed 42 -> official partition 1; other seeds -> official test set and the
                official train+val pool re-split (stratified) with the same validation size.
  With --reference_labels, the test labels are compared with the reference labels in
  data/labels/ (seed-42 partition), to confirm that the test set is the same for every pipeline.

Outputs (in --out_dir)
  <prefix>_convmixer_tc_seed<S>_preds.npz      y_true, y_pred, y_prob of the test set
  <prefix>_convmixer_tc_per_seed_metrics.csv
  <prefix>_convmixer_tc_summary_metrics.csv     mean and standard deviation over the seeds

Usage (from the repository root)
  python end_to_end/convmixer_tc.py --dataset CIFAR100 --splits_dir data/splits --out_dir ./results
  python end_to_end/convmixer_tc.py --dataset UCM --seeds 42 123 456 789 1024
  python end_to_end/convmixer_tc.py --dataset UCM --seeds 42 \
         --reference_labels data/labels/UCM/ucm_labels_test.npy
"""
import argparse
import gc
import math
import os
import random
import time
import warnings

import numpy as np
import torch
import torch.nn as nn
import torchvision.datasets as tvd
import torchvision.transforms as T
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score, f1_score,
                             matthews_corrcoef, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from torch.amp import GradScaler, autocast
from torch.utils.checkpoint import checkpoint
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset
from tqdm.auto import tqdm

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
warnings.filterwarnings('ignore')

# dataset: prefix, classes, epochs, input size, batch size, how the split is obtained
# (small batches + gradient checkpointing: a 112x112 feature map with dim 512 and 16 blocks is heavy)
DATASETS = {
    'UCM':      dict(prefix='ucm',      n_classes=21,  epochs=20, size=256, batch=16, split='hf_npz'),
    'CIFAR100': dict(prefix='cifar100', n_classes=100, epochs=20, size=224, batch=32, split='cifar_official'),
    'FOOD101':  dict(prefix='food101',  n_classes=101, epochs=20, size=224, batch=32, split='food_official_npz'),
    'DTD':      dict(prefix='dtd',      n_classes=47,  epochs=20, size=224, batch=32, split='dtd_official'),
    'SUN397':   dict(prefix='sun397',   n_classes=397, epochs=20, size=224, batch=32, split='hf_npz'),
}
HF_REPOS = {'UCM': 'blanchon/UC_Merced', 'SUN397': '1aurent/SUN397'}
RESTRATIFY_IF_MISSING = {'UCM'}          # see "Data partitions" above


class CFG:
    dim, depth, ksize, psize = 512, 16, 5, 2
    grad_accum, grad_checkpoint = 2, True
    lr_max, wd, warmup, min_lr = 0.01, 0.01, 5, 1e-6
    ra_n, ra_m, reprob, mixup_alpha, label_smoothing, clip = 1, 8, 0.25, 0.2, 0.1, 1.0


cfg = CFG()
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_AMP = torch.cuda.is_available()


# ============================================================================ architecture
class Block(nn.Module):
    def __init__(self, dim, k, ckpt=False):
        super().__init__()
        self.ckpt = ckpt
        self.dw = nn.Sequential(nn.Conv2d(dim, dim, k, groups=dim, padding='same'), nn.GELU(), nn.BatchNorm2d(dim))
        self.pw = nn.Sequential(nn.Conv2d(dim, dim, 1), nn.GELU(), nn.BatchNorm2d(dim))

    def forward(self, x):
        if self.ckpt and self.training:
            x = x + checkpoint(self.dw, x, use_reentrant=False)
            return checkpoint(self.pw, x, use_reentrant=False)
        x = x + self.dw(x)
        return self.pw(x)


class ConvMixer(nn.Module):
    def __init__(self, dim, depth, k=5, p=2, n_classes=100, ckpt=False):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, dim, kernel_size=p, stride=p), nn.GELU(), nn.BatchNorm2d(dim))
        self.blocks = nn.Sequential(*[Block(dim, k, ckpt) for _ in range(depth)])
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(dim, n_classes))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)))


# ============================================================================ transforms
def to_rgb(img):
    return img.convert('RGB')


def make_transform(train, dataset, size):
    ops = [T.Resize((size, size)), T.Lambda(to_rgb)]
    if train:
        ops += [T.RandomResizedCrop(size, scale=(0.75, 1.0)), T.RandomHorizontalFlip(0.5)]
        if dataset == 'UCM':
            ops += [T.RandomVerticalFlip(0.3), T.RandomRotation(20)]
        if dataset == 'SUN397':
            ops += [T.RandomRotation(15)]
        ops += [T.RandAugment(num_ops=cfg.ra_n, magnitude=cfg.ra_m), T.ColorJitter(0.1, 0.1, 0.1)]
    ops += [T.ToTensor(), T.Normalize(MEAN, STD)]
    if train:
        ops += [T.RandomErasing(p=cfg.reprob)]
    return T.Compose(ops)


# ============================================================================ partitions
def stratified_70_15_15(labels, seed):
    idx = np.arange(len(labels))
    tr, tmp = train_test_split(idx, test_size=0.15 + 0.15, stratify=labels, random_state=seed)
    va, te = train_test_split(tmp, test_size=0.15 / (0.15 + 0.15), stratify=labels[tmp], random_state=seed)
    return tr, va, te


def stratified_val(labels, seed, val_fraction):
    return train_test_split(np.arange(len(labels)), test_size=val_fraction, stratify=labels, random_state=seed)


def read_split(args, prefix, seed, labels=None):
    """Published split file for this seed; UCM falls back to the documented re-split."""
    candidates = [os.path.join(args.splits_dir, f'{prefix}_split_indices_seed{seed}.npz')]
    if seed == 42:
        candidates.append(os.path.join(args.splits_dir, f'{prefix}_split_indices.npz'))
    for path in candidates:
        if os.path.exists(path):
            with np.load(path, allow_pickle=False) as z:
                print(f'  seed {seed}: partition read from {os.path.basename(path)}')
                return tuple(z[k].astype(int) for k in ('train_idx', 'val_idx', 'test_idx'))
    if args.dataset in RESTRATIFY_IF_MISSING and seed != 42 and labels is not None:
        print(f'  seed {seed}: stratified 70/15/15 re-split with random_state={seed}')
        return stratified_70_15_15(labels, seed)
    raise FileNotFoundError(f'no split file for {prefix}, seed {seed} in {args.splits_dir}: '
                            f'expected {[os.path.basename(c) for c in candidates]}')


class HFImages(Dataset):
    def __init__(self, hf, indices, transform):
        self.hf, self.indices, self.transform = hf, [int(i) for i in indices], transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, pos):
        item = self.hf[self.indices[pos]]
        return self.transform(item['image'].convert('RGB')), item['label']


def load_hf(dataset, cache_dir):
    from datasets import load_dataset
    d = load_dataset(HF_REPOS[dataset], cache_dir=cache_dir)
    if dataset == 'UCM':
        return d['train'] if 'train' in d else d[list(d.keys())[0]]
    return d[list(d.keys())[0]]                      # SUN397: the repository has a single split


def build_loaders(args, c, seed):
    tf_tr = make_transform(True, args.dataset, c['size'])
    tf_ev = make_transform(False, args.dataset, c['size'])
    kw = dict(num_workers=args.workers, pin_memory=torch.cuda.is_available(), persistent_workers=args.workers > 0)
    root, bs = args.data_root, c['batch']

    def loaders(train_ds, val_ds, test_ds):
        return (DataLoader(train_ds, bs, shuffle=True, **kw),
                DataLoader(val_ds, bs, shuffle=False, **kw),
                DataLoader(test_ds, bs, shuffle=False, **kw))

    if c['split'] == 'hf_npz':                                     # UCM, SUN397: Hugging Face order
        hf = load_hf(args.dataset, args.hf_cache)
        labels = np.array(hf['label'], dtype=np.int64)              # label column only, no image decoding
        tr, va, te = read_split(args, c['prefix'], seed, labels)
        return loaders(HFImages(hf, tr, tf_tr), HFImages(hf, va, tf_ev), HFImages(hf, te, tf_ev))

    if c['split'] == 'cifar_official':
        full_tr = tvd.CIFAR100(root, train=True, download=True, transform=tf_tr)
        full_ev = tvd.CIFAR100(root, train=True, download=True, transform=tf_ev)
        test = tvd.CIFAR100(root, train=False, download=True, transform=tf_ev)
        tr, va = stratified_val(np.array(full_tr.targets), seed, 0.1)
        return loaders(Subset(full_tr, tr), Subset(full_ev, va), test)

    if c['split'] == 'food_official_npz':
        full_tr = tvd.Food101(root, 'train', download=True, transform=tf_tr)
        full_ev = tvd.Food101(root, 'train', download=True, transform=tf_ev)
        test = tvd.Food101(root, 'test', download=True, transform=tf_ev)
        main_file = os.path.join(args.splits_dir, f"{c['prefix']}_split_indices.npz")
        if seed == 42:
            if not os.path.exists(main_file):
                raise FileNotFoundError(main_file)
            with np.load(main_file, allow_pickle=False) as z:
                tr, va = z['train_idx'].astype(int), z['val_idx'].astype(int)
            print('  seed 42: train/val read from the split file; official test set')
        else:
            tr, va = stratified_val(np.array(full_tr._labels), seed, 0.1)
        return loaders(Subset(full_tr, tr), Subset(full_ev, va), test)

    if c['split'] == 'dtd_official':
        dtd = lambda s, t: tvd.DTD(root, s, partition=1, transform=t, download=True)
        train_o, val_o, test = dtd('train', tf_tr), dtd('val', tf_ev), dtd('test', tf_ev)
        if seed == 42:
            return loaders(train_o, val_o, test)
        pool_labels = np.array(list(train_o._labels) + list(val_o._labels))
        pool_tr = ConcatDataset([dtd('train', tf_tr), dtd('val', tf_tr)])
        pool_ev = ConcatDataset([dtd('train', tf_ev), val_o])
        tr, va = stratified_val(pool_labels, seed, len(val_o) / (len(train_o) + len(val_o)))
        return loaders(Subset(pool_tr, tr), Subset(pool_ev, va), test)

    raise ValueError(c['split'])


# ============================================================================ metrics
def full_metrics(y_true, y_pred, prob, n_classes):
    k = min(5, n_classes)
    order = np.argsort(-prob, axis=1)
    ranks = np.array([int(np.where(order[i] == y_true[i])[0][0]) + 1 for i in range(len(y_true))])
    return {'accuracy': accuracy_score(y_true, y_pred),
            'balanced_accuracy': balanced_accuracy_score(y_true, y_pred),
            'macro_f1': f1_score(y_true, y_pred, average='macro', zero_division=0),
            'weighted_f1': f1_score(y_true, y_pred, average='weighted', zero_division=0),
            'precision_macro': precision_score(y_true, y_pred, average='macro', zero_division=0),
            'recall_macro': recall_score(y_true, y_pred, average='macro', zero_division=0),
            'mcc': matthews_corrcoef(y_true, y_pred), 'kappa': cohen_kappa_score(y_true, y_pred),
            'top5_accuracy': float(np.mean(ranks <= k)), 'mrr': float(np.mean(1.0 / ranks)),
            'mean_rank': float(np.mean(ranks))}


def model_stats(m):
    n = sum(p.numel() for p in m.parameters() if p.requires_grad)
    mb = (sum(p.nelement() * p.element_size() for p in m.parameters())
          + sum(b.nelement() * b.element_size() for b in m.buffers())) / 1024 ** 2
    return int(n), float(mb)


@torch.no_grad()
def inference_ms(m, loader, n_batches=15):
    m.eval()
    times, n = [], 0
    for i, (x, _) in enumerate(loader):
        if i >= n_batches:
            break
        x = x.to(DEVICE)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.time()
        with autocast('cuda', enabled=USE_AMP):
            m(x)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append(time.time() - t0)
        n += x.size(0)
    return float(np.sum(times) / max(n, 1) * 1000) if times else float('nan')


@torch.no_grad()
def evaluate(m, loader):
    m.eval()
    yt, yp, pr = [], [], []
    for x, y in tqdm(loader, desc='eval', leave=False):
        with autocast('cuda', enabled=USE_AMP):
            logits = m(x.to(DEVICE)).float()
        pr.append(torch.softmax(logits, 1).cpu().numpy())
        yp.append(logits.argmax(1).cpu().numpy())
        yt.append(np.asarray(y))
    return np.concatenate(yt), np.concatenate(yp), np.concatenate(pr)


def check_reference_labels(path, y_test):
    """Compares the test labels with reference labels: an .npy such as
    data/labels/<DATASET>/<prefix>_labels_test.npy, or an .npz with a 'test_labels' array."""
    if path.endswith('.npz'):
        with np.load(path, allow_pickle=False) as z:
            ref = z['test_labels']
    else:
        ref = np.load(path)
    ref = ref.astype(int)
    if len(ref) != len(y_test):
        print(f'  WARNING: test size {len(y_test)} != reference {len(ref)}')
        return
    match = float(np.mean(ref == y_test))
    print(f"  test labels vs. reference: {match * 100:.2f}% "
          f"({'same test set' if match > 0.999 else 'CHECK the test set'})")


# ============================================================================ training
def lr_cosine(t, total, base, peak, warmup):
    if t < warmup:
        return base + (peak - base) * (t / warmup)
    p = (t - warmup) / max(total - warmup, 1)
    return base + 0.5 * (peak - base) * (1 + math.cos(math.pi * p))


def mixup(x, y, alpha):
    if alpha <= 0:
        return x, y, y, 1.0
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[idx], y, y[idx], lam


def run_seed(args, c, seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    n_classes, epochs = c['n_classes'], c['epochs']
    train_dl, val_dl, test_dl = build_loaders(args, c, seed)
    model = ConvMixer(cfg.dim, cfg.depth, cfg.ksize, cfg.psize, n_classes, cfg.grad_checkpoint).to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr_max, weight_decay=cfg.wd)
    scaler = GradScaler('cuda', enabled=USE_AMP)
    best_f1, best_state, epoch_times = -1.0, None, []
    for ep in range(epochs):
        t0 = time.time()
        model.train()
        opt.zero_grad(set_to_none=True)
        for i, (x, y) in enumerate(tqdm(train_dl, desc=f'epoch {ep + 1}/{epochs}', leave=False)):
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            for g in opt.param_groups:                               # per-iteration schedule
                g['lr'] = lr_cosine(ep + (i + 1) / len(train_dl), epochs, cfg.min_lr, cfg.lr_max, cfg.warmup)
            xm, ya, yb, lam = mixup(x, y, cfg.mixup_alpha)
            with autocast('cuda', enabled=USE_AMP):
                logits = model(xm)
                loss = (lam * criterion(logits, ya) + (1 - lam) * criterion(logits, yb)) / cfg.grad_accum
            scaler.scale(loss).backward()
            if (i + 1) % cfg.grad_accum == 0:
                if cfg.clip:
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
        epoch_times.append(time.time() - t0)
        yv, pv, _ = evaluate(model, val_dl)
        f1 = f1_score(yv, pv, average='macro', zero_division=0)
        print(f'  epoch {ep + 1}/{epochs}: {epoch_times[-1]:.0f} s, val macro-F1 = {f1:.4f}')
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    yt, yp, pr = evaluate(model, test_dl)
    if args.reference_labels:
        check_reference_labels(args.reference_labels, yt)

    key = f"{c['prefix']}_convmixer_tc_seed{seed}"
    np.savez_compressed(os.path.join(args.out_dir, f'{key}_preds.npz'),
                        y_true=yt.astype(np.int64), y_pred=yp.astype(np.int64), y_prob=pr.astype(np.float32))
    m = full_metrics(yt, yp, pr, n_classes)
    n_params, size_mb = model_stats(model)
    m.update({'seed': seed, 'n_params': n_params, 'model_size_mb': round(size_mb, 4),
              'avg_train_epoch_s': round(float(np.mean(epoch_times)), 4),
              'total_train_s': round(float(np.sum(epoch_times)), 2),
              'infer_ms_per_img': round(inference_ms(model, test_dl), 4),
              'best_val_f1': round(best_f1, 4), 'n_test': int(len(yt))})
    print(f"  {key}: acc = {m['accuracy']:.4f}, macro-F1 = {m['macro_f1']:.4f}, params = {n_params:,}")
    del model, opt, scaler
    torch.cuda.empty_cache()
    gc.collect()
    return m


def main():
    import pandas as pd
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', required=True, choices=list(DATASETS))
    ap.add_argument('--seeds', type=int, nargs='+', default=[42])
    ap.add_argument('--splits_dir', default='data/splits', help='folder with the published split files')
    ap.add_argument('--data_root', default='./data_raw',
                    help='torchvision download folder (not the data/ folder of the repository)')
    ap.add_argument('--hf_cache', default='./hf_cache', help='Hugging Face cache folder')
    ap.add_argument('--out_dir', default='./results')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--reference_labels', default=None,
                    help='reference test labels, e.g. data/labels/<DATASET>/<prefix>_labels_test.npy '
                         '(partition of seed 42)')
    args = ap.parse_args()
    c = DATASETS[args.dataset]
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"ConvMixer-TC | {args.dataset} | classes={c['n_classes']} epochs={c['epochs']} "
          f"seeds={args.seeds} device={DEVICE}")

    rows = [run_seed(args, c, s) for s in args.seeds]
    key = f"{c['prefix']}_convmixer_tc"
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out_dir, f'{key}_per_seed_metrics.csv'), index=False)
    cols = ['accuracy', 'balanced_accuracy', 'macro_f1', 'weighted_f1', 'precision_macro', 'recall_macro',
            'mcc', 'kappa', 'top5_accuracy', 'mrr', 'mean_rank', 'avg_train_epoch_s', 'total_train_s',
            'infer_ms_per_img']
    summary = {'model': key, 'dataset': args.dataset, 'n_seeds': len(df),
               'n_params': int(df['n_params'].iloc[0]), 'model_size_mb': float(df['model_size_mb'].iloc[0]),
               'seeds': ','.join(map(str, args.seeds))}
    for col in cols:
        summary[f'{col}_mean'] = round(float(df[col].mean()), 4)
        summary[f'{col}_std'] = round(float(df[col].std(ddof=1)) if len(df) > 1 else 0.0, 4)
    pd.DataFrame([summary]).to_csv(os.path.join(args.out_dir, f'{key}_summary_metrics.csv'), index=False)
    print(f"\nSummary ({key}): accuracy = {summary['accuracy_mean']:.4f} +- {summary['accuracy_std']:.4f}, "
          f"macro-F1 = {summary['macro_f1_mean']:.4f} +- {summary['macro_f1_std']:.4f}")
    print(f'Results in {args.out_dir}/')


if __name__ == '__main__':
    main()