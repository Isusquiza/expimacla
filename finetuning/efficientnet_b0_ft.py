# -*- coding: utf-8 -*-
"""
EfficientNet-B0 fine-tuning (EfficientNet-FT), multi-seed, six datasets.

Datasets: UCM | CIFAR100 | FOOD101 | DTD | SUN397 | CALTECH256

Recipe (identical for every dataset)
  - timm 'efficientnet_b0', ImageNet-pretrained, all weights fine-tuned
  - AdamW, lr = 1e-4, weight decay = 1e-5
  - ReduceLROnPlateau on validation log-loss (factor 0.1, patience 5)
  - cross-entropy loss (no label smoothing, mixup, gradient clipping or EMA)
  - 20 epochs; the checkpoint with the best validation macro-F1 is evaluated on the test set
  - train: Resize(256) + RandomCrop(224) + horizontal flip (UCM also: vertical flip p=0.3,
    rotation +-20 deg); evaluation: Resize(256) + CenterCrop(224); ImageNet normalization

Data partitions
  The model is trained on the SAME partitions as every other pipeline of the paper, read from
  the split files in --splits_dir (the `data/splits/` folder of this repository):
    UCM, SUN397, CALTECH256 : <prefix>_split_indices_seed<S>.npz, or <prefix>_split_indices.npz
                              for seed 42 (stratified 70/15/15). A missing file is an error.
    FOOD101                 : seed 42 -> train/val indices of <prefix>_split_indices.npz;
                              official test set.
    CIFAR100, FOOD101 (other seeds): official test set; stratified 10% of the official training
                              set as validation (scikit-learn, random_state = seed), as stated
                              in the paper.
    DTD                     : seed 42 -> official partition 1; other seeds -> official test set,
                              and the official train+val pool re-split (stratified) with the
                              same validation size.
  Fine-tuning needs the images: the datasets are read from Hugging Face (UCM, SUN397) or
  torchvision (the others). With --reference_labels, the test labels are compared with the
  reference labels in data/labels/ (seed-42 partition), to confirm that the test set is the same.

Outputs (in --out_dir)
  <prefix>_efficientnet_ft_seed<S>_preds.npz   y_true, y_pred, y_prob of the test set
  <prefix>_efficientnet_ft_per_seed_metrics.csv
  <prefix>_efficientnet_ft_summary_metrics.csv  mean and standard deviation over the seeds

Usage (from the repository root)
  python finetuning/efficientnet_b0_ft.py --dataset CALTECH256 --splits_dir data/splits --out_dir ./results
  python finetuning/efficientnet_b0_ft.py --dataset UCM --seeds 42 \
         --reference_labels data/labels/UCM/ucm_labels_test.npy
"""
import argparse
import gc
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
                             log_loss, matthews_corrcoef, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset
from tqdm.auto import tqdm

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
warnings.filterwarnings('ignore')

# dataset: prefix, number of classes, epochs, batch size, how the split is obtained
DATASETS = {
    'UCM':        dict(prefix='ucm',        n_classes=21,  epochs=20, batch=32, split='hf_npz'),
    'CIFAR100':   dict(prefix='cifar100',   n_classes=100, epochs=20, batch=64, split='cifar_official'),
    'FOOD101':    dict(prefix='food101',    n_classes=101, epochs=20, batch=64, split='food_official_npz'),
    'DTD':        dict(prefix='dtd',        n_classes=47,  epochs=20, batch=64, split='dtd_official'),
    'SUN397':     dict(prefix='sun397',     n_classes=397, epochs=20, batch=64, split='hf_npz'),
    'CALTECH256': dict(prefix='caltech256', n_classes=257, epochs=20, batch=64, split='caltech_npz'),
}
HF_REPOS = {'UCM': 'blanchon/UC_Merced', 'SUN397': '1aurent/SUN397'}
LR, WEIGHT_DECAY = 1e-4, 1e-5
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ============================================================================ transforms
def to_rgb(img):
    return img.convert('RGB')


def make_transform(train, dataset):
    if train:
        ops = [T.Resize(256), T.Lambda(to_rgb), T.RandomCrop(224), T.RandomHorizontalFlip()]
        if dataset == 'UCM':
            ops += [T.RandomVerticalFlip(0.3), T.RandomRotation(20)]
    else:
        ops = [T.Resize(256), T.Lambda(to_rgb), T.CenterCrop(224)]
    return T.Compose(ops + [T.ToTensor(), T.Normalize(MEAN, STD)])


# ============================================================================ partitions
def stratified_val(labels, seed, val_fraction):
    idx = np.arange(len(labels))
    return train_test_split(idx, test_size=val_fraction, stratify=labels, random_state=seed)


def read_split_file(splits_dir, prefix, seed):
    """Train/val/test indices from the published split files (never generated here)."""
    candidates = [os.path.join(splits_dir, f'{prefix}_split_indices_seed{seed}.npz')]
    if seed == 42:
        candidates.append(os.path.join(splits_dir, f'{prefix}_split_indices.npz'))
    for path in candidates:
        if os.path.exists(path):
            with np.load(path, allow_pickle=False) as z:
                print(f'  seed {seed}: partition read from {os.path.basename(path)}')
                return tuple(z[k].astype(int) for k in ('train_idx', 'val_idx', 'test_idx'))
    raise FileNotFoundError(f'no split file for {prefix}, seed {seed} in {splits_dir}: '
                            f'expected {[os.path.basename(c) for c in candidates]}')


class HFImages(Dataset):
    def __init__(self, hf, indices, transform):
        self.hf, self.indices, self.transform = hf, [int(i) for i in indices], transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, pos):
        item = self.hf[self.indices[pos]]
        return self.transform(item['image'].convert('RGB')), item['label']


def build_loaders(args, cfg, seed):
    tf_tr, tf_ev = make_transform(True, args.dataset), make_transform(False, args.dataset)
    kw = dict(num_workers=args.workers, pin_memory=torch.cuda.is_available(),
              persistent_workers=args.workers > 0)
    bs, root, split = cfg['batch'], args.data_root, cfg['split']

    def loaders(train_ds, val_ds, test_ds):
        return (DataLoader(train_ds, bs, shuffle=True, **kw),
                DataLoader(val_ds, bs, shuffle=False, **kw),
                DataLoader(test_ds, bs, shuffle=False, **kw))

    if split == 'hf_npz':                                   # UCM, SUN397: Hugging Face order
        from datasets import load_dataset
        d = load_dataset(HF_REPOS[args.dataset], cache_dir=args.hf_cache)
        hf = d['train'] if 'train' in d else d[list(d.keys())[0]]
        tr, va, te = read_split_file(args.splits_dir, cfg['prefix'], seed)
        return loaders(HFImages(hf, tr, tf_tr), HFImages(hf, va, tf_ev), HFImages(hf, te, tf_ev))

    if split == 'caltech_npz':                              # Caltech-256: torchvision order
        full_tr = tvd.Caltech256(root, download=True, transform=tf_tr)
        full_ev = tvd.Caltech256(root, download=False, transform=tf_ev)
        tr, va, te = read_split_file(args.splits_dir, cfg['prefix'], seed)
        return loaders(Subset(full_tr, tr), Subset(full_ev, va), Subset(full_ev, te))

    if split == 'cifar_official':                           # official test; 10% of train as val
        full_tr = tvd.CIFAR100(root, train=True, download=True, transform=tf_tr)
        full_ev = tvd.CIFAR100(root, train=True, download=True, transform=tf_ev)
        test = tvd.CIFAR100(root, train=False, download=True, transform=tf_ev)
        tr, va = stratified_val(np.array(full_tr.targets), seed, 0.1)
        return loaders(Subset(full_tr, tr), Subset(full_ev, va), test)

    if split == 'food_official_npz':                        # official test; 10% of train as val
        full_tr = tvd.Food101(root, 'train', download=True, transform=tf_tr)
        full_ev = tvd.Food101(root, 'train', download=True, transform=tf_ev)
        test = tvd.Food101(root, 'test', download=True, transform=tf_ev)
        main_file = os.path.join(args.splits_dir, f"{cfg['prefix']}_split_indices.npz")
        if seed == 42:
            if not os.path.exists(main_file):
                raise FileNotFoundError(main_file)
            with np.load(main_file, allow_pickle=False) as z:
                tr, va = z['train_idx'].astype(int), z['val_idx'].astype(int)
            print('  seed 42: train/val read from the split file; official test set')
        else:
            tr, va = stratified_val(np.array(full_tr._labels), seed, 0.1)
        return loaders(Subset(full_tr, tr), Subset(full_ev, va), test)

    if split == 'dtd_official':                             # official partition 1
        dtd = lambda s, t: tvd.DTD(root, s, partition=1, transform=t, download=True)
        train_o, val_o, test = dtd('train', tf_tr), dtd('val', tf_ev), dtd('test', tf_ev)
        if seed == 42:
            return loaders(train_o, val_o, test)
        pool_labels = np.array(list(train_o._labels) + list(val_o._labels))
        pool_tr = ConcatDataset([dtd('train', tf_tr), dtd('val', tf_tr)])
        pool_ev = ConcatDataset([dtd('train', tf_ev), val_o])
        tr, va = stratified_val(pool_labels, seed, len(val_o) / (len(train_o) + len(val_o)))
        return loaders(Subset(pool_tr, tr), Subset(pool_ev, va), test)

    raise ValueError(split)


# ============================================================================ model
def build_model(n_classes):
    import timm
    model = timm.create_model('efficientnet_b0', pretrained=True)
    if hasattr(model, 'classifier') and isinstance(model.classifier, nn.Linear):
        model.classifier = nn.Linear(model.classifier.in_features, n_classes)
    else:
        model.reset_classifier(num_classes=n_classes)
    return model.to(DEVICE)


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
    total = sum(p.numel() for p in m.parameters())
    trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    mb = (sum(p.nelement() * p.element_size() for p in m.parameters())
          + sum(b.nelement() * b.element_size() for b in m.buffers())) / 1024 ** 2
    return int(total), int(trainable), float(mb)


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
def run_seed(args, cfg, seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    n_classes, epochs = cfg['n_classes'], cfg['epochs']
    train_dl, val_dl, test_dl = build_loaders(args, cfg, seed)
    model = build_model(n_classes)
    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.1, patience=5)
    best_f1, best_state, epoch_times = -1.0, None, []
    for ep in range(epochs):
        t0 = time.time()
        model.train()
        run_loss, n_seen = 0.0, 0
        for x, y in tqdm(train_dl, desc=f'epoch {ep + 1}/{epochs}', leave=False):
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            opt.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()
            run_loss += loss.item() * x.size(0)
            n_seen += x.size(0)
        epoch_times.append(time.time() - t0)
        yv, pv, prv = evaluate(model, val_dl)                # val log-loss -> scheduler, macro-F1 -> selection
        try:
            val_loss = log_loss(yv, prv, labels=list(range(n_classes)))
        except Exception:
            val_loss = run_loss / max(n_seen, 1)
        f1 = f1_score(yv, pv, average='macro', zero_division=0)
        sched.step(val_loss)
        print(f'  epoch {ep + 1}/{epochs}: {epoch_times[-1]:.0f} s, val macro-F1 = {f1:.4f}')
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    yt, yp, pr = evaluate(model, test_dl)
    if args.reference_labels:
        check_reference_labels(args.reference_labels, yt)

    key = f"{cfg['prefix']}_efficientnet_ft_seed{seed}"
    np.savez_compressed(os.path.join(args.out_dir, f'{key}_preds.npz'),
                        y_true=yt.astype(np.int64), y_pred=yp.astype(np.int64), y_prob=pr.astype(np.float32))
    m = full_metrics(yt, yp, pr, n_classes)
    total, trainable, mb = model_stats(model)
    m.update({'seed': seed, 'n_params_total': total, 'n_params_trainable': trainable,
              'model_size_mb': round(mb, 4), 'avg_train_epoch_s': round(float(np.mean(epoch_times)), 4),
              'total_train_s': round(float(np.sum(epoch_times)), 2),
              'infer_ms_per_img': round(inference_ms(model, test_dl), 4),
              'best_val_f1': round(best_f1, 4), 'n_test': int(len(yt))})
    print(f"  {key}: acc = {m['accuracy']:.4f}, macro-F1 = {m['macro_f1']:.4f}, params = {total:,}")
    del model, opt
    torch.cuda.empty_cache()
    gc.collect()
    return m


def main():
    import pandas as pd
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', required=True, choices=list(DATASETS))
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 456, 789, 1024])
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
    cfg = DATASETS[args.dataset]
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"EfficientNet-B0 FT | {args.dataset} | classes={cfg['n_classes']} epochs={cfg['epochs']} "
          f"seeds={args.seeds} device={DEVICE}")

    rows = [run_seed(args, cfg, s) for s in args.seeds]
    key = f"{cfg['prefix']}_efficientnet_ft"
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out_dir, f'{key}_per_seed_metrics.csv'), index=False)
    cols = ['accuracy', 'balanced_accuracy', 'macro_f1', 'weighted_f1', 'precision_macro', 'recall_macro',
            'mcc', 'kappa', 'top5_accuracy', 'mrr', 'mean_rank', 'avg_train_epoch_s', 'total_train_s',
            'infer_ms_per_img']
    summary = {'model': key, 'dataset': args.dataset, 'n_seeds': len(df), 'variant': 'efficientnet_b0',
               'n_params_total': int(df['n_params_total'].iloc[0]),
               'n_params_trainable': int(df['n_params_trainable'].iloc[0]),
               'model_size_mb': float(df['model_size_mb'].iloc[0]),
               'seeds': ','.join(map(str, args.seeds))}
    for c in cols:
        summary[f'{c}_mean'] = round(float(df[c].mean()), 4)
        summary[f'{c}_std'] = round(float(df[c].std(ddof=1)) if len(df) > 1 else 0.0, 4)
    pd.DataFrame([summary]).to_csv(os.path.join(args.out_dir, f'{key}_summary_metrics.csv'), index=False)
    print(f"\nSummary ({key}): accuracy = {summary['accuracy_mean']:.4f} +- {summary['accuracy_std']:.4f}, "
          f"macro-F1 = {summary['macro_f1_mean']:.4f} +- {summary['macro_f1_std']:.4f}")
    print(f'Results in {args.out_dir}/')


if __name__ == '__main__':
    main()