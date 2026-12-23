# -*- coding: utf-8 -*-
"""
Bamboo ViT-B/16 fine-tuning (Bamboo-FT) on the six datasets of the paper.

Part of the code for
  E. Isusquiza, D. Moctezuma, and E. S. Tellez, "Trade-offs in Image Classification: An
  Experimental Comparison of Neural Architectures Across Diverse Datasets," IEEE Access, 2026.

Model (all datasets)
  timm 'vit_base_patch16_224' initialized with the Bamboo checkpoint
  (Bamboo_v0-1_ViT-B16.pth.tar.convert, from the official Bamboo release; pass its path with
  --checkpoint). The ViT head is removed and replaced by LayerNorm -> Dropout(0.2) -> Linear(768, C).
  --mode finetune (default, used in the paper) trains all weights; --mode linear_probe freezes the
  backbone.

Common recipe
  AdamW (weight decay 1e-4), base lr 3e-4, CosineAnnealingLR over the epochs (eta_min 1e-6, one
  step per epoch), cross-entropy with label smoothing 0.1, gradient clipping 1.0, full precision
  (fp32: with fp16 autocast the Bamboo ViT overflows and does not train). The checkpoint with the
  best validation score is evaluated on the test set.

Per-dataset settings (exactly those of the runs reported in the paper)
  dataset     epochs batch workers selection   backbone lr   normalization   source / partition
  UCM         30     32    0       val acc     3e-4          ImageNet        HF blanchon/UC_Merced, split file
  SUN397      20     64    2       val acc     3e-4          ImageNet        HF 1aurent/SUN397, split file
  CIFAR100    20     128   2       val acc     3e-4          CIFAR-100       official test; 10% of train as val
  FOOD101     20     64    2       val acc     3e-5 (x0.1)   ImageNet        official test; split file (train/val)
  CALTECH256  20     64    2       val mac-F1  3e-4          CIFAR-100*      torchvision, split file per seed
  DTD         20     128   2       val acc     3e-4          ImageNet        official partition 1
  (* the Caltech-256 runs normalize with the CIFAR-100 statistics; grayscale images are repeated
  to three channels.) The augmentations of each dataset are in make_transforms().

Seeds
  The paper reports seed 42 for every dataset and seeds 42, 123, 456, 789 and 1024 for
  Caltech-256 (Section V-C). UCM and SUN397 also accept the seeds that have a split file;
  CIFAR100, FOOD101 and DTD only seed 42. This script fixes the Python, NumPy and PyTorch seeds of
  every run; the original single-seed runs of FOOD101 and SUN397 did not fix them, and GPU
  kernels are not deterministic, so retraining reproduces the reported accuracies up to run-to-run
  variation, not bit for bit. The exact test-set predictions of the paper are in
  data/paper_snapshot/.

Outputs (in --out_dir)
  bamboo_finetuning_<prefix>_seed<S>_preds.npz    y_true, y_pred, y_prob of the test set
  bamboo_finetuning_<prefix>_seed<S>_epochs.csv   per-epoch loss and validation scores
  bamboo_finetuning_<prefix>_per_seed_metrics.csv, bamboo_finetuning_<prefix>_summary_metrics.csv

Usage
  python finetuning/bamboo_ft.py --dataset SUN397 --checkpoint Bamboo_v0-1_ViT-B16.pth.tar.convert
  python finetuning/bamboo_ft.py --dataset CALTECH256 --seeds 42 123 456 789 1024 \
         --reference_labels data/labels/CALTECH256/caltech256_labels_test.npy
"""
import argparse
import csv
import gc
import json
import os
import random
import time
import warnings

import numpy as np
import timm
import torch
import torch.nn as nn
import torchvision.datasets as tvd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score, f1_score,
                             matthews_corrcoef, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms as T
from tqdm.auto import tqdm

warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

BASE_LR, WEIGHT_DECAY, LABEL_SMOOTHING, CLIP_NORM, ETA_MIN = 3e-4, 1e-4, 0.1, 1.0, 1e-6
IMAGENET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
CIFAR100_STATS = ([0.5071, 0.4867, 0.4408], [0.2675, 0.2565, 0.2761])

DATASETS = {
    'UCM':        dict(prefix='ucm',        n_classes=21,  epochs=30, batch=32,  workers=0,
                       select='accuracy', backbone_lr_factor=1.0, bench_runs=200, seeds='split_files'),
    'SUN397':     dict(prefix='sun397',     n_classes=397, epochs=20, batch=64,  workers=2,
                       select='accuracy', backbone_lr_factor=1.0, bench_runs=100, seeds='split_files'),
    'CIFAR100':   dict(prefix='cifar100',   n_classes=100, epochs=20, batch=128, workers=2,
                       select='accuracy', backbone_lr_factor=1.0, bench_runs=200, seeds='42_only'),
    'FOOD101':    dict(prefix='food101',    n_classes=101, epochs=20, batch=64,  workers=2,
                       select='accuracy', backbone_lr_factor=0.1, bench_runs=200, seeds='42_only'),
    'CALTECH256': dict(prefix='caltech256', n_classes=257, epochs=20, batch=64,  workers=2,
                       select='macro_f1', backbone_lr_factor=1.0, bench_runs=200, seeds='split_files'),
    'DTD':        dict(prefix='dtd',        n_classes=47,  epochs=20, batch=128, workers=2,
                       select='accuracy', backbone_lr_factor=1.0, bench_runs=200, seeds='42_only'),
}
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ============================================================================ transforms
def gray_to_rgb(x):
    """Caltech-256 contains grayscale images: repeat the single channel three times."""
    return x.repeat(3, 1, 1) if x.shape[0] == 1 else x


def make_transforms(dataset):
    """(train, eval) transforms of each dataset, as in the runs reported in the paper."""
    if dataset == 'UCM':
        norm = T.Normalize(*IMAGENET)
        train = [T.Resize((224, 224)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                 T.RandomRotation(degrees=90), T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
                 T.ToTensor(), norm]
        evals = [T.Resize((224, 224)), T.ToTensor(), norm]
    elif dataset == 'SUN397':
        norm = T.Normalize(*IMAGENET)
        train = [T.Resize((256, 256)), T.RandomCrop((224, 224)), T.RandomHorizontalFlip(p=0.5),
                 T.RandomRotation(15), T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                 T.ToTensor(), norm]
        evals = [T.Resize((224, 224)), T.ToTensor(), norm]
    elif dataset == 'CIFAR100':
        norm = T.Normalize(*CIFAR100_STATS)
        train = [T.Resize((224, 224)), T.RandomCrop((224, 224), padding=16), T.RandomHorizontalFlip(),
                 T.RandomRotation(10), T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                 T.ToTensor(), norm]
        evals = [T.Resize((224, 224)), T.ToTensor(), norm]
    elif dataset == 'FOOD101':
        norm = T.Normalize(*IMAGENET)
        train = [T.Resize((256, 256)), T.RandomCrop((224, 224)), T.RandomHorizontalFlip(p=0.5),
                 T.RandomRotation(15), T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                 T.ToTensor(), norm]
        evals = [T.Resize((256, 256)), T.CenterCrop((224, 224)), T.ToTensor(), norm]
    elif dataset == 'CALTECH256':
        norm = T.Normalize(*CIFAR100_STATS)
        train = [T.Resize((256, 256)), T.RandomCrop((224, 224)), T.RandomRotation(15),
                 T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                 T.ToTensor(), T.Lambda(gray_to_rgb), norm]
        evals = [T.Resize((224, 224)), T.ToTensor(), T.Lambda(gray_to_rgb), norm]
    elif dataset == 'DTD':
        norm = T.Normalize(*IMAGENET)
        train = [T.Resize((256, 256)), T.RandomCrop(224), T.RandomHorizontalFlip(), T.ToTensor(), norm]
        evals = [T.Resize((256, 256)), T.CenterCrop(224), T.ToTensor(), norm]
    else:
        raise ValueError(dataset)
    return T.Compose(train), T.Compose(evals)


# ============================================================================ data
class IndexedImages(Dataset):
    """Images of a Hugging Face split or a torchvision dataset, selected by index, converted to RGB."""

    def __init__(self, source, indices, transform, hf=False):
        self.source, self.indices, self.transform, self.hf = source, [int(i) for i in indices], transform, hf

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, pos):
        if self.hf:
            item = self.source[self.indices[pos]]
            image, label = item['image'], item['label']
        else:
            image, label = self.source[self.indices[pos]]
        if image.mode != 'RGB':
            image = image.convert('RGB')
        return self.transform(image), label


def read_split(splits_dir, prefix, seed, keys=('train_idx', 'val_idx', 'test_idx')):
    """Indices from the published split files (data/splits/); never generated here."""
    candidates = [os.path.join(splits_dir, f'{prefix}_split_indices_seed{seed}.npz')]
    if seed == 42:
        candidates.append(os.path.join(splits_dir, f'{prefix}_split_indices.npz'))
    for path in candidates:
        if os.path.exists(path):
            with np.load(path, allow_pickle=False) as z:
                print(f'  seed {seed}: partition read from {os.path.basename(path)}')
                return tuple(z[k].astype(int) for k in keys)
    raise FileNotFoundError(f'no split file for {prefix}, seed {seed} in {splits_dir}: '
                            f'expected {[os.path.basename(c) for c in candidates]}')


def build_datasets(args, cfg, seed):
    tf_train, tf_eval = make_transforms(args.dataset)
    root, prefix = args.data_root, cfg['prefix']

    if args.dataset in ('UCM', 'SUN397'):
        from datasets import load_dataset
        repo = 'blanchon/UC_Merced' if args.dataset == 'UCM' else '1aurent/SUN397'
        d = load_dataset(repo, cache_dir=args.hf_cache)
        split = ('train' if (args.dataset == 'UCM' and 'train' in d) else list(d.keys())[0])
        hf = d[split]
        tr, va, te = read_split(args.splits_dir, prefix, seed)
        return (IndexedImages(hf, tr, tf_train, hf=True), IndexedImages(hf, va, tf_eval, hf=True),
                IndexedImages(hf, te, tf_eval, hf=True))

    if args.dataset == 'CALTECH256':
        full_tr = tvd.Caltech256(root, download=True, transform=tf_train)
        full_ev = tvd.Caltech256(root, download=False, transform=tf_eval)
        tr, va, te = read_split(args.splits_dir, prefix, seed)
        return Subset(full_tr, tr), Subset(full_ev, va), Subset(full_ev, te)

    if args.dataset == 'CIFAR100':
        full_tr = tvd.CIFAR100(root, train=True, download=True, transform=tf_train)
        full_ev = tvd.CIFAR100(root, train=True, download=False, transform=tf_eval)
        test = tvd.CIFAR100(root, train=False, download=True, transform=tf_eval)
        # the original runs regenerate the validation split; it is the published one (checked below)
        tr, va = train_test_split(np.arange(len(full_tr)), test_size=0.10,
                                  stratify=np.array(full_tr.targets), random_state=42)
        published = os.path.join(args.splits_dir, 'cifar100_split_indices_dino_order.npz')
        if os.path.exists(published):
            with np.load(published, allow_pickle=False) as z:
                same = set(tr.tolist()) == set(z['train_idx'].tolist()) and \
                       set(va.tolist()) == set(z['val_idx'].tolist())
            print(f'  train/val split {"matches" if same else "DOES NOT match"} {os.path.basename(published)}')
        return Subset(full_tr, tr), Subset(full_ev, va), test

    if args.dataset == 'FOOD101':
        base_train = tvd.Food101(root, split='train', download=True)
        base_test = tvd.Food101(root, split='test', download=True)
        tr, va = read_split(args.splits_dir, prefix, seed, keys=('train_idx', 'val_idx'))
        return (IndexedImages(base_train, tr, tf_train), IndexedImages(base_train, va, tf_eval),
                IndexedImages(base_test, range(len(base_test)), tf_eval))

    if args.dataset == 'DTD':
        dtd = lambda s, t: tvd.DTD(root, split=s, partition=1, download=True, transform=t)
        return dtd('train', tf_train), dtd('val', tf_eval), dtd('test', tf_eval)

    raise ValueError(args.dataset)


# ============================================================================ model
def load_bamboo_backbone(checkpoint_path):
    # the Bamboo release stores a full training checkpoint, so weights_only must be False:
    # load only the checkpoint of the official release
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    state_dict = checkpoint.get('state_dict', checkpoint)
    model = timm.create_model('vit_base_patch16_224', pretrained=False, num_classes=0)
    cleaned = {(k[7:] if k.startswith('module.') else k): v
               for k, v in state_dict.items() if not (k.startswith('head.') or k.startswith('module.head.'))}
    model.load_state_dict(cleaned, strict=False)
    model.head = nn.Identity()
    return model


class BambooClassifier(nn.Module):
    def __init__(self, backbone, num_classes, num_features=768, mode='finetune'):
        super().__init__()
        self.backbone = backbone
        self.classifier = nn.Sequential(nn.LayerNorm(num_features), nn.Dropout(0.2),
                                        nn.Linear(num_features, num_classes))
        if mode == 'linear_probe':
            for p in self.backbone.parameters():
                p.requires_grad = False

    def forward(self, x):
        return self.classifier(self.backbone(x))


def make_optimizer(model, mode, backbone_lr_factor):
    if mode == 'linear_probe':
        return torch.optim.AdamW(model.classifier.parameters(), lr=BASE_LR, weight_decay=WEIGHT_DECAY)
    if backbone_lr_factor == 1.0:
        return torch.optim.AdamW(model.parameters(), lr=BASE_LR, weight_decay=WEIGHT_DECAY)
    return torch.optim.AdamW([                          # FOOD101: lower lr for the backbone
        {'params': model.backbone.parameters(), 'lr': BASE_LR * backbone_lr_factor},
        {'params': model.classifier.parameters(), 'lr': BASE_LR},
    ], weight_decay=WEIGHT_DECAY)


# ============================================================================ metrics
def full_metrics(y_true, y_pred, prob, n_classes):
    order = np.argsort(-prob, axis=1)
    ranks = np.array([int(np.where(order[i] == y_true[i])[0][0]) + 1 for i in range(len(y_true))])
    return {'accuracy': accuracy_score(y_true, y_pred),
            'balanced_accuracy': balanced_accuracy_score(y_true, y_pred),
            'macro_f1': f1_score(y_true, y_pred, average='macro', zero_division=0),
            'weighted_f1': f1_score(y_true, y_pred, average='weighted', zero_division=0),
            'precision_macro': precision_score(y_true, y_pred, average='macro', zero_division=0),
            'recall_macro': recall_score(y_true, y_pred, average='macro', zero_division=0),
            'mcc': matthews_corrcoef(y_true, y_pred), 'kappa': cohen_kappa_score(y_true, y_pred),
            'top5_accuracy': float(np.mean(ranks <= min(5, n_classes))),
            'top10_accuracy': float(np.mean(ranks <= min(10, n_classes))),
            'mrr': float(np.mean(1.0 / ranks)), 'mean_rank': float(np.mean(ranks))}


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    yt, yp, pr, loss_sum, t0 = [], [], [], 0.0, time.perf_counter()
    for x, y in tqdm(loader, desc='eval', leave=False):
        x, y = x.to(DEVICE), torch.as_tensor(y).to(DEVICE)
        logits = model(x)
        loss_sum += criterion(logits, y).item() * x.size(0)
        pr.append(torch.softmax(logits, 1).cpu().numpy())
        yp.append(logits.argmax(1).cpu().numpy())
        yt.append(y.cpu().numpy())
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    yt, yp, pr = np.concatenate(yt), np.concatenate(yp), np.concatenate(pr)
    return yt, yp, pr, loss_sum / len(yt), (time.perf_counter() - t0) / len(yt) * 1000


@torch.no_grad()
def latency_batch1(model, n_runs, n_warmup=20):
    """Latency of one image (batch size 1), as reported in the paper."""
    model.eval()
    x = torch.randn(1, 3, 224, 224, device=DEVICE)
    for _ in range(n_warmup):
        model(x)
    times = []
    for _ in range(n_runs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model(x)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    return {'latency_mean_ms': float(np.mean(times)), 'latency_p95_ms': float(np.percentile(times, 95)),
            'throughput_fps': float(1000 / np.mean(times))}


def check_reference_labels(path, y_test):
    """Compares the test labels with the reference labels (.npy) or a split file with test_labels."""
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
    torch.backends.cudnn.benchmark = args.dataset == 'CALTECH256'
    epochs, n_classes = cfg['epochs'], cfg['n_classes']
    kw = dict(num_workers=cfg['workers'], pin_memory=torch.cuda.is_available(),
              persistent_workers=cfg['workers'] > 0)
    train_ds, val_ds, test_ds = build_datasets(args, cfg, seed)
    train_dl = DataLoader(train_ds, cfg['batch'], shuffle=True, **kw)
    val_dl = DataLoader(val_ds, cfg['batch'], shuffle=False, **kw)
    test_dl = DataLoader(test_ds, cfg['batch'], shuffle=False, **kw)
    print(f'  train={len(train_ds):,}  val={len(val_ds):,}  test={len(test_ds):,}')

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f'Bamboo checkpoint not found: {args.checkpoint}')
    model = BambooClassifier(load_bamboo_backbone(args.checkpoint), n_classes, mode=args.mode).to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    key = f"bamboo_finetuning_{cfg['prefix']}_seed{seed}"
    history, best_score, best_state, epoch_times = [], -1.0, None, []

    if args.eval_only:                                   # evaluate a fine-tuned model saved earlier
        state = torch.load(args.eval_only, map_location=DEVICE, weights_only=False)
        model.load_state_dict(state.get('model_state_dict', state))
    else:
        opt = make_optimizer(model, args.mode, cfg['backbone_lr_factor'])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=ETA_MIN)
        for ep in range(epochs):
            t0 = time.time()
            model.train()
            loss_sum, n_seen = 0.0, 0
            for x, y in tqdm(train_dl, desc=f'epoch {ep + 1}/{epochs}', leave=False):
                x, y = x.to(DEVICE), torch.as_tensor(y).to(DEVICE)
                opt.zero_grad()
                loss = criterion(model(x), y)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=CLIP_NORM)
                opt.step()
                loss_sum += loss.item() * x.size(0)
                n_seen += x.size(0)
            epoch_times.append(time.time() - t0)
            yv, pv, _, val_loss, _ = evaluate(model, val_dl, criterion)
            val_acc = float(np.mean(yv == pv))
            val_f1 = f1_score(yv, pv, average='macro', zero_division=0)
            score = val_f1 if cfg['select'] == 'macro_f1' else val_acc
            improved = score > best_score
            if improved:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            history.append(dict(epoch=ep + 1, train_loss=loss_sum / n_seen, val_loss=val_loss,
                                val_accuracy=val_acc, val_macro_f1=val_f1, lr=opt.param_groups[-1]['lr'],
                                epoch_s=epoch_times[-1], best=improved))
            print(f'  epoch {ep + 1}/{epochs}: {epoch_times[-1]:.0f} s, val acc = {val_acc:.4f}, '
                  f'val macro-F1 = {val_f1:.4f}' + ('  (best)' if improved else ''))
            sched.step()
        model.load_state_dict(best_state)
        if args.save_checkpoint:
            torch.save(best_state, os.path.join(args.out_dir, f'{key}_best.pth'))
        with open(os.path.join(args.out_dir, f'{key}_epochs.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(history[0]))
            w.writeheader()
            w.writerows(history)

    yt, yp, pr, _, test_ms = evaluate(model, test_dl, criterion)
    if args.reference_labels:
        check_reference_labels(args.reference_labels, yt)
    np.savez_compressed(os.path.join(args.out_dir, f'{key}_preds.npz'),
                        y_true=yt.astype(np.int64), y_pred=yp.astype(np.int64), y_prob=pr.astype(np.float32))
    m = full_metrics(yt, yp, pr, n_classes)
    m.update(latency_batch1(model, cfg['bench_runs']))
    m.update({'seed': seed, 'n_test': int(len(yt)), 'test_batch_ms_per_img': test_ms,
              'n_params_total': sum(p.numel() for p in model.parameters()),
              'n_params_trainable': sum(p.numel() for p in model.parameters() if p.requires_grad),
              'best_val_score': best_score if not args.eval_only else None, 'selection': cfg['select'],
              'avg_train_epoch_s': float(np.mean(epoch_times)) if epoch_times else None})
    print(f"  {key}: acc = {m['accuracy']:.4f}, macro-F1 = {m['macro_f1']:.4f}, "
          f"latency = {m['latency_mean_ms']:.2f} ms")
    del model
    torch.cuda.empty_cache()
    gc.collect()
    return m


def main():
    import pandas as pd
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', required=True, choices=list(DATASETS))
    ap.add_argument('--checkpoint', default='Bamboo_v0-1_ViT-B16.pth.tar.convert',
                    help='path to the Bamboo ViT-B/16 checkpoint')
    ap.add_argument('--mode', default='finetune', choices=['finetune', 'linear_probe'])
    ap.add_argument('--seeds', type=int, nargs='+', default=[42])
    ap.add_argument('--splits_dir', default='data/splits', help='folder with the published split files')
    ap.add_argument('--data_root', default='./data_raw', help='torchvision download folder')
    ap.add_argument('--hf_cache', default='./hf_cache', help='Hugging Face cache folder')
    ap.add_argument('--out_dir', default='./results')
    ap.add_argument('--reference_labels', default=None,
                    help='reference test labels (.npy), e.g. data/labels/<DATASET>/<prefix>_labels_test.npy')
    ap.add_argument('--save_checkpoint', action='store_true', help='also save the best fine-tuned weights')
    ap.add_argument('--eval_only', default=None, metavar='WEIGHTS',
                    help='skip training and evaluate fine-tuned weights saved earlier')
    args = ap.parse_args()
    cfg = DATASETS[args.dataset]
    if cfg['seeds'] == '42_only' and args.seeds != [42]:
        raise SystemExit(f'{args.dataset} was run with seed 42 only (official or single partition)')
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Bamboo-FT | {args.dataset} | classes={cfg['n_classes']} epochs={cfg['epochs']} "
          f"batch={cfg['batch']} mode={args.mode} seeds={args.seeds} device={DEVICE}")

    rows = [run_seed(args, cfg, s) for s in args.seeds]
    base = f"bamboo_finetuning_{cfg['prefix']}"
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out_dir, f'{base}_per_seed_metrics.csv'), index=False)
    cols = ['accuracy', 'balanced_accuracy', 'macro_f1', 'weighted_f1', 'top5_accuracy', 'top10_accuracy',
            'mrr', 'mean_rank', 'latency_mean_ms']
    summary = {'model': base, 'dataset': args.dataset, 'n_seeds': len(df), 'mode': args.mode,
               'seeds': ','.join(map(str, args.seeds)), 'config': json.dumps(cfg)}
    for c in cols:
        summary[f'{c}_mean'] = round(float(df[c].mean()), 4)
        summary[f'{c}_std'] = round(float(df[c].std(ddof=1)) if len(df) > 1 else 0.0, 4)
    pd.DataFrame([summary]).to_csv(os.path.join(args.out_dir, f'{base}_summary_metrics.csv'), index=False)
    print(f"\nSummary ({base}): accuracy = {summary['accuracy_mean']:.4f} +- {summary['accuracy_std']:.4f}")
    print(f'Results in {args.out_dir}/')


if __name__ == '__main__':
    main()
