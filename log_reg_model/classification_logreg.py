# ============================================================================
# LOGISTIC REGRESSION CLASSIFICATION — MULTI-EMBEDDING
# ============================================================================
#
# Evaluates a Logistic Regression classifier on top of frozen embeddings
# produced by any model (DINOv2, CLIP, SigLIP,
# MAE, ViT, ResNet, ConvNeXt, etc.).
#
# Expected directory layout (output of extract_embeddings.py):
#   {BASE_DIR}/{DATASET}/{MODEL_NAME}/{PREFIX}_{MODEL_NAME}_embeddings_{split}.npy
#
# USAGE MODES:
#   A) Single embedding model  → set EMBEDDING_MODELS = ['dino_v2_large']
#   B) Multiple models         → EMBEDDING_MODELS = ['dino_v2_large', 'clip_vit_l14', ...]
#
# OUTPUTS (per embedding model):
#   • {prefix}_{model}_LR_metrics.csv       — scalar metrics
#   • {prefix}_{model}_LR_per_class.csv     — per-class breakdown
#   • {prefix}_{model}_LR_predictions.csv   — sample-level predictions
#   • {prefix}_{model}_LR_preds.npz         — compressed arrays for CompStats
#   • {prefix}_{model}_confusion_LR.csv     — confusion matrix
#   • {prefix}_comparison_all_models.csv    — global comparison table
# ============================================================================

import os
import time
import warnings
import numpy as np
import pandas as pd
from collections import Counter
from tqdm import tqdm

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    precision_recall_fscore_support, confusion_matrix,
)

warnings.filterwarnings('ignore')


# ============================================================================
# SECTION 1 — CONFIGURATION  ← EDIT HERE
# ============================================================================

# -- Dataset ------------------------------------------------------------------
# Options: 'UCM' | 'DTD' | 'CALTECH101' | 'CALTECH256' | 'SUN397' | 'CIFAR100' | 'FOOD101'
DATASET_NAME = 'CIFAR100'

# -- Embedding models to evaluate ---------------------------------------------
# List of MODEL_NAME values already extracted with extract_embeddings_multimodel_v3.py.
# The script processes each one in sequence and saves a global comparison at the end.
EMBEDDING_MODELS = [
     'vit_b_16',
    #  'dino_v2_large',       # dim=1024
    # 'dino_v2_giant',     # dim=1536
    # 'siglip_so400m',     # dim=1152
    #  'clip_vit_b32',      # dim=512
    # 'clip_vit_l14',      # dim=768
    # 'mae_vit_l16',       # dim=1024
    # 'eva02_large',       # dim=1024
    # 'intern_vit_300m',   # dim=1024
    # 'convnext_large',    # dim=1536
    # 'resnet101',         # dim=2048
]

# -- Classifier flags ---------------------------------------------------------
RUN_LR = True    # Logistic Regression

# -- Paths --------------------------------------------------------------------
BASE_DIR = 'your_base_path_here'
# PREDS_DIR and OUTPUT_DIR are derived dynamically from DATASET_NAME (see below)

# -- Inference timing ---------------------------------------------------------
N_INFERENCE_RUNS = 100   # number of timed forward passes for latency estimation


# ============================================================================
# SECTION 2 — DATASET REGISTRY
# ============================================================================

DATASET_CONFIG = {
    'UCM': {
        'save_dir':    os.path.join(BASE_DIR, 'UCM'),
        'prefix':      'ucm',
        'num_classes': 21,
        'description': 'UC Merced Land Use (21 classes)',
        'class_names': [
            'agricultural', 'airplane', 'baseballdiamond', 'beach', 'buildings',
            'chaparral', 'denseresidential', 'forest', 'freeway', 'golfcourse',
            'harbor', 'intersection', 'mediumresidential', 'mobilehomepark', 'overpass',
            'parkinglot', 'river', 'runway', 'sparseresidential', 'storagetanks', 'tenniscourt',
        ],
    },
    'DTD': {
        'save_dir':    os.path.join(BASE_DIR, 'DTD'),
        'prefix':      'dtd',
        'num_classes': 47,
        'description': 'Describable Textures (47 classes)',
        'class_names': None,
    },
    'CALTECH256': {
        'save_dir':    os.path.join(BASE_DIR, 'CALTECH256'),
        'prefix':      'caltech256',
        'num_classes': 257,
        'description': 'Caltech-256 (257 classes)',
        'class_names': None,
    },
    'SUN397': {
        'save_dir':    os.path.join(BASE_DIR, 'SUN397'),
        'prefix':      'sun397',
        'num_classes': 397,
        'description': 'SUN-397 Scene Recognition (397 classes)',
        'class_names': None,
    },
    'CIFAR100': {
        'save_dir':    os.path.join(BASE_DIR, 'CIFAR100'),
        'prefix':      'cifar100',
        'num_classes': 100,
        'description': 'CIFAR-100 (100 classes)',
        'class_names': None,
    },
    'FOOD101': {
        'save_dir':    os.path.join(BASE_DIR, 'FOOD101'),
        'prefix':      'food101',
        'num_classes': 101,
        'description': 'Food-101 (101 classes)',
        'class_names': None,
    },
}

config      = DATASET_CONFIG[DATASET_NAME]
SAVE_DIR    = config['save_dir']
PREFIX      = config['prefix']
NUM_CLASSES = config['num_classes']
CLASS_NAMES = config['class_names']

# Directory layout derived from DATASET_NAME:
#   {BASE_DIR}/{DATASET}/                        <- SAVE_DIR
#   {BASE_DIR}/{DATASET}/{MODEL}/                <- embeddings + timing CSV
#   {BASE_DIR}/{DATASET}/{PREFIX}_split_indices.npz
#   {BASE_DIR}/{DATASET}/predictions/            <- PREDS_DIR (.npz for CompStats)
#   {BASE_DIR}/{DATASET}/classification/         <- metrics and per-class CSVs
PREDS_DIR  = os.path.join(SAVE_DIR, 'predictions')
OUTPUT_DIR = os.path.join(SAVE_DIR, 'compstats_results')   # reference path for CompStats

os.makedirs(PREDS_DIR, exist_ok=True)

print("=" * 80)
print("  LOGISTIC REGRESSION — MULTI-EMBEDDING CLASSIFICATION")
print("=" * 80)
print(f"\n  Dataset    : {DATASET_NAME} — {config['description']}")
print(f"  Models     : {EMBEDDING_MODELS}")
print(f"  Embeddings : {SAVE_DIR}/{{model}}/")
print(f"  Preds      : {PREDS_DIR}/  (for CompStats)")
print(f"  CompStats  : {OUTPUT_DIR}/")


# ============================================================================
# SECTION 3 — FORMATTING UTILITIES
# ============================================================================

def fmt_num(n: float) -> str:
    """Convert a large integer/float to a human-readable string (K / M / B / T)."""
    if n >= 1e12: return f"{n/1e12:.2f}T"
    if n >= 1e9:  return f"{n/1e9:.2f}B"
    if n >= 1e6:  return f"{n/1e6:.2f}M"
    if n >= 1e3:  return f"{n/1e3:.2f}K"
    return str(int(n))


def fmt_bytes(b: float) -> str:
    """Convert a byte count to a human-readable string (B / KB / MB / GB)."""
    if b >= 1e9: return f"{b/1e9:.2f} GB"
    if b >= 1e6: return f"{b/1e6:.2f} MB"
    if b >= 1e3: return f"{b/1e3:.2f} KB"
    return f"{b} B"


def fmt_time(s: float) -> str:
    """Convert a duration in seconds to a human-readable string (µs / ms / s / min / h)."""
    if s >= 3600: return f"{s/3600:.2f} h"
    if s >= 60:   return f"{s/60:.2f} min"
    if s >= 1:    return f"{s:.3f} s"
    if s >= 1e-3: return f"{s*1000:.4f} ms"
    return f"{s*1e6:.2f} µs"


# ============================================================================
# SECTION 4 — RANKING METRICS
# ============================================================================

def topk_acc(y_true: np.ndarray, y_proba: np.ndarray,
             classes: np.ndarray, k: int) -> float:
    """Compute top-k accuracy.

    For each sample the prediction is considered correct if the ground-truth
    label appears among the k classes with the highest predicted probability.

    Args:
        y_true:  1-D array of integer ground-truth labels, shape (N,).
        y_proba: 2-D probability matrix, shape (N, C).
        classes: Sorted array of unique class labels, shape (C,).
        k:       Number of top predictions to consider.

    Returns:
        Top-k accuracy in [0, 1].
    """
    k = min(k, len(classes))
    hits = sum(
        y_true[i] in classes[np.argsort(y_proba[i])[-k:]]
        for i in range(len(y_true))
    )
    return hits / len(y_true)


def mrr_score(y_true: np.ndarray, y_proba: np.ndarray,
              classes: np.ndarray) -> float:
    """Compute Mean Reciprocal Rank (MRR).

    MRR = mean(1 / rank_i), where rank_i is the 1-based position of the
    ground-truth label when predictions are sorted by descending probability.

    Args:
        y_true:  1-D array of integer ground-truth labels, shape (N,).
        y_proba: 2-D probability matrix, shape (N, C).
        classes: Sorted array of unique class labels, shape (C,).

    Returns:
        MRR score in (0, 1].
    """
    rr = []
    for i in range(len(y_true)):
        rank = np.where(classes[np.argsort(y_proba[i])[::-1]] == y_true[i])[0][0] + 1
        rr.append(1.0 / rank)
    return float(np.mean(rr))


def mean_rank_stats(y_true: np.ndarray, y_proba: np.ndarray,
                    classes: np.ndarray):
    """Compute mean, median, and std of the ground-truth rank across samples.

    The rank of a sample is the 1-based position of the correct class when
    predictions are sorted by descending probability (rank 1 = most confident).

    Args:
        y_true:  1-D array of integer ground-truth labels, shape (N,).
        y_proba: 2-D probability matrix, shape (N, C).
        classes: Sorted array of unique class labels, shape (C,).

    Returns:
        Tuple (mean_rank, median_rank, std_rank, ranks_array).
    """
    ranks = np.array([
        int(np.where(classes[np.argsort(y_proba[i])[::-1]] == y_true[i])[0][0]) + 1
        for i in range(len(y_true))
    ])
    return float(np.mean(ranks)), float(np.median(ranks)), float(np.std(ranks)), ranks


# ============================================================================
# SECTION 5 — MODEL SIZE / COMPLEXITY UTILITIES
# ============================================================================

def count_params(model) -> int:
    """Count the total number of learnable scalar parameters in a fitted model.

    Supports scikit-learn linear models (``coef_`` / ``intercept_``).

    Args:
        model: A fitted scikit-learn estimator.

    Returns:
        Total parameter count as an integer.
    """
    if hasattr(model, 'coef_'):
        return model.coef_.size + model.intercept_.size
    return 0


def model_bytes(model) -> int:
    """Return the memory footprint (in bytes) of a fitted model's parameters.

    Supports scikit-learn linear models (``coef_`` / ``intercept_``).

    Args:
        model: A fitted scikit-learn estimator.

    Returns:
        Memory footprint in bytes.
    """
    if hasattr(model, 'coef_'):
        return model.coef_.nbytes + model.intercept_.nbytes
    return 0


def clf_flops(input_dim: int, hidden_dims: list, n_classes: int) -> int:
    """Estimate the number of floating-point operations for one forward pass.

    For Logistic Regression this is a single linear layer followed by softmax:
        FLOPs = input_dim * n_classes  (linear)
              + n_classes              (bias add)
              + 3 * n_classes          (softmax: exp, sum, divide)

    Args:
        input_dim:   Dimensionality of the input embedding.
        hidden_dims: Unused for LR; kept for API compatibility.
        n_classes:   Number of output classes.

    Returns:
        Estimated FLOPs as an integer.
    """
    return input_dim * n_classes + n_classes + 3 * n_classes


# ============================================================================
# SECTION 6 — EMBEDDING LOADER
# ============================================================================

def load_embeddings(embedding_model: str):
    """Load pre-computed embeddings and labels for train, val, and test splits.

    Looks for files following the naming convention produced by
    ``extract_embeddings_multimodel_v3.py``:
        {SAVE_DIR}/{embedding_model}/{PREFIX}_{embedding_model}_{kind}_{split}.npy

    A legacy fallback (``{PREFIX}_dinov2_*``) is also tried for backwards
    compatibility with older extraction scripts.

    The val split is merged into the train split so the full labelled data is
    used for fitting the classifier, which is standard practice for linear
    probe evaluation.

    The extractor's average per-image inference time is read from the
    accompanying timing CSV when available; otherwise a default of 20 ms is
    used.

    Args:
        embedding_model: MODEL_NAME string (e.g. ``'dino_v2_large'``).

    Returns:
        Tuple of:
            X_train (np.ndarray): Training embeddings, shape (N_train, D).
            y_train (np.ndarray): Training labels, shape (N_train,).
            X_test  (np.ndarray): Test embeddings, shape (N_test, D).
            y_test  (np.ndarray): Test labels, shape (N_test,).
            classes (np.ndarray): Sorted unique class labels.
            emb_dim (int):        Embedding dimensionality D.
            emb_time_ms (float):  Average extractor latency per image in ms.

    Raises:
        FileNotFoundError: If neither the new nor legacy embedding file is found.
    """
    model_dir = os.path.join(SAVE_DIR, embedding_model)

    # Fallback: some older runs stored everything flat in SAVE_DIR
    if not os.path.isdir(model_dir):
        model_dir = SAVE_DIR

    def _path(kind: str, split: str) -> str:
        """Resolve the .npy path for a given (kind, split) pair."""
        new = os.path.join(model_dir, f'{PREFIX}_{embedding_model}_{kind}_{split}.npy')
        old = os.path.join(model_dir, f'{PREFIX}_dinov2_{kind}_{split}.npy')
        if os.path.exists(new): return new
        if os.path.exists(old): return old
        raise FileNotFoundError(
            f"Embedding file not found:\n  {new}\n  {old}\n"
            f"Run extract_embeddings_multimodel_v3.py with MODEL_NAME='{embedding_model}' first."
        )

    print(f"\n  Loading embeddings: {embedding_model}")
    X_tr = np.load(_path('embeddings', 'train'))
    X_va = np.load(_path('embeddings', 'val'))
    X_te = np.load(_path('embeddings', 'test'))
    y_tr = np.load(_path('labels', 'train'))
    y_va = np.load(_path('labels', 'val'))
    y_te = np.load(_path('labels', 'test'))

    # Merge train + val for fitting (no held-out val set needed for LR)
    X_train_full = np.vstack([X_tr, X_va])
    y_train_full = np.concatenate([y_tr, y_va])
    classes      = np.unique(y_train_full)
    emb_dim      = X_tr.shape[1]

    # Load extractor inference time from timing CSV if available
    emb_time_ms = 20.0  # default: 20 ms
    for timing_fname in [
        f'{PREFIX}_{embedding_model}_timing_summary.csv',
        f'{PREFIX}_dinov2_timing_summary.csv',
    ]:
        timing_path = os.path.join(model_dir, timing_fname)
        if os.path.exists(timing_path):
            tdf = pd.read_csv(timing_path)
            col = next((c for c in ('avg_inference_per_image_ms', 'per_image_inference_ms')
                        if c in tdf.columns), None)
            if col:
                emb_time_ms = float(tdf[col].values[0])
            break

    print(f"  dim={emb_dim} | train={len(y_train_full):,} | test={len(y_te):,} | "
          f"classes={len(classes)} | emb_time={emb_time_ms:.3f} ms")

    return X_train_full, y_train_full, X_te, y_te, classes, emb_dim, emb_time_ms


# ============================================================================
# SECTION 7 — RESULT CONTAINER
# ============================================================================

class ModelResult:
    """Container for all evaluation metrics of a (embedding_model, classifier) pair.

    Attributes:
        embedding_model (str): Name of the feature extractor used.
        clf_name (str):        Human-readable classifier name.
        clf_tag  (str):        Short tag used in output file names (e.g. ``'LR'``).
        m (dict):              Dictionary of scalar metrics populated by :meth:`compute`.
        _arrays (dict):        Internal store for numpy arrays and DataFrames.
    """

    def __init__(self, embedding_model: str, clf_name: str, clf_tag: str):
        self.embedding_model = embedding_model
        self.clf_name        = clf_name
        self.clf_tag         = clf_tag
        self.m               = {}
        self._arrays         = {}

    def compute(self, y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray,
                classes: np.ndarray, class_names,
                model, emb_dim: int, n_classes: int,
                train_time: float, emb_time_ms: float) -> 'ModelResult':
        """Compute and store all scalar and per-class metrics.

        Args:
            y_true:      Ground-truth labels for the test set, shape (N,).
            y_pred:      Hard predictions, shape (N,).
            y_proba:     Probability matrix, shape (N, C).
            classes:     Sorted unique class labels, shape (C,).
            class_names: List of human-readable class names, or None.
            model:       The fitted sklearn estimator (used for param counting).
            emb_dim:     Embedding dimensionality.
            n_classes:   Number of classes.
            train_time:  Wall-clock training time in seconds.
            emb_time_ms: Extractor inference time per image in milliseconds.

        Returns:
            self, to allow method chaining.
        """
        m = self.m

        # -- Classification metrics -------------------------------------------
        m['accuracy']          = accuracy_score(y_true, y_pred)
        m['balanced_accuracy'] = balanced_accuracy_score(y_true, y_pred)
        m['top1']              = m['accuracy']
        m['top3']              = topk_acc(y_true, y_proba, classes, 3)
        m['top5']              = topk_acc(y_true, y_proba, classes, 5)
        m['top10']             = topk_acc(y_true, y_proba, classes, min(10, len(classes)))
        m['mrr']               = mrr_score(y_true, y_proba, classes)

        mean_r, med_r, std_r, ranks = mean_rank_stats(y_true, y_proba, classes)
        m['mean_rank']   = mean_r
        m['median_rank'] = med_r
        m['std_rank']    = std_r

        p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(
            y_true, y_pred, average='macro',    zero_division=0)
        p_wt,  r_wt,  f1_wt,  _ = precision_recall_fscore_support(
            y_true, y_pred, average='weighted', zero_division=0)
        m['precision_macro']    = p_mac;  m['recall_macro']    = r_mac;  m['f1_macro']    = f1_mac
        m['precision_weighted'] = p_wt;   m['recall_weighted'] = r_wt;   m['f1_weighted'] = f1_wt

        # -- Classifier complexity --------------------------------------------
        m['n_parameters']     = count_params(model)
        m['model_size_bytes'] = model_bytes(model)
        m['model_size_mb']    = m['model_size_bytes'] / 1024**2
        m['classifier_flops'] = clf_flops(emb_dim, [], n_classes)
        m['train_time_sec']   = train_time
        m['n_train_samples']  = None   

        emb_flops_map = {
            'dino_v2_small': 22_000_000_000,  'dino_v2_base':  54_000_000_000,
            'dino_v2_large': 61_600_000_000,  'dino_v2_giant': 390_000_000_000,
            'clip_vit_b32':  4_360_000_000,   'clip_vit_l14':  81_100_000_000,
            'siglip_so400m': 132_000_000_000, 'vit_b_16':      17_600_000_000,
            'vit_l_16':      61_600_000_000,  'resnet50':       4_100_000_000,
            'resnet101':     7_800_000_000,   'convnext_large': 34_400_000_000,
        }
        m['extractor_flops'] = emb_flops_map.get(self.embedding_model, 61_600_000_000)
        m['total_flops']     = m['extractor_flops'] + m['classifier_flops']

        m['emb_time_ms'] = emb_time_ms

        # -- Store arrays for downstream saving -------------------------------
        self._arrays['y_true']  = y_true
        self._arrays['y_pred']  = y_pred
        self._arrays['y_proba'] = y_proba
        self._arrays['classes'] = classes
        self._arrays['ranks']   = ranks

        self._arrays['per_class'] = self._compute_per_class(
            y_true, y_pred, y_proba, classes, class_names)

        return self

    def add_inference_timing(self, inference_times_list: list,
                             n_samples: int, emb_time_ms: float) -> None:
        """Record classifier latency statistics from repeated timed forward passes.

        Computes per-sample statistics and combines them with the extractor
        latency to obtain end-to-end throughput figures.

        Args:
            inference_times_list: List of wall-clock durations (seconds) for
                                  each full forward pass over the test set.
            n_samples:            Number of test samples (used to normalise to
                                  per-image latency).
            emb_time_ms:          Average extractor latency per image in ms.
        """
        m = self.m
        t   = np.array(inference_times_list)
        per = t / n_samples   # seconds per sample

        m['clf_mean_ms']         = per.mean() * 1000
        m['clf_std_ms']          = per.std()  * 1000
        m['clf_p50_ms']          = np.percentile(per, 50) * 1000
        m['clf_p95_ms']          = np.percentile(per, 95) * 1000
        m['clf_p99_ms']          = np.percentile(per, 99) * 1000
        m['clf_per_sample_ms']   = per.mean() * 1000
        m['total_per_sample_ms'] = emb_time_ms + m['clf_per_sample_ms']
        m['throughput_imgs_s']   = 1000.0 / m['total_per_sample_ms']
        m['pct_emb']             = emb_time_ms / m['total_per_sample_ms'] * 100
        m['pct_clf']             = m['clf_per_sample_ms'] / m['total_per_sample_ms'] * 100

    def _compute_per_class(self, y_true: np.ndarray, y_pred: np.ndarray,
                           y_proba: np.ndarray, classes: np.ndarray,
                           class_names) -> pd.DataFrame:
        """Build a per-class metrics DataFrame.

        For each class the following metrics are computed:
            - support, accuracy, precision, recall, F1
            - top-3 and top-5 accuracy
            - MRR and mean rank
            - average predicted probability for the correct class
            - number of misclassified samples and the most frequent confusion target

        Args:
            y_true:      Ground-truth labels, shape (N,).
            y_pred:      Hard predictions, shape (N,).
            y_proba:     Probability matrix, shape (N, C).
            classes:     Sorted unique class labels, shape (C,).
            class_names: List of string names aligned with ``classes``, or None.

        Returns:
            DataFrame with one row per class.
        """
        prec, rec, f1, sup = precision_recall_fscore_support(
            y_true, y_pred, labels=classes, zero_division=0)
        rows = []
        for idx, cls in enumerate(classes):
            mask = y_true == cls
            if mask.sum() == 0:
                continue

            cls_proba   = y_proba[mask]
            cls_pred    = y_pred[mask]
            cls_true    = y_true[mask]
            cls_idx_arr = np.where(classes == cls)[0][0]

            avg_conf = float(np.mean(cls_proba[:, cls_idx_arr]))
            top3_    = sum(cls in classes[np.argsort(p)[-3:]] for p in cls_proba) / mask.sum()
            top5_    = sum(cls in classes[np.argsort(p)[-5:]] for p in cls_proba) / mask.sum()
            mrr_     = mrr_score(cls_true, cls_proba, classes)
            mean_r_, _, _, _ = mean_rank_stats(cls_true, cls_proba, classes)

            wrong    = cls_pred[cls_pred != cls]
            top_conf = Counter(wrong).most_common(1)

            rows.append({
                'class_id':           int(cls),
                'class_name':         (class_names[idx] if class_names and idx < len(class_names)
                                       else f"class_{cls}"),
                'support':            int(sup[idx]),
                'accuracy':           float((cls_pred == cls).mean()),
                'precision':          float(prec[idx]),
                'recall':             float(rec[idx]),
                'f1':                 float(f1[idx]),
                'top3_acc':           float(top3_),
                'top5_acc':           float(top5_),
                'mrr':                float(mrr_),
                'mean_rank':          float(mean_r_),
                'avg_probability':    avg_conf,
                'n_errors':           int((cls_pred != cls).sum()),
                'top_confused_with':  (int(top_conf[0][0]) if top_conf else None),
                'top_confused_count': (int(top_conf[0][1]) if top_conf else 0),
            })
        return pd.DataFrame(rows)

    def print_summary(self) -> None:
        """Print a concise summary of the most important metrics to stdout."""
        m = self.m
        print(f"""
  ─────────────────────────────────────────────────────────────────────
  {self.clf_name} + {self.embedding_model}
  ─────────────────────────────────────────────────────────────────────
  Accuracy:   {m['accuracy']:.4f}  |  Balanced: {m['balanced_accuracy']:.4f}
  Top-3/5/10: {m['top3']:.4f} / {m['top5']:.4f} / {m['top10']:.4f}
  F1 Macro:   {m['f1_macro']:.4f}  |  MRR: {m['mrr']:.4f}  |  Mean Rank: {m['mean_rank']:.2f}
  Timing:     emb={m.get('emb_time_ms',20):.3f} ms  clf={m.get('clf_per_sample_ms',0):.4f} ms  total={m.get('total_per_sample_ms',0):.3f} ms
  Throughput: {m.get('throughput_imgs_s',0):.1f} img/s
  Train time: {fmt_time(m['train_time_sec'])}  |  Params: {fmt_num(m['n_parameters'])}""")

    def to_row(self) -> dict:
        """Return a flat dictionary suitable for one row in the comparison table.

        Returns:
            Dictionary with rounded scalar metrics and metadata fields.
        """
        m = self.m
        return {
            'embedding_model':     self.embedding_model,
            'classifier':          self.clf_name,
            'embedding_dim':       m.get('embedding_dim', '—'),
            'accuracy':            round(m['accuracy'],          4),
            'balanced_accuracy':   round(m['balanced_accuracy'], 4),
            'top3':                round(m['top3'],              4),
            'top5':                round(m['top5'],              4),
            'top10':               round(m['top10'],             4),
            'f1_macro':            round(m['f1_macro'],          4),
            'f1_weighted':         round(m['f1_weighted'],       4),
            'mrr':                 round(m['mrr'],               4),
            'mean_rank':           round(m['mean_rank'],         2),
            'precision_macro':     round(m['precision_macro'],   4),
            'recall_macro':        round(m['recall_macro'],      4),
            'emb_time_ms':         round(m.get('emb_time_ms', 20),          4),
            'clf_per_sample_ms':   round(m.get('clf_per_sample_ms', 0),     4),
            'total_per_sample_ms': round(m.get('total_per_sample_ms', 0),   4),
            'throughput_imgs_s':   round(m.get('throughput_imgs_s', 0),     1),
            'train_time_sec':      round(m['train_time_sec'],    2),
            'n_parameters':        m['n_parameters'],
            'model_size_mb':       round(m['model_size_mb'],     3),
            'total_flops':         m['total_flops'],
        }

    def to_dict_flat(self) -> dict:
        """Return all scalar entries of ``self.m`` (no arrays or DataFrames).

        Returns:
            Dictionary of metric name → scalar value.
        """
        return {k: v for k, v in self.m.items()
                if not isinstance(v, (np.ndarray, pd.DataFrame, list))}

    def save_all(self, output_dir: str, save_preds_for_compstats: bool = True) -> None:
        """Persist all results to disk.

        Writes the following files under ``output_dir``:
            - ``{base}_metrics.csv``      — scalar metrics (one row)
            - ``{base}_per_class.csv``    — per-class breakdown
            - ``{base}_predictions.csv``  — sample-level predictions and ranks

        And, when ``save_preds_for_compstats=True``, also writes:
            - ``{PREDS_DIR}/{base}_preds.npz`` — compressed y_true / y_pred / y_prob
              arrays consumed by ``compstats_comparison.py``

        Args:
            output_dir:              Directory where CSV files are written.
            save_preds_for_compstats: If True, also write the .npz file to
                                      ``PREDS_DIR`` for statistical comparison.
        """
        os.makedirs(output_dir, exist_ok=True)
        base = f"{PREFIX}_{self.embedding_model}_{self.clf_tag}"

        # Scalar metrics
        flat = self.to_dict_flat()
        flat.update({'embedding_model': self.embedding_model,
                     'classifier': self.clf_name, 'dataset': DATASET_NAME})
        pd.DataFrame([flat]).to_csv(
            os.path.join(output_dir, f'{base}_metrics.csv'), index=False)

        # Per-class metrics
        if 'per_class' in self._arrays:
            self._arrays['per_class'].to_csv(
                os.path.join(output_dir, f'{base}_per_class.csv'), index=False)

        # Sample-level predictions
        pred_df = pd.DataFrame({
            'y_true':  self._arrays['y_true'],
            'y_pred':  self._arrays['y_pred'],
            'correct': self._arrays['y_true'] == self._arrays['y_pred'],
            'rank':    self._arrays['ranks'],
        })
        pred_df.to_csv(
            os.path.join(output_dir, f'{base}_predictions.csv'), index=False)

        if save_preds_for_compstats:
            npz_path = os.path.join(PREDS_DIR, f"{base}_preds.npz")
            np.savez_compressed(
                npz_path,
                y_true=self._arrays['y_true'].astype(np.int64),
                y_pred=self._arrays['y_pred'].astype(np.int64),
                y_prob=self._arrays['y_proba'].astype(np.float32),
            )
            print(f"  CompStats -> {npz_path}")


# ============================================================================
# SECTION 8 — TRAINING PIPELINE
# ============================================================================

def _measure_inference(model, X_test: np.ndarray,
                       n_runs: int, warmup: int = 10) -> list:
    """Time repeated ``predict_proba`` calls to estimate classifier latency.

    A warmup phase is performed first to allow JIT compilation or cache warming
    before measurements begin.

    Args:
        model:   A fitted sklearn estimator with a ``predict_proba`` method.
        X_test:  Test feature matrix, shape (N, D).
        n_runs:  Number of timed forward passes.
        warmup:  Number of un-timed warm-up passes (default: 10).

    Returns:
        List of wall-clock durations (seconds), one per timed run.
    """
    for _ in range(warmup):
        model.predict_proba(X_test)
    times = []
    for _ in tqdm(range(n_runs), desc="  Inference timing", leave=False):
        t0 = time.perf_counter()
        model.predict_proba(X_test)
        times.append(time.perf_counter() - t0)
    return times


def run_classifier(clf_name: str, clf_tag: str, model,
                   X_train: np.ndarray, y_train: np.ndarray,
                   X_test: np.ndarray, y_test: np.ndarray,
                   classes: np.ndarray, class_names,
                   emb_dim: int, emb_time_ms: float,
                   embedding_model: str,
                   n_inference_runs: int = N_INFERENCE_RUNS) -> ModelResult:
    """Train a classifier, evaluate it, measure inference latency, and return results.

    This is the single entry point for all classifiers; each trainer function
    builds its sklearn model and delegates here.

    Args:
        clf_name:          Human-readable classifier name (used in reports).
        clf_tag:           Short identifier used in output file names (e.g. ``'LR'``).
        model:             An un-fitted sklearn estimator.
        X_train:           Training embeddings, shape (N_train, D).
        y_train:           Training labels, shape (N_train,).
        X_test:            Test embeddings, shape (N_test, D).
        y_test:            Test labels, shape (N_test,).
        classes:           Sorted unique class labels.
        class_names:       List of human-readable class names, or None.
        emb_dim:           Embedding dimensionality D.
        emb_time_ms:       Extractor latency per image in milliseconds.
        embedding_model:   Name of the feature extractor.
        n_inference_runs:  Number of timed forward passes for latency estimation.

    Returns:
        A fully populated :class:`ModelResult` instance.
    """
    print(f"\n  {'='*65}")
    print(f"  {clf_name}  +  {embedding_model}")
    print(f"  {'='*65}")

    n_classes = len(classes)

    # Training
    print("  Training...")
    t0 = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - t0
    print(f"  Done — {fmt_time(train_time)}")

    # Evaluation
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    result = ModelResult(embedding_model, clf_name, clf_tag)
    result.compute(
        y_test, y_pred, y_proba, model.classes_, class_names,
        model, emb_dim, n_classes, train_time, emb_time_ms
    )
    result.m['n_train_samples'] = len(y_train)
    result.m['embedding_dim']   = emb_dim

    # Latency measurement
    print(f"  Measuring inference latency ({n_inference_runs} runs)...")
    times = _measure_inference(model, X_test, n_inference_runs)
    result.add_inference_timing(times, len(y_test), emb_time_ms)
    result.print_summary()

    return result


def train_lr(X_tr: np.ndarray, y_tr: np.ndarray,
             X_te: np.ndarray, y_te: np.ndarray,
             classes: np.ndarray, class_names,
             emb_dim: int, emb_time_ms: float,
             emb_model: str) -> ModelResult:
    """Train and evaluate a Logistic Regression classifier.

    Uses L2 regularisation (C=1.0), up to 2 000 solver iterations, and
    all available CPU cores via ``n_jobs=-1``.

    Args:
        X_tr:         Training embeddings, shape (N_train, D).
        y_tr:         Training labels, shape (N_train,).
        X_te:         Test embeddings, shape (N_test, D).
        y_te:         Test labels, shape (N_test,).
        classes:      Sorted unique class labels.
        class_names:  List of human-readable class names, or None.
        emb_dim:      Embedding dimensionality D.
        emb_time_ms:  Extractor latency per image in milliseconds.
        emb_model:    Name of the feature extractor.

    Returns:
        A fully populated :class:`ModelResult` instance with tag ``'LR'``.
    """
    return run_classifier(
        clf_name="Logistic Regression", clf_tag="LR",
        model=LogisticRegression(max_iter=2000, random_state=42, n_jobs=-1, C=1.0),
        X_train=X_tr, y_train=y_tr, X_test=X_te, y_test=y_te,
        classes=classes, class_names=class_names, emb_dim=emb_dim,
        emb_time_ms=emb_time_ms, embedding_model=emb_model,
    )


# ============================================================================
# SECTION 9 — PER-EMBEDDING PIPELINE
# ============================================================================

def run_for_embedding_model(embedding_model: str) -> list:
    """Run the full LR pipeline for a single embedding model.

    Loads the pre-computed embeddings, trains Logistic Regression, saves all
    metrics and predictions, and writes the confusion matrix.

    Args:
        embedding_model: MODEL_NAME string matching the extracted embedding files.

    Returns:
        List of :class:`ModelResult` objects (one per enabled classifier).
    """
    print(f"\n{'#'*80}")
    print(f"  EMBEDDING: {embedding_model.upper()}")
    print(f"{'#'*80}")

    X_tr, y_tr, X_te, y_te, classes, emb_dim, emb_time_ms = load_embeddings(embedding_model)

    # Output directory: {SAVE_DIR}/{embedding_model}/classification/
    out_dir = os.path.join(SAVE_DIR, embedding_model, 'classification')
    os.makedirs(out_dir, exist_ok=True)
    print(f"  Output: {out_dir}")

    results = []
    kwargs  = dict(X_tr=X_tr, y_tr=y_tr, X_te=X_te, y_te=y_te,
                   classes=classes, class_names=CLASS_NAMES,
                   emb_dim=emb_dim, emb_time_ms=emb_time_ms, emb_model=embedding_model)

    if RUN_LR:
        r = train_lr(**kwargs)
        r.save_all(out_dir)
        results.append(r)

    # Confusion matrix
    if results:
        best = results[0]
        print(f"\n  LR acc={best.m['accuracy']:.4f}")
        conf = confusion_matrix(best._arrays['y_true'], best._arrays['y_pred'])
        cn   = CLASS_NAMES[:len(classes)] if CLASS_NAMES else [f"c{i}" for i in range(len(classes))]
        pd.DataFrame(conf, index=cn, columns=cn).to_csv(
            os.path.join(out_dir, f'{PREFIX}_{embedding_model}_confusion_LR.csv'))

    return results


# ============================================================================
# SECTION 10 — MAIN PIPELINE
# ============================================================================

def main() -> None:
    """Entry point: iterate over all configured embedding models and aggregate results.

    For each embedding model in ``EMBEDDING_MODELS``, trains Logistic Regression
    and collects :class:`ModelResult` objects.  After all models are processed:
        - Prints a global comparison table sorted by accuracy.
        - Saves ``{prefix}_comparison_all_models.csv`` to ``SAVE_DIR``.
        - Prints an inference latency breakdown.
        - Prints the best overall configuration.
        - Prints the MODELS_CONFIG snippet needed for ``compstats_comparison.py``.
    """
    all_results = []

    for emb_model in EMBEDDING_MODELS:
        try:
            results = run_for_embedding_model(emb_model)
            all_results.extend(results)
        except FileNotFoundError as e:
            print(f"\n  [ERROR] {emb_model}: {e}")
            continue
        except Exception as e:
            import traceback
            print(f"\n  [ERROR] Unexpected error for {emb_model}:")
            traceback.print_exc()
            continue

    if not all_results:
        print("\n  [ERROR] No results collected. Check that embeddings have been generated.")
        return

    # -- Global comparison table ----------------------------------------------
    print(f"\n{'='*80}")
    print(f"  GLOBAL COMPARISON: {DATASET_NAME}")
    print(f"{'='*80}")

    comp_rows = [r.to_row() for r in all_results]
    comp_df   = pd.DataFrame(comp_rows).sort_values(['accuracy'], ascending=False)

    show_cols = ['embedding_model', 'classifier', 'accuracy', 'balanced_accuracy',
                 'top5', 'f1_macro', 'mrr', 'mean_rank',
                 'total_per_sample_ms', 'throughput_imgs_s', 'train_time_sec']
    print(f"\n{comp_df[show_cols].to_string(index=False)}")

    comp_path = os.path.join(SAVE_DIR, f'{PREFIX}_comparison_all_models.csv')
    comp_df.to_csv(comp_path, index=False)
    print(f"\n  Comparison table -> {comp_path}")

    # -- Inference latency breakdown ------------------------------------------
    print(f"\n{'='*80}")
    print("  INFERENCE LATENCY BREAKDOWN")
    print(f"{'='*80}")
    print(f"\n  {'Embedding':<22} {'Classifier':<26} {'Emb(ms)':>8} {'Clf(ms)':>8} "
          f"{'Total(ms)':>10} {'img/s':>7}")
    print(f"  {'-'*82}")
    for r in sorted(all_results, key=lambda x: x.m.get('total_per_sample_ms', 999)):
        m = r.m
        print(f"  {r.embedding_model:<22} {r.clf_name:<26} "
              f"{m.get('emb_time_ms', 20):>8.3f} "
              f"{m.get('clf_per_sample_ms', 0):>8.4f} "
              f"{m.get('total_per_sample_ms', 0):>10.3f} "
              f"{m.get('throughput_imgs_s', 0):>7.1f}")

    # -- Best overall configuration -------------------------------------------
    winner = max(all_results, key=lambda r: r.m['accuracy'])
    wm     = winner.m
    print(f"""
{'='*80}
  BEST CONFIGURATION
{'='*80}
  Embedding:    {winner.embedding_model}
  Classifier:   {winner.clf_name}
  Accuracy:     {wm['accuracy']*100:.2f}%
  Balanced Acc: {wm['balanced_accuracy']*100:.2f}%
  Top-5:        {wm['top5']*100:.2f}%
  F1 Macro:     {wm['f1_macro']:.4f}
  MRR:          {wm['mrr']:.4f}  |  Mean Rank: {wm['mean_rank']:.2f}
  Latency:      {wm.get('total_per_sample_ms', 0):.3f} ms/img
  Throughput:   {wm.get('throughput_imgs_s', 0):.1f} img/s
  Train time:   {fmt_time(wm['train_time_sec'])}
{'='*80}
""")

    print("  NEXT STEP — CompStats")
    print(f"  .npz files are in: {PREDS_DIR}/")
    print("  Add the following entries to MODELS_CONFIG in compstats_comparison.py:")
    print()
    for r in all_results:
        key   = f"{PREFIX}_{r.embedding_model}_{r.clf_tag}"
        label = f"{r.embedding_model.replace('_', ' ').title()} + {r.clf_name}"
        print(f'    "{label}": "{key}",')
    print()


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == '__main__':
    main()
