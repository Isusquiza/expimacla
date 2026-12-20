# Data released with the paper

This folder contains the data partitions, the reference labels and the test-set predictions behind
Table 3 of the paper. The frozen image and caption embeddings are archived on Zenodo (link in the
main README) because of their size (~10 GB).

## `splits/` — data partitions

Every pipeline uses one partition per dataset; all 108 test-set prediction files in `paper_snapshot/`
have the same `y_true`, in the same order, as `labels/<DATASET>/<prefix>_labels_test.npy`.

| Dataset | File(s) | Protocol | Train / val / test |
|---|---|---|---|
| UC Merced | `ucm_split_indices.npz` | stratified 70/15/15, seed 42 | 1,470 / 315 / 315 |
| SUN-397 | `sun397_split_indices.npz` | stratified 70/15/15, seed 42 | 76,127 / 16,313 / 16,314 |
| Caltech-256 | `caltech256_split_indices.npz` | stratified 70/15/15, seed 42 | 21,424 / 4,591 / 4,592 |
| CIFAR-100 | `cifar100_split_indices_dino_order.npz` | official test; stratified 10% of the official training set as validation, seed 42 | 45,000 / 5,000 / 10,000 |
| Food-101 | `food101_split_indices.npz` | official test; stratified 10% of the official training set as validation, seed 42 | 68,175 / 7,575 / 25,250 |
| DTD | — | official partition 1 (torchvision `DTD(partition=1)`) | 1,880 / 1,880 / 1,880 |

`*_split_indices_seed{123,456,789,1024}.npz` (UCM, SUN-397, Caltech-256) are the partitions of the
five-seed analysis; seed 42 is the main file.

Index spaces: UCM and SUN-397 index the Hugging Face datasets `blanchon/UC_Merced` and
`1aurent/SUN397` (first split, dataset order); Caltech-256 indexes `torchvision.datasets.Caltech256`;
CIFAR-100 and Food-101 index the official training set (`train_idx`, `val_idx`) and the official
test set in its original order (`test_idx`).

## `labels/` — reference labels

`<prefix>_labels_{train,val,test}.npy` give the class of every row of the embedding files, in the
order of the partition. They are copies of the label files of the DinoV2 extraction.

## `paper_snapshot/` — predictions behind Table 3

`manifest.csv` lists, for each dataset and pipeline, the source prediction file and its accuracy;
`<DATASET>/<pipeline>.npz` contain `y_true` and `y_pred` on the test set. Recomputing
`mean(y_true == y_pred)` reproduces every cell of Table 3; `python data/reproduce_table3.py` does it for all 108 cells. The Zenodo archive also includes the
class probabilities (`y_prob`).

## Embedding folders (Zenodo) and the pipelines that use them

| Folder | Pipelines |
|---|---|
| `dino_v2_large` | DinoV2-FE-LogReg, MetaLearning, +FusionLLaMA32/DinoV2 |
| `clip_vit_b32` | CLIP-ViT-FE-LogReg |
| `vit_b_16` | ViT-FE-LogReg |
| `clip_jina_v1` (`clip_jina_v1_tvfix` on Food-101) | CLIP-JinaV1-FE-LogReg, +FusionLLaMA32/JinaV1 |
| `gemini_text` (`gemini_text-04` on SUN-397, `gemini_text_tvfix` on Food-101) | LLaMA32-LogReg and both early fusions (LLaMA-3.2 captions, Gemini `text-embedding-004`) |
| `instructblip_gemini` | InstructBlip-LogReg |
| `chameleon_gemini` | Chameleon-LogReg |
| `embeddinggemma`, `qwen3_emb_0_6b`, `bge_m3` (`*_tvfix` on Food-101) | open-source text encoders, Section V-D |

Each folder holds `<prefix>_<model>_embeddings_{train,val,test}.npy`, the matching
`_labels_{split}.npy`, and, for the caption-based models, a row map
(`_valid_tv_indices_{split}.npy` or `_pos_idx_{split}.npy`) that gives, for each row, the index of the
image in the dataset index space described above. Use the row map to align caption embeddings with
image embeddings before concatenating them.

## Known irregularities (none changes a value reported in the paper)

- **SUN-397:** in the label files of `clip_jina_v1`, `bge_m3` and `qwen3_emb_0_6b`, the class indices
  206 (`jail_indoor`) and 207 (`jail_cell`) are swapped with respect to `labels/`. Rows and images are
  the same; use the reference labels in `labels/`.
- **CIFAR-100:** in `gemini_text`, 7 training rows and 1 test row carry the placeholder label 0
  (`apple`) because their caption could not be generated; the affected test image changes the
  LLaMA32-LogReg accuracy by at most 0.0001. In `instructblip_gemini`, 131 training labels differ
  from the reference. `chameleon_gemini` was trained with a different train/validation split of the
  official training set; its test set is the official one, identical to all other pipelines.
- **Caltech-256:** the InstructBLIP folders have 4,590 validation rows (one caption missing).
- **Food-101:** `gemini_text_tvfix` has 68,173 training rows (two captions missing). Some test
  captions were missing and imputed; `*_imputed_mask_test.npy` marks them. The `_tvfix` folders
  replace earlier versions whose caption rows were not aligned with the image rows.
- **Accuracies ending in 5 at the fourth decimal** (e.g., 0.7675 and 0.6215 on CIFAR-100) are shown
  in Table 3 as formatted by Python (0.767, 0.621).
