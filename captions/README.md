# Caption generation

Scripts that describe each image with a vision–language model (VLM). The caption-based and fusion pipelines of the paper use these captions.

| File | Description |
|---|---|
| [caption_common.py](caption_common.py) | Shared code: the prompt, the dataset loaders, the command-line options, and the loop that writes the output CSV. |
| [caption_chameleon.py](caption_chameleon.py) | Captions with Chameleon-7B. |
| [caption_instructblip.py](caption_instructblip.py) | Captions with InstructBLIP-Vicuna-7B. |
| [caption_llama32.py](caption_llama32.py) | Captions with LLaMA-3.2-11B-Vision-Instruct. |
| [download_models.py](download_models.py) | Optional: downloads the three checkpoints from the Hugging Face Hub. |

There is one script per VLM, because each model has its own input format and generation settings. The dataset is chosen with `--dataset`.

## Datasets

| `--dataset` | Source | Splits (`--split`) | Size before captioning |
|---|---|---|---|
| `CIFAR100` | torchvision | `train`, `test` (official) | native 32×32 |
| `FOOD101` | torchvision | `train`, `test` (official) | 224×224 |
| `DTD` | torchvision | `train`, `val`, `test` (official partition 1) | 224×224 |
| `CALTECH256` | torchvision | `full` | 224×224 |
| `SUN397` | Hugging Face `1aurent/SUN397` | `full` | 224×224 |
| `UCM` | Hugging Face `blanchon/UC_Merced` | `full` | 224×224 |

Each dataset is read from the same source and in the same order as [embeddings/extract_embeddings.py](../embeddings/extract_embeddings.py). So the `id` of a caption is the same index that the embeddings and the split files (`<prefix>_split_indices.npz`) use. For Caltech-256, SUN-397 and UCM, the stratified 70/15/15 split is applied to the `full` dataset later. For CIFAR-100 and Food-101, the validation set is a subset of the official training set.

## Prompt

Every VLM and dataset uses the same generic prompt, which does not mention the class names:

```
Describes the content of the image in the greatest detail
```

## Generation settings

| VLM | Checkpoint | Precision | Decoding |
|---|---|---|---|
| Chameleon | `facebook/chameleon-7b` | bfloat16 | checkpoint defaults, up to 200 new tokens |
| InstructBLIP | `Salesforce/instructblip-vicuna-7b` | bfloat16 | beam search, 4 beams, `max_length=256`, `repetition_penalty=1.5` |
| LLaMA-3.2-Vision | `meta-llama/Llama-3.2-11B-Vision-Instruct` | bfloat16 | greedy, up to 200 new tokens |

## Usage

```bash
pip install torch torchvision "transformers>=4.45" accelerate huggingface_hub datasets tqdm

# Chameleon and LLaMA-3.2-Vision are gated: accept their licenses on the Hub and log in first
huggingface-cli login

python caption_llama32.py      --dataset CIFAR100 --split all --out_dir ./captions_out
python caption_instructblip.py --dataset CIFAR100 --split all --out_dir ./captions_out
python caption_chameleon.py    --dataset CIFAR100 --split all --out_dir ./captions_out
```

`--split` takes one of the splits of the dataset (see the table above) or `all` (default). If a run is interrupted, run the same command again: images already in the output CSV are skipped.

## Output

`<out_dir>/<dataset>_<vlm>_caption.csv`, one row per image:

| Column | Content |
|---|---|
| `id` | Index of the image in its split, in the order of the source (same index as the embeddings) |
| `label` | Class name |
| `response` | Generated caption |
| `seconds` | Time to caption the image |
| `image_from` | Split (`train`, `val`, `test` or `full`) |
| `image_path` | Relative identifier of the image |

The caption files are large (tens of MB per dataset and VLM), so they are not stored in this repository.
