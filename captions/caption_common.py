# -*- coding: utf-8 -*-
"""
Shared code for the caption-generation scripts (caption_<vlm>.py).

- PROMPT: the single generic prompt used for every VLM and dataset.
- DATASETS: image loaders. Each loader reads the dataset from the same source and in the same
  order as embeddings/extract_embeddings.py, so the `id` of a caption is the index of its image
  in that order: the same index used by the embeddings and by the split files
  (<prefix>_split_indices.npz).
- build_parser(): command-line options common to the three VLM scripts.
- run_captioning(): loops over the images, calls the VLM and appends one CSV row per image.
  An interrupted run can be resumed: images already in the output CSV are skipped.

Datasets and splits
  CIFAR100    torchvision, official 'train' (50,000) and 'test' (10,000); native 32x32
  FOOD101     torchvision, official 'train' (75,750) and 'test' (25,250)
  DTD         torchvision, partition 1: 'train', 'val' and 'test' (1,880 each)
  CALTECH256  torchvision, 'full' dataset (30,607); no official split
  SUN397      Hugging Face 1aurent/SUN397, 'full' dataset; no official split
  UCM         Hugging Face blanchon/UC_Merced, 'full' dataset (2,100); no official split
  For CIFAR100 and FOOD101 the validation set is a subset of the official training set, and for
  CALTECH256, SUN397 and UCM the 70/15/15 split is applied later, so captioning these splits
  covers every image used in the paper.

Image size
  Every image is converted to RGB. Images are resized to 224x224 before captioning, except
  CIFAR-100, which is captioned at its native 32x32 resolution.

Output CSV: <out_dir>/<dataset>_<vlm>_caption.csv with columns
  id          index of the image in its split (see above)
  label       class name
  response    generated caption
  seconds     wall-clock time to caption the image
  image_from  split (train / val / test / full)
  image_path  relative identifier of the image
"""
import argparse
import csv
import os
import sys
import time

import torchvision.transforms.functional as TF
from tqdm import tqdm

COLUMNS = ['id', 'label', 'response', 'seconds', 'image_from', 'image_path']

# Prompt used to generate every caption of the paper, kept verbatim. It does not mention the
# class names.
PROMPT = 'Describes the content of the image in the greatest detail'

CAPTION_SIZE = [224, 224]   # resize applied before captioning (all datasets except CIFAR-100)


# ============================================================================
# Datasets
# ============================================================================

class _ImageSource:
    """Base loader: subclasses define `splits`, `__len__` and `_item(i)`."""

    splits = ()
    resize = True     # resize to CAPTION_SIZE before captioning

    def __getitem__(self, i):
        image, label, image_path = self._item(i)
        if image.mode != 'RGB':
            image = image.convert('RGB')
        if self.resize:
            image = TF.resize(image, CAPTION_SIZE)
        return image, label, image_path


class CIFAR100Images(_ImageSource):
    splits = ('train', 'test')
    resize = False    # captioned at the native 32x32 resolution

    def __init__(self, root, split):
        from torchvision.datasets import CIFAR100
        self.ds = CIFAR100(root, train=(split == 'train'), download=True)
        self.split = split

    def __len__(self):
        return len(self.ds)

    def _item(self, i):
        image, target = self.ds[i]
        name = self.ds.classes[target]
        return image, name, f'cifar-100-python/{self.split}/{name}/image_{i}.png'


class Food101Images(_ImageSource):
    splits = ('train', 'test')

    def __init__(self, root, split):
        from torchvision.datasets import Food101
        self.ds = Food101(root, split=split, download=True)

    def __len__(self):
        return len(self.ds)

    def _item(self, i):
        image, target = self.ds[i]
        path = self.ds._image_files[i]
        return image, self.ds.classes[target], f'food-101/images/{path.parent.name}/{path.name}'


class DTDImages(_ImageSource):
    splits = ('train', 'val', 'test')

    def __init__(self, root, split):
        from torchvision.datasets import DTD
        self.ds = DTD(root, split=split, partition=1, download=True)

    def __len__(self):
        return len(self.ds)

    def _item(self, i):
        image, target = self.ds[i]
        path = self.ds._image_files[i]
        return image, self.ds.classes[target], f'dtd/images/{path.parent.name}/{path.name}'


class Caltech256Images(_ImageSource):
    splits = ('full',)

    def __init__(self, root, split):
        from torchvision.datasets import Caltech256
        self.ds = Caltech256(root, download=True)

    def __len__(self):
        return len(self.ds)

    def _item(self, i):
        image, target = self.ds[i]
        folder = self.ds.categories[target]                 # e.g. 001.ak47
        name = folder.split('.', 1)[1]                      # e.g. ak47
        file = f'{target + 1:03d}_{self.ds.index[i]:04d}.jpg'   # as in torchvision
        return image, name, f'256_ObjectCategories/{folder}/{file}'


class _HuggingFaceImages(_ImageSource):
    """Full dataset from the Hugging Face Hub (columns 'image' and 'label')."""

    splits = ('full',)
    hf_repo = None

    def __init__(self, root, split):
        from datasets import load_dataset
        ds = load_dataset(self.hf_repo, cache_dir=os.path.join(root, 'hf_cache'))
        self.ds = ds['train'] if 'train' in ds else ds[list(ds.keys())[0]]
        feature = self.ds.features['label']
        self.names = getattr(feature, 'names', None)
        self.prefix = self.hf_repo.split('/')[-1]

    def __len__(self):
        return len(self.ds)

    def _item(self, i):
        item = self.ds[i]
        name = self.names[item['label']] if self.names else str(item['label'])
        return item['image'], name, f'{self.prefix}/{name}/{i}'


class SUN397Images(_HuggingFaceImages):
    hf_repo = '1aurent/SUN397'


class UCMImages(_HuggingFaceImages):
    hf_repo = 'blanchon/UC_Merced'


DATASETS = {
    'CIFAR100': CIFAR100Images,
    'FOOD101': Food101Images,
    'DTD': DTDImages,
    'CALTECH256': Caltech256Images,
    'SUN397': SUN397Images,
    'UCM': UCMImages,
}


# ============================================================================
# Command line and main loop
# ============================================================================

def build_parser(description, default_model):
    ap = argparse.ArgumentParser(description=description,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', required=True, choices=sorted(DATASETS))
    ap.add_argument('--split', default='all',
                    help="split to caption (train, val, test or full, depending on the dataset), "
                         "or 'all' (default) for every split of the dataset")
    ap.add_argument('--data_root', default='./data_raw',
                    help='folder where the dataset is downloaded (not the data/ folder of the repository)')
    ap.add_argument('--model_path', default=default_model,
                    help='Hugging Face model id, or a local folder created by download_models.py '
                         f'(default: {default_model})')
    ap.add_argument('--out_dir', default='./captions_out', help='folder for the output CSV')
    return ap


def _already_done(out_csv):
    """(split, id) pairs already written to out_csv, so that a run can be resumed."""
    if not os.path.exists(out_csv):
        return set()
    with open(out_csv, newline='', encoding='utf-8') as fh:
        return {(row['image_from'], int(row['id'])) for row in csv.DictReader(fh)}


def run_captioning(args, vlm, caption_fn):
    """Caption every image of the selected split(s) with caption_fn(PIL image) -> str."""
    loader = DATASETS[args.dataset]
    splits = loader.splits if args.split == 'all' else [args.split]
    for split in splits:
        if split not in loader.splits:
            sys.exit(f'Unknown split {split!r} for {args.dataset}; options: {loader.splits}')

    os.makedirs(args.out_dir, exist_ok=True)
    out_csv = os.path.join(args.out_dir, f'{args.dataset.lower()}_{vlm}_caption.csv')
    done = _already_done(out_csv)
    if not os.path.exists(out_csv):
        with open(out_csv, 'w', newline='', encoding='utf-8') as fh:
            csv.writer(fh).writerow(COLUMNS)

    for split in splits:
        images = loader(args.data_root, split)
        for i in tqdm(range(len(images)), desc=f'{args.dataset} {split} ({vlm})'):
            if (split, i) in done:
                continue
            image, label, image_path = images[i]
            try:
                start = time.perf_counter()
                response = caption_fn(image)
                seconds = time.perf_counter() - start
            except Exception as e:  # log and continue with the next image
                print(f'[{split} {i}] error: {e}', file=sys.stderr)
                continue
            with open(out_csv, 'a', newline='', encoding='utf-8') as fh:
                csv.writer(fh).writerow([i, label, response, seconds, split, image_path])
    return out_csv
