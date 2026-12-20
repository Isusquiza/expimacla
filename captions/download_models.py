# -*- coding: utf-8 -*-
"""
Download the VLM checkpoints used to generate the captions.

Chameleon and LLaMA-3.2-Vision are gated models: accept their licenses on the Hugging Face Hub,
then log in with `huggingface-cli login` or set the HF_TOKEN environment variable.
Do not write the token in the code.

This step is optional: the caption scripts can also load the models directly from the Hub.

Usage
  python download_models.py --models chameleon instructblip llama32 --out_dir ./models
  python caption_llama32.py --dataset CIFAR100 --model_path ./models/llama32
"""
import argparse
import os

from huggingface_hub import snapshot_download

MODELS = {
    'chameleon': 'facebook/chameleon-7b',
    'instructblip': 'Salesforce/instructblip-vicuna-7b',
    'llama32': 'meta-llama/Llama-3.2-11B-Vision-Instruct',
}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--models', nargs='+', default=list(MODELS), choices=list(MODELS))
    ap.add_argument('--out_dir', default='./models')
    args = ap.parse_args()

    for name in args.models:
        path = snapshot_download(repo_id=MODELS[name], local_dir=os.path.join(args.out_dir, name))
        print(f'{name}: {path}')


if __name__ == '__main__':
    main()
