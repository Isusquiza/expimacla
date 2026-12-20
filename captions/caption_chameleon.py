# -*- coding: utf-8 -*-
"""
Caption generation with Chameleon-7B (captions of the Chameleon-LogReg pipeline).

Settings used for the captions of the paper
  - checkpoint facebook/chameleon-7b, bfloat16, one GPU
  - prompt: "<PROMPT> > <image>" (PROMPT in caption_common.py)
  - default generation settings of the checkpoint, max_new_tokens = 200

Usage
  python caption_chameleon.py --dataset CIFAR100 --split all --out_dir ./captions_out
  python caption_chameleon.py --dataset CIFAR100 --split test --model_path ./models/chameleon
"""
import torch
from torchvision.transforms.functional import pil_to_tensor
from transformers import ChameleonForConditionalGeneration, ChameleonProcessor

from caption_common import PROMPT, build_parser, run_captioning

MODEL_ID = 'facebook/chameleon-7b'
MAX_NEW_TOKENS = 200


def main():
    args = build_parser(__doc__, MODEL_ID).parse_args()

    processor = ChameleonProcessor.from_pretrained(args.model_path)
    model = ChameleonForConditionalGeneration.from_pretrained(
        args.model_path, device_map='cuda:0', torch_dtype=torch.bfloat16).eval()
    prompt = f'{PROMPT} > <image>'

    def caption(image):
        # The image is passed as a uint8 tensor (C, H, W), as in the runs of the paper.
        inputs = processor(prompt, images=pil_to_tensor(image),
                           return_tensors='pt').to(model.device, torch.bfloat16)
        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS)
        text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        # The decoded text repeats the prompt; the caption follows '> '.
        return text.split('> ')[1]

    out_csv = run_captioning(args, 'chameleon', caption)
    print('Captions saved to', out_csv)


if __name__ == '__main__':
    main()
