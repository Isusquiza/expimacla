# -*- coding: utf-8 -*-
"""
Caption generation with InstructBLIP-Vicuna-7B (captions of the InstructBlip-LogReg and
+InstructBlip-ViT/BERT-DNN pipelines).

Settings (Section IV and Appendix D of the paper)
  - checkpoint Salesforce/instructblip-vicuna-7b, bfloat16, split across the available GPUs
  - prompt: PROMPT (caption_common.py)
  - beam search with 4 beams, at most 256 tokens: see GENERATION below

Usage
  python caption_instructblip.py --dataset CIFAR100 --split all --out_dir ./captions_out
  python caption_instructblip.py --dataset CIFAR100 --split test --model_path ./models/instructblip
"""
import torch
from transformers import InstructBlipForConditionalGeneration, InstructBlipProcessor

from caption_common import PROMPT, build_parser, run_captioning

MODEL_ID = 'Salesforce/instructblip-vicuna-7b'
GENERATION = dict(
    do_sample=False,
    num_beams=4,
    max_length=256,
    min_length=1,
    top_p=0.9,
    repetition_penalty=1.5,
    length_penalty=1.0,
    temperature=1,
)


def main():
    args = build_parser(__doc__, MODEL_ID).parse_args()

    processor = InstructBlipProcessor.from_pretrained(args.model_path)
    model = InstructBlipForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, device_map='auto').eval()

    def caption(image):
        inputs = processor(images=image, text=PROMPT,
                           return_tensors='pt').to(model.device, torch.bfloat16)
        with torch.no_grad():
            outputs = model.generate(**inputs, **GENERATION)
        return processor.batch_decode(outputs, skip_special_tokens=True)[0].strip()

    out_csv = run_captioning(args, 'instructblip', caption)
    print('Captions saved to', out_csv)


if __name__ == '__main__':
    main()
