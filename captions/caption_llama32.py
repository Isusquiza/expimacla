# -*- coding: utf-8 -*-
"""
Caption generation with LLaMA-3.2-11B-Vision-Instruct (captions of the LLaMA32-LogReg,
+LLaMA32-ViT/BERT-DNN, +FusionLLaMA32/JinaV1 and +FusionLLaMA32/DinoV2 pipelines).

Settings (Section IV and Appendix D of the paper)
  - checkpoint meta-llama/Llama-3.2-11B-Vision-Instruct, bfloat16, split across the available GPUs
  - chat template with one image and the text PROMPT (caption_common.py)
  - greedy decoding, at most 200 new tokens
  - line breaks are removed from the caption

Usage
  python caption_llama32.py --dataset CIFAR100 --split all --out_dir ./captions_out
  python caption_llama32.py --dataset CIFAR100 --split test --model_path ./models/llama32
"""
import torch
from torchvision.transforms.functional import pil_to_tensor
from transformers import AutoProcessor, MllamaForConditionalGeneration

from caption_common import PROMPT, build_parser, run_captioning

MODEL_ID = 'meta-llama/Llama-3.2-11B-Vision-Instruct'
MAX_NEW_TOKENS = 200
# Greedy decoding; temperature and top_p are cleared so that the sampling values of the
# checkpoint's generation_config.json are not used.
GENERATION = dict(max_new_tokens=MAX_NEW_TOKENS, do_sample=False, temperature=None, top_p=None)


def main():
    args = build_parser(__doc__, MODEL_ID).parse_args()

    model = MllamaForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, device_map='auto').eval()
    processor = AutoProcessor.from_pretrained(args.model_path)

    messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': PROMPT}]}]
    input_text = processor.apply_chat_template(messages, add_generation_prompt=True)
    answer_start = (f'<|image|>{PROMPT}<|eot_id|>'
                    '<|start_header_id|>assistant<|end_header_id|>')

    def caption(image):
        # The image is passed as a uint8 tensor (C, H, W), as in the runs of the paper.
        inputs = processor(pil_to_tensor(image), input_text, add_special_tokens=False,
                           return_tensors='pt').to(model.device)
        with torch.no_grad():
            output = model.generate(**inputs, **GENERATION)
        text = processor.decode(output[0])
        text = text.split(answer_start)[1].split('<|eot_id|')[0]
        return text.replace('\n\n', '').replace('\n', '')

    out_csv = run_captioning(args, 'llama32', caption)
    print('Captions saved to', out_csv)


if __name__ == '__main__':
    main()
