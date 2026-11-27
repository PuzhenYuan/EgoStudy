"""Qwen3-VL features for an instruction and the available camera views."""

import logging

import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from transformers.utils import is_flash_attn_2_available


class QwenBackbone(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        weights = config.framework.qwenvl.base_vlm
        attention = config.model.attention_backend
        if attention == "flash_attention_2" and not is_flash_attn_2_available():
            logging.getLogger(__name__).info("FlashAttention is unavailable, using PyTorch SDPA")
            attention = "sdpa"
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            weights, dtype=torch.bfloat16, attn_implementation=attention
        )
        self.processor = AutoProcessor.from_pretrained(weights)
        self.processor.tokenizer.padding_side = "left"

    def build_qwenvl_inputs(self, images, instructions):
        messages = []
        for views, instruction in zip(images, instructions, strict=True):
            content = [{"type": "image", "image": im} for im in views]
            content.append({"type": "text", "text": instruction})
            messages.append([{"role": "user", "content": content}])
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            padding=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        return inputs.to(self.model.device)

    def forward(self, **kwargs):
        return self.model(**kwargs)
