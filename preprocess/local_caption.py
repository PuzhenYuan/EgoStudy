"""Optional on-device Qwen3-VL inference for the same frame-annotation prompts."""

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


class LocalCaptionModel:
    def __init__(self, model_id):
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = (
            Qwen3VLForConditionalGeneration.from_pretrained(
                model_id, dtype=torch.bfloat16, attn_implementation="sdpa"
            )
            .eval()
            .to("cuda")
        )

    @torch.inference_mode()
    def answer(self, prompt, frames, indices, fps):
        content = [{"type": "text", "text": prompt + " Return only a JSON object."}]
        for i in indices:
            content.extend(
                [
                    {"type": "text", "text": f"Frame {i} at {i / fps:.3f} s"},
                    {"type": "image", "image": Image.fromarray(frames[i])},
                ]
            )
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)
        generated = self.model.generate(**inputs, max_new_tokens=1536, do_sample=False)
        tokens = generated[:, inputs.input_ids.shape[1] :]
        return self.processor.batch_decode(tokens, skip_special_tokens=True)[0]
