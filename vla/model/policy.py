# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Junqiu YU / Fudan University] in [2025].
# Design and Merged by [Jinhui YE / HKUST University] in [2025].

import numpy as np
import torch

from .head import get_action_model
from .masked_loss import example_mask_kwargs
from .qwen import QwenBackbone


class Qwen_GR00T(torch.nn.Module):
    """Condition a GR00T flow-matching action head on Qwen's visual and language features."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.qwen_vl_interface = QwenBackbone(config)
        action = config.framework.action_model
        action.diffusion_model_cfg.cross_attention_dim = (
            self.qwen_vl_interface.model.config.text_config.hidden_size
        )
        self.action_model = get_action_model(config=config)
        self.action_horizon = int(action.action_horizon)

    def _condition(self, examples):
        inputs = self.qwen_vl_interface.build_qwenvl_inputs(
            images=[sample["image"] for sample in examples],
            instructions=[sample["lang"] for sample in examples],
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = self.qwen_vl_interface(
                **inputs, output_attentions=False, output_hidden_states=True, return_dict=True
            )
        features = output.hidden_states[-1]
        mask = inputs.get("attention_mask")
        state = None
        if "state" in examples[0]:
            state = torch.as_tensor(
                np.stack([sample["state"] for sample in examples]),
                device=features.device,
                dtype=features.dtype,
            )
        return features, mask.bool() if mask is not None else None, state

    def forward(self, examples: list[dict]) -> dict[str, torch.Tensor]:
        """Compute the masked flow-matching loss on the final action horizon of each example."""
        features, mask, state = self._condition(examples)
        if self.config.model.detach_action_grad_to_vlm:
            features = features.detach()
        targets = torch.as_tensor(
            np.stack([sample["action"] for sample in examples]),
            device=features.device,
            dtype=features.dtype,
        )[:, -self.action_horizon :]
        # Repeat conditions in the same order as targets, once per independent noise draw.
        repeats = int(self.config.framework.action_model.repeated_diffusion_steps)
        with torch.autocast("cuda", enabled=False):
            loss = self.action_model(
                features.repeat(repeats, 1, 1),
                targets.repeat(repeats, 1, 1),
                state.repeat(repeats, 1, 1) if state is not None else None,
                encoder_attention_mask=mask.repeat(repeats, 1) if mask is not None else None,
                **example_mask_kwargs(examples, targets, repeats),
            )
        return {"action_loss": loss}

    @torch.inference_mode()
    def predict_action(self, examples: list[dict] | dict) -> dict[str, np.ndarray]:
        """Denoise a normalized trajectory of shape (batch, action_horizon, action_dim)."""
        if isinstance(examples, dict):
            examples = [examples]
        features, mask, state = self._condition(examples)
        with torch.autocast("cuda", enabled=False):
            actions = self.action_model.predict_action(features, state, encoder_attention_mask=mask)
        return {"normalized_actions": actions.float().cpu().numpy()}
