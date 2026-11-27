"""Validity-aware flow matching without altering unmasked legacy objectives."""

import numpy as np
import torch


def example_mask_kwargs(examples, target, repeats):
    if not any("action_valid_mask" in sample for sample in examples):
        return {}
    masks = [
        sample.get("action_valid_mask", np.ones_like(sample["action"], dtype=bool)) for sample in examples
    ]
    mask = torch.as_tensor(np.stack(masks), device=target.device, dtype=torch.bool)
    mask = mask[:, -target.shape[1] :].repeat(repeats, 1, 1)
    return {"action_valid_mask": mask}


def masked_mse_per_sample(prediction, target, mask=None, coordinate_weights=None):
    if mask is None:
        error = (prediction.float() - target.float()).square()
        if coordinate_weights is not None:
            error = error * coordinate_weights
        return error.mean(dim=(1, 2))
    mask = mask.to(device=prediction.device, dtype=torch.bool)
    if mask.shape != prediction.shape or target.shape != prediction.shape:
        raise ValueError("Action mask, target and prediction shapes must match")
    difference = torch.where(mask, prediction.float() - target.float(), 0)
    error = difference.square()
    if coordinate_weights is not None:
        error = error * coordinate_weights
    return error.sum(dim=(1, 2)) / mask.sum(dim=(1, 2)).clamp_min(1)
