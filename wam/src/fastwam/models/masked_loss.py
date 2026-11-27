"""Optional elementwise action supervision; all-invalid samples contribute zero."""

import torch


def masked_action_mse(prediction, target, valid_mask, action_is_pad=None):
    if valid_mask.shape != prediction.shape or target.shape != prediction.shape:
        raise ValueError("Action supervision mask must match [B,T,D] prediction/target")
    valid = valid_mask.to(device=prediction.device, dtype=torch.bool)
    if action_is_pad is not None:
        valid = valid & ~action_is_pad.to(device=prediction.device, dtype=torch.bool)[..., None]
    # where BEFORE squaring also protects against NaN labels at masked locations.
    delta = torch.where(valid, prediction.float() - target.float(), 0.0)
    return delta.square().sum((1, 2)) / valid.sum((1, 2)).clamp_min(1)
