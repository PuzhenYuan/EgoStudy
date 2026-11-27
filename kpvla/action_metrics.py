"""Denormalized 108D action errors, grouped by wrist and fingertip components."""

import numpy as np


ACTION_COMPONENT_METRICS = tuple(
    f"action_{part}_{loss}" for part in ("pos", "rot", "pose", "finger") for loss in ("l1", "l2")
)


def action_component_errors(difference):
    """Average over a chunk's time steps and both hands; L2 means elementwise MSE.

    Pose order is L wrist, L five fingertips, R wrist, R five fingertips.
    Every pose occupies nine coordinates: xyz followed by rotation6D.
    Inputs must already have been converted back from normalization.
    """
    error = np.asarray(difference)
    if error.ndim < 2 or error.shape[-1] != 108:
        raise ValueError(f"Expected [..., T, 108] action errors, got {error.shape}")
    positions = np.r_[0:3, 54:57]
    rotations = np.r_[3:9, 57:63]
    wrist_poses = np.r_[0:9, 54:63]
    fingers = np.r_[9:54, 63:108]
    values = []
    for indices in (positions, rotations, wrist_poses, fingers):
        component = error[..., indices]
        values.extend((np.abs(component).mean(), np.square(component).mean()))
    return np.asarray(values, dtype=np.float64)
