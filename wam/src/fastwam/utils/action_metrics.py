"""Component-wise errors for denormalized EgoDex/ERA-DH 108D actions."""

import torch


ACTION_COMPONENT_METRICS = tuple(
    f"action_{component}_{loss}" for component in ("pos", "rot", "pose", "finger") for loss in ("l1", "l2")
)


def action_component_errors(difference: torch.Tensor) -> torch.Tensor:
    """Return CPU float64 means in ACTION_COMPONENT_METRICS order.

    Layout: [L wrist, L five tips, R wrist, R five tips], each pos3+rot6.
    pos/rot/pose refer only to the two wrists; finger includes all ten tips.
    L2 is elementwise MSE, not RMSE or a rotation geodesic distance.
    """
    if difference.ndim < 2 or difference.shape[-1] != 108:
        raise ValueError(f"Expected [..., T, 108] action errors, got {tuple(difference.shape)}")
    hands = difference.reshape(*difference.shape[:-1], 2, 6, 9)
    wrists = hands[..., 0, :]
    components = (wrists[..., :3], wrists[..., 3:], wrists, hands[..., 1:, :])
    return (
        torch.stack(
            [
                error
                for component in components
                for error in (component.abs().mean(), component.square().mean())
            ]
        )
        .detach()
        .to(device="cpu", dtype=torch.float64)
    )
