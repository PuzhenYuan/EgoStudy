import torch
import torch.nn as nn
import torchvision.transforms as TF


class SharedColorJitter(nn.Module):
    """Sample once per clip; reuse factors/order for all frames and cameras."""

    def __init__(self, brightness=0.3, contrast=0.4, saturation=0.5, hue=0.02, p=1.0):
        super().__init__()
        if not 0 <= p <= 1:
            raise ValueError("ColorJitter probability must be in [0, 1]")
        self.p = p
        self.jitter = TF.ColorJitter(brightness, contrast, saturation, hue)

    def sample_params(self):
        if self.p == 0 or (self.p < 1 and torch.rand(()).item() >= self.p):
            return None
        return self.jitter.get_params(
            self.jitter.brightness, self.jitter.contrast, self.jitter.saturation, self.jitter.hue
        )

    def forward(self, images, params):
        # images: [T,3,H,W], float [0,1], before model normalization.
        if params is None:
            return images
        order, *factors = params
        adjustments = (
            TF.functional.adjust_brightness,
            TF.functional.adjust_contrast,
            TF.functional.adjust_saturation,
            TF.functional.adjust_hue,
        )
        for index in order:
            index = int(index)
            if factors[index] is not None:
                images = adjustments[index](images, factors[index])
        return images
