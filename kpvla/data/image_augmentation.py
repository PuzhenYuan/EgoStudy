"""Independent per-camera, training-only PIL augmentation."""

import math

from torchvision.transforms import ColorJitter, InterpolationMode
from torchvision.transforms import functional as F


class ImageAugmentation:
    def __init__(self, config):
        color = config["shared_color"]
        self.color = ColorJitter(**{k: color[k] for k in ("brightness", "contrast", "saturation", "hue")})
        self.p = float(color["p"])
        geometry = config["vla_geometry"]
        self.height_fraction = float(geometry["crop_height_fraction"])
        self.width_fraction = float(geometry["crop_width_fraction"])
        self.resize_back = bool(geometry["resize_back"])
        self.degrees = tuple(map(float, geometry["rotation_degrees"]))
        self.apply_to_wrist = bool(geometry["apply_to_wrist"])
        if not 0 <= self.p <= 1 or not 0 < self.height_fraction <= 1 or not 0 < self.width_fraction <= 1:
            raise ValueError("Invalid image augmentation probability/crop fractions")
        if (
            len(self.degrees) != 2
            or not all(map(math.isfinite, self.degrees))
            or self.degrees[0] > self.degrees[1]
        ):
            raise ValueError("rotation_degrees must be an ordered finite pair")

    def __call__(self, image, rng, wrist=False):
        if not wrist or self.apply_to_wrist:
            width, height = image.size
            crop_h = max(1, round(height * self.height_fraction))
            crop_w = max(1, round(width * self.width_fraction))
            top = int(rng.integers(height - crop_h + 1))
            left = int(rng.integers(width - crop_w + 1))
            image = F.crop(image, top, left, crop_h, crop_w)
            if self.resize_back:
                image = F.resize(image, [height, width], interpolation=InterpolationMode.BILINEAR)
            angle = float(rng.uniform(*self.degrees))
            image = F.rotate(image, angle, interpolation=InterpolationMode.BILINEAR, expand=False, fill=0)
        if self.p == 1 or rng.random() < self.p:
            # torchvision ColorJitter ranges and random ordering, using the sample RNG.
            operations = (F.adjust_brightness, F.adjust_contrast, F.adjust_saturation, F.adjust_hue)
            ranges = (self.color.brightness, self.color.contrast, self.color.saturation, self.color.hue)
            order = rng.permutation(4)
            factors = [None if interval is None else float(rng.uniform(*interval)) for interval in ranges]
            for index in order:
                if factors[index] is not None:
                    image = operations[index](image, factors[index])
        return image

    def views(self, images, keys, rng):
        return [
            self(image, rng, wrist=key.rsplit(".", 1)[-1] in ("cam_left", "cam_right"))
            for image, key in zip(images, keys)
        ]
