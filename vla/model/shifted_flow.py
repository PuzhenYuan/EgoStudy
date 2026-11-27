"""Independent continuous shifted flow schedule for action-only cotraining."""

import math

import torch


class ShiftedFlow:
    def __init__(self, train_shift=5.0, infer_shift=5.0, num_train_timesteps=1000):
        self.train_shift = float(train_shift)
        self.infer_shift = float(infer_shift)
        self.steps = int(num_train_timesteps)
        if self.steps <= 0 or any(
            not math.isfinite(x) or x <= 0 for x in (self.train_shift, self.infer_shift)
        ):
            raise ValueError("Flow shifts and num_train_timesteps must be positive and finite")
        grid = self.shift(torch.linspace(1, 0, self.steps + 1, dtype=torch.float64)[:-1], self.train_shift)
        values = torch.exp(-2 * (grid - 0.5).square())
        self.weight_min = values.min().item()
        self.weight_norm = (values - self.weight_min).mean().item()

    @staticmethod
    def shift(u, amount):
        return amount * u / (1 + (amount - 1) * u)

    def sample(self, batch, device, dtype):
        u = torch.rand(batch, device=device, dtype=torch.float32)
        return (self.shift(u, self.train_shift) * self.steps).to(dtype)

    def weight(self, times):
        values = torch.exp(-2 * ((times.float() - self.steps / 2) / self.steps).square())
        return (values - self.weight_min) / (self.weight_norm + 1e-10)

    def inference(self, count, device, dtype):
        if count <= 0:
            raise ValueError("Inference step count must be positive")
        sigmas = self.shift(
            torch.linspace(1, 0, count + 1, device=device, dtype=torch.float32), self.infer_shift
        )
        return (sigmas[:-1] * self.steps).to(dtype), (sigmas[1:] - sigmas[:-1]).to(dtype)


def from_config(config):
    mode = config.get("noise_schedule", "beta")
    if mode == "beta":
        return None
    if mode != "shifted_flow":
        raise ValueError(f"Unknown action noise schedule: {mode}")
    return ShiftedFlow(
        config.get("train_shift", 5.0),
        config.get("infer_shift", 5.0),
        config.get("num_train_timesteps", 1000),
    )
