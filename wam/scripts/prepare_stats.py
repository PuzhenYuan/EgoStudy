"""Fit or reuse the per-family normalization before distributed workers start."""

import hydra
import torch
from hydra.utils import instantiate

from fastwam.datasets.lerobot.family_stats import ensure_family_stats
from fastwam.utils.config_resolvers import register_default_resolvers

register_default_resolvers()


@hydra.main(config_path="../configs", config_name="ego_all", version_base="1.3")
def main(cfg):
    torch.set_num_threads(2)
    ensure_family_stats(instantiate(cfg.data.train, stats_only=True))


if __name__ == "__main__":
    main()
