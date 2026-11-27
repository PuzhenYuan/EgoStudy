"""Metadata-only episode selection shared by both pretraining pipelines."""

import math
from pathlib import Path

import numpy as np


def is_human(family):
    return family not in {"eradh", "robocasa"}


def prefix_size(lengths, fraction, unit="episodes"):
    """Keep a nested prefix of whole episodes. Duration can overshoot by one episode."""
    if not 0 < fraction <= 1 or unit not in {"episodes", "duration"}:
        raise ValueError("Use 0 < ego_fraction <= 1 and scale_unit=episodes or duration")
    if not len(lengths) or fraction == 1:
        return len(lengths)
    if unit == "episodes":
        return math.ceil(len(lengths) * fraction)
    cumulative = np.cumsum(lengths, dtype=np.int64)
    # Each subset has one FPS, which cancels when taking a time fraction.
    return int(np.searchsorted(cumulative, fraction * cumulative[-1], side="left")) + 1


def holdout_ids(directory, count, manifest, seed, val_fraction):
    """Reserve a reproducible holdout for newly converted data or use explicit episode IDs."""
    if manifest == "auto":
        # New conversions assign new episode IDs. Draw outside validation, retain training data.
        pool = np.random.default_rng(seed).permutation(count)[: int(count * (1 - val_fraction))]
        n = min(max(0, len(pool) - 1), math.ceil(0.001 * count))
        return set(map(int, np.random.default_rng(seed + 1).choice(pool, n, replace=False)))
    if not manifest:
        return set()
    from omegaconf import OmegaConf

    spec = OmegaConf.to_container(OmegaConf.load(manifest), resolve=True)
    root = Path(directory)
    rules = spec.get("datasets", {})
    group = rules.get(root.parent.name, {})
    rule = rules.get(
        str(root), rules.get(root.name, group.get(root.name, group.get("default", spec.get("default"))))
    )
    if not rule or not rule.get("enabled", True):
        return set()
    if spec.get("version", 1) != 1 or "episodes" not in rule:
        raise ValueError("A holdout manifest must give explicit episode IDs for this subset")
    ids = set(rule["episodes"])
    if any(type(i) is not int or not 0 <= i < count for i in ids):
        raise ValueError(f"Invalid holdout episode in {root.name}")
    return ids
