"""Metadata-only episode selection shared by both pretraining pipelines."""

import math
from pathlib import Path

import numpy as np

# Used when a training configuration requests automatic mixture weights.
AUTO_ROBOT_SHARES = {"robocasa": 0.05}


def is_human(family):
    return family not in AUTO_ROBOT_SHARES


def family_domain(family):
    return "ego" if is_human(family) else family


def prefix_size(lengths, fraction, unit="duration"):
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


def scaled_training_episodes(subsets, fraction, unit):
    """Select training IDs for each (family, episode lengths, eligible IDs) subset."""
    selected = []
    present = set()
    fallback = {}
    for index, (family, lengths, eligible) in enumerate(subsets):
        ids = eligible
        if is_human(family):
            stop = prefix_size(lengths, fraction, unit)
            if stop < len(lengths):
                ids = eligible[eligible < stop]
            if len(ids):
                present.add(family)
            elif len(eligible):
                first = int(eligible.min())
                # This episode enters the normal prefix as soon as the fraction
                # exceeds the share preceding it in its own subset.
                if unit == "duration":
                    before = lengths[:first].sum() / lengths.sum()
                else:
                    before = first / len(lengths)
                candidate = (before, index, first)
                if family not in fallback or candidate < fallback[family]:
                    fallback[family] = candidate
        selected.append(ids)

    # For a family with only held-out frames in its prefixes, choose the episode
    # that enters first as the fraction grows. This keeps smaller scales nested.
    for family, (_, index, episode) in fallback.items():
        if family not in present:
            selected[index] = np.array([episode], dtype=np.int64)
    return selected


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
