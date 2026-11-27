"""Locked, atomic family normalizer caches; invalid supervision never enters stats."""

import fcntl
import hashlib
import json
import logging
import math
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from preprocess.episodes import is_human

from .episode_scale import scale_tag
from .family_keypoint_dataset import sample_timeline, stable_seed
from .utils.normalizer import save_dataset_stats_to_json

logger = logging.getLogger(__name__)


class MaskedMoments:
    def __init__(self, dim):
        self.count = np.zeros(dim, np.int64)
        self.total = np.zeros(dim, np.float64)
        self.square = self.total.copy()
        self.lo = np.full(dim, np.inf)
        self.hi = -self.lo.copy()

    def add(self, value, valid):
        x = np.asarray(value).reshape(-1, len(self.count)).astype(np.float64)
        valid = np.asarray(valid).reshape(x.shape) & np.isfinite(x)
        self.count += valid.sum(0)
        safe = np.where(valid, x, 0)
        self.total += safe.sum(0)
        self.square += (safe * safe).sum(0)
        self.lo = np.minimum(self.lo, np.where(valid, x, np.inf).min(0))
        self.hi = np.maximum(self.hi, np.where(valid, x, -np.inf).max(0))

    def finish(self):
        count = self.count.clip(1)
        mean = self.total / count
        missing = self.count == 0
        if missing.any():
            logger.warning(
                "Stats sample has %d unobserved dimensions; use identity affine for these dimensions",
                missing.sum(),
            )
        return dict(
            count=self.count.tolist(),
            mean=mean.tolist(),
            std=np.sqrt(np.maximum(self.square / count - mean**2, 0)).tolist(),
            min=np.where(missing, 0, self.lo).tolist(),
            max=np.where(missing, 0, self.hi).tolist(),
        )


def stats_spec(dataset, family):
    subsets = [s for s in dataset.subsets if s["family"] == family]
    scope = getattr(dataset, "stats_scope", "train")
    if scope not in ("train", "all_episodes"):
        raise ValueError("stats_scope must be train or all_episodes")
    if scope == "all_episodes":
        # This identity is deliberately identical to starVLA's family cache.
        # No training scale, split/holdout, backbone or training seed dependency.
        identity = dict(
            version=dataset.stats_version,
            scope=scope,
            family=family,
            datasets=[str(s["root"]) for s in subsets],
            metadata=[
                hashlib.sha256(json.dumps(s["info"], sort_keys=True).encode()).hexdigest() for s in subsets
            ],
            mode=dataset.mode,
            horizon=dataset.horizon,
            stride=dataset.stride,
            action_offset=dataset.action_target_offset,
            action_dim=dataset.action_output_dim,
            state_dim=dataset.proprio_output_dim,
            seed=dataset.stats_seed,
            episode_fraction=dataset.action_stats_episode_fraction,
        )
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
        name = f"{family}_all_{dataset.mode}_act{dataset.horizon}_stats_relative_{digest}.json"
        return dataset.stats_dir / family / name, identity
    # Preserve the legacy identity exactly for old runs and posttraining.
    holdout = (
        Path(dataset.holdout_manifest).read_text()
        if dataset.holdout_manifest not in (None, "auto")
        else str(dataset.holdout_manifest or "")
    )
    identity = dict(
        version=dataset.stats_version,
        family=family,
        datasets=[str(s["root"]) for s in subsets],
        metadata=[
            hashlib.sha256(json.dumps(s["info"], sort_keys=True).encode()).hexdigest() for s in subsets
        ],
        mode=dataset.mode,
        horizon=dataset.horizon,
        stride=dataset.stride,
        seed=dataset.seed,
        ego_fraction=dataset.ego_fraction if is_human(family) else 1.0,
        episode_fraction=dataset.action_stats_episode_fraction,
        val_fraction=dataset.val_set_proportion,
        holdout=holdout,
    )
    identity["scale_unit"] = dataset.scale_unit
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    tag = scale_tag(identity["ego_fraction"])
    ho = Path(dataset.holdout_manifest).stem if dataset.holdout_manifest else "none"
    name = (
        f"{family}_{tag}_{dataset.mode}_act{dataset.horizon}_stats_relative_holdout_{ho}_{digest[:12]}.json"
    )
    return dataset.stats_dir / family / name, identity


def stats_episode_sample(dataset, family, identity):
    """Reproduce starVLA's deterministic 1% draw, including episode ordering."""
    if identity.get("scope", "train") == "all_episodes":
        eligible = [
            (si, ep)
            for si, s in enumerate(dataset.subsets)
            if s["family"] == family
            for ep in range(len(s["lengths"]))
        ]
    else:
        eligible = [
            (si, ep) for si, ep in dataset.pools["train"] if dataset.subsets[si]["family"] == family
        ]
    if not eligible:
        raise ValueError(f"No eligible episodes for family {family}")
    rng = np.random.default_rng(stable_seed(identity["seed"], family, "stats"))
    count = max(1, math.ceil(len(eligible) * identity["episode_fraction"]))
    selected = sorted(rng.choice(len(eligible), count, replace=False))
    return [eligible[int(i)] for i in selected], len(eligible)


def compute_family_stats(dataset, family, identity):
    selected, eligible_count = stats_episode_sample(dataset, family, identity)
    action, state = MaskedMoments(dataset.action_output_dim), MaskedMoments(dataset.proprio_output_dim)
    manifest = []
    windows = 0
    for si, ep in tqdm(
        selected,
        desc=f"{family} masked act{dataset.horizon} stats ({identity['episode_fraction']:.0%}, {identity.get('scope', 'train')})",
        unit="episode",
    ):
        s = dataset.subsets[si]
        raw = dataset.read_episode(str(dataset.episode_path(si, ep)))
        length = len(raw["action"])
        rng_episode = np.random.default_rng(stable_seed(identity["seed"], str(s["root"]), ep, "stats"))
        if dataset.mode == "fixstep":
            starts = np.arange(length)
        else:
            starts = [None]
        for offset in range(0, len(starts), 128):
            times = [
                sample_timeline(length, dataset.num_frames, dataset.mode, rng_episode, v, dataset.stride)
                for v in starts[offset : offset + 128]
            ]
            timeline = np.stack([t for t, _ in times])
            padded = torch.tensor(np.stack([p for _, p in times]))
            g = dataset.geometry_from_raw(raw, timeline)
            mask = g["action_valid_mask"] & ~dataset.action_padding(padded)[..., None]
            action.add(g["action"], mask)
            state.add(g["state"][:, 0], g["state_valid_mask"][:, 0])
            windows += len(timeline)
        manifest.append([str(s["root"]), ep])
    return dict(
        identity=identity,
        action=action.finish(),
        state=state.finish(),
        eligible_episodes=eligible_count,
        sampled_episodes=len(selected),
        windows=windows,
        selected_episodes=manifest,
    )


def ensure_family_stats(dataset):
    result = {}
    for family in dict.fromkeys(s["family"] for s in dataset.subsets):
        path, identity = stats_spec(dataset, family)
        path.parent.mkdir(parents=True, exist_ok=True)
        # The OS releases the lock on process death; no stale PID-lock cleanup.
        with path.with_suffix(".lock").open("a") as lock:
            logger.info("Checking/waiting for family stats: %s", path)
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            if path.exists():
                payload = json.loads(path.read_text())
                if payload.get("identity") != identity:
                    raise ValueError(f"Stats identity mismatch: {path}")
                logger.info("Reusing stats cache: %s", path)
            else:
                payload = compute_family_stats(dataset, family, identity)
                save_dataset_stats_to_json(payload, str(path))
            result[family] = payload
    return result
