"""Per-family masked statistics with full-data and legacy train-only cache scopes."""

import fcntl
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
from tqdm import tqdm

from preprocess.episodes import is_human

from .family_dataset import stable_seed
from .scale import scale_tag


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False
        ) as file:
            temporary = file.name
            json.dump(value, file, indent=2, allow_nan=False)
            file.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)


def stats_spec(catalog, family):
    selected = [i for i, f in enumerate(catalog.families) if f == family]
    # Missing scope means an old saved config (or the separate posttrain recipe).
    # Keep its identity byte-for-byte compatible with its original stats snapshot.
    scope = catalog.cfg.data.get("stats_scope", "train")
    if scope not in ("train", "all_episodes"):
        raise ValueError("data.stats_scope must be train or all_episodes")
    if scope == "all_episodes":
        identity = {
            "version": catalog.stats_version,
            "scope": scope,
            "family": family,
            "datasets": [str(catalog.roots[i]) for i in selected],
            "metadata": [
                hashlib.sha256(json.dumps(catalog.info[i], sort_keys=True).encode()).hexdigest()
                for i in selected
            ],
            "mode": catalog.mode,
            "horizon": catalog.horizon,
            "stride": catalog.stride,
            "action_offset": catalog.action_offset,
            "action_dim": catalog.action_dim,
            "state_dim": catalog.state_dim,
            "seed": int(catalog.cfg.data.get("stats_seed", 42)),
            "episode_fraction": catalog.stats_fraction,
        }
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
        filename = f"{family}_all_{catalog.mode}_act{catalog.horizon}_stats_relative_{digest}.json"
        return Path(catalog.cfg.data.stats_dir) / family / filename, identity
    manifest = catalog.cfg.data.train.holdout_manifest
    identity = {
        "version": catalog.stats_version,
        "family": family,
        "datasets": [str(catalog.roots[i]) for i in selected],
        "metadata": [
            hashlib.sha256(json.dumps(catalog.info[i], sort_keys=True).encode()).hexdigest()
            for i in selected
        ],
        "mode": catalog.mode,
        "horizon": catalog.horizon,
        "stride": catalog.stride,
        "seed": catalog.seed,
        "ego_fraction": catalog.ego_fraction if is_human(family) else 1.0,
        "scale_unit": catalog.scale_unit,
        "episode_fraction": catalog.stats_fraction,
        "val_fraction": catalog.val_fraction,
        "holdout": Path(manifest).read_text() if manifest not in (None, "auto") else str(manifest or ""),
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
    holdout = Path(manifest).stem if manifest else "none"
    filename = f"{family}_{scale_tag(identity['ego_fraction'])}_{catalog.mode}_act{catalog.horizon}_stats_relative_holdout_{holdout}_{digest}.json"
    return Path(catalog.cfg.data.stats_dir) / family / filename, identity


class MaskedMoments:
    def __init__(self, dimensions):
        self.count = np.zeros(dimensions, np.int64)
        self.total = np.zeros(dimensions, np.float64)
        self.squares = np.zeros(dimensions, np.float64)
        self.minimum = np.full(dimensions, np.inf)
        self.maximum = np.full(dimensions, -np.inf)

    def add(self, values, mask):
        values = np.asarray(values, np.float64).reshape(-1, len(self.count))
        valid = np.asarray(mask, bool).reshape(values.shape) & np.isfinite(values)
        clean = np.where(valid, values, 0)
        self.count += valid.sum(0)
        self.total += clean.sum(0)
        self.squares += (clean * clean).sum(0)
        self.minimum = np.minimum(self.minimum, np.where(valid, values, np.inf).min(0))
        self.maximum = np.maximum(self.maximum, np.where(valid, values, -np.inf).max(0))

    def finish(self):
        denominator = np.maximum(self.count, 1)
        mean = self.total / denominator
        return {
            "count": self.count.tolist(),
            "mean": mean.tolist(),
            "std": np.sqrt(np.maximum(self.squares / denominator - mean**2, 0)).tolist(),
            "min": np.where(self.count, self.minimum, 0).tolist(),
            "max": np.where(self.count, self.maximum, 0).tolist(),
        }


def stats_episode_sample(catalog, family, identity):
    """Select once from the full raw episode pool, or reproduce a legacy pool."""
    if identity.get("scope", "train") == "all_episodes":
        eligible = [
            (ds, ep, int(length))
            for ds, lengths in enumerate(catalog.episodes)
            if catalog.families[ds] == family
            for ep, length in enumerate(lengths)
        ]
    else:
        eligible = [
            (ds, ep, length) for ds, ep, length in catalog.splits["train"] if catalog.families[ds] == family
        ]
    if not eligible:
        raise ValueError(f"No eligible episodes for {family} stats")
    rng = np.random.default_rng(stable_seed(identity["seed"], family, "stats"))
    selected = np.sort(
        rng.choice(
            len(eligible), max(1, math.ceil(len(eligible) * identity["episode_fraction"])), replace=False
        )
    )
    return [eligible[int(i)] for i in selected], len(eligible)


def compute_family_stats(catalog, family, identity):
    selected, eligible_count = stats_episode_sample(catalog, family, identity)
    action, state = MaskedMoments(catalog.action_dim), MaskedMoments(catalog.state_dim)
    episodes, windows = [], 0
    for ds, ep, length in tqdm(
        selected,
        desc=f"{family}: masked act{catalog.horizon} stats ({identity['episode_fraction']:.0%}, {identity.get('scope', 'train')})",
    ):
        raw = catalog.table(ds, ep)
        episode_rng = np.random.default_rng(
            stable_seed(identity["seed"], str(catalog.roots[ds]), ep, "stats")
        )
        starts = range(length) if catalog.mode == "fixstep" else [None]
        for offset in range(0, len(starts), 128):
            sampled = [
                catalog.timeline(length, episode_rng, start) for start in starts[offset : offset + 128]
            ]
            indices = np.stack([pair[0] for pair in sampled])
            padding = np.stack([pair[1] for pair in sampled])
            g = catalog.geometry(raw, indices)
            action.add(g["action"], g["action_valid_mask"] & ~padding[:, 1:, None])
            state.add(g["state"][:, 0], g["state_valid_mask"][:, 0])
            windows += len(indices)
        episodes.append([str(catalog.roots[ds]), ep])
    return dict(
        identity=identity,
        action=action.finish(),
        state=state.finish(),
        eligible_episodes=eligible_count,
        sampled_episodes=len(selected),
        windows=windows,
        selected_episodes=episodes,
    )


class FamilyNormalizer:
    def __init__(self, bundle, catalog):
        if bundle.get("format") != catalog.stats_version:
            raise ValueError("Expected family stats bundle, not legacy joint stats")
        self.bundle, self.affines = bundle, {}
        for family in dict.fromkeys(catalog.families):
            stats = bundle["families"].get(family, {})
            if stats.get("identity") != stats_spec(catalog, family)[1]:
                raise ValueError(f"Stats identity mismatch: {family}")
            self.affines[family] = {}
            for key, dim in (("state", catalog.state_dim), ("action", catalog.action_dim)):
                low, high = (np.asarray(stats[key][field], np.float32) for field in ("min", "max"))
                if (
                    low.shape != (dim,)
                    or high.shape != (dim,)
                    or not np.isfinite([low, high]).all()
                    or (high < low).any()
                ):
                    raise ValueError(f"Invalid {family} {key} statistics")
                span = high - low
                scale = np.where(span >= 1e-4, 2 / np.maximum(span, 1e-4), 1).astype(np.float32)
                offset = np.where(span >= 1e-4, -1 - scale * low, -low)
                self.affines[family][key] = scale, offset

    def forward(self, family, state, action):
        result = []
        for key, values in (("state", state), ("action", action)):
            scale, offset = self.affines[family][key]
            result.append(np.clip(values * scale + offset, -5, 5).astype(np.float32))
        return tuple(result)

    def backward(self, action, family):
        scale, offset = self.affines[family]["action"]
        return (np.asarray(action, np.float32) - offset) / scale


def prepare_family_stats(catalog, allow_compute=True):
    """Lock each shared cache; store a self-contained checkpoint bundle locally."""
    requested = catalog.cfg.data.train.action_stats_path
    if requested:
        path = Path(requested)
        bundle = json.loads(path.read_text())
        return FamilyNormalizer(bundle, catalog), path
    families, paths = {}, {}
    for family in dict.fromkeys(catalog.families):
        path, identity = stats_spec(catalog, family)
        if not allow_compute and not path.is_file():
            raise RuntimeError(f"Prepare stats before distributed training: missing {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.is_file():
                payload = json.loads(path.read_text())
                if payload.get("identity") != identity:
                    raise ValueError(f"Stats identity mismatch: {path}")
                print(f"[family stats] Reuse {path}", flush=True)
            else:
                payload = compute_family_stats(catalog, family, identity)
                atomic_json(path, payload)
                print(f"[family stats] Created {path}", flush=True)
        families[family], paths[family] = payload, str(path)
    bundle = {"format": catalog.stats_version, "families": families, "paths": paths}
    # A repaired shared cache can retain its identity/path. Include contents so
    # an older checkpoint bundle never silently shadows the current normalizer.
    digest = hashlib.sha256(json.dumps(bundle, sort_keys=True).encode()).hexdigest()[:16]
    path = Path(catalog.cfg.data.stats_cache_dir) / f"family_bundle_{digest}.json"
    normalizer = FamilyNormalizer(bundle, catalog)
    # Multiple workers may write identical contents atomically; no partial JSON.
    if not path.is_file():
        atomic_json(path, bundle)
    return normalizer, path
