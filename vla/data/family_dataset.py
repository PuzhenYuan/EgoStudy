"""LeRobot episode indexing, native multiview observations and per-family sampling."""

import hashlib
import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from torch.utils.data import Dataset, Sampler

from preprocess.episodes import (
    AUTO_ROBOT_SHARES,
    family_domain,
    holdout_ids,
    is_human,
    scaled_training_episodes,
)

from .family_geometry import masked_geometry
from .reader import Catalog, sampling_mode

STATS_VERSION = "family_masked_fields_c0_delta_wrist_local_finger_v1"
SPLITS = ("train", "val", "denoise", "holdout")


def stable_seed(*values):
    digest = hashlib.sha256(":".join(str(v) for v in values).encode()).digest()
    return int.from_bytes(digest[:8], byteorder="little")


def sample_timeline(length, horizon, mode, rng, start=None, stride=1):
    if length < 1 or horizon < 1 or stride < 1:
        raise ValueError("Positive length, horizon and stride required")
    count = horizon + 1
    if mode == "uniform_random":
        indices = np.sort(rng.choice(length, count, replace=length < count))
    elif mode in ("uniform_temporal", "uniform_start"):
        first = int(rng.integers(length - count + 1)) if mode == "uniform_start" and length >= count else 0
        indices = np.rint(np.linspace(first, length - 1, count)).astype(np.int64)
    elif mode == "fixstep":
        anchor = int(rng.integers(length)) if start is None else int(start)
        indices = anchor + np.arange(count) * stride
    else:
        raise ValueError(f"Unknown temporal sampling mode: {mode}")
    return indices.clip(max=length - 1).astype(np.int64), indices >= length


class FamilyCatalog(Catalog):
    """Read metadata once; retain small numeric episode arrays, not captions."""

    action_dim, state_dim = 108, 117
    stats_version = STATS_VERSION
    action_offset = 1

    def timeline(self, length, rng, start=None):
        return sample_timeline(length, self.horizon, self.mode, rng, start, self.stride)

    def complete_windows(self, length):
        return max(0, length - (self.horizon - 1 + self.action_offset) * self.stride)

    def geometry(self, raw, indices):
        hand = raw.get("observation.state.hand_valid")
        return masked_geometry(
            raw["action"][indices],
            raw["observation.state"][indices],
            None if hand is None else hand[indices],
        )

    def load_views(self, ds, ep, frame, augmentation=None, rng=None):
        keys = sorted(
            k
            for k, feature in self.info[ds]["features"].items()
            if k.startswith("observation.images.") and feature["dtype"] == "video"
        )
        # Native cotrain views: main first, followed by any real wrist cameras.
        keys.sort(key=lambda k: (k != "observation.images.image", k))
        views = [self.image(ds, ep, key, frame) for key in keys]
        return augmentation.views(views, keys, rng) if augmentation else views

    def __init__(self, cfg):
        self.cfg = cfg
        self.mode = sampling_mode(cfg.data.train).replace("contiguous", "fixstep")
        self.horizon = int(cfg.data.train.num_frames) - 1
        self.stride, self.seed = int(cfg.data.train.global_sample_stride), int(cfg.seed)
        self.ego_fraction = float(cfg.data.ego_fraction)
        self.scale_unit = cfg.data.scale_unit
        self.val_fraction = float(cfg.data.train.val_set_proportion)
        self.denoise_fraction = float(cfg.data.denoise_fraction)
        self.stats_fraction = float(cfg.data.stats_episode_fraction)
        if cfg.data.get("stats_scope", "train") not in ("train", "all_episodes"):
            raise ValueError("data.stats_scope must be train or all_episodes")
        stats_seed = cfg.data.get("stats_seed", 42)
        if type(stats_seed) is not int or stats_seed < 0:
            raise ValueError("data.stats_seed must be a nonnegative integer")
        if not 0 < self.denoise_fraction <= self.val_fraction < 1 or not 0 < self.stats_fraction <= 1:
            raise ValueError("Require 0 < denoise_fraction <= val fraction < 1; stats fraction in (0,1]")
        if cfg.data.train.future_action_offset != self.action_offset:
            raise ValueError(f"{type(self).__name__} requires future_action_offset={self.action_offset}")
        if cfg.data.norm_mode != "min/max" or cfg.data.use_stepwise_action_norm:
            raise ValueError("Shared family stats require min/max normalization without stepwise stats")
        if cfg.data.max_episodes_per_dataset is not None:
            raise ValueError(
                "Use eval_max_samples_per_domain for smoke tests; never truncate shared stats metadata"
            )
        self.roots, self.families, self.info, self.episodes, self.labels = [], [], [], [], []
        self.splits = {split: [] for split in SPLITS}
        train_subsets = []
        for family, directory in cfg.data.family_roots.items():
            root = Path(directory).expanduser().resolve()
            roots = (
                [root]
                if (root / "meta/info.json").is_file()
                else sorted(p.parent.parent for p in root.glob("*/meta/info.json"))
            )
            if not roots:
                raise FileNotFoundError(f"No LeRobot subsets: {family}: {root}")
            for root in roots:
                si = len(self.roots)
                info = json.loads((root / "meta/info.json").read_text())
                if info["fps"] != 20 or "observation.state.camera_intrinsics" not in info["features"]:
                    raise ValueError(f"Expected 20 FPS and calibrated camera intrinsics: {root}")
                n = int(info["total_episodes"])
                lengths = np.zeros(n, np.int64)
                with (root / "meta/episodes.jsonl").open() as file:
                    for line in file:
                        row = json.loads(line)
                        ep = int(row["episode_index"])
                        if not 0 <= ep < n or lengths[ep] != 0:
                            raise ValueError(f"Invalid/duplicate episode metadata: {root}")
                        lengths[ep] = row["length"]
                if (lengths <= 0).any():
                    raise ValueError(f"Missing or empty episodes: {root}")
                self.roots.append(root)
                self.families.append(family)
                self.labels.append(family_domain(family))
                self.info.append(info)
                self.episodes.append(lengths)
                held = holdout_ids(root, n, cfg.data.train.holdout_manifest, self.seed, self.val_fraction)
                order = np.random.default_rng(self.seed).permutation(n)
                cut = int(n * (1 - self.val_fraction))
                eligible = np.asarray([ep for ep in order[:cut] if ep not in held], dtype=np.int64)
                train_subsets.append((family, lengths, eligible))
                val = np.asarray([ep for ep in order[cut:] if ep not in held], np.int64)
                rng = np.random.default_rng(stable_seed(self.seed, str(root), "denoise"))
                denoise = rng.choice(
                    val, min(len(val), max(1, math.ceil(n * self.denoise_fraction))), replace=False
                )
                for split, selected in (
                    ("val", val),
                    ("denoise", denoise),
                    ("holdout", held),
                ):
                    self.splits[split].extend((si, int(ep), int(lengths[ep])) for ep in sorted(selected))
        for si, ids in enumerate(scaled_training_episodes(train_subsets, self.ego_fraction, self.scale_unit)):
            self.splits["train"].extend((si, int(ep), int(self.episodes[si][ep])) for ep in sorted(ids))
        self.counts = Counter(self.families[si] for si, _, _ in self.splits["train"])
        if set(self.counts) != set(self.families):
            raise ValueError("Every requested family needs at least one training episode")
        self.probabilities = dict(cfg.data.family_probabilities or {})
        if not self.probabilities:
            self.probabilities = {f: p for f, p in AUTO_ROBOT_SHARES.items() if f in self.counts}
            mass = self.counts
            if self.scale_unit == "duration":
                mass = Counter()
                for si, _, frames in self.splits["train"]:
                    mass[self.families[si]] += frames
            weights = {f: math.sqrt(n) for f, n in mass.items() if is_human(f)}
            if not weights:
                raise ValueError("At least one ego family is required")
            remainder = 1 - sum(self.probabilities.values())
            self.probabilities.update(
                {f: remainder * w / sum(weights.values()) for f, w in weights.items()}
            )
        if (
            set(self.probabilities) != set(self.counts)
            or any(not math.isfinite(p) or p < 0 for p in self.probabilities.values())
            or not math.isclose(sum(self.probabilities.values()), 1)
        ):
            raise ValueError(
                "family_probabilities must be finite, nonnegative, cover all selected families and sum to 1"
            )

    def episode_path(self, ds, ep):
        info = self.info[ds]
        return self.roots[ds] / info["data_path"].format(
            episode_chunk=ep // info["chunks_size"], episode_index=ep
        )

    @lru_cache(maxsize=4)
    def table(self, ds, ep):
        path = self.episode_path(ds, ep)
        names = pq.read_schema(path).names
        columns = ["action", "observation.state", "task_index"]
        columns += [
            k for k in ("observation.state.hand_valid", "observation.state.camera_intrinsics") if k in names
        ]
        table = pq.read_table(path, columns=columns)
        result = {
            k: np.asarray(table[k].to_pylist(), dtype=bool if k.endswith("hand_valid") else np.float32)
            for k in columns
        }
        if len(table) != self.episodes[ds][ep]:
            raise ValueError(f"Episode length differs from metadata: {path}")
        return result


class FamilyDataset(Dataset):
    def __init__(self, catalog, split, normalizer=None):
        self.catalog, self.cfg, self.split = catalog, catalog.cfg, split
        instruction = self.cfg.get("override_instruction")
        if instruction is not None and not isinstance(instruction, str):
            raise ValueError("override_instruction must be a string or null")
        self.override_instruction = instruction.strip() or None if instruction is not None else None
        self.normalizer = normalizer
        self.mode, self.horizon = catalog.mode, catalog.horizon
        self.records = catalog.splits[split]
        self.domain_records = {
            label: np.asarray(
                [i for i, (ds, _, _) in enumerate(self.records) if catalog.labels[ds] == label], np.int64
            )
            for label in dict.fromkeys(catalog.labels)
        }
        self.family_records = {
            family: np.asarray(
                [i for i, (ds, _, _) in enumerate(self.records) if catalog.families[ds] == family], np.int64
            )
            for family in dict.fromkeys(catalog.families)
        }
        self.image_augmentation = None
        if split == "train" and self.cfg.data.image_aug.enabled:
            from .image_augmentation import ImageAugmentation

            self.image_augmentation = ImageAugmentation(self.cfg.data.image_aug)

    def __len__(self):
        return len(self.records)

    def sample_episode(self, record, start=None, rng=None, images=True, unpadded=False):
        rng = np.random.default_rng() if rng is None else rng
        ds, ep, length = self.records[record]
        indices, padded = self.catalog.timeline(length, rng, start)
        if unpadded and padded.any():
            raise ValueError("Evaluation window extends beyond the episode")
        raw = self.catalog.table(ds, ep)
        g = self.catalog.geometry(raw, indices)
        mask = g["action_valid_mask"] & ~padded[1:, None]
        family = self.catalog.families[ds]
        state, action = g["state"][:1], g["action"]
        if self.normalizer is not None:
            state, action = self.normalizer.forward(family, state, action)
        state = np.where(g["state_valid_mask"][:1], state, 0)
        action = np.where(mask, action, 0)
        if self.split == "train" and rng.random() < self.cfg.data.train.state_dropout_prob:
            state = np.zeros_like(state)
        sample = dict(
            state=state,
            action=action,
            raw_action=g["action"],
            action_valid_mask=mask,
            state_valid_mask=g["state_valid_mask"][:1],
            action_is_pad=padded[1:],
            camera=g["world_camera_poses"][0],
            reference=g["world_keypoint_poses"][:1],
            future=g["world_keypoint_poses"][1:],
            keypoint_valid=g["keypoint_valid"],
            camera_valid=g["camera_valid"],
            indices=indices,
            dataset_name=self.catalog.labels[ds],
            family=family,
            subset=self.catalog.roots[ds].name,
            episode_index=ep,
            record_index=record,
        )
        if self.override_instruction is None:
            task = int(raw["task_index"][indices[0]])
            sample["lang"] = self.catalog.tasks(ds)[task]
        else:
            sample["lang"] = self.override_instruction
        sample["intrinsics"] = raw["observation.state.camera_intrinsics"][indices[0]].reshape(3, 3)
        if images:
            sample["image"] = self.catalog.load_views(ds, ep, int(indices[0]), self.image_augmentation, rng)
        return sample

    def __getitem__(self, index):
        # The sampler provides a per-draw seed, reproducible across data workers.
        if isinstance(index, tuple):
            index, seed = index
            return self.sample_episode(index, rng=np.random.default_rng(seed))
        return self.sample_episode(index)


class FamilySampler(Sampler):
    def __init__(self, dataset):
        self.dataset, self.epoch = dataset, 0
        self.duration_cdf = {}
        if dataset.catalog.scale_unit == "duration":
            for family, records in dataset.family_records.items():
                self.duration_cdf[family] = np.cumsum(
                    [dataset.records[i][2] for i in records], dtype=np.int64
                )

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.dataset)

    def __iter__(self):
        catalog = self.dataset.catalog
        rng = np.random.default_rng(stable_seed(catalog.seed, self.epoch, "train_sampler"))
        families = list(catalog.probabilities)
        probabilities = [catalog.probabilities[f] for f in families]
        for _ in range(len(self)):
            family = families[int(rng.choice(len(families), p=probabilities))]
            records = self.dataset.family_records[family]
            if self.duration_cdf:
                cumulative = self.duration_cdf[family]
                position = np.searchsorted(cumulative, rng.integers(cumulative[-1]), side="right")
                record = int(records[position])
            else:
                record = int(rng.choice(records))
            yield record, int(rng.integers(0, 2**63 - 1))
