"""LeRobot episode windows with camera-relative actions and per-family normalization."""

import hashlib
import json
import logging
import math
from functools import lru_cache
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
import torch
import torchvision.transforms.functional as TF
from tqdm import tqdm

from preprocess.episodes import holdout_ids, is_human, prefix_size

from .episode_scale import scale_tag
from .geometry import (
    world_pose12_to_camera_relative_action9,
    world_pose12_to_camera_state117,
)
from .text import DEFAULT_PROMPT, load_text_context
from .transforms.image import SharedColorJitter

logger = logging.getLogger(__name__)
VERSION = "family_masked_fields_c0_delta_wrist_local_finger_v1"


def discover_family_datasets(roots):
    """Deterministic discovery of complete v2.1 roots; fail on absent families."""
    result = []
    for family, root in roots.items():
        root = Path(root).expanduser().resolve()
        paths = (
            [root]
            if (root / "meta/info.json").is_file()
            else sorted(p.parent.parent for p in root.glob("*/meta/info.json"))
        )
        if not paths:
            raise FileNotFoundError(f"No LeRobot subsets for {family}: {root}")
        result.extend(str(p) for p in paths)
    return result


def family_of(directory, roots):
    path = Path(directory).resolve()
    matches = [
        f for f, r in roots.items() if path == Path(r).resolve() or Path(r).resolve() in path.parents
    ]
    if len(matches) != 1:
        raise ValueError(f"Ambiguous/unconfigured family: {directory}")
    return matches[0]


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256(":".join(map(str, parts)).encode()).digest()[:8], "little")


def sample_timeline(length, count, mode, rng, start=None, stride=1):
    """Same four temporal definitions as BaseLerobotDataset."""
    if length <= 0:
        raise ValueError("Empty episode")
    if mode == "uniform_random":
        timeline = np.sort(rng.choice(length, count, replace=length < count))
    elif mode in ("uniform_temporal", "uniform_start"):
        first = 0
        if mode == "uniform_start" and length >= count:
            first = int(rng.integers(0, length - count + 1))
        timeline = np.rint(np.linspace(first, length - 1, count)).astype(np.int64)
    else:
        if start is None:
            # Legacy fixed-step training samples any anchor; tail padding is
            # repeated pixels/poses with supervision masks, not new targets.
            start = int(rng.integers(length))
        timeline = start + np.arange(count) * stride
    padded = timeline >= length
    return np.minimum(timeline, length - 1).astype(np.int64), padded


def masked_geometry(world, cameras, hand_valid=None):
    """Sanitize BEFORE arithmetic; masks are true for supervised components.

    Supports [T,D] or [B,T,D]. A missing t0 wrist invalidates wrist delta only;
    valid current wrist-local fingers still train. Future camera is unnecessary
    for C0-relative actions. No null/NaN is ever passed to the model.
    """
    world = torch.as_tensor(world, dtype=torch.float32)
    cameras = torch.as_tensor(cameras, dtype=torch.float32)
    single = world.ndim == 2
    if single:
        world, cameras = world[None], cameras[None]
        if hand_valid is not None:
            hand_valid = torch.as_tensor(hand_valid)[None]
    b, t = world.shape[:2]
    poses = world.reshape(b, t, 2, 6, 12)
    # A partially missing fingertip must not discard the other fingers/wrist.
    # Position and rotation also have different transformation dependencies.
    pv = torch.isfinite(poses[..., :3]).all(-1)
    rv = torch.isfinite(poses[..., 3:]).all(-1)
    if hand_valid is not None:
        hand = torch.as_tensor(hand_valid, dtype=torch.bool)[..., None]
        pv &= hand
        rv &= hand
    cp = torch.isfinite(cameras[..., :3]).all(-1)
    cr = torch.isfinite(cameras[..., 3:]).all(-1)
    identity_rotation = torch.eye(3).flatten()
    poses = torch.cat(
        (
            torch.where(pv[..., None], poses[..., :3], 0),
            torch.where(rv[..., None], poses[..., 3:], identity_rotation),
        ),
        -1,
    ).reshape(b, t, 144)
    cameras = torch.cat(
        (
            torch.where(cp[..., None], cameras[..., :3], 0),
            torch.where(cr[..., None], cameras[..., 3:], identity_rotation),
        ),
        -1,
    )
    action = world_pose12_to_camera_relative_action9(poses[:, 1:], cameras[:, :-1], True, poses[:, :1])
    state = world_pose12_to_camera_state117(cameras, poses)
    # Local tip translation needs wrist translation+rotation; local tip
    # rotation needs wrist rotation only. Camera validity is irrelevant here.
    local_p = pv & pv[..., :1] & rv[..., :1]
    local_r = rv & rv[..., :1]

    def pose_mask(pos, rot):
        return torch.cat((pos[..., None].expand(*pos.shape, 3), rot[..., None].expand(*rot.shape, 6)), -1)

    am = pose_mask(local_p[:, 1:], local_r[:, 1:])
    # Camera translation cancels in p_C0(t)-p_C0(0), unlike absolute state.
    am[..., 0, :3] = (pv[:, 1:, :, 0] & pv[:, :1, :, 0] & cr[:, :1, None])[..., None]
    am[..., 0, 3:] = (rv[:, 1:, :, 0] & rv[:, :1, :, 0] & cr[:, :1, None])[..., None]
    sm = pose_mask(local_p, local_r)
    sm[..., 0, :3] = (pv[..., 0] & cp[..., None] & cr[..., None])[..., None]
    sm[..., 0, 3:] = (rv[..., 0] & cr[..., None])[..., None]
    sm = torch.cat((pose_mask(cp, cr), sm.reshape(b, t, 108)), -1)
    am = am.reshape(b, t - 1, 108)
    output = dict(
        action=action.masked_fill(~am, 0),
        state=state.masked_fill(~sm, 0),
        action_valid_mask=am,
        state_valid_mask=sm,
        world_keypoint_poses=poses,
        world_camera_poses=cameras,
        hand_valid=(pv | rv).any(-1),
        keypoint_valid=(pv & rv).reshape(b, t, 12),
        camera_valid=cp & cr,
    )
    return {k: v[0] if single else v for k, v in output.items()}


@lru_cache(maxsize=4)
def read_episode(path):
    names = pq.read_schema(path).names
    keys = ["action", "observation.state", "task_index"]
    keys += [
        k for k in ("observation.state.hand_valid", "observation.state.camera_intrinsics") if k in names
    ]
    table = pq.read_table(path, columns=keys)
    return {
        k: np.asarray(table[k].to_pylist(), dtype=bool if k.endswith("hand_valid") else np.float32)
        for k in keys
    }


def read_video(path, indices):
    """Seek once, decode through requested interval; duplicates retain alignment."""
    wanted = sorted(set(map(int, indices)))
    frames = {}
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "SLICE"
        stream.codec_context.thread_count = 1
        fps = float(stream.average_rate)
        origin = stream.start_time or 0
        seek_pts = origin + int(wanted[0] / fps / float(stream.time_base))
        container.seek(seek_pts, stream=stream, backward=True)
        for frame in container.decode(stream):
            index = round((frame.pts - origin) * float(stream.time_base) * fps)
            if index in wanted:
                frames[index] = torch.from_numpy(frame.to_ndarray(format="rgb24")).permute(2, 0, 1)
            if index >= wanted[-1]:
                break
    missing = set(wanted) - frames.keys()
    if missing:
        raise ValueError(f"Video missing selected frames {sorted(missing)}: {path}")
    return torch.stack([frames[int(i)] for i in indices]).float() / 255


class FamilyKeypointDataset(torch.utils.data.Dataset):
    family_keypoints = True
    use_relative_finger_kp = True
    stats_version = VERSION
    action_output_dim = 108
    proprio_output_dim = 117
    action_target_offset = 1
    read_episode = staticmethod(read_episode)

    def __init__(
        self,
        dataset_dirs,
        family_roots,
        num_frames=33,
        is_training_set=False,
        ego_fraction=1.0,
        scale_unit="episodes",
        val_set_proportion=0.01,
        denoise_fraction=0.001,
        holdout_manifest=None,
        seed=42,
        uniform_temporal_sampling=False,
        uniform_start_sampling=False,
        uniform_random_sampling=False,
        global_sample_stride=1,
        action_video_freq_ratio=4,
        video_size=(256, 576),
        stats_dir="../dataset/.stats",
        action_stats_episode_fraction=0.01,
        pretrained_norm_stats=None,
        text_embedding_cache_dir="../dataset/.text",
        text_embedding_encoder_id="wan22ti2v5b",
        context_len=128,
        load_text_context=True,
        image_aug=True,
        shared_color=None,
        state_dropout_prob=0.0,
        stats_only=False,
        family_probabilities=None,
        processor=None,
        use_wrist_images=True,
        stats_scope="train",
        stats_seed=42,
        override_instruction=None,
    ):
        self.dataset_dirs = list(map(str, dataset_dirs))
        self.family_roots = dict(family_roots)
        self.is_training_set = bool(is_training_set)
        self.ego_fraction = float(ego_fraction)
        self.scale_unit = scale_unit
        scale_tag(self.ego_fraction)
        self.seed = int(seed)
        self.num_frames = int(num_frames)
        self.horizon = self.num_frames - 1
        self.action_video_freq_ratio = int(action_video_freq_ratio)
        if self.horizon <= 0 or self.horizon % 16 or self.action_video_freq_ratio != 4:
            raise ValueError("Family keypoint task requires act16*k and action/video ratio 4")
        modes = [
            n
            for n, on in [
                ("uniform_temporal", uniform_temporal_sampling),
                ("uniform_start", uniform_start_sampling),
                ("uniform_random", uniform_random_sampling),
            ]
            if on
        ]
        if len(modes) > 1:
            raise ValueError("Only one uniform sampling mode may be enabled")
        self.mode = modes[0] if modes else "fixstep"
        self.stride = int(global_sample_stride)
        if self.stride < 1:
            raise ValueError("global_sample_stride must be positive")
        self.video_size = tuple(video_size)
        self.use_wrist_images = bool(use_wrist_images)
        self.holdout_manifest = holdout_manifest
        self.val_set_proportion = float(val_set_proportion)
        self.denoise_fraction = float(denoise_fraction)
        if not 0 < self.denoise_fraction <= self.val_set_proportion < 1:
            raise ValueError("Require 0 < denoise_fraction <= val_set_proportion < 1")
        self.stats_dir = Path(stats_dir)
        # Old configs/posttrain retain train-only normalization. New cotrain
        # configs explicitly opt into the shared starVLA full-pool cache.
        if stats_scope not in ("train", "all_episodes"):
            raise ValueError("stats_scope must be train or all_episodes")
        if type(stats_seed) is not int or stats_seed < 0:
            raise ValueError("stats_seed must be a nonnegative integer")
        self.stats_scope = stats_scope
        self.stats_seed = stats_seed
        self.action_stats_episode_fraction = float(action_stats_episode_fraction)
        if not 0 < self.action_stats_episode_fraction <= 1:
            raise ValueError("Stats episode fraction must be in (0,1]")
        self.text_embedding_cache_dir = text_embedding_cache_dir
        self.text_embedding_encoder_id = text_embedding_encoder_id
        self.context_len = int(context_len)
        self.load_text_context = load_text_context
        if override_instruction is not None and not isinstance(override_instruction, str):
            raise ValueError("override_instruction must be a string or null")
        # Match precompute_text_embeds._get_override_prompt, including blank-as-default.
        self.override_instruction = (
            override_instruction.strip() or None if override_instruction is not None else None
        )
        self.state_dropout_prob = float(state_dropout_prob)
        if not 0 <= self.state_dropout_prob <= 1:
            raise ValueError("state_dropout_prob must be in [0,1]")
        self.jitter = (
            SharedColorJitter(**dict(shared_color or {})) if image_aug and is_training_set else None
        )
        self.subsets = []
        # Metadata only: discard captions here; load task strings lazily per subset.
        split_name = "train" if self.is_training_set else "val"
        for directory in tqdm(self.dataset_dirs, desc=f"Index {split_name} family metadata", unit="subset"):
            root = Path(directory).expanduser().resolve()
            info = json.loads((root / "meta/info.json").read_text())
            if info["fps"] != 20:
                raise ValueError(f"Expected 20 FPS, got {info['fps']}: {root}")
            if "observation.state.camera_intrinsics" not in info["features"]:
                raise ValueError(f"Missing calibrated intrinsics: {root}")
            lengths = np.zeros(info["total_episodes"], dtype=np.int64)
            with (root / "meta/episodes.jsonl").open() as f:
                for line in f:
                    e = json.loads(line)
                    index = e["episode_index"]
                    if index < 0 or index >= len(lengths) or lengths[index] or e["length"] < 1:
                        raise ValueError(f"Invalid or duplicate episode metadata: {root}")
                    lengths[index] = e["length"]
            if (lengths <= 0).any():
                raise ValueError(f"Missing/empty/non-contiguous episode metadata: {root}")
            self.subsets.append(
                dict(root=root, info=info, lengths=lengths, family=family_of(directory, self.family_roots))
            )
        held = [
            holdout_ids(s["root"], len(s["lengths"]), holdout_manifest, seed, self.val_set_proportion)
            for s in self.subsets
        ]
        entries = []
        self.pools = {k: [] for k in ("train", "val", "denoise", "holdout")}
        self._tasks = {}
        for si, (s, ho) in enumerate(zip(self.subsets, held)):
            n = len(s["lengths"])
            ids = np.arange(n)
            np.random.default_rng(seed).shuffle(ids)
            cut = int(n * (1 - self.val_set_proportion))
            hs = set(ho)
            train = np.asarray([i for i in ids[:cut] if i not in hs], dtype=np.int64)
            if is_human(s["family"]):
                train = train[train < prefix_size(s["lengths"], self.ego_fraction, scale_unit)]
            val = np.asarray([i for i in ids[cut:] if i not in hs], dtype=np.int64)
            # Stable random subset of validation, independent of GPU count / scale.
            rng = np.random.default_rng(stable_seed(seed, str(s["root"]), "denoise"))
            dn = rng.choice(val, min(len(val), max(1, math.ceil(n * self.denoise_fraction))), replace=False)
            for key, selected in [("train", train), ("val", val), ("denoise", dn), ("holdout", ho)]:
                self.pools[key].extend((si, int(i)) for i in sorted(selected))
            selected = train if is_training_set else val
            entries.extend((si, int(i)) for i in sorted(selected))
        self.entries = np.asarray(entries, dtype=np.int64).reshape(-1, 2)
        if not len(entries):
            raise ValueError("No selected episodes")
        self.stats = {}
        if not stats_only:
            if pretrained_norm_stats:
                payload = json.loads(Path(pretrained_norm_stats).read_text())
                if payload.get("format") != self.stats_version:
                    raise ValueError("Expected a family normalizer bundle, not shared legacy stats")
                self.stats = payload["families"]
                from .family_stats import stats_spec

                for family in dict.fromkeys(s["family"] for s in self.subsets):
                    _, expected = stats_spec(self, family)
                    if self.stats.get(family, {}).get("identity") != expected:
                        raise ValueError(f"Normalizer does not match {family} data/sampler/holdout/scale")
            else:
                from .family_stats import ensure_family_stats

                self.stats = ensure_family_stats(self)
            from fastwam.utils import misc

            from .utils.normalizer import save_dataset_stats_to_json

            if (
                is_training_set
                and misc.get_work_dir()
                and int(__import__("os").environ.get("RANK", 0)) == 0
            ):
                save_dataset_stats_to_json(
                    dict(format=self.stats_version, families=self.stats),
                    str(Path(misc.get_work_dir()) / "dataset_stats.json"),
                )
        self.affines = {
            family: {key: self._affine(stats[key]) for key in ("action", "state")}
            for family, stats in self.stats.items()
        }
        # Episode indexed for every training mode: family -> uniform episode ->
        # temporal sampler. Fixed-step chooses a random contiguous window inside it.
        self.family_ranges = {}
        counts = {}
        for family in dict.fromkeys(s["family"] for s in self.subsets):
            indexes = np.asarray(
                [i for i, (si, _) in enumerate(entries) if self.subsets[si]["family"] == family]
            )
            if len(indexes):
                boundaries = np.r_[0, np.flatnonzero(np.diff(indexes) != 1) + 1, len(indexes)]
                self.family_ranges[family] = [
                    (int(indexes[a]), int(indexes[b - 1]) + 1)
                    for a, b in zip(boundaries[:-1], boundaries[1:])
                ]
                counts[family] = len(indexes)
        self.family_counts = counts
        self.episode_frames = np.array([self.subsets[i]["lengths"][ep] for i, ep in entries])
        self.family_frames = {
            f: sum(self.episode_frames[a:b].sum() for a, b in ranges)
            for f, ranges in self.family_ranges.items()
        }
        self.probabilities = dict(family_probabilities or {})
        if not self.probabilities:
            self.probabilities = {k: v for k, v in [("eradh", 0.20), ("robocasa", 0.05)] if k in counts}
            remaining = 1 - sum(self.probabilities.values())
            weights = {
                f: math.sqrt(n)
                for f, n in (self.family_frames if scale_unit == "duration" else counts).items()
                if is_human(f)
            }
            self.probabilities.update(
                {f: remaining * w / sum(weights.values()) for f, w in weights.items()}
            )
        if set(self.probabilities) != set(counts) or not math.isclose(sum(self.probabilities.values()), 1):
            raise ValueError("Family probabilities must cover nonempty selected families and sum to one")
        if self.is_training_set:
            logger.info("Family training episodes=%s, probabilities=%s", counts, self.probabilities)
        else:
            logger.info("Family validation episodes=%s (no training probability reweighting)", counts)

    @staticmethod
    def _affine(stats):
        lo, hi = torch.tensor(stats["min"]), torch.tensor(stats["max"])
        if (
            lo.shape != hi.shape
            or not torch.isfinite(lo).all()
            or not torch.isfinite(hi).all()
            or (hi < lo).any()
        ):
            raise ValueError("Invalid/non-finite family normalization bounds")
        span = hi - lo
        scale = torch.where(span >= 1e-4, 2 / span.clamp_min(1e-4), torch.ones_like(span))
        offset = torch.where(span >= 1e-4, -1 - scale * lo, -lo)
        return scale, offset

    def __len__(self):
        return len(self.entries)

    def duration_weights(self):
        """The family mixture stays fixed; inside each family, draw in proportion to duration."""
        weights = np.zeros(len(self.entries), dtype=np.float64)
        for family, ranges in self.family_ranges.items():
            for first, last in ranges:
                weights[first:last] = (
                    self.probabilities[family]
                    * self.episode_frames[first:last]
                    / self.family_frames[family]
                )
        return weights

    def sampling_groups(self):
        keys = list(self.family_ranges)
        return [self.family_ranges[k] for k in keys], [self.probabilities[k] for k in keys]

    def episode_path(self, si, episode):
        s = self.subsets[si]
        return s["root"] / s["info"]["data_path"].format(
            episode_chunk=episode // s["info"]["chunks_size"], episode_index=episode
        )

    def geometry(self, si, episode, timeline):
        data = self.read_episode(str(self.episode_path(si, episode)))
        return self.geometry_from_raw(data, timeline)

    @staticmethod
    def geometry_from_raw(data, timeline):
        hand = data.get("observation.state.hand_valid")
        return masked_geometry(
            data["action"][timeline],
            data["observation.state"][timeline],
            None if hand is None else hand[timeline],
        )

    def action_padding(self, padded):
        return padded[..., 1:] if self.action_target_offset == 1 else padded[..., :-1]

    def get_episode_sample(self, si, episode, rng=None, start=None, images=True):
        rng = rng or np.random.default_rng(np.random.randint(2**32))
        s = self.subsets[si]
        family = s["family"]
        timeline, padded = sample_timeline(
            int(s["lengths"][episode]), self.num_frames, self.mode, rng, start, self.stride
        )
        geometry = self.geometry(si, episode, timeline)
        action_padded = self.action_padding(padded)
        geometry["action_valid_mask"] &= ~torch.from_numpy(action_padded[:, None])
        if not images:
            return geometry
        data = self.read_episode(str(self.episode_path(si, episode)))
        task = self.override_instruction
        if task is None:
            if si not in self._tasks:
                with (s["root"] / "meta/tasks.jsonl").open() as f:
                    self._tasks[si] = {int(v["task_index"]): v["task"] for v in map(json.loads, f)}
            task = self._tasks[si][int(data["task_index"][timeline[0]])]
        frame_ids = timeline[::4]
        params = None if self.jitter is None else self.jitter.sample_params()
        cameras = []
        for key, size in [("image", (256, 448)), ("cam_left", (128, 128)), ("cam_right", (128, 128))]:
            feature = f"observation.images.{key}"
            if (key != "image" and not self.use_wrist_images) or feature not in s["info"]["features"]:
                # Keep the pretrained layout, without decoding/augmenting unused views.
                camera = torch.zeros(len(frame_ids), 3, *size)
            else:
                video = s["root"] / s["info"]["video_path"].format(
                    episode_chunk=episode // s["info"]["chunks_size"],
                    episode_index=episode,
                    video_key=feature,
                )
                camera = read_video(video, frame_ids)
                if tuple(camera.shape[-2:]) != size:
                    camera = TF.resize(camera, list(size), antialias=True)
                if self.jitter is not None:
                    camera = self.jitter(camera, params)
            cameras.append(camera)
        video = torch.cat((cameras[0], torch.cat(cameras[1:], dim=-2)), dim=-1)
        if tuple(video.shape[-2:]) != self.video_size:
            raise ValueError("Family task layout must remain 576x256")
        scale, offset = self.affines[family]["action"]
        action = (
            (geometry["action"] * scale + offset)
            .clamp(-5, 5)
            .masked_fill(~geometry["action_valid_mask"], 0)
        )
        ss, so = self.affines[family]["state"]
        proprio = (
            (geometry["state"] * ss + so).clamp(-5, 5).masked_fill(~geometry["state_valid_mask"], 0)[:-1]
        )
        if self.is_training_set and torch.rand(()) < self.state_dropout_prob:
            proprio.zero_()
        intrinsics = torch.tensor(data["observation.state.camera_intrinsics"][timeline[0]]).reshape(3, 3)
        source_hw = s["info"]["features"]["observation.images.image"]["shape"][:2]
        intrinsics = intrinsics.clone()
        intrinsics[0] *= 448 / source_hw[1]
        intrinsics[1] *= 256 / source_hw[0]
        sample = dict(
            video=video.permute(1, 0, 2, 3) * 2 - 1,
            action=action,
            proprio=proprio,
            physical_action=geometry["action"],
            prompt=DEFAULT_PROMPT.format(task=task),
            action_valid_mask=geometry["action_valid_mask"],
            action_is_pad=torch.tensor(action_padded),
            image_is_pad=torch.tensor(padded[::4]),
            proprio_is_pad=torch.tensor(padded[:-1]),
            action_scale=scale,
            action_offset=offset,
            world_camera_poses=geometry["world_camera_poses"],
            world_keypoint_poses=geometry["world_keypoint_poses"],
            hand_valid=geometry["hand_valid"],
            keypoint_valid=geometry["keypoint_valid"],
            camera_valid=geometry["camera_valid"],
            camera_intrinsics=intrinsics,
            dataset_name=family,
            eval_domain="ego" if is_human(family) else ("era_dh" if family == "eradh" else family),
            episode_index=int(episode),
            subset_index=int(si),
            sampled_frame_indices=torch.tensor(timeline),
        )
        # Command-target datasets provide their own GT poses for action overlays;
        # the measured state poses remain the anchor for predicted wrist deltas.
        for key in ("world_action_keypoint_poses", "action_keypoint_valid"):
            if key in geometry:
                sample[key] = geometry[key]
        if self.load_text_context:
            context, mask = load_text_context(
                self.text_embedding_cache_dir,
                self.text_embedding_encoder_id,
                self.context_len,
                sample["prompt"],
            )
            context[~mask] = 0
            sample.update(context=context, context_mask=torch.ones_like(mask))
        return sample

    def __getitem__(self, index):
        si, episode = self.entries[index]
        return self.get_episode_sample(int(si), int(episode))

    @staticmethod
    def denormalize(action, sample):
        return (action.detach().float().cpu() - sample["action_offset"].cpu()) / sample[
            "action_scale"
        ].cpu()

    def evaluation_items(self, split):
        """No padding in fixed-step eval; uniform modes retain short episodes."""
        for si, episode in self.pools[split]:
            length = int(self.subsets[si]["lengths"][episode])
            if self.mode == "fixstep":
                for start in range(max(0, length - self.horizon * self.stride)):
                    yield si, episode, start
            else:
                yield si, episode, None
