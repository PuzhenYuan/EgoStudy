"""Write synchronized RGB, calibrated cameras and bimanual keypoints in LeRobot v2.1."""

import json
import os
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

DATASET = Path(__file__).resolve().parents[1] / "dataset"
FPS = 20
MAIN = "observation.images.image"
DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"


def pose12(transform):
    rotation = transform[..., :3, :3].reshape(*transform.shape[:-2], 9)
    return np.concatenate((transform[..., :3, 3], rotation), axis=-1).astype(np.float32)


def columns(action, camera, intrinsics):
    hand = action.reshape(-1, 2, 6, 12)
    return {
        "action": hand.reshape(-1, 144),
        "observation.state": camera,
        "observation.state.camera_pose": camera,
        "observation.state.wrist_poses": hand[:, :, 0].reshape(-1, 24),
        "observation.state.fingertip_poses": hand[:, :, 1:].reshape(-1, 120),
        "observation.state.camera_intrinsics": intrinsics.reshape(-1, 9),
    }


def statistics(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        name: np.atleast_1d(fn(values, axis=0)).tolist()
        for name, fn in (("min", np.min), ("max", np.max), ("mean", np.mean), ("std", np.std))
    } | {"count": [len(values)]}


def write_video(path, frames):
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width, _ = frames[0].shape
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=FPS)
        stream.width, stream.height = width, height
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18", "preset": "fast", "threads": "1"}
        for frame in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return {
        "dtype": "video",
        "shape": [height, width, 3],
        "names": ["height", "width", "rgb"],
        "info": {
            "video.height": height,
            "video.width": width,
            "video.fps": FPS,
            "video.channels": 3,
            "video.codec": "h264",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "has_audio": False,
        },
    }


@dataclass
class EncodedVideo:
    """An encoded camera view and the statistics of its original RGB frames."""

    path: Path
    feature: dict
    stats: dict

    def __len__(self):
        return self.stats["count"][0]

    @classmethod
    def encode(cls, path, frames):
        feature = write_video(path, frames)
        n = len(frames)
        # Sample RGB pixels at the same spatial and temporal strides in both conversion modes.
        pixels = np.asarray(frames[:: max(1, n // 32)])[:, ::8, ::8].reshape(-1, 3) / 255
        image_stats = statistics(pixels)
        stats = {
            k: np.asarray(v).reshape(3, 1, 1).tolist() for k, v in image_stats.items() if k != "count"
        } | {"count": [n]}
        return cls(path, feature, stats)


def validate_clip(values, views, caption, source):
    n = len(values["action"])
    if (
        not n
        or not caption
        or MAIN not in views
        or any(len(x) != n for x in (*values.values(), *views.values()))
    ):
        raise ValueError(f"Empty or unsynchronized clip {source}")


class DatasetWriter:
    def __init__(self, root, robot_type, stack):
        self.root, self.robot_type = root, robot_type
        self.episode = self.frames = self.video_count = 0
        self.tasks, self.features = {}, {}
        meta = root / "meta"
        meta.mkdir(parents=True)
        self.episodes = stack.enter_context((meta / "episodes.jsonl").open("w"))
        self.stats = stack.enter_context((meta / "episodes_stats.jsonl").open("w"))

    def append(self, values, views, caption, source):
        validate_clip(values, views, caption, source)
        n = len(values["action"])
        ep = self.episode
        task = self.tasks.setdefault(caption, len(self.tasks))
        values = dict(
            values,
            timestamp=np.arange(n, dtype=np.float32) / FPS,
            frame_index=np.arange(n),
            episode_index=np.full(n, ep),
            index=self.frames + np.arange(n),
            task_index=np.full(n, task),
        )
        fmt = dict(episode_chunk=ep // 1000, episode_index=ep)
        table, features, stats = {}, {}, {}
        for name, data in values.items():
            data = np.asarray(data)
            if not np.isfinite(data).all():
                raise ValueError(f"Non-finite {name} in {source}")
            shape = list(data.shape[1:]) or [1]
            features[name] = {"dtype": str(data.dtype), "shape": shape, "names": None}
            if data.ndim == 1:
                table[name] = pa.array(data)
            else:
                table[name] = pa.FixedSizeListArray.from_arrays(pa.array(data.reshape(-1)), shape[0])
            stats[name] = statistics(data)
        for key, view in views.items():
            path = self.root / VIDEO_PATH.format(**fmt, video_key=key)
            if isinstance(view, EncodedVideo):
                path.parent.mkdir(parents=True, exist_ok=True)
                view.path.replace(path)
            else:
                view = EncodedVideo.encode(path, view)
            features[key], stats[key] = view.feature, view.stats
        if self.features and self.features != features:
            raise ValueError("Episodes in one dataset must share a feature schema")
        self.features = features
        path = self.root / DATA_PATH.format(**fmt)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(table), path, compression="zstd")
        self.episodes.write(json.dumps(dict(episode_index=ep, tasks=[caption], length=n, **source)) + "\n")
        self.stats.write(json.dumps({"episode_index": ep, "stats": stats}) + "\n")
        self.episode += 1
        self.frames += n
        self.video_count += len(views)

    def finish(self):
        if not self.episode:
            raise ValueError("No usable episodes were converted")
        meta = self.root / "meta"
        with (meta / "tasks.jsonl").open("w") as file:
            for task, i in self.tasks.items():
                file.write(json.dumps({"task_index": i, "task": task}) + "\n")
        info = dict(
            codebase_version="v2.1",
            robot_type=self.robot_type,
            fps=FPS,
            chunks_size=1000,
            total_chunks=(self.episode + 999) // 1000,
            total_episodes=self.episode,
            total_frames=self.frames,
            total_tasks=len(self.tasks),
            total_videos=self.video_count,
            splits={"train": f"0:{self.episode}"},
            data_path=DATA_PATH,
            video_path=VIDEO_PATH,
            features=self.features,
        )
        (meta / "info.json").write_text(json.dumps(info, indent=2) + "\n")


@contextmanager
def new_dataset(destination, robot_type):
    """Publish the whole dataset together so a failed conversion cannot look complete."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Choose a new output directory: {destination}")
    with TemporaryDirectory(prefix=".converting-", dir=destination.parent) as tmp:
        root = Path(tmp) / "dataset"
        with ExitStack() as stack:
            writer = DatasetWriter(root, robot_type, stack)
            yield writer
            writer.finish()
        os.rename(root, destination)
        print(f"Wrote {writer.episode} episodes, {writer.frames} frames to {destination}")
