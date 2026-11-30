"""Convert one folder of paired EgoDex MP4/HDF5 recordings."""

import argparse
from itertools import islice
from pathlib import Path

import av
import h5py
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from ..caption import CAMERA_PROMPT, caption
from ..lerobot import DATASET, FPS, MAIN, columns, new_dataset, pose12
from ..parallel import add_worker_arguments, convert_sources

TIPS = ("ThumbTip", "IndexFingerTip", "MiddleFingerTip", "RingFingerTip", "LittleFingerTip")
WIDTH, HEIGHT = 448, 256


def segment(frames, fps, annotator, description):
    prompt = (
        f"The main camera is worn by a person. The recording spans frames [0, {len(frames)}) at {fps:g} Hz. "
        f"The dataset's possibly imperfect source instruction is {description!r}. Check it against the images. "
        "Divide visible manipulation into complete actions, usually 1–4 seconds each. Omit idle periods. "
        "For each action give the first frame (start) and the first frame after the action (end). "
        "Include the observed grasp, transport and release of the object in the same clip. Use an exclusive end "
        "up to the recording length. Intervals must be ordered and disjoint. "
        "Write one English action sentence beginning 'A person uses' describing the visible hand, object, motion "
        "and outcome. "
        + CAMERA_PROMPT
        + " Use a segments array of objects with integer start, integer end, action and camera fields. "
        "Only return an empty list if there is no manipulation."
    )

    def validate(answer):
        clips = []
        end = 0
        segments = answer["segments"]
        if not isinstance(segments, list):
            raise ValueError("Expected a list of segments")
        for item in segments:
            first, last = item["start"], item["end"]
            if type(first) is not int or type(last) is not int or not end <= first < last <= len(frames):
                raise ValueError("Invalid or overlapping video intervals")
            if last - first < 2:
                raise ValueError("A clip needs at least two source poses")
            clips.append((first, last, caption(item, "A person uses")))
            end = last
        return clips

    return annotator.infer(prompt, frames, fps, validate)


def resample(transforms, positions):
    """Linear translation and spherical linear rotation interpolation at source-frame times."""
    source = np.arange(len(transforms))
    transforms = pose12(transforms)
    xyz = np.stack([np.interp(positions, source, axis) for axis in transforms[:, :3].T], axis=1)
    rotations = Rotation.from_matrix(transforms[:, 3:].reshape(-1, 3, 3))
    matrices = Slerp(source, rotations)(positions).as_matrix().reshape(-1, 9)
    return np.column_stack((xyz, matrices)).astype(np.float32)


def review_clip(frames, rate, camera, description, proposal, annotator):
    """Review the selected frames, with camera-track magnitudes to distinguish head and hand motion."""
    positions = camera[:, :3, 3]
    translation = np.max(np.linalg.norm(positions - positions[0], axis=1))
    relative = np.swapaxes(camera[0, :3, :3], -1, -2) @ camera[:, :3, :3]
    angle = np.rad2deg(Rotation.from_matrix(relative).magnitude()).max()
    prompt = (
        f"Review this ego-view segment. The original instruction was {description!r}. "
        f"A first pass proposed {proposal!r}. Check the actual frames, including the last frame. "
        "Correct errors in hand, object, movement or outcome. Describe visible handling of objects; "
        "only mention pouring if liquid can actually be seen. Use one action sentence beginning "
        "'A person uses'. The head camera's maximum displacement from its initial pose during this "
        f"clip was {translation:.3f} metres and its maximum angular change was {angle:.1f} degrees. "
        "Use this measurement with the visible scene to describe the main camera. "
        + CAMERA_PROMPT
        + ' Return {"action":"...","camera":"..."}.'
    )
    return annotator.infer(prompt, frames, rate, lambda item: caption(item, "A person uses"))


def convert_recording(path, writer, annotator):
    with h5py.File(path) as h5, av.open(str(path.with_suffix(".mp4"))) as video:
        stream = video.streams.video[0]
        rate = float(stream.average_rate)
        description = h5.attrs.get("description", "")
        if isinstance(description, bytes):
            description = description.decode("utf-8", errors="replace")
        tracks = h5["transforms"]
        keys = [side + joint for side in ("left", "right") for joint in ("Hand", *TIPS)]
        count = min(len(tracks[k]) for k in ["camera", *keys])
        K = np.asarray(h5["camera/intrinsic"], dtype=np.float32)
        K = np.diag([WIDTH / stream.width, HEIGHT / stream.height, 1]).astype(np.float32) @ K
        decoded = video.decode(stream)
        for offset in range(0, count, max(1, round(30 * rate))):
            limit = min(round(30 * rate), count - offset)
            frames = [
                f.reformat(width=WIDTH, height=HEIGHT, format="rgb24").to_ndarray()
                for f in islice(decoded, limit)
            ]
            if not frames:
                break
            for first, last, text in segment(frames, rate, annotator, description):
                bounds = slice(offset + first, offset + last)
                n = int(np.floor((last - first - 1) * FPS / rate)) + 1
                positions = np.minimum(np.arange(n) * rate / FPS, last - first - 1)
                source_camera = tracks["camera"][bounds]
                text = review_clip(frames[first:last], rate, source_camera, description, text, annotator)
                camera = resample(source_camera, positions)
                hand = np.stack([resample(tracks[k][bounds], positions) for k in keys], axis=1)
                images = [frames[first + i] for i in np.rint(positions).astype(int)]
                values = columns(hand, camera, np.broadcast_to(K, (n, 3, 3)))
                writer.append(
                    values,
                    {MAIN: images},
                    text,
                    {"raw_file_name": path.name, "source_frame_range": [bounds.start, bounds.stop]},
                )
            if len(frames) < limit:
                break


def main():
    parser = argparse.ArgumentParser(prog="python -m preprocess.egodex", description=__doc__)
    parser.add_argument("input", type=Path, help="A task directory such as basic_pick_place")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int, help="Maximum number of source recordings")
    parser.add_argument("--caption-cache", type=Path, default=DATASET / ".captions")
    add_worker_arguments(parser, caption_workers=8)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    files = sorted(
        args.input.glob("*.hdf5"),
        key=lambda p: (not p.stem.isdecimal(), int(p.stem) if p.stem.isdecimal() else p.stem),
    )
    if not files:
        parser.error(f"No HDF5 recordings in {args.input}")
    target = args.output or DATASET / "egodex_split_lerobot" / args.input.resolve().name
    with new_dataset(target, "human_hand") as writer:
        convert_sources(
            files[: args.limit],
            convert_recording,
            writer,
            args.caption_cache,
            workers=args.workers,
            caption_workers=args.caption_workers,
        )
