"""Convert one or more official GR1 teleoperation HDF5 task files."""

import argparse
from functools import partial
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from ..caption import CAMERA_PROMPT, caption
from ..lerobot import DATASET, FPS, MAIN, columns, new_dataset
from ..parallel import add_worker_arguments, convert_sources

VIEWS = (MAIN, "observation.images.cam_left", "observation.images.cam_right")
CLOSE_TASKS = {
    "PnPBottleToCabinetClose",
    "PnPCanToDrawerClose",
    "PnPCupToDrawerClose",
    "PnPMilkToMicrowaveClose",
    "PnPPotatoToMicrowaveClose",
    "PnPWineToCabinetClose",
}

VIEW_LAYOUT = (
    "The upper panel is the robot's head camera. The lower left and lower right panels "
    "are synchronized views from its left and right wrists, respectively. "
)

CAPTION_PROMPT = (
    VIEW_LAYOUT
    + "Describe only the manipulation visible in this clip, in chronological order. "
    "Write one English action sentence beginning 'The robot'. Identify the acting hand "
    "from the robot's perspective when clear. Mention the object's visible appearance, "
    "where it starts and where it goes. Describe contact or release only if visible. "
    "Judge opening or closing by how the moving part travels relative to its frame. "
    "Use qualitative language for motion. "
    + CAMERA_PROMPT
    + ' Use only the upper panel for the camera sentence. Return {"action":"...","camera":"..."}.'
)

BOUNDARY_PROMPT = (
    VIEW_LAYOUT
    + "Find the transition from placing an object inside a fixture to closing the fixture. "
    "Keep preparatory opening, placement and release together. Choose the moment just after "
    "release when the hands withdraw or redirect toward closing, before the fixture is shut. "
    "The images are evenly spaced in time. Estimate the transition as a fraction of the clip's "
    'duration, from zero at the start to one at the end. Return {"cut_fraction": <number>}.'
)


def caption_clip(frames, annotator):
    return annotator.infer(
        CAPTION_PROMPT,
        frames,
        FPS,
        lambda answer: caption(answer, "The robot"),
        include_frame_times=False,
    )


def annotate(frames, task, annotator):
    n = len(frames)
    segments = [(0, n, "full")]
    if task in CLOSE_TASKS:
        if n < 2:
            raise ValueError("Placement and closing each need at least one frame")

        def boundary(answer):
            fraction = answer["cut_fraction"]
            if type(fraction) not in (int, float) or not 0 < fraction < 1:
                raise ValueError("Expected a cut fraction inside the clip")
            return max(1, round(fraction * (n - 1)))

        cut = annotator.infer(BOUNDARY_PROMPT, frames, FPS, boundary, include_frame_times=False)
        segments = [(0, cut, "pick"), (cut, n, "close")]
    for first, last, phase in segments:
        yield first, last, phase, caption_clip(frames[first:last], annotator)


def convert_demo(group, task, source_name, writer, annotator, assets):
    from .capture import Capture

    capture = Capture(group.attrs["model_file"], assets=assets)
    actions, cameras, calibration, panels = [], [], [], []
    views = {name: [] for name in VIEWS}
    states, controls = group["states"][()], group["actions"][()]
    if len(states) != len(controls):
        raise ValueError(f"State/action length mismatch in {source_name}")
    try:
        for state in states:
            capture.set_state(state)
            hand, camera, K = capture.poses()
            actions.append(hand)
            cameras.append(camera)
            calibration.append(K)
            head, left, right = capture.images()
            for key, image in zip(VIEWS, (head, left, right)):
                views[key].append(image)
            panel = Image.new("RGB", (448, 384))
            for im, xy in ((head, (0, 0)), (left, (80, 256)), (right, (240, 256))):
                panel.paste(Image.fromarray(im), xy)
            panels.append(np.asarray(panel))
    finally:
        capture.close()
    action, camera, K = map(np.asarray, (actions, cameras, calibration))
    n = len(action)
    values = columns(action, camera[:, 0], K[:, 0])
    for j, side in enumerate(("left", "right"), 1):
        values[f"observation.state.cam_{side}_pose"] = camera[:, j]
        values[f"observation.state.cam_{side}_intrinsics"] = K[:, j]
    hand = action.reshape(n, 2, 6, 12)
    wrist_rot = hand[:, :, :1, 3:].reshape(n, 2, 1, 3, 3).swapaxes(-1, -2)
    local_xyz = (wrist_rot @ (hand[:, :, 1:, :3] - hand[:, :, :1, :3])[..., None])[..., 0]
    local_rot = wrist_rot @ hand[:, :, 1:, 3:].reshape(n, 2, 5, 3, 3)
    values["observation.state.fingertip_poses_wrist"] = np.concatenate(
        (local_xyz, local_rot.reshape(n, 2, 5, 9)), axis=-1
    ).reshape(n, 120)
    values.update(
        {
            "observation.state.hand_valid": np.ones((n, 2), dtype=bool),
            "observation.state.robot": states[:, 1:40].astype(np.float32),
            "action.robot": controls.astype(np.float32),
            "source_frame_index": np.arange(n),
            "simulation_timestamp": states[:, 0].astype(np.float32),
        }
    )
    for first, last, phase, text in annotate(panels, task, annotator):
        writer.append(
            {k: v[first:last] for k, v in values.items()},
            {k: v[first:last] for k, v in views.items()},
            text,
            {
                "source_task": task,
                "source_demo": source_name,
                "segment": phase,
                "source_frame_range": [first, last],
                "asset_substitutions": capture.asset_substitutions,
            },
        )


def convert_source(source, writer, annotator, *, assets):
    path, demo = source
    with h5py.File(path) as h5:
        convert_demo(h5["data"][demo], path.stem, demo, writer, annotator, assets)


def main():
    parser = argparse.ArgumentParser(prog="python -m preprocess.robocasa", description=__doc__)
    parser.add_argument("hdf5", type=Path, nargs="+", help="Task HDF5 files from the Teleop-Sim release")
    parser.add_argument(
        "--robocasa", type=Path, required=True, help="Directory containing the robocasa package assets"
    )
    parser.add_argument(
        "--robosuite", type=Path, required=True, help="Directory containing the robosuite package assets"
    )
    parser.add_argument("--output", type=Path, default=DATASET / "robocasa_gr1_split_lerobot")
    parser.add_argument("--limit", type=int, help="Maximum number of raw demonstrations per task")
    parser.add_argument("--caption-cache", type=Path, default=DATASET / ".captions")
    add_worker_arguments(parser, caption_workers=64)
    parser.add_argument("--gpus", type=int, nargs="+", help="EGL device IDs to distribute render workers across")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.gpus and min(args.gpus) < 0:
        parser.error("--gpus must contain non-negative EGL device IDs")
    assets = {"robocasa": args.robocasa.resolve(), "robosuite": args.robosuite.resolve()}
    with new_dataset(args.output, "fourier_gr1") as writer:
        sources = []
        for path in args.hdf5:
            with h5py.File(path) as h5:
                ids = sorted((s for s in h5["data"] if s.startswith("demo_")), key=lambda s: int(s[5:]))
                sources.extend((path, demo) for demo in ids[: args.limit])
        convert_sources(
            sources,
            partial(convert_source, assets=assets),
            writer,
            args.caption_cache,
            workers=args.workers,
            caption_workers=args.caption_workers,
            gpus=args.gpus,
        )
