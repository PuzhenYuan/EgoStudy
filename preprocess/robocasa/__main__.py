"""Convert one or more official GR1 teleoperation HDF5 task files."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from ..caption import CAMERA_PROMPT, Annotator, caption
from ..lerobot import DATASET, FPS, MAIN, columns, new_dataset
from .capture import Capture

VIEWS = (MAIN, "observation.images.cam_left", "observation.images.cam_right")
CLOSE_TASKS = {
    "PnPBottleToCabinetClose",
    "PnPCanToDrawerClose",
    "PnPCupToDrawerClose",
    "PnPMilkToMicrowaveClose",
    "PnPPotatoToMicrowaveClose",
    "PnPWineToCabinetClose",
}


def fixture_motion(model, states, task):
    """Read fixture openness from the recorded MuJoCo joint, in metres or radians."""
    names = {"Cabinet": "cabinet_tabletop", "Drawer": "drawer_tabletop", "Microwave": "microwave"}
    prefix = next(value for name, value in names.items() if name in task)
    joints = [i for i in range(model.njnt) if (model.joint(i).name or "").startswith(prefix)]
    if not joints:
        raise ValueError(f"No moving {prefix} joint found in the recorded scene")
    curves = [np.abs(states[:, 1 + model.jnt_qposadr[j]]) for j in joints]
    return max(curves, key=np.ptp)


def annotate(frames, task, instruction, annotator, openness):
    n = len(frames)
    segments = [(0, n, "full")]
    if task in CLOSE_TASKS:
        reference = max(float(np.percentile(openness, 90)), 1e-8)
        above_half = np.flatnonzero(openness >= 0.5 * reference)
        hint = (
            (
                f"The fixture is still at least half open at frame {above_half[-1]}. "
                "Use this as an upper guide for the release, checking all three views. "
            )
            if len(above_half)
            else ""
        )
        prompt = (
            f"Robot task: {task}. The upper panel is the head camera, the two lower panels are wrists. "
            f"There are {n} frames. {hint}Locate the transition after the object is placed and released, "
            "before the robot retracts or reaches for the door or drawer to close it. Preparatory opening "
            'belongs to the first segment. Return {"cut": <first integer frame of the closing phase>}.'
        )

        def boundary(answer):
            cut = answer["cut"]
            if type(cut) is not int or not 0 < cut < n:
                raise ValueError("Expected an interior pick/close boundary")
            return cut

        cut = annotator.infer(prompt, frames, FPS, boundary)
        segments = [(0, cut, "pick"), (cut, n, "close")]
    for first, last, phase in segments:
        phase_hint = ""
        if phase == "pick":
            phase_hint = "This stage ends with placing and releasing the object into the open fixture. "
        elif phase == "close":
            phase_hint = (
                "The rigid object has already been placed inside the fixture. Describe the robotic "
                "hand approaching and shutting the fixture, including any visible withdrawal. "
                f"Measured fixture opening goes from {openness[first]:.3f} to {openness[last - 1]:.3f}. "
            )
        prompt = (
            f"Watch this {phase} segment of a GR1 robot demonstration. The original instruction is "
            f"{instruction!r}. {phase_hint}The upper panel is the head camera; the lower panels are the left and right "
            "wrist views. Use only actions visible in this segment. Write one English sentence starting "
            "'The robot' identifying the robotic hand, manipulated object, motion and outcome. "
            + CAMERA_PROMPT
            + ' Return {"action":"...","camera":"..."}.'
        )
        text = annotator.infer(prompt, frames[first:last], FPS, lambda a: caption(a, "The robot"))
        yield first, last, phase, text


def convert_demo(group, task, source_name, writer, annotator, assets):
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
    instruction = json.loads(group.attrs["ep_meta"]).get("lang", task)
    openness = fixture_motion(capture.m, states, task) if task in CLOSE_TASKS else None
    for first, last, phase, text in annotate(panels, task, instruction, annotator, openness):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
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
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    assets = {"robocasa": args.robocasa.resolve(), "robosuite": args.robosuite.resolve()}
    annotator = Annotator(args.caption_cache)
    with new_dataset(args.output, "fourier_gr1") as writer:
        for path in args.hdf5:
            with h5py.File(path) as h5:
                data = h5["data"]
                ids = sorted((s for s in data if s.startswith("demo_")), key=lambda s: int(s[5:]))
                for demo in ids[: args.limit]:
                    convert_demo(data[demo], path.stem, demo, writer, annotator, assets)


if __name__ == "__main__":
    main()
