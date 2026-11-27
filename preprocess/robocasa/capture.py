"""Replay saved MuJoCo states and measure EgoDex-compatible runtime poses."""

from __future__ import annotations

import os
import re

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from .renderer import make_views

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
CAMERAS = ("egoview", "robot0_eye_in_left_hand", "robot0_eye_in_right_hand")
SIZES = ((448, 256), (128, 128), (128, 128))
CAM_FLIP = np.diag([1.0, -1.0, -1.0])
# Anatomical palm basis: wrist->middle knuckle, little->index knuckle, cross.
# EgoDex wrist has +X distal on the left, -X distal on the right; +Y follows
# the cross product of the two geometric palm directions on each side.
PALM_TO_EGO = {
    "left": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]], float),
    "right": np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0.0]], float),
}


def unit(v):
    return v / np.linalg.norm(v)


def pose12(pos, rot):
    return np.r_[pos, np.asarray(rot).ravel()].astype(np.float32)


def local_xml(xml, assets, allow_book_substitution=True):
    """Resolve paths, recording any explicit background-book substitution.

    Only state playback is supported with substitutions: changed collision meshes
    are not suitable for claiming faithful dynamics replay.
    """
    root = ET.fromstring(xml)
    substitutions = []
    for element in root.iter():
        old = element.get("file")
        if old:
            for name, base in assets.items():
                marker = "/" + name + "/"
                if marker in old:
                    path = base / old.rsplit(marker, 1)[1]
                    if not path.is_file():
                        match = re.search(r"/sketchfab/book/(book_[0124])/", str(path))
                        if not (
                            allow_book_substitution
                            and match
                            and element.get("name", "").startswith("distractor_obj_back_edge_type_0_num_0_")
                        ):
                            raise FileNotFoundError(path)
                        replacement = Path(
                            str(path).replace(match[1], "book_3").replace("_collision_1_", "_collision_0_")
                        )
                        if not replacement.is_file():
                            raise FileNotFoundError(replacement)
                        substitutions.append(
                            {
                                "asset_name": element.get("name"),
                                "original": path.name,
                                "replacement": replacement.name,
                                "reason": "unreleased background book asset; official issue 17 book_3 fallback",
                            }
                        )
                        path = replacement
                    element.set("file", str(path))
                    break
        if element.tag == "site" and "pinch_spheres" in element.get("name", ""):
            element.set("rgba", "0 0 0 0")
    return ET.tostring(root, encoding="unicode"), substitutions


def mesh_in_body(model, geom_id):
    mid = model.geom_dataid[geom_id]
    vertices = model.mesh_vert[model.mesh_vertadr[mid] : model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, model.geom_quat[geom_id])
    return vertices @ rotation.reshape(3, 3).T + model.geom_pos[geom_id]


class Capture:
    def __init__(self, xml, assets, render=True, allow_book_substitution=True, render_backend="shared"):
        self.xml, self.asset_substitutions = local_xml(xml, assets, allow_book_substitution)
        self.m = mujoco.MjModel.from_xml_string(self.xml)
        self.d = mujoco.MjData(self.m)
        mujoco.mj_forward(self.m, self.d)
        self.camera_ids = [self.m.camera(n).id for n in CAMERAS]
        self.renderers = []
        if render:
            if render_backend == "shared":
                self.renderers = make_views(self.m, SIZES[:2])
            elif render_backend == "native":
                self.renderers = [mujoco.Renderer(self.m, height=h, width=w) for w, h in SIZES[:2]]
            else:
                raise ValueError(render_backend)
        self.option = mujoco.MjvOption()
        self.option.geomgroup[0] = 0  # robosuite collision meshes
        self.option.geomgroup[1] = 1
        self.option.sitegroup[:] = 0
        self.hands = []
        self.geometry = {}
        for side, letter in [("left", "L"), ("right", "R")]:
            prefix = f"gripper0_{side}_"
            palm = self.m.body(prefix + side[0] + "_palm").id
            wr = self.d.xmat[palm].reshape(3, 3)
            center = self.d.xpos[palm]
            p = lambda f: self.d.xpos[self.m.body(prefix + letter + "_" + f + "_proximal_link").id]
            x = unit(p("middle") - center)
            y = p("index") - p("pinky")
            y = unit(y - np.dot(x, y) * x)
            wrist_axes = wr.T @ np.stack([x, y, np.cross(x, y)], -1) @ PALM_TO_EGO[side]
            tips = []
            records = []
            for finger in FINGERS:
                stem = (
                    prefix
                    + letter
                    + "_"
                    + finger
                    + ("_distal_link" if finger == "thumb" else "_intermediate_link")
                )
                body = self.m.body(stem).id
                geom = self.m.geom(stem + "_col").id
                vertices = mesh_in_body(self.m, geom)
                cap = vertices[vertices[:, 0] > vertices[:, 0].max() - 0.0005]
                offset = np.array(
                    [
                        vertices[:, 0].max(),
                        (cap[:, 1].min() + cap[:, 1].max()) / 2,
                        (cap[:, 2].min() + cap[:, 2].max()) / 2,
                    ]
                )
                direction = unit(offset)
                x = direction * (1 if side == "left" else -1)
                z = self.m.jnt_axis[self.m.body_jntadr[body]].copy()
                z = unit(z - np.dot(z, x) * x)
                axes = np.stack([x, np.cross(z, x), z], -1)
                tips.append((body, offset, axes))
                records.append(
                    {
                        "finger": finger,
                        "body": stem,
                        "offset_m": offset.tolist(),
                        "body_from_egodex_frame": axes.tolist(),
                    }
                )
            self.hands.append((palm, wrist_axes, tips))
            self.geometry[side] = {
                "palm": self.m.body(palm).name,
                "palm_from_egodex_wrist": wrist_axes.tolist(),
                "tips": records,
            }

    def set_state(self, state):
        assert len(state) == 1 + self.m.nq + self.m.nv
        self.d.time = state[0]
        self.d.qpos[:] = state[1 : 1 + self.m.nq]
        self.d.qvel[:] = state[1 + self.m.nq :]
        mujoco.mj_forward(self.m, self.d)

    def poses(self):
        action = np.empty((2, 6, 12), np.float32)
        for h, (palm, wrist_axes, tips) in enumerate(self.hands):
            action[h, 0] = pose12(self.d.xpos[palm], self.d.xmat[palm].reshape(3, 3) @ wrist_axes)
            for j, (body, offset, axes) in enumerate(tips, 1):
                r = self.d.xmat[body].reshape(3, 3)
                action[h, j] = pose12(self.d.xpos[body] + r @ offset, r @ axes)
        cameras, intrinsics = [], []
        for cid, (w, h) in zip(self.camera_ids, SIZES):
            cameras.append(pose12(self.d.cam_xpos[cid], self.d.cam_xmat[cid].reshape(3, 3) @ CAM_FLIP))
            fy = 0.5 * h / np.tan(np.deg2rad(self.m.cam_fovy[cid]) / 2)
            intrinsics.append(np.array([[fy, 0, w / 2], [0, fy, h / 2], [0, 0, 1]], np.float32).ravel())
        return action, np.array(cameras), np.array(intrinsics)

    def images(self):
        result = []
        for k, cid in enumerate(self.camera_ids):
            renderer = self.renderers[0 if k == 0 else 1]
            renderer.update_scene(self.d, camera=cid, scene_option=self.option)
            result.append(renderer.render().copy())
        return result

    def close(self):
        for renderer in self.renderers:
            renderer.close()
