"""RGB views sharing one MuJoCo render context and texture upload per episode.

Uses the same public mjv/mjr operations as mujoco.Renderer. Each view has its
own viewport, while cameras are selected by update_scene before each render.
"""

import mujoco
import numpy as np
from mujoco import gl_context


class SharedContext:
    def __init__(self, model, sizes):
        self.model = model
        self.gl = gl_context.GLContext(max(w for w, h in sizes), max(h for w, h in sizes))
        self.gl.make_current()
        self.context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.context)
        self.scene = mujoco.MjvScene(model, maxgeom=10000)
        self.option = mujoco.MjvOption()
        self.closed = False

    def close(self):
        if not self.closed:
            self.gl.make_current()
            self.context.free()
            self.gl.free()
            self.closed = True


class RGBView:
    def __init__(self, owner, size):
        self.owner = owner
        self.width, self.height = size
        self.rect = mujoco.MjrRect(0, 0, self.width, self.height)

    @property
    def scene(self):
        return self.owner.scene

    def update_scene(self, data, camera, scene_option=None):
        view = mujoco.MjvCamera()
        view.type = mujoco.mjtCamera.mjCAMERA_FIXED
        view.fixedcamid = camera
        mujoco.mjv_updateScene(
            self.owner.model,
            data,
            scene_option or self.owner.option,
            None,
            view,
            mujoco.mjtCatBit.mjCAT_ALL,
            self.scene,
        )

    def render(self):
        self.owner.gl.make_current()
        image = np.empty((self.height, self.width, 3), np.uint8)
        mujoco.mjr_render(self.rect, self.scene, self.owner.context)
        mujoco.mjr_readPixels(image, None, self.rect, self.owner.context)
        return image[::-1].copy()

    def close(self):
        self.owner.close()


def make_views(model, sizes):
    owner = SharedContext(model, sizes)
    return [RGBView(owner, size) for size in sizes]
