"""Column-major rotation-6D and state-camera wrist / wrist-local tip actions.

Order: left wrist, thumb/index/middle/ring/little; then the same for right.
All pose12 inputs store xyz followed by a row-major world-from-joint matrix.
"""

import numpy as np

ACTION_DEFINITION = "state_camera_frame_future_wrist_relative_fingers_v2"


def unpack(poses):
    poses = np.asarray(poses, dtype=np.float32).reshape(*np.shape(poses)[:-1], -1, 12)
    return poses[..., :3], poses[..., 3:].reshape(*poses.shape[:-1], 3, 3)


def rot6(matrix):
    return np.swapaxes(matrix[..., :, :2], -1, -2).reshape(*matrix.shape[:-2], 6)


def matrix6(values):
    cols = np.asarray(values).reshape(*values.shape[:-1], 2, 3)
    x = cols[..., 0, :]
    x = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)
    y = cols[..., 1, :] - (x * cols[..., 1, :]).sum(-1, keepdims=True) * x
    y = y / np.maximum(np.linalg.norm(y, axis=-1, keepdims=True), 1e-8)
    return np.stack((x, y, np.cross(x, y)), axis=-1)


def mv(rotation, position):
    return (rotation @ position[..., None])[..., 0]


def state_keypoints(wrists, fingertips):
    w = np.asarray(wrists).reshape(-1, 2, 12)
    f = np.asarray(fingertips).reshape(-1, 10, 12)
    return np.concatenate((w[:, :1], f[:, :5], w[:, 1:], f[:, 5:]), axis=1).reshape(-1, 144)


def encode(camera0, reference, future):
    """Return state [1,117], action [H,108]; reference is OBSERVED t0, never future t1."""
    camera0 = np.asarray(camera0, dtype=np.float32).reshape(12)
    cp, cr = camera0[:3], camera0[3:].reshape(3, 3)
    p0, r0 = unpack(np.asarray(reference).reshape(1, 144))
    p, r = unpack(future)
    state_p = mv(cr.T, p0 - cp)
    state_r = cr.T @ r0
    action_p = mv(cr.T, p - p0)
    # Left relative rotation about state-camera axes, NOT inv(wrist0) @ wrist_t.
    action_r = (cr.T @ r) @ np.swapaxes(cr.T @ r0, -1, -2)
    for wrist in (0, 6):
        tips = slice(wrist + 1, wrist + 6)
        state_p[:, tips] = mv(
            np.swapaxes(r0[:, wrist : wrist + 1], -1, -2), p0[:, tips] - p0[:, wrist : wrist + 1]
        )
        state_r[:, tips] = np.swapaxes(r0[:, wrist : wrist + 1], -1, -2) @ r0[:, tips]
        action_p[:, tips] = mv(
            np.swapaxes(r[:, wrist : wrist + 1], -1, -2), p[:, tips] - p[:, wrist : wrist + 1]
        )
        action_r[:, tips] = np.swapaxes(r[:, wrist : wrist + 1], -1, -2) @ r[:, tips]
    state = np.concatenate((camera0[:3], rot6(cr), np.concatenate((state_p, rot6(state_r)), -1).ravel()))[
        None
    ]
    action = np.concatenate((action_p, rot6(action_r)), -1).reshape(-1, 108)
    return state.astype(np.float32), action.astype(np.float32)


def decode(actions, camera0, reference):
    """Inverse actions into world positions and orientations for visualization."""
    a = np.asarray(actions).reshape(-1, 12, 9)
    p0, r0 = unpack(np.asarray(reference).reshape(1, 144))
    cr = np.asarray(camera0)[3:].reshape(3, 3)
    p = p0 + mv(cr, a[..., :3])
    r = cr @ matrix6(a[..., 3:]) @ cr.T @ r0
    for wrist in (0, 6):
        tips = slice(wrist + 1, wrist + 6)
        p[:, tips] = p[:, wrist : wrist + 1] + mv(r[:, wrist : wrist + 1], a[:, tips, :3])
        r[:, tips] = r[:, wrist : wrist + 1] @ matrix6(a[:, tips, 3:])
    return p, r
