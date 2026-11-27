"""Masked 108D wrist-delta / wrist-local fingertip poses for the new data.

Validity is tracked separately for positions and rotations. Sanitize before
matrix products: multiplying NaNs by a loss mask afterward is not sufficient.
"""

import numpy as np

from .geometry import mv, rot6


def pose_mask(position, rotation):
    return np.concatenate(
        (np.repeat(position[..., None], 3, -1), np.repeat(rotation[..., None], 6, -1)), axis=-1
    )


def masked_geometry(world, cameras, hand_valid=None):
    world, cameras = np.asarray(world, np.float32), np.asarray(cameras, np.float32)
    single = world.ndim == 2
    if single:
        world, cameras = world[None], cameras[None]
        if hand_valid is not None:
            hand_valid = np.asarray(hand_valid)[None]
    if world.ndim != 3 or world.shape[-1] != 144 or cameras.shape != (*world.shape[:2], 12):
        raise ValueError("Expected world [B,T,144] and cameras [B,T,12]")
    b, t = world.shape[:2]
    if t < 2:
        raise ValueError("A trajectory needs an anchor and at least one target")
    poses = world.reshape(b, t, 2, 6, 12)
    pv, rv = np.isfinite(poses[..., :3]).all(-1), np.isfinite(poses[..., 3:]).all(-1)
    if hand_valid is not None:
        hand = np.asarray(hand_valid, bool)
        if hand.shape != (b, t, 2):
            raise ValueError("hand_valid must have one boolean per frame and hand")
        pv &= hand[..., None]
        rv &= hand[..., None]
    cp, cr = np.isfinite(cameras[..., :3]).all(-1), np.isfinite(cameras[..., 3:]).all(-1)
    p = np.where(pv[..., None], poses[..., :3], 0)
    r = np.where(rv[..., None, None], poses[..., 3:].reshape(b, t, 2, 6, 3, 3), np.eye(3, dtype=np.float32))
    camera_p = np.where(cp[..., None], cameras[..., :3], 0)
    camera_r = np.where(
        cr[..., None, None], cameras[..., 3:].reshape(b, t, 3, 3), np.eye(3, dtype=np.float32)
    )
    wrist_inverse = r[..., :1, :, :].swapaxes(-1, -2)
    local_p = mv(wrist_inverse, p - p[..., :1, :])
    local_r = wrist_inverse @ r
    state_p, state_r = local_p.copy(), local_r.copy()
    camera_inverse = camera_r.swapaxes(-1, -2)
    state_p[..., 0, :] = mv(camera_inverse[:, :, None], p[..., 0, :] - camera_p[:, :, None])
    state_r[..., 0, :, :] = camera_inverse[:, :, None] @ r[..., 0, :, :]
    action_p, action_r = local_p[:, 1:].copy(), local_r[:, 1:].copy()
    c0 = camera_inverse[:, :1, None]
    action_p[..., 0, :] = mv(c0, p[:, 1:, :, 0] - p[:, :1, :, 0])
    action_r[..., 0, :, :] = (c0 @ r[:, 1:, :, 0]) @ (c0 @ r[:, :1, :, 0]).swapaxes(-1, -2)
    action = np.concatenate((action_p, rot6(action_r)), -1).reshape(b, t - 1, 108)
    state = np.concatenate(
        (camera_p, rot6(camera_r), np.concatenate((state_p, rot6(state_r)), -1).reshape(b, t, 108)), -1
    )
    local_pv, local_rv = pv & pv[..., :1] & rv[..., :1], rv & rv[..., :1]
    am = pose_mask(local_pv[:, 1:], local_rv[:, 1:])
    am[..., 0, :3] = (pv[:, 1:, :, 0] & pv[:, :1, :, 0] & cr[:, :1, None])[..., None]
    am[..., 0, 3:] = (rv[:, 1:, :, 0] & rv[:, :1, :, 0] & cr[:, :1, None])[..., None]
    sm = pose_mask(local_pv, local_rv)
    sm[..., 0, :3] = (pv[..., 0] & cp[..., None] & cr[..., None])[..., None]
    sm[..., 0, 3:] = (rv[..., 0] & cr[..., None])[..., None]
    am = am.reshape(b, t - 1, 108)
    sm = np.concatenate((pose_mask(cp, cr), sm.reshape(b, t, 108)), -1)
    result = dict(
        action=np.where(am, action, 0),
        state=np.where(sm, state, 0),
        action_valid_mask=am,
        state_valid_mask=sm,
        world_keypoint_poses=np.concatenate((p, r.reshape(b, t, 2, 6, 9)), -1).reshape(b, t, 144),
        world_camera_poses=np.concatenate((camera_p, camera_r.reshape(b, t, 9)), -1),
        keypoint_valid=(pv & rv).reshape(b, t, 12),
        camera_valid=cp & cr,
        hand_valid=(pv | rv).any(-1),
    )
    return {k: v[0] if single else v for k, v in result.items()}
