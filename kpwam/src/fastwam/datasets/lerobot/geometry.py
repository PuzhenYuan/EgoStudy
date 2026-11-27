from typing import Optional

import torch


def world_pose12_to_camera_state117(
    world_camera_poses: torch.Tensor,
    world_keypoint_poses: torch.Tensor,
) -> torch.Tensor:
    """Build [camera9, left-hand54, right-hand54] state at each timestep.

    Camera pose is absolute in world coordinates. Wrists are absolute in the
    same-frame camera coordinate system, and fingertips are absolute in their
    same-frame ARKit wrist coordinate system. Every rotation uses the first two
    matrix columns, flattened column by column.
    """
    if world_camera_poses.ndim not in (2, 3) or world_camera_poses.shape[-1] != 12:
        raise ValueError(f"Expected camera poses [T,12] or [B,T,12], got {tuple(world_camera_poses.shape)}")
    if (
        world_keypoint_poses.shape[:-1] != world_camera_poses.shape[:-1]
        or world_keypoint_poses.shape[-1] != 144
    ):
        raise ValueError(
            f"Expected aligned 12-keypoint poses ending in 144, got "
            f"{tuple(world_keypoint_poses.shape)} vs {tuple(world_camera_poses.shape)}"
        )
    squeeze = world_camera_poses.ndim == 2
    cameras = world_camera_poses.unsqueeze(0) if squeeze else world_camera_poses
    keypoints = world_keypoint_poses.unsqueeze(0) if squeeze else world_keypoint_poses
    batch, horizon, _ = cameras.shape

    camera_position_w = cameras[..., :3]
    rotation_wc = cameras[..., 3:].reshape(batch, horizon, 3, 3)
    rotation_cw = rotation_wc.transpose(-1, -2)
    camera_rotation6d = rotation_wc[..., :, :2].transpose(-1, -2).reshape(batch, horizon, 6)

    keypoints = keypoints.reshape(batch, horizon, 12, 12)
    position_w = keypoints[..., :3]
    rotation_wk = keypoints[..., 3:].reshape(batch, horizon, 12, 3, 3)
    position_ck = (
        rotation_cw[:, :, None] @ (position_w - camera_position_w[:, :, None]).unsqueeze(-1)
    ).squeeze(-1)
    rotation_ck = rotation_cw[:, :, None] @ rotation_wk
    rotation_ck6d = rotation_ck[..., :, :2].transpose(-1, -2).reshape(batch, horizon, 12, 6)
    hand_state = torch.cat((position_ck, rotation_ck6d), dim=-1)

    for wrist_index in (0, 6):
        finger_slice = slice(wrist_index + 1, wrist_index + 6)
        wrist_position_w = position_w[:, :, wrist_index : wrist_index + 1]
        wrist_rotation_w_t = rotation_wk[:, :, wrist_index : wrist_index + 1].transpose(-1, -2)
        finger_position_wrist = (
            wrist_rotation_w_t @ (position_w[:, :, finger_slice] - wrist_position_w).unsqueeze(-1)
        ).squeeze(-1)
        finger_rotation_wrist = wrist_rotation_w_t @ rotation_wk[:, :, finger_slice]
        finger_rotation6d = (
            finger_rotation_wrist[..., :, :2].transpose(-1, -2).reshape(batch, horizon, 5, 6)
        )
        hand_state[:, :, finger_slice] = torch.cat((finger_position_wrist, finger_rotation6d), dim=-1)

    result = torch.cat((camera_position_w, camera_rotation6d, hand_state.flatten(-2)), dim=-1)
    return result.squeeze(0) if squeeze else result


def world_pose12_to_camera_relative_action9(
    world_poses: torch.Tensor,
    world_camera_poses: torch.Tensor,
    use_relative_finger_kp: bool = False,
    reference_world_poses: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Express keypoint motion relative to the observed state in its camera frame.

    Translation is ``R_WC0.T @ (p_WKt - p_WKref)``. Rotation is the left
    relative rotation ``R_C0Kt @ R_C0Kref.T`` and therefore is expressed around
    axes of the state camera frame. The reference defaults to the first action
    pose for backward compatibility. If ``use_relative_finger_kp`` is enabled,
    the two wrist entries retain that definition while each fingertip is
    expressed in its same-frame ARKit wrist coordinate system. Inputs support
    ``[T,D]`` and ``[B,T,D]``.
    """
    if world_poses.ndim not in (2, 3) or world_poses.shape[-1] % 12:
        raise ValueError(f"Expected world poses [T,12*K] or [B,T,12*K], got {tuple(world_poses.shape)}")
    squeeze = world_poses.ndim == 2
    poses = world_poses.unsqueeze(0) if squeeze else world_poses
    cameras = world_camera_poses.unsqueeze(0) if world_camera_poses.ndim == 2 else world_camera_poses
    if cameras.shape[:2] != poses.shape[:2] or cameras.shape[-1] != 12:
        raise ValueError(
            f"Camera/keypoint pose shape mismatch: {tuple(cameras.shape)} vs {tuple(poses.shape)}"
        )
    batch, horizon, _ = poses.shape
    count = poses.shape[-1] // 12
    poses = poses.reshape(batch, horizon, count, 12)
    if reference_world_poses is None:
        reference_poses = poses[:, :1]
    else:
        reference_poses = (
            reference_world_poses.unsqueeze(0) if reference_world_poses.ndim == 2 else reference_world_poses
        )
        if reference_poses.shape[:2] != (batch, 1) or reference_poses.shape[-1] != count * 12:
            raise ValueError(
                f"Reference pose shape must be [B,1,{count * 12}], got {tuple(reference_poses.shape)}"
            )
        reference_poses = reference_poses.reshape(batch, 1, count, 12)
    position_w = poses[..., :3]
    rotation_wk = poses[..., 3:].reshape(batch, horizon, count, 3, 3)
    reference_position_w = reference_poses[..., :3]
    reference_rotation_wk = reference_poses[..., 3:].reshape(batch, 1, count, 3, 3)
    rotation_wc0_t = cameras[:, :1, 3:].reshape(batch, 1, 3, 3).transpose(-1, -2)
    position_delta_c0 = (
        rotation_wc0_t[:, :, None] @ (position_w - reference_position_w).unsqueeze(-1)
    ).squeeze(-1)
    rotation_c0k = rotation_wc0_t[:, :, None] @ rotation_wk
    reference_rotation_c0k = rotation_wc0_t[:, :, None] @ reference_rotation_wk
    rotation_delta_c0 = rotation_c0k @ reference_rotation_c0k.transpose(-1, -2)
    rotation6d = rotation_delta_c0[..., :, :2].transpose(-1, -2).reshape(batch, horizon, count, 6)
    result = torch.cat((position_delta_c0, rotation6d), dim=-1)
    if use_relative_finger_kp:
        if count != 12:
            raise ValueError(
                "Wrist-relative fingertip actions require 12 keypoints ordered as "
                "[left wrist, 5 left fingertips, right wrist, 5 right fingertips], "
                f"got {count}."
            )
        # ARKit transforms are world-from-joint transforms. Express each tip in
        # its same-frame wrist coordinate system: T_WristTip = inv(T_WWrist) @ T_WTip.
        for wrist_index in (0, 6):
            finger_slice = slice(wrist_index + 1, wrist_index + 6)
            wrist_rotation_w = rotation_wk[:, :, wrist_index : wrist_index + 1]
            wrist_rotation_w_t = wrist_rotation_w.transpose(-1, -2)
            wrist_position_w = position_w[:, :, wrist_index : wrist_index + 1]
            finger_position_wrist = (
                wrist_rotation_w_t @ (position_w[:, :, finger_slice] - wrist_position_w).unsqueeze(-1)
            ).squeeze(-1)
            finger_rotation_wrist = wrist_rotation_w_t @ rotation_wk[:, :, finger_slice]
            finger_rotation6d = (
                finger_rotation_wrist[..., :, :2].transpose(-1, -2).reshape(batch, horizon, 5, 6)
            )
            result[:, :, finger_slice] = torch.cat((finger_position_wrist, finger_rotation6d), dim=-1)
    result = result.reshape(batch, horizon, count * 9)
    return result.squeeze(0) if squeeze else result
