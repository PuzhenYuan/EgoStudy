"""Action-only validation and fixed-observation keypoint videos."""

import json
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image, ImageDraw

from kpvla.data.geometry import decode, unpack, mv


def overlay(image, positions, rotations, camera, intrinsics, valid=None):
    cp, cr = camera[:3], camera[3:].reshape(3, 3)
    signs = np.r_[np.ones(6), -np.ones(6)]
    ends = positions + 0.05 * rotations[..., :, 0] * signs[:, None]
    camera_points = mv(cr.T, np.stack((positions, ends)) - cp)
    projected = mv(intrinsics, camera_points)
    uv = projected[..., :2] / np.maximum(projected[..., 2:], 1e-6)
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    for i in range(12):
        if valid is not None and not valid[i]:
            continue
        if np.any(camera_points[:, i, 2] <= 1e-6) or not np.isfinite(uv[:, i]).all():
            continue
        start, end = uv[:, i]
        if not (
            -canvas.width <= start[0] <= 2 * canvas.width
            and -canvas.height <= start[1] <= 2 * canvas.height
        ):
            continue
        # Avoid unreasonable raster coordinates from unconstrained early predictions.
        end = np.clip(end, -10000, 10000)
        draw.line([tuple(start), tuple(end)], fill="red", width=3)
        x, y = start
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill="red")
        d = end - start
        length = np.linalg.norm(d)
        if length > 1e-3:
            unit = d / length
            side = np.array([-unit[1], unit[0]])
            base = end - 10 * unit
            draw.polygon([tuple(end), tuple(base + 4 * side), tuple(base - 4 * side)], fill="red")
    return canvas


def save_video(path, sample, actions, fps=32):
    """FastWAM's right panels: predicted / GT / GT over the same observed image.

    Separate model inputs are laid out only for this exported visualization.
    Missing EgoDex wrist views are black in the visualization, never model input.
    """
    head = sample["image"][0]
    background = Image.new("RGB", (576, 256))
    background.paste(head.resize((448, 256)), (0, 0))
    for i, im in enumerate(sample["image"][1:3]):
        background.paste(im.resize((128, 128)), (448, 128 * i))
    intrinsics = sample["intrinsics"].copy()
    intrinsics[0] *= 448 / head.width
    intrinsics[1] *= 256 / head.height
    p, r = decode(actions, sample["camera"], sample["reference"])
    p0, r0 = unpack(sample["reference"])
    gp, gr = unpack(sample["future"])
    p, r = np.concatenate((p0, p)), np.concatenate((r0, r))
    gp, gr = np.concatenate((p0, gp)), np.concatenate((r0, gr))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as output:
        stream = output.add_stream("libx264", rate=fps)
        stream.width, stream.height = 576, 768
        stream.pix_fmt = "yuv420p"
        for t in range(len(p)):
            if "keypoint_valid" in sample:
                camera_valid = bool(sample["camera_valid"][0]) and np.isfinite(intrinsics).all()
                gt_valid = sample["keypoint_valid"][t] & camera_valid
                pred_valid = gt_valid & np.repeat(sample["keypoint_valid"][0].reshape(2, 6)[:, 0], 6)
                if t:
                    valid = sample["action_valid_mask"][t - 1].reshape(2, 6, 9).all(-1)
                    pred_valid &= (valid & valid[:, :1]).reshape(12)
                # Intrinsics calibrate the main view only, never the wrist panels.
                predicted, target = background.copy(), background.copy()
                high = background.crop((0, 0, 448, 256))
                if camera_valid:
                    predicted.paste(
                        overlay(high, p[t], r[t], sample["camera"], intrinsics, pred_valid), (0, 0)
                    )
                    target.paste(
                        overlay(high, gp[t], gr[t], sample["camera"], intrinsics, gt_valid), (0, 0)
                    )
            else:
                predicted = overlay(background, p[t], r[t], sample["camera"], intrinsics)
                target = overlay(background, gp[t], gr[t], sample["camera"], intrinsics)
            canvas = Image.new("RGB", (576, 768))
            for row, im in enumerate((predicted, target, target)):
                canvas.paste(im, (0, row * 256))
            for packet in stream.encode(av.VideoFrame.from_image(canvas)):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    path.with_suffix(".json").write_text(
        json.dumps(
            {k: sample[k] for k in ("dataset_name", "subset", "episode_index", "lang")}
            | {
                "indices": sample["indices"].tolist(),
                "panels": ["prediction", "ground_truth", "ground_truth"],
                "fps": fps,
                **(
                    {
                        "family": sample["family"],
                        "keypoint_valid": sample["keypoint_valid"].tolist(),
                        "camera_valid": sample["camera_valid"].tolist(),
                    }
                    if "family" in sample
                    else {}
                ),
            },
            indent=2,
        )
    )


@torch.no_grad()
def predict_both(model, samples, partial=True, fully_denoise=True):
    """Use each native framework's conditioning for partial and full denoising."""
    interface = model.qwen_vl_interface
    inputs = interface.build_qwenvl_inputs([s["image"] for s in samples], [s["lang"] for s in samples])
    mask = inputs.get("attention_mask")
    mask = mask.bool() if mask is not None else None
    with torch.autocast("cuda", dtype=torch.bfloat16):
        states = interface(**inputs, output_hidden_states=True, return_dict=True).hidden_states
        hidden = states[-1]
        state = torch.as_tensor(
            np.stack([s["state"] for s in samples]), device=hidden.device, dtype=hidden.dtype
        )
        target = torch.as_tensor(
            np.stack([s["action"] for s in samples]), device=hidden.device, dtype=hidden.dtype
        )
        from .model.masked_loss import example_mask_kwargs

        details = (
            model.action_model(
                hidden,
                target,
                state,
                encoder_attention_mask=mask,
                return_denoising_details=True,
                **example_mask_kwargs(samples, target, 1),
            )
            if partial
            else None
        )
        prediction = (
            model.action_model.predict_action(hidden, state, encoder_attention_mask=mask)
            if fully_denoise
            else None
        )
    return (
        details["loss"].float().item() if partial else None,
        details["predicted_actions"].float().cpu().numpy() if partial else None,
        prediction.float().cpu().numpy() if fully_denoise else None,
    )
