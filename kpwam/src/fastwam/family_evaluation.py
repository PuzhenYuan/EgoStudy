"""Masked physical-unit evaluation for the new seven-family tasks only.

All ranks share fixed episode selection, shard work without duplication, and
reduce sums AND valid-dimension counts (never averages of unequal averages).
"""

from preprocess.episodes import is_human
import json
import logging
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
from torch.utils.data import default_collate
from tqdm import tqdm

from .datasets.lerobot.family_keypoint_dataset import stable_seed
from .utils.video_io import save_mp4
from .utils.video_metrics import pil_frames_to_video_tensor, video_psnr, video_ssim

logger = logging.getLogger(__name__)
DOMAINS = ("ego", "era_dh", "robocasa")
COMPONENTS = ("", "pos_", "rot_", "pose_", "finger_")


def domain(family):
    return "ego" if is_human(family) else ("era_dh" if family == "eradh" else family)


def component_masks(action_dim=108):
    if action_dim not in (108, 111):
        raise ValueError(f"Unsupported keypoint action dimension: {action_dim}")
    index = torch.arange(108).reshape(2, 6, 9)
    result = [
        torch.arange(action_dim),
        index[:, 0, :3].flatten(),
        index[:, 0, 3:].flatten(),
        index[:, 0].flatten(),
        index[:, 1:].flatten(),
    ]
    return result + ([torch.arange(108, 111)] if action_dim == 111 else [])


class ActionErrors:
    def __init__(self, domains=DOMAINS, action_dim=108):
        # domain, component, [absolute sum, squared sum, valid count]
        self.domains = tuple(domains)
        self.action_dim = action_dim
        self.components = COMPONENTS + (("waist_",) if action_dim == 111 else ())
        self.values = torch.zeros(len(self.domains), len(self.components), 3, dtype=torch.float64)
        self.samples = torch.zeros(len(self.domains), dtype=torch.float64)

    def add(self, label, predicted, target, valid):
        d = self.domains.index(label)
        predicted, target = predicted.reshape(-1, self.action_dim), target.reshape(-1, self.action_dim)
        valid = valid.reshape(-1, self.action_dim).bool()
        if not torch.isfinite(predicted).all():
            raise FloatingPointError("Non-finite denoised model action")
        difference = (predicted - target).double()
        for j, indices in enumerate(component_masks(self.action_dim)):
            x = difference[:, indices][valid[:, indices]]
            self.values[d, j] += torch.tensor([x.abs().sum(), x.square().sum(), x.numel()])
        self.samples[d] += 1

    def metrics(self):
        result = {}
        for d, label in enumerate(self.domains):
            result[f"samples_{label}"] = self.samples[d].item()
            for j, c in enumerate(self.components):
                total, square, count = self.values[d, j].tolist()
                if count:
                    result[f"action_{c}l1_{label}_denoise"] = total / count
                    result[f"action_{c}l2_{label}_denoise"] = square / count
                result[f"valid_{c or 'all_'}components_{label}"] = count
        return result


def reduce_sum(trainer, tensor):
    if trainer.eval_process_group is not None:
        dist.all_reduce(tensor, group=trainer.eval_process_group)


def infer_sample(model, sample, steps, seed=42):
    kwargs = dict(
        input_image=sample["video"][:, 0][None],
        num_video_frames=sample["video"].shape[1],
        action_horizon=len(sample["action"]),
        proprio=sample["proprio"][0],
        text_cfg_scale=1.0,
        num_inference_steps=steps,
        seed=seed,
        tiled=False,
        test_action_with_infer_action=False,
    )
    if "context" in sample:
        kwargs.update(prompt=None, context=sample["context"], context_mask=sample["context_mask"])
    else:
        kwargs["prompt"] = sample["prompt"]
    return model.infer_joint(**kwargs)


def render_sample(model, dataset, sample, prediction, path):
    """Three rows x two columns; fixed C0/background, 4x-rate masked overlays."""
    from .trainer import _recover_world_keypoint_poses, _pose12_parts, _draw_keypoint_overlay

    gt = (sample["video"].cpu().float().clamp(-1, 1) + 1) / 2
    pred = pil_frames_to_video_tensor(prediction["video"])
    latent = model._encode_video_latents(
        sample["video"][None].to(model.device, model.torch_dtype), tiled=False
    )
    vae = pil_frames_to_video_tensor(model._decode_latents(latent, tiled=False))
    if pred.shape != gt.shape or vae.shape != gt.shape:
        raise ValueError(f"Prediction/VAE/GT video shape mismatch: {pred.shape}/{vae.shape}/{gt.shape}")

    def pil(frame):
        return Image.fromarray((frame.permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8))

    panels = (pred, vae, gt)
    background = pil(gt[:, 0])
    physical = dataset.denormalize(prediction["action"], sample)[..., :108].reshape(-1, 108)
    wp, wc = sample["world_keypoint_poses"], sample["world_camera_poses"]
    pp, pr = _recover_world_keypoint_poses(physical, wp, wc, True)
    gp, gr = _pose12_parts(sample.get("world_action_keypoint_poses", wp))
    frames = []
    intrinsic = sample["camera_intrinsics"]
    camera_valid = bool(sample["camera_valid"][0]) and bool(torch.isfinite(intrinsic).all())
    keypoint_valid = sample.get(
        "action_keypoint_valid",
        sample.get("keypoint_valid", sample["hand_valid"].repeat_interleave(6, dim=-1)),
    )
    for t in range(len(physical) + 1):
        gt_mask = keypoint_valid[t] & camera_valid
        # Recovering world tips from predicted local poses also needs the
        # current predicted wrist delta and its observed t0 reference pose.
        reference_valid = keypoint_valid[0].reshape(2, 6)[:, 0].repeat_interleave(6)
        pred_mask = gt_mask & reference_valid
        if t:
            action_valid = sample["action_valid_mask"][t - 1, :108].reshape(2, 6, 9).all(-1)
            pred_mask &= (action_valid & action_valid[:, :1]).flatten()
        kp = [(gp[0], gr[0])] if t == 0 else [(pp[t - 1], pr[t - 1])]
        kp += [(gp[t], gr[t])] * 2
        canvas = Image.new("RGB", (background.width * 2, background.height * 3))
        for row, ((p, r), panel) in enumerate(zip(kp, panels)):
            # Intrinsics describe HIGH camera only. Never draw into wrist panels.
            high = background.crop((0, 0, 448, 256))
            if camera_valid:
                high = _draw_keypoint_overlay(
                    high, p, r, wc[0], intrinsic, valid_mask=pred_mask if row == 0 else gt_mask
                )
            overlay = background.copy()
            overlay.paste(high, (0, 0))
            canvas.paste(pil(panel[:, t // 4]), (0, row * background.height))
            canvas.paste(overlay, (background.width, row * background.height))
        frames.append(canvas)
    save_mp4(frames, str(path), fps=32)  # Same playback speed as existing eval.
    source = dict(
        family=sample["dataset_name"],
        dataset_dir=str(dataset.subsets[sample["subset_index"]]["root"]),
        episode_index=sample["episode_index"],
        sampled_frame_indices=sample["sampled_frame_indices"].tolist(),
        hand_valid=sample["hand_valid"].tolist(),
        keypoint_valid=keypoint_valid.tolist(),
        camera_valid=sample["camera_valid"].tolist(),
        camera_intrinsics=intrinsic.tolist() if torch.isfinite(intrinsic).all() else None,
        action_target_offset=getattr(dataset, "action_target_offset", 1),
        overlay_frame="state_camera_C0",
        video_fps=8,
        overlay_fps=32,
    )
    Path(path).with_suffix(".json").write_text(json.dumps(source, indent=2) + "\n")
    values = []
    for a, b in ((pred, gt), (pred, vae), (vae, gt)):
        values.extend([float(video_psnr(pred=a, target=b)), float(video_ssim(pred=a, target=b))])
    return values


def video_selection(dataset, step):
    """Global domain quotas, independent of ranks (cotrain 10; posttrain 2)."""
    rng = np.random.default_rng(stable_seed(dataset.seed, step, "eval_videos"))
    result = []
    for label, count in getattr(dataset, "eval_video_counts", [("era_dh", 2), ("robocasa", 2), ("ego", 6)]):
        pool = [
            (si, ep) for si, ep in dataset.pools["val"] if domain(dataset.subsets[si]["family"]) == label
        ]
        if not pool:
            raise ValueError(f"No validation episodes for visualization domain {label}")
        result.extend(pool[i] for i in rng.choice(len(pool), count, replace=len(pool) < count))
    return result


@torch.no_grad()
def evaluate_family(trainer, holdout=False, limit=None):
    """Optional ordinary-val denoising; holdout always enumerates its full pool.

    limit is only a benchmark hook. Old configs without the switch keep their
    previous behavior; the current seven-family cotrain task defaults to off.
    """
    dataset = trainer.val_dataset
    model = trainer.accelerator.unwrap_model(trainer.model)
    was_training = model.dit.training
    model.eval()
    started = time.monotonic()
    rank, world = trainer.accelerator.process_index, trainer.accelerator.num_processes
    split = "holdout" if holdout else "denoise"
    run_denoise = holdout or bool(getattr(trainer, "cfg", {}).get("eval_denoise_validation", True))
    # EgoDex remains part of the aggregate ego group. The additional holdout
    # view reuses the same predictions, without changing sampling or inference.
    domains = tuple(getattr(dataset, "evaluation_domains", DOMAINS))
    errors = ActionErrors(
        (*domains, "egodex") if holdout and "ego" in domains else domains,
        action_dim=getattr(dataset, "action_output_dim", 108),
    )
    forward = torch.zeros(len(domains), 4, dtype=torch.float64)  # total,video,action,count
    videos = torch.zeros(7, dtype=torch.float64)
    failure = torch.zeros(1, dtype=torch.int64)
    detail = None
    try:
        if not holdout:
            for di, label in enumerate(domains):
                pool = [
                    (si, ep)
                    for si, ep in dataset.pools["val"]
                    if domain(dataset.subsets[si]["family"]) == label
                ]
                if not pool:
                    raise ValueError(f"No validation episodes for {label}")
                rng = np.random.default_rng(stable_seed(dataset.seed, trainer.global_step, rank, label))
                for _ in range(trainer.num_eval_batch_per_device):
                    si, ep = pool[int(rng.integers(len(pool)))]
                    sample = dataset.get_episode_sample(si, ep, rng=rng)
                    with trainer.accelerator.autocast():
                        loss, parts = model.training_loss(default_collate([sample]))
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite single-forward validation loss")
                    forward[di] += torch.tensor([float(loss), parts["loss_video"], parts["loss_action"], 1])
            for slot, (si, ep) in enumerate(video_selection(dataset, trainer.global_step)):
                if slot % world != rank:
                    continue
                rng = np.random.default_rng(stable_seed(dataset.seed, trainer.global_step, "video", slot))
                start = None
                if dataset.mode == "fixstep":
                    length = int(dataset.subsets[si]["lengths"][ep])
                    start = int(rng.integers(max(1, length - dataset.horizon * dataset.stride)))
                sample = dataset.get_episode_sample(si, ep, rng=rng, start=start)
                prediction = infer_sample(model, sample, trainer.eval_num_inference_steps)
                path = (
                    Path(trainer.eval_dir)
                    / f"step_{trainer.global_step:06d}_{sample['dataset_name']}_slot_{slot:02d}_rank_{rank:03d}.mp4"
                )
                values = render_sample(model, dataset, sample, prediction, path)
                videos += torch.tensor([*values, 1])

        if run_denoise:
            total = sum(1 for _ in dataset.evaluation_items(split))
            if limit is not None:
                total = min(total, limit)
            logger.info(
                "%s: %d episodes -> %d rollouts; %d ranks, %d denoise steps",
                split,
                len(dataset.pools[split]),
                total,
                world,
                trainer.eval_num_inference_steps,
            )
            progress = tqdm(
                total=(total + world - 1 - rank) // world,
                desc=f"{split} rank {rank}",
                unit="rollout",
                disable=rank != 0,
            )
            for index, (si, ep, start) in enumerate(dataset.evaluation_items(split)):
                if index >= total:
                    break
                if index % world != rank:
                    continue
                rng = np.random.default_rng(
                    stable_seed(dataset.seed, split, str(dataset.subsets[si]["root"]), ep)
                )
                sample = dataset.get_episode_sample(si, ep, rng=rng, start=start)
                prediction = infer_sample(model, sample, trainer.eval_num_inference_steps)
                # infer() decodes the video too, even though metrics below use action.
                physical = dataset.denormalize(prediction["action"], sample)
                # Compare to actual physical GT, not an inverse of the training
                # normalizer's [-5,5] safety clamp (important for a 1% stats sample).
                target = sample.get("physical_action")
                if target is None:  # Older smoke samples serialized before this field.
                    target = dataset.denormalize(sample["action"], sample)
                errors.add(domain(sample["dataset_name"]), physical, target, sample["action_valid_mask"])
                if holdout and sample["dataset_name"] == "egodex":
                    errors.add("egodex", physical, target, sample["action_valid_mask"])
                progress.update()
            progress.close()
        else:
            logger.info(
                "Skipping ordinary-val denoising (eval_denoise_validation=false); "
                "single-forward validation and video visualization remain enabled."
            )
    except Exception as exc:
        logger.exception("Family eval failed on rank %d", rank)
        failure[0] = 1
        detail = exc
    finally:
        if was_training:
            trainer._set_dit_only_train_mode()
    # All ranks report errors before returning to training; never silently skip.
    reduce_sum(trainer, failure)
    if failure.item():
        raise RuntimeError(f"{failure.item()} rank(s) failed family evaluation") from detail
    for value in (errors.values, errors.samples, forward, videos):
        reduce_sum(trainer, value)
    elapsed = torch.tensor(time.monotonic() - started, dtype=torch.float64)
    if trainer.eval_process_group is not None:
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX, group=trainer.eval_process_group)
    # Do not log zero sample counts/losses for an evaluation that did not run.
    result = errors.metrics() if run_denoise else {}
    result["duration_seconds"] = elapsed.item()
    if not holdout:
        result["val_loss"] = float(forward[:, 0].sum() / forward[:, 3].sum().clamp_min(1))
        for i, label in enumerate(domains):
            for j, name in enumerate(("val_loss", "val_loss_video", "val_loss_action")):
                result[f"{name}_{label}"] = float(forward[i, j] / forward[i, 3].clamp_min(1))
        for j, name in enumerate(("psnr_rg", "ssim_rg", "psnr_rd", "ssim_rd", "psnr_dg", "ssim_dg")):
            result[name] = float(videos[j] / videos[-1].clamp_min(1))
    if rank == 0:
        metrics_name = split if run_denoise else "validation"
        path = Path(trainer.eval_dir) / f"step_{trainer.global_step:06d}_{metrics_name}_metrics.json"
        path.write_text(json.dumps(result, indent=2) + "\n")
    return result
