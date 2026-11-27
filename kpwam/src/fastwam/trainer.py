import json
import os
import re
from math import ceil
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist
from accelerate import Accelerator
from omegaconf import DictConfig
from PIL import Image, ImageDraw
from torch.optim.lr_scheduler import ConstantLR, CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

from .utils.fs import ensure_dir
from .utils.logging_config import get_logger
from .utils.pytorch_utils import set_global_seed
from .utils.samplers import ResumableEpochSampler
from .utils.optimizer import zero_safe_param_groups

logger = get_logger(__name__)


def _pose12_parts(poses: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    poses = poses.reshape(*poses.shape[:-1], -1, 12)
    return poses[..., :3], poses[..., 3:].reshape(*poses.shape[:-2], poses.shape[-2], 3, 3)


def _rotation6d_columns_to_matrix(rotation6d: torch.Tensor) -> torch.Tensor:
    columns = rotation6d.reshape(*rotation6d.shape[:-1], 2, 3)
    first = torch.nn.functional.normalize(columns[..., 0, :], dim=-1)
    second_raw = columns[..., 1, :]
    second = torch.nn.functional.normalize(
        second_raw - (first * second_raw).sum(-1, keepdim=True) * first, dim=-1
    )
    third = torch.cross(first, second, dim=-1)
    return torch.stack((first, second, third), dim=-1)


def _recover_world_keypoint_poses(
    relative_action: torch.Tensor,
    world_keypoint_poses: torch.Tensor,
    world_camera_poses: torch.Tensor,
    use_relative_finger_kp: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Recover predicted world poses from first-camera-frame relative actions."""
    action = relative_action.reshape(relative_action.shape[0], -1, 9)
    delta_position_c0 = action[..., :3]
    delta_rotation_c0 = _rotation6d_columns_to_matrix(action[..., 3:])
    position_w0, rotation_wk0 = _pose12_parts(world_keypoint_poses[:1])
    camera_position_w0, rotation_wc0 = _pose12_parts(world_camera_poses[:1])
    camera_position_w0 = camera_position_w0[..., 0, :]
    rotation_wc0 = rotation_wc0[..., 0, :, :]
    rotation_c0w = rotation_wc0.transpose(-1, -2)
    position_c0k0 = (
        rotation_c0w[:, None] @ (position_w0 - camera_position_w0[:, None]).unsqueeze(-1)
    ).squeeze(-1)
    rotation_c0k0 = rotation_c0w[:, None] @ rotation_wk0
    position_c0k = position_c0k0 + delta_position_c0
    rotation_c0k = delta_rotation_c0 @ rotation_c0k0
    position_wk = (rotation_wc0[:, None] @ position_c0k.unsqueeze(-1)).squeeze(-1) + camera_position_w0[
        :, None
    ]
    rotation_wk = rotation_wc0[:, None] @ rotation_c0k
    if use_relative_finger_kp:
        if action.shape[-2] != 12:
            raise ValueError(f"Expected 12 EgoDex keypoints, got {action.shape[-2]}")
        for wrist_index in (0, 6):
            finger_slice = slice(wrist_index + 1, wrist_index + 6)
            wrist_position_w = position_wk[:, wrist_index : wrist_index + 1]
            wrist_rotation_w = rotation_wk[:, wrist_index : wrist_index + 1]
            finger_position_wrist = action[:, finger_slice, :3]
            finger_rotation_wrist = _rotation6d_columns_to_matrix(action[:, finger_slice, 3:])
            position_wk[:, finger_slice] = (wrist_rotation_w @ finger_position_wrist.unsqueeze(-1)).squeeze(
                -1
            ) + wrist_position_w
            rotation_wk[:, finger_slice] = wrist_rotation_w @ finger_rotation_wrist
    return position_wk, rotation_wk


def _draw_keypoint_overlay(
    image: Image.Image,
    position_wk: torch.Tensor,
    rotation_wk: torch.Tensor,
    world_camera_pose: torch.Tensor,
    intrinsics: torch.Tensor,
    arrow_length_m: float = 0.05,
    valid_mask: torch.Tensor | None = None,
) -> Image.Image:
    """Draw bimanual positions and signed local-X orientation arrows."""
    camera_position_w, rotation_wc = _pose12_parts(world_camera_pose.unsqueeze(0))
    camera_position_w = camera_position_w[0, 0]
    rotation_cw = rotation_wc[0, 0].transpose(-1, -2)
    signs = torch.ones(position_wk.shape[0], dtype=position_wk.dtype)
    signs[position_wk.shape[0] // 2 :] = -1.0  # EgoDex right-hand local X points inward.
    direction_w = rotation_wk[..., :, 0] * signs[:, None]
    arrow_end_w = position_wk + arrow_length_m * direction_w

    def project(points_w):
        points_c = (rotation_cw @ (points_w - camera_position_w).unsqueeze(-1)).squeeze(-1)
        pixels_h = (intrinsics @ points_c.unsqueeze(-1)).squeeze(-1)
        pixels = pixels_h[..., :2] / pixels_h[..., 2:].clamp_min(1e-6)
        return pixels, points_c[..., 2] > 1e-6

    starts, valid_start = project(position_wk)
    ends, valid_end = project(arrow_end_w)
    valid_start &= torch.isfinite(starts).all(-1) & torch.isfinite(ends).all(-1)
    if valid_mask is not None:
        valid_start &= valid_mask.bool()
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    width, height = canvas.size
    for start, end, valid in zip(starts, ends, valid_start & valid_end, strict=True):
        if not bool(valid):
            continue
        x0, y0 = start.tolist()
        x1, y1 = end.tolist()
        if not (-width <= x0 <= 2 * width and -height <= y0 <= 2 * height):
            continue
        draw.line((x0, y0, x1, y1), fill=(255, 0, 0), width=3)
        draw.ellipse((x0 - 4, y0 - 4, x0 + 4, y0 + 4), fill=(255, 0, 0))
        vector = np.asarray([x1 - x0, y1 - y0], dtype=np.float32)
        norm = float(np.linalg.norm(vector))
        if norm > 1e-3:
            unit = vector / norm
            side = np.asarray([-unit[1], unit[0]], dtype=np.float32)
            tip = np.asarray([x1, y1])
            base = tip - 10.0 * unit
            draw.polygon([tuple(tip), tuple(base + 4.0 * side), tuple(base - 4.0 * side)], fill=(255, 0, 0))
    return canvas


class Wan22Trainer:
    def __init__(self, model, train_dataset, val_dataset=None, *, cfg: DictConfig):
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.cfg = cfg
        self.output_dir = str(cfg.output_dir)
        self.learning_rate = float(cfg.learning_rate)
        self.weight_decay = float(cfg.weight_decay)
        self.batch_size = int(cfg.batch_size)
        self.num_workers = int(cfg.num_workers)
        self.num_epochs = int(cfg.num_epochs)
        max_steps = cfg.max_steps
        self.max_steps = int(max_steps) if max_steps is not None else None
        self.log_every = int(cfg.log_every)
        self.save_every = int(cfg.save_every)
        self.eval_every = int(cfg.eval_every)
        self.eval_num_inference_steps = int(cfg.eval_num_inference_steps)
        self.num_eval_batch_per_device = int(getattr(cfg, "num_eval_batch_per_device", 0))
        if self.num_eval_batch_per_device < 0:
            raise ValueError("num_eval_batch_per_device must be non-negative")
        self.eval_holdout_every = int(getattr(cfg, "eval_holdout_every", 0))
        if self.eval_holdout_every < 0:
            raise ValueError("eval_holdout_every must be non-negative")
        self.gradient_accumulation_steps = int(cfg.gradient_accumulation_steps)
        self.max_grad_norm = float(cfg.max_grad_norm)
        self.seed = int(cfg.seed)
        self.resume = cfg.resume
        self.mixed_precision = str(cfg.mixed_precision).strip().lower()
        if self.mixed_precision not in {"no", "fp16", "bf16"}:
            raise ValueError(
                f"Unsupported mixed_precision: {cfg.mixed_precision}. "
                "Expected one of: ['no', 'fp16', 'bf16']."
            )
        self.wandb_enabled = bool(cfg.wandb.enabled)

        self.accelerator = Accelerator(
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            mixed_precision=self.mixed_precision,
            step_scheduler_with_optimizer=False,
        )

        deepspeed_plugin = self.accelerator.state.deepspeed_plugin
        zero_stage = (
            deepspeed_plugin.deepspeed_config.get("zero_optimization", {}).get("stage", "unknown")
            if deepspeed_plugin is not None
            else "disabled"
        )
        logger.info(
            "Accelerate training: distributed_type=%s zero_stage=%s world_size=%d process_index=%d cfg_mixed_precision=%s accelerator_mixed_precision=%s grad_accum=%d grad_clip=%.4f",
            self.accelerator.distributed_type,
            zero_stage,
            self.accelerator.num_processes,
            self.accelerator.process_index,
            self.mixed_precision,
            self.accelerator.mixed_precision,
            self.gradient_accumulation_steps,
            self.max_grad_norm,
        )
        logger.info("using accelerator.device=%s", self.accelerator.device)
        worker_init_fn = set_global_seed(self.seed, get_worker_init_fn=True)
        # Freeze non-trainable modules before optimizer/deepspeed initialization.
        # This keeps DiT (+ optional proprio encoder) as trainable when ZeRO builds optimizer state.
        self._apply_dit_only_train_mode(self.model)
        if self.max_grad_norm <= 0:
            self._disable_deepspeed_zero_grad_norm()
        trainable_params = list(self.model.dit.parameters())
        proprio_encoder = getattr(self.model, "proprio_encoder", None)
        if proprio_encoder is not None:
            trainable_params.extend(list(proprio_encoder.parameters()))
        optimizer_params = trainable_params
        if zero_stage in (1, 2):
            optimizer_params = zero_safe_param_groups(trainable_params, self.accelerator.num_processes)
            if len(optimizer_params) > 1:
                logger.info(
                    "Splitting large ZeRO optimizer groups to keep FP32 partitions bounded: %s elements; "
                    "all groups use the same AdamW hyperparameters.",
                    [sum(p.numel() for p in group["params"]) for group in optimizer_params],
                )
        self.optimizer = torch.optim.AdamW(
            optimizer_params,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.95),
        )

        self.train_loader = self._build_loader(self.train_dataset, worker_init_fn=worker_init_fn)
        total_train_steps = self._estimate_total_train_steps()
        self.max_steps = total_train_steps
        warmup_steps = int(total_train_steps * 0.05)
        self.scheduler = self._build_scheduler(
            scheduler_type=cfg.lr_scheduler_type,
            total_train_steps=total_train_steps,
            warmup_steps=warmup_steps,
        )
        self.global_step = 0
        self.epoch = 0
        self.batch_in_epoch = 0

        self.checkpoint_root = os.path.join(self.output_dir, "checkpoints")
        self.weights_dir = os.path.join(self.checkpoint_root, "weights")
        self.state_dir = os.path.join(self.checkpoint_root, "state")
        self.eval_dir = os.path.join(self.output_dir, "eval")

        ensure_dir(self.output_dir)
        ensure_dir(self.checkpoint_root)
        ensure_dir(self.weights_dir)
        ensure_dir(self.state_dir)
        ensure_dir(self.eval_dir)

        self.model, self.optimizer, self.train_loader, self.scheduler = self.accelerator.prepare(
            self.model, self.optimizer, self.train_loader, self.scheduler
        )
        self.eval_process_group = None
        if (self.eval_every > 0 or self.eval_holdout_every > 0) and self.accelerator.num_processes > 1:
            from datetime import timedelta

            self.eval_process_group = dist.new_group(
                backend="gloo", timeout=timedelta(seconds=int(getattr(cfg, "eval_timeout_seconds", 1800)))
            )
            logger.info("Evaluation metrics and synchronization will use the CPU Gloo process group.")
        self._assert_dataset_length_consistent(self.train_dataset, "train_dataset")
        if self.val_dataset is not None:
            self._assert_dataset_length_consistent(self.val_dataset, "val_dataset")
        self.optimizer.zero_grad(set_to_none=True)
        self.wandb_run = None
        self._init_wandb()
        self._resume_or_load_checkpoint()

        self._log_dataset_sizes()

    def _log_dataset_sizes(self):
        logger.info("Training episodes by family: %s", self.train_dataset.family_counts)
        logger.info("Validation episodes by family: %s", self.val_dataset.family_counts)

    def _init_wandb(self):
        if not self.wandb_enabled or not self.accelerator.is_main_process:
            return
        try:
            import wandb
        except ImportError as e:
            raise ImportError(
                "wandb logging is enabled in config (`wandb.enabled=true`) but wandb is not installed."
            ) from e

        self.wandb_run = wandb.init(
            entity=self.cfg.wandb.workspace,
            project=self.cfg.wandb.project,
            name=self.cfg.wandb.name,
            group=None if self.cfg.wandb.group in (None, "null", "") else str(self.cfg.wandb.group),
            mode=self.cfg.wandb.mode,
            dir=self.output_dir,
        )
        logger.info(
            "Initialized wandb run: workspace=%s project=%s name=%s",
            self.cfg.wandb.workspace,
            self.cfg.wandb.project,
            self.cfg.wandb.name,
        )

    def _wandb_log(self, payload: dict):
        if self.wandb_run is None:
            return
        self.wandb_run.log(payload, step=self.global_step)

    def _finish_wandb(self):
        if self.wandb_run is None:
            return
        self.wandb_run.finish()
        self.wandb_run = None

    def _build_loader(self, dataset, worker_init_fn=None):
        sampling_group_ranges = None
        sampling_group_probabilities = None
        if dataset.scale_unit == "duration":
            sample_weights = dataset.duration_weights()
        else:
            sampling_group_ranges, sampling_group_probabilities = dataset.sampling_groups()
            sample_weights = None
        self.train_sampler = ResumableEpochSampler(
            dataset=dataset,
            seed=self.seed,
            batch_size=self.batch_size,
            num_processes=self.accelerator.num_processes,
            weights=sample_weights,
            sampling_group_ranges=sampling_group_ranges,
            sampling_group_probabilities=sampling_group_probabilities,
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            sampler=self.train_sampler,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            worker_init_fn=worker_init_fn,
        )

    def _assert_dataset_length_consistent(self, dataset, dataset_name: str):
        if not hasattr(dataset, "__len__"):
            raise TypeError(f"`{dataset_name}` must implement __len__ for rank consistency checks.")

        local_length = len(dataset)
        gathered_lengths = self.accelerator.gather(
            torch.tensor([local_length], device=self.accelerator.device, dtype=torch.int64)
        ).reshape(-1)
        if torch.all(gathered_lengths == gathered_lengths[0]):
            return

        if self.accelerator.is_main_process:
            print(f"[dataset-check] {dataset_name} length mismatch across ranks after initialization:")
            for rank, rank_length in enumerate(gathered_lengths.cpu().tolist()):
                print(f"rank {rank}: {rank_length}")
        self.accelerator.wait_for_everyone()
        raise RuntimeError(
            f"{dataset_name} length mismatch across ranks: {gathered_lengths.cpu().tolist()}"
        )

    def _estimate_total_train_steps(self) -> int:
        if self.max_steps is not None:
            return max(int(self.max_steps), 1)

        if not hasattr(self.train_dataset, "__len__"):
            raise TypeError("`train_dataset` must implement __len__ when `max_steps` is None.")

        num_processes = max(int(self.accelerator.num_processes), 1)
        global_batch_size = max(self.batch_size * num_processes, 1)
        micro_steps_per_epoch = max(ceil(len(self.train_dataset) / global_batch_size), 1)
        opt_steps_per_epoch = max(
            ceil(micro_steps_per_epoch / self.gradient_accumulation_steps),
            1,
        )
        return max(opt_steps_per_epoch * self.num_epochs, 1)

    def _build_scheduler(self, scheduler_type, total_train_steps: int, warmup_steps: int = 0):
        scheduler_type = str(scheduler_type).strip().lower()
        total_train_steps = max(int(total_train_steps), 1)
        warmup_steps = min(max(int(warmup_steps), 0), total_train_steps - 1)

        remaining_steps = max(total_train_steps - warmup_steps, 1)
        if scheduler_type == "cosine":
            main_scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=remaining_steps,
                eta_min=self.learning_rate * 0.01,
            )
        elif scheduler_type == "constant":
            main_scheduler = ConstantLR(self.optimizer, factor=1.0, total_iters=remaining_steps)
        else:
            raise ValueError(
                f"Unsupported lr_scheduler_type: {scheduler_type}. Expected one of: ['cosine', 'constant']."
            )

        if warmup_steps <= 0:
            return main_scheduler

        warmup_scheduler = LinearLR(
            self.optimizer,
            start_factor=1.0 / warmup_steps,
            end_factor=1.0,
            total_iters=warmup_steps,
        )
        return SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[warmup_steps],
        )

    def _estimate_eta(self):
        elapsed = max(time.perf_counter() - self.run_start_time, 1e-6)
        done_steps = max(self.global_step - self.run_start_step, 1)
        steps_per_sec = done_steps / elapsed
        remaining_steps = max(self.max_steps - self.global_step, 0)
        eta_seconds = int(remaining_steps / max(steps_per_sec, 1e-9))
        eta_h, eta_rem = divmod(eta_seconds, 3600)
        eta_m, eta_s = divmod(eta_rem, 60)
        return f"{eta_h:02d}:{eta_m:02d}:{eta_s:02d}", steps_per_sec

    def _resume_or_load_checkpoint(self):
        resume = self.resume
        if not resume:
            return
        resume_path = Path(str(resume))
        if resume_path.is_dir():
            logger.info("Resuming full training state from directory: %s", resume)
            self.load_training_state(str(resume_path))
            return
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume}")
        logger.info("Loading weight checkpoint only: %s", resume)
        self.accelerator.unwrap_model(self.model).load_checkpoint(str(resume_path), optimizer=None)
        logger.warning("Loaded .pt weights only; optimizer/scheduler/step were not restored under ZeRO2.")

    def _set_dit_only_train_mode(self):
        # Match DiffSynth's freeze_except("dit"): only DiT stays trainable/in-train-mode.
        logger.info("Setting DiT to train mode and freezing other model components.")
        model = self.accelerator.unwrap_model(self.model)
        self._apply_dit_only_train_mode(model)

    @staticmethod
    def _apply_dit_only_train_mode(model):
        model.eval()
        model.requires_grad_(False)
        model.dit.train()
        model.dit.requires_grad_(True)
        proprio_encoder = getattr(model, "proprio_encoder", None)
        if proprio_encoder is not None:
            proprio_encoder.train()
            proprio_encoder.requires_grad_(True)

    @staticmethod
    def _disable_deepspeed_zero_grad_norm():
        try:
            from deepspeed.runtime.zero.stage_1_and_2 import DeepSpeedZeroOptimizer
        except Exception as exc:
            logger.warning("Unable to patch DeepSpeed ZeRO grad norm calculation: %s", exc)
            return

        if getattr(DeepSpeedZeroOptimizer, "_fastwam_grad_norm_disabled", False):
            return

        def _zero_scaled_global_norm(self, norm_type=2):
            return torch.tensor(0.0, dtype=torch.float32, device=self.device)

        DeepSpeedZeroOptimizer.scaled_global_norm = _zero_scaled_global_norm
        DeepSpeedZeroOptimizer._fastwam_grad_norm_disabled = True
        logger.warning("Disabled DeepSpeed ZeRO grad norm calculation because max_grad_norm <= 0.")

    @torch.no_grad()
    def evaluate_denoised_holdout(self):
        from .family_evaluation import evaluate_family

        return evaluate_family(self, holdout=True)

    @torch.no_grad()
    def evaluate(self):
        from .family_evaluation import evaluate_family

        return evaluate_family(self)

    def _save_weights_checkpoint(self, step_tag: str):
        model = self.accelerator.unwrap_model(self.model)
        ckpt_path = os.path.join(self.weights_dir, f"{step_tag}.pt")
        model.save_checkpoint(ckpt_path, optimizer=None, step=self.global_step)
        return ckpt_path

    def _save_trainer_state(self, state_path: str):
        state_file = os.path.join(state_path, "trainer_state.json")
        payload = {
            "global_step": int(self.global_step),
            "epoch": int(self.epoch),
            "batch_in_epoch": int(self.batch_in_epoch),
        }
        with open(state_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=True, indent=2)

    def save_checkpoint(self):
        step_tag = f"step_{self.global_step:06d}"

        self.accelerator.wait_for_everyone()
        ckpt_path = None
        if self.accelerator.is_main_process:
            ckpt_path = self._save_weights_checkpoint(step_tag=step_tag)
        self.accelerator.wait_for_everyone()

        state_path = os.path.join(self.state_dir, step_tag)
        ensure_dir(state_path)
        self.accelerator.save_state(output_dir=state_path)
        if self.accelerator.is_main_process:
            self._save_trainer_state(state_path)
        self.accelerator.wait_for_everyone()

        return {"weights_path": ckpt_path, "state_path": state_path}

    def load_training_state(self, state_dir: str):
        self.accelerator.load_state(input_dir=state_dir)
        state_file = Path(state_dir) / "trainer_state.json"
        if state_file.exists():
            with open(state_file, "r", encoding="utf-8") as f:
                payload = json.load(f)
            self.global_step = int(payload["global_step"])

            if "epoch" in payload and "batch_in_epoch" in payload:
                self.epoch = int(payload["epoch"])
                self.batch_in_epoch = int(payload["batch_in_epoch"])
                self.train_sampler.set_epoch_offset(self.epoch)
                self.train_sampler.set_resume_batch_offset(self.batch_in_epoch)
                logger.info(
                    "Restored dataloader progress: epoch=%d batch_in_epoch=%d sample_offset=%d",
                    self.epoch,
                    self.batch_in_epoch,
                    self.batch_in_epoch * self.batch_size * self.accelerator.num_processes,
                )
            else:
                self.epoch = 0
                self.batch_in_epoch = 0
                self.train_sampler.clear_resume_batch_offset()
                logger.warning(
                    "State file does not contain `epoch`/`batch_in_epoch`; "
                    "optimizer/scheduler were restored, but dataloader progress resume is skipped."
                )
            self.accelerator.wait_for_everyone()
            return

        match = re.search(r"step[_-](\d+)$", str(state_dir).rstrip("/"))
        if match:
            self.global_step = int(match.group(1))
        else:
            self.global_step = 0
        self.epoch = 0
        self.batch_in_epoch = 0
        self.train_sampler.clear_resume_batch_offset()
        self.accelerator.wait_for_everyone()
        logger.info("Loaded accelerate training state from %s at step=%d", state_dir, self.global_step)
        logger.warning(
            "State file `%s` is missing; dataloader progress resume is skipped.",
            state_file,
        )

    def train(self):
        self._set_dit_only_train_mode()

        unwrapped_model = self.accelerator.unwrap_model(self.model)

        if self.max_steps is None:
            raise ValueError("`max_steps` must be set before entering the while-step training loop.")

        logger.info("Starting training with max_steps=%d.", self.max_steps)
        data_iter = iter(self.train_loader)
        self.run_start_step = self.global_step
        self.run_start_time = time.perf_counter()

        while self.global_step < self.max_steps:
            try:
                sample = next(data_iter)
                self.batch_in_epoch += 1
            except StopIteration:
                self.epoch += 1
                self.batch_in_epoch = 0
                self.train_sampler.clear_resume_batch_offset()
                data_iter = iter(self.train_loader)
                continue

            with self.accelerator.accumulate(self.model):
                train_model = (
                    self.model
                    if hasattr(self.model, "training_loss")
                    else self.accelerator.unwrap_model(self.model)
                )

                with self.accelerator.autocast():
                    loss, loss_dict = train_model.training_loss(sample)
                self.accelerator.backward(loss)

                if self.accelerator.sync_gradients:
                    if self.max_grad_norm > 0:
                        grad_norm = self.accelerator.clip_grad_norm_(
                            self.model.parameters(), self.max_grad_norm
                        )
                    else:
                        grad_norm = torch.tensor(0.0, device=loss.device)
                    self.optimizer.step()
                    if not self.accelerator.optimizer_step_was_skipped:
                        self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    self.global_step += 1
                    global_loss = float(
                        self.accelerator.gather(loss.detach().float().reshape(1)).mean().item()
                    )
                    global_loss_metrics = {}
                    for key, value in loss_dict.items():
                        metric_tensor = torch.tensor(
                            float(value), device=loss.device, dtype=torch.float32
                        ).reshape(1)
                        global_loss_metrics[key] = float(
                            self.accelerator.gather(metric_tensor).mean().item()
                        )
                    if isinstance(grad_norm, torch.Tensor):
                        grad_norm_tensor = (
                            grad_norm.detach().to(device=loss.device, dtype=torch.float32).reshape(1)
                        )
                    else:
                        grad_norm_tensor = torch.tensor(
                            float(grad_norm), device=loss.device, dtype=torch.float32
                        ).reshape(1)
                    global_grad_norm = float(self.accelerator.gather(grad_norm_tensor).mean().item())

                    current_lr = float(self.optimizer.param_groups[0]["lr"])

                    if (
                        self.log_every > 0
                        and self.global_step % self.log_every == 0
                        and self.accelerator.is_main_process
                    ):
                        eta_str, steps_per_sec = self._estimate_eta()
                        description = "[train] epoch=%d step=%d/%d loss=%.4f " % (
                            self.epoch,
                            self.global_step,
                            self.max_steps,
                            global_loss,
                        )
                        if global_loss_metrics:
                            detail_str = " ".join(
                                [f"{k}={v:.4f}" for k, v in sorted(global_loss_metrics.items())]
                            )
                            description += detail_str + " "
                        description += "lr=%.2e speed=%.2f step/s, %.2f samples/s eta=%s" % (
                            current_lr,
                            steps_per_sec,
                            steps_per_sec * self.batch_size * self.accelerator.num_processes,
                            eta_str,
                        )
                        logger.info(description)

                        wandb_payload = {
                            "train/loss": global_loss,
                            "train/grad_norm": global_grad_norm,
                            "train/lr": current_lr,
                            "performance/steps_per_sec": steps_per_sec,
                            "performance/samples_per_sec": steps_per_sec
                            * self.batch_size
                            * self.accelerator.num_processes,
                        }
                        for key, value in global_loss_metrics.items():
                            wandb_payload[f"train/{key}"] = value
                        self._wandb_log(wandb_payload)

                    if (
                        self.eval_every > 0
                        and self.val_dataset is not None
                        and self.global_step % self.eval_every == 0
                    ):
                        metrics = self.evaluate()
                        if self.eval_process_group is not None:
                            dist.barrier(group=self.eval_process_group)
                        if metrics is not None and self.accelerator.is_main_process:
                            description = "[eval] step=%d val_loss=%.4f infer_psnr=%.4f infer_ssim=%.4f" % (
                                self.global_step,
                                metrics["val_loss"],
                                metrics["psnr_rd"],
                                metrics["ssim_rd"],
                            )
                            if "action_l2" in metrics:
                                description += " action_l2=%.4f" % metrics["action_l2"]
                            if "action_l1" in metrics:
                                description += " action_l1=%.4f" % metrics["action_l1"]
                            logger.info(description)
                            eval_payload = {
                                "eval/val_loss": float(metrics["val_loss"]),
                                "eval/psnr_rg": float(metrics["psnr_rg"]),
                                "eval/ssim_rg": float(metrics["ssim_rg"]),
                                "eval/psnr_rd": float(metrics["psnr_rd"]),
                                "eval/ssim_rd": float(metrics["ssim_rd"]),
                                "eval/psnr_dg": float(metrics["psnr_dg"]),
                                "eval/ssim_dg": float(metrics["ssim_dg"]),
                            }
                            if "action_l2" in metrics:
                                eval_payload["eval/action_l2"] = float(metrics["action_l2"])
                            if "action_l1" in metrics:
                                eval_payload["eval/action_l1"] = float(metrics["action_l1"])
                            for key, value in metrics.items():
                                if (key.startswith("action_") and key.endswith("_denoise")) or (
                                    getattr(self.val_dataset, "family_keypoints", False)
                                    and (
                                        key.startswith(("val_loss_", "samples_", "valid_"))
                                        or key.endswith("_seconds")
                                    )
                                ):
                                    eval_payload[f"eval/{key}"] = float(value)
                            self._wandb_log(eval_payload)

                    if (
                        self.eval_holdout_every > 0
                        and self.val_dataset is not None
                        and self.global_step % self.eval_holdout_every == 0
                    ):
                        holdout_metrics = self.evaluate_denoised_holdout()
                        if self.eval_process_group is not None:
                            dist.barrier(group=self.eval_process_group)
                        if self.accelerator.is_main_process:
                            logger.info(
                                "[holdout_eval] step=%d metrics=%s", self.global_step, holdout_metrics
                            )
                            self._wandb_log(
                                {
                                    f"holdout_eval/{key}": float(value)
                                    for key, value in holdout_metrics.items()
                                }
                            )

                    checkpoint_saved = False
                    ckpt_info = None
                    if self.save_every > 0 and self.global_step % self.save_every == 0:
                        ckpt_info = self.save_checkpoint()
                        checkpoint_saved = True
                        if self.accelerator.is_main_process:
                            logger.info(
                                "[ckpt] step=%d weights=%s state=%s",
                                self.global_step,
                                ckpt_info["weights_path"],
                                ckpt_info["state_path"],
                            )

                    if self.global_step >= self.max_steps:
                        if self.save_every > 0:
                            if not checkpoint_saved:
                                ckpt_info = self.save_checkpoint()
                            if self.accelerator.is_main_process:
                                logger.info(
                                    "[done] max_steps reached step=%d weights=%s state=%s",
                                    self.global_step,
                                    ckpt_info["weights_path"],
                                    ckpt_info["state_path"],
                                )
                        elif self.accelerator.is_main_process:
                            logger.info(
                                "[done] max_steps reached step=%d checkpoint=skipped", self.global_step
                            )
                        return

        if self.save_every > 0:
            ckpt_info = self.save_checkpoint()
            if self.accelerator.is_main_process:
                logger.info(
                    "[done] training finished step=%d weights=%s state=%s",
                    self.global_step,
                    ckpt_info["weights_path"],
                    ckpt_info["state_path"],
                )
        elif self.accelerator.is_main_process:
            logger.info("[done] training finished step=%d checkpoint=skipped", self.global_step)
