import argparse
import json
import math
import os
import time
from itertools import count
from pathlib import Path
from datetime import timedelta

import torch
from accelerate import Accelerator
from accelerate.utils import (
    DistributedDataParallelKwargs,
    DistributedType,
    GradientAccumulationPlugin,
    InitProcessGroupKwargs,
    set_seed,
)
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from .data.reader import collate_examples, sampling_mode
from .data.family_dataset import FamilyCatalog, FamilyDataset, FamilySampler, SPLITS
from .data.family_stats import prepare_family_stats
from .family_eval import evaluate
from .model.policy import Qwen_GR00T
from .run_paths import append_name_suffix, create_run_identity

ROOT = Path(__file__).resolve().parent
TASK = "ego_all_eradh_robocasa_joint_3cam256_1e-4"


def load_config(argv=None):
    parser = argparse.ArgumentParser(description="Pretrain the EgoStudy vision-language-action model.")
    parser.add_argument("--prepare-stats", action="store_true")
    parser.add_argument(
        "--dry-run", action="store_true", help="Inspect the dataset split and sampling probabilities"
    )
    parser.add_argument(
        "--smoke-steps", type=int, help="Stop after this many updates while retaining the LR schedule"
    )
    parser.add_argument("--eval-only", action="store_true")
    args, overrides = parser.parse_known_args(argv)
    base = OmegaConf.load(ROOT / "configs/ego_all.yaml")
    task = OmegaConf.load(ROOT / "configs/task" / (TASK + ".yaml"))
    data = OmegaConf.load(ROOT / "configs/data" / (task.pop("data_config") + ".yaml"))
    cfg = OmegaConf.merge(base, task, {"data": data})
    OmegaConf.set_struct(cfg, True)
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    if cfg.task != TASK:
        parser.error(f"The supported pretraining task is {TASK}")
    cfg.framework.action_model.action_horizon = int(cfg.data.train.num_frames) - 1
    if cfg.framework.action_model.action_horizon < 1:
        parser.error("data.train.num_frames must include an observation and future actions")
    if min(cfg.batch_size, cfg.gradient_accumulation_steps, cfg.max_steps, cfg.log_every) < 1:
        parser.error("Training batch size, accumulation, log interval and update budget must be positive")
    if args.smoke_steps is not None and args.smoke_steps < 1:
        parser.error("--smoke-steps must be positive")
    sampling_mode(cfg.data.train)
    return cfg, args


def training_timing(start_step, step, total_steps, elapsed):
    """Estimate remaining updates from this process's wall time, also after resume."""
    elapsed = max(float(elapsed), 1e-6)
    completed = max(step - start_step, 0)
    remaining = max(total_steps - step, 0)
    average_speed = completed / elapsed
    eta = remaining / average_speed if average_speed > 0 else 0.0
    hours, remainder = divmod(int(eta), 3600)
    minutes, seconds = divmod(remainder, 60)
    return {
        "performance/elapsed_seconds": elapsed,
        "performance/avg_steps_per_sec": average_speed,
        "performance/remaining_steps": remaining,
        "performance/eta_seconds": eta,
    }, f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def build_scheduler(optimizer, cfg, total_steps):
    # Reproduce FastWAM's LinearLR -> CosineAnnealingLR sequence, including
    # its warmup boundary and nonzero cosine floor. No FastWAM imports.
    total_steps = max(1, int(total_steps))
    warmup = cfg.get("warmup_steps")
    warmup = int(total_steps * cfg.get("warmup_ratio", 0.05)) if warmup is None else int(warmup)
    warmup = min(max(warmup, 0), total_steps - 1)
    cfg.warmup_steps = warmup
    remaining = max(1, total_steps - warmup)
    if cfg.lr_scheduler_type == "cosine":
        main = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=remaining, eta_min=cfg.learning_rate * cfg.get("min_lr_ratio", 0.01)
        )
    elif cfg.lr_scheduler_type == "constant":
        main = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0, total_iters=remaining)
    else:
        raise ValueError("lr_scheduler_type must be cosine or constant")
    if not warmup:
        return main
    ramp = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1.0 / warmup, end_factor=1.0, total_iters=warmup
    )
    return torch.optim.lr_scheduler.SequentialLR(optimizer, [ramp, main], milestones=[warmup])


def build_optimizer(model, cfg):
    """Keep old checkpoint groups unless a separate VLM learning rate is requested."""
    vlm_lr = cfg.trainer.get("vlm_learning_rate")
    if vlm_lr is None or cfg.trainer.freeze_vlm or cfg.model.detach_action_grad_to_vlm:
        parameters = [p for p in model.parameters() if p.requires_grad]
    else:
        backbone = [p for p in model.qwen_vl_interface.parameters() if p.requires_grad]
        backbone_ids = {id(p) for p in backbone}
        other = [p for p in model.parameters() if p.requires_grad and id(p) not in backbone_ids]
        parameters = [
            {"params": other, "lr": cfg.learning_rate, "name": "action"},
            {"params": backbone, "lr": vlm_lr, "name": "vlm"},
        ]
    return torch.optim.AdamW(
        parameters,
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        betas=tuple(cfg.get("optimizer_betas", [0.9, 0.95])),
        eps=cfg.get("optimizer_eps", 1e-8),
    )


def metadata_report(catalog, datasets):
    result = {
        split: {
            "samples": len(ds),
            "episodes": len(ds.records),
            "domains": {label: len(ids) for label, ids in ds.domain_records.items()},
        }
        for split, ds in datasets.items()
    }
    for split, dataset in datasets.items():
        if hasattr(dataset, "family_records"):
            result[split]["families"] = {family: len(ids) for family, ids in dataset.family_records.items()}
            if split == "train":
                result[split]["sampling_probabilities"] = dataset.catalog.probabilities
    return result


def build_data(cfg, accelerator):
    catalog = FamilyCatalog(cfg)
    normalizer, stats = prepare_family_stats(catalog, allow_compute=accelerator.num_processes == 1)
    datasets = {name: FamilyDataset(catalog, name, normalizer) for name in SPLITS}
    return datasets, FamilySampler(datasets["train"]), stats


def run(cfg, args):
    append_name = os.environ.get("APPEND_NAME", "")
    append_name_suffix(append_name)  # Validate on every rank before loading data/models.
    set_seed(cfg.seed)
    # Accelerate 1.5's launcher exports the literal "auto" from its YAML;
    # Accelerator parses that environment variable as int before resolving DS.
    # This recipe's config is the authoritative value for both components.
    os.environ["ACCELERATE_GRADIENT_ACCUMULATION_STEPS"] = str(cfg.gradient_accumulation_steps)
    os.environ["ACCELERATE_GRADIENT_CLIPPING"] = str(cfg.max_grad_norm)
    accelerator = Accelerator(
        gradient_accumulation_plugin=GradientAccumulationPlugin(
            num_steps=cfg.gradient_accumulation_steps,
            # Accelerate 1.5 invokes engine.step inside backward, which cannot
            # run inside DeepSpeed 0.16's no_sync context. DS owns accumulation.
            sync_each_batch=os.environ.get("ACCELERATE_USE_DEEPSPEED", "false").lower() == "true",
        ),
        mixed_precision=cfg.mixed_precision,
        kwargs_handlers=[
            DistributedDataParallelKwargs(find_unused_parameters=True),
            InitProcessGroupKwargs(timeout=timedelta(seconds=int(cfg.get("eval_timeout_seconds", 1800)))),
        ],
    )
    if args.dry_run:
        catalog = FamilyCatalog(cfg)
        datasets = {split: FamilyDataset(catalog, split) for split in SPLITS}
        report = metadata_report(catalog, datasets)
        report["training_probabilities"] = catalog.probabilities
        accelerator.print(json.dumps(report, indent=2))
        return
    datasets, sampler, stats_path = build_data(cfg, accelerator)
    cfg.data.train.action_stats_path = str(Path(stats_path).resolve())
    cfg.data.val.action_stats_path = cfg.data.train.action_stats_path
    if not len(datasets["train"]):
        raise ValueError("Empty training split")
    model = Qwen_GR00T(cfg)
    if cfg.trainer.gradient_checkpointing:
        model.qwen_vl_interface.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.qwen_vl_interface.model.config.use_cache = False
    if cfg.trainer.freeze_vlm or cfg.model.detach_action_grad_to_vlm:
        model.qwen_vl_interface.requires_grad_(False)
    # Native QwenGR00T uses bf16 VLM features and an autocast-disabled head.
    model = model.to(dtype=torch.bfloat16 if cfg.mixed_precision == "bf16" else torch.float32)
    optimizer = build_optimizer(model, cfg)
    loader = DataLoader(
        datasets["train"],
        batch_size=cfg.batch_size,
        sampler=sampler,
        num_workers=cfg.num_workers,
        collate_fn=collate_examples,
        persistent_workers=cfg.num_workers > 0,
        pin_memory=True,
    )
    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)
    steps_epoch = math.ceil(len(loader) / cfg.gradient_accumulation_steps)
    max_steps = int(cfg.max_steps) if cfg.max_steps else int(cfg.num_epochs) * steps_epoch

    scheduler = build_scheduler(optimizer, cfg, max_steps)
    stop_step = min(max_steps, args.smoke_steps) if args.smoke_steps else max_steps
    accelerator.register_for_checkpointing(scheduler)
    # Broadcast run name so ranks save into the same directory.
    from accelerate.utils import broadcast_object_list

    run_identity = [None, None]
    if accelerator.is_main_process:
        run_identity = create_run_identity(cfg.output_dir, cfg.wandb.name or cfg.task, append_name)
    run_name, output_path = broadcast_object_list(run_identity)
    output = Path(output_path)
    if accelerator.is_main_process:
        print(f"Run directory: {output.resolve()}", flush=True)
        print(f"W&B run name: {run_name}", flush=True)
        OmegaConf.save(cfg, output / "config.yaml")
        (output / "action_stats.json").write_bytes(Path(stats_path).read_bytes())
        (output / "dataset_summary.json").write_text(json.dumps(metadata_report(None, datasets), indent=2))
    tracker = None
    if accelerator.is_main_process and cfg.wandb.get("enabled", True) and cfg.wandb.mode != "disabled":
        import wandb

        tracker = wandb.init(
            project=cfg.wandb.project,
            entity=cfg.wandb.get("workspace"),
            group=cfg.wandb.get("group"),
            name=run_name,
            mode=cfg.wandb.mode,
            dir=str(output),
            config=OmegaConf.to_container(cfg, resolve=True),
        )

    def log(payload, step):
        if accelerator.is_main_process:
            record = {"global_step": step, **{k: float(v) for k, v in payload.items()}}
            print(json.dumps(record), flush=True)
            with (output / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(record) + "\n")
            if tracker:
                tracker.log(record, step=step)

    global_step, start_epoch, skip_batches = 0, 0, 0
    if cfg.resume:
        accelerator.load_state(cfg.resume)
        progress = json.loads((Path(cfg.resume) / "progress.json").read_text())
        global_step, start_epoch, skip_batches = (progress[k] for k in ("step", "epoch", "batches"))
    if args.eval_only:
        if not cfg.resume:
            raise ValueError("--eval-only requires resume=CHECKPOINT_DIR")
        log(evaluate(accelerator, model, datasets["val"], global_step, output), global_step)
        log(
            evaluate(accelerator, model, datasets["holdout"], global_step, output, holdout=True),
            global_step,
        )
        if tracker:
            tracker.finish()
        accelerator.end_training()
        return

    def checkpoint(epoch, batches):
        dest = output / "checkpoints" / f"step_{global_step:08d}"
        accelerator.save_state(str(dest))
        if accelerator.is_main_process:
            (dest / "progress.json").write_text(
                json.dumps({"step": global_step, "epoch": epoch, "batches": batches})
            )
            OmegaConf.save(cfg, dest / "config.yaml")
            (dest / "action_stats.json").write_bytes(Path(stats_path).read_bytes())

    accelerator.print(f"Training {len(datasets['train'])} samples, stats={stats_path}, output={output}")
    done = global_step >= stop_step
    epoch, batch_index = start_epoch, 0
    last_log_time = time.monotonic()
    last_log_step = global_step
    run_start_time, run_start_step = last_log_time, global_step
    try:
        # An explicit max_steps takes precedence over num_epochs, including
        # episode samplers whose epochs can be much shorter than frame epochs.
        for epoch in count(start_epoch):
            if done:
                break
            sampler.set_epoch(epoch)
            loader.set_epoch(epoch)
            active_loader = (
                accelerator.skip_first_batches(loader, skip_batches)
                if epoch == start_epoch and skip_batches
                else loader
            )
            offset = skip_batches if epoch == start_epoch else 0
            model.train()
            for batch_index, batch in enumerate(active_loader, start=offset):
                with accelerator.accumulate(model):
                    if accelerator.distributed_type == DistributedType.DEEPSPEED:
                        # Also flush a final incomplete accumulation group at
                        # the same boundary used by the prepared dataloader.
                        model.set_gradient_accumulation_boundary(accelerator.sync_gradients)
                    output_model = model(examples=batch)
                    loss = output_model["action_loss"]
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite training loss")
                    accelerator.backward(loss)
                    if accelerator.sync_gradients:
                        grad_norm = accelerator.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                if not accelerator.sync_gradients:
                    continue
                scheduler.step()
                global_step += 1
                if global_step % cfg.log_every == 0 or global_step >= stop_step:
                    speed = (global_step - last_log_step) / max(1e-6, time.monotonic() - last_log_time)
                    timing, eta = training_timing(
                        run_start_step, global_step, stop_step, time.monotonic() - run_start_time
                    )
                    if grad_norm is None and hasattr(model, "get_global_grad_norm"):
                        grad_norm = model.get_global_grad_norm()
                    log(
                        {
                            **timing,
                            "train/loss": accelerator.reduce(
                                loss.detach().float(), reduction="mean"
                            ).item(),
                            "train/action_loss": accelerator.reduce(
                                loss.detach().float(), reduction="mean"
                            ).item(),
                            "train/lr": (scheduler.get_last_lr()[0]),
                            "train/vlm_lr": (
                                0.0
                                if (cfg.trainer.freeze_vlm or cfg.model.detach_action_grad_to_vlm)
                                else scheduler.get_last_lr()[-1]
                            ),
                            "train/grad_norm": float(grad_norm or 0),
                            "performance/steps_per_sec": speed,
                            "performance/samples_per_sec": (
                                speed
                                * cfg.batch_size
                                * accelerator.num_processes
                                * cfg.gradient_accumulation_steps
                            ),
                        },
                        global_step,
                    )
                    if accelerator.is_main_process:
                        print(
                            f"[train] step={global_step}/{stop_step} "
                            f"eta={eta} "
                            f"avg_steps/s={timing['performance/avg_steps_per_sec']:.4f} "
                            f"remaining_steps={stop_step - global_step}",
                            flush=True,
                        )
                    last_log_time, last_log_step = time.monotonic(), global_step
                if cfg.eval_every and global_step % cfg.eval_every == 0:
                    log(evaluate(accelerator, model, datasets["val"], global_step, output), global_step)
                if cfg.eval_holdout_every and global_step % cfg.eval_holdout_every == 0:
                    log(
                        evaluate(
                            accelerator, model, datasets["holdout"], global_step, output, holdout=True
                        ),
                        global_step,
                    )
                if cfg.save_every and global_step % cfg.save_every == 0:
                    checkpoint(epoch, batch_index + 1)
                if global_step >= stop_step:
                    done = True
                    break
        if cfg.save_final and not (cfg.save_every and global_step % cfg.save_every == 0):
            checkpoint(epoch, batch_index + 1)
    finally:
        if tracker:
            tracker.finish()
        accelerator.end_training()


def main():
    cfg, args = load_config()
    if args.prepare_stats:
        if not args.dry_run:
            prepare_family_stats(FamilyCatalog(cfg))
        return
    run(cfg, args)


if __name__ == "__main__":
    main()
