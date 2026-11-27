"""Masked physical-unit action metrics for the training mixture and holdout episodes."""

import time
import traceback
from datetime import timedelta
from itertools import islice
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from tqdm import tqdm

from preprocess.episodes import AUTO_ROBOT_SHARES
from vla.data.family_dataset import FamilyDataset, stable_seed
from vla.data.family_stats import atomic_json
from .evaluation_utils import predict_both, save_video

DOMAINS = ("ego", *AUTO_ROBOT_SHARES)
COMPONENTS = {
    "": np.arange(108),
    "pos_": np.r_[0:3, 54:57],
    "rot_": np.r_[3:9, 57:63],
    "pose_": np.r_[0:9, 54:63],
    "finger_": np.r_[9:54, 63:108],
}


class ActionErrors:
    """Accumulate sums/counts, so uneven hand masks and batch tails are weighted correctly."""

    def __init__(self, domains=DOMAINS, action_dim=108):
        self.domains = tuple(domains)
        self.action_dim = action_dim
        self.components = dict(COMPONENTS)
        if action_dim == 111:
            self.components[""] = np.arange(111)
            self.components["waist_"] = np.arange(108, 111)
        elif action_dim != 108:
            raise ValueError(f"Unsupported action dimension: {action_dim}")
        self.values = np.zeros((len(domains), len(self.components), 3), np.float64)
        self.samples = np.zeros(len(domains), np.float64)

    def add(self, domain, predicted, target, valid):
        predicted, target, valid = np.asarray(predicted), np.asarray(target), np.asarray(valid, bool)
        if (
            predicted.shape != target.shape
            or valid.shape != target.shape
            or target.shape[-1] != self.action_dim
        ):
            raise ValueError(f"Expected matching [T,{self.action_dim}] predictions, raw targets and masks")
        if not np.isfinite(predicted).all() or not np.isfinite(target[valid]).all():
            raise FloatingPointError("Nonfinite evaluated action")
        index = self.domains.index(domain)
        difference = predicted.astype(np.float64) - target.astype(np.float64)
        for component, coordinates in enumerate(self.components.values()):
            selected = difference[..., coordinates][valid[..., coordinates]]
            self.values[index, component] += [
                np.abs(selected).sum(),
                np.square(selected).sum(),
                selected.size,
            ]
        self.samples[index] += 1

    def metrics(self, suffix="_denoise"):
        result = {}
        for index, label in enumerate(self.domains):
            result[f"samples_{label}"] = float(self.samples[index])
            result[f"num_chunks_{label}"] = float(self.samples[index])
            result[f"num_padded_chunks_{label}"] = 0.0
            for component, name in enumerate(self.components):
                absolute, square, count = self.values[index, component]
                if count:
                    result[f"action_{name}l1_{label}{suffix}"] = absolute / count
                    result[f"action_{name}l2_{label}{suffix}"] = square / count
                result[f"valid_{name or 'all_'}components_{label}"] = count
        # The overlapping EgoDex view must never be counted twice in global metrics.
        total = sum(
            (self.values[i, 0] for i, name in enumerate(self.domains) if name != "egodex"), np.zeros(3)
        )
        if total[2]:
            result[f"action_l1{suffix}"] = total[0] / total[2]
            result[f"action_l2{suffix}"] = total[1] / total[2]
        return result


def evaluation_jobs(dataset, limit=None):
    """Uniform: one rollout/episode; fixed-step: every complete (unpadded) window."""
    counts = dict.fromkeys(dataset.domain_records, 0)
    for record, (si, _, length) in enumerate(dataset.records):
        label = dataset.catalog.labels[si]
        if limit is not None and counts[label] >= limit:
            continue
        starts = range(dataset.catalog.complete_windows(length)) if dataset.mode == "fixstep" else [None]
        for start in starts:
            if limit is not None and counts[label] >= limit:
                break
            counts[label] += 1
            yield record, start


def evaluation_counts(dataset):
    result = dict.fromkeys(dataset.domain_records, 0)
    for si, _, length in dataset.records:
        result[dataset.catalog.labels[si]] += (
            dataset.catalog.complete_windows(length) if dataset.mode == "fixstep" else 1
        )
    return result


def video_selection(dataset, step):
    rng = np.random.default_rng(stable_seed(dataset.cfg.seed, step, "eval_videos"))
    chosen = []
    for label in (*AUTO_ROBOT_SHARES, "ego"):
        if label not in dataset.domain_records:
            continue
        count = int(dataset.cfg.eval_video_counts.get(label, 0))
        if count < 0:
            raise ValueError("Video counts must be nonnegative")
        records = dataset.domain_records.get(label, [])
        if count and not len(records):
            raise ValueError(f"No validation videos available for {label}")
        chosen.extend(
            int(records[i]) for i in rng.choice(len(records), count, replace=len(records) < count)
        )
    return chosen


def _eval_group(accelerator, timeout):
    if accelerator.num_processes == 1:
        return None
    if not hasattr(accelerator, "_family_eval_group"):
        # Metrics collectives are CPU/Gloo: long uneven validation loops must not
        # leave an NCCL collective waiting while other ranks are doing inference.
        accelerator._family_eval_group = dist.new_group(backend="gloo", timeout=timedelta(seconds=timeout))
    return accelerator._family_eval_group


@torch.no_grad()
def evaluate(accelerator, model, dataset, step, output, holdout=False):
    """Optional ordinary-val denoising; holdout always runs its denoising sweep.

    Configs predating the switch retain their original full evaluation behavior.
    """
    cfg = dataset.cfg
    group = _eval_group(accelerator, int(cfg.eval_timeout_seconds))
    model = accelerator.unwrap_model(model)
    was_training = model.training
    model.eval()
    started = time.monotonic()
    rank, world = accelerator.process_index, accelerator.num_processes
    split, prefix = ("holdout", "holdout_eval") if holdout else ("denoise", "eval")
    run_denoise = holdout or cfg.get("eval_denoise_validation", True)
    domains = tuple(d for d in DOMAINS if d in dataset.domain_records)
    extra = ("egodex",) if holdout and "egodex" in dataset.family_records else ()
    errors = ActionErrors(domains + extra, dataset.catalog.action_dim)
    partial_errors = ActionErrors(domains, dataset.catalog.action_dim)
    forward = np.zeros((len(domains), 2), np.float64)
    video_counts = np.zeros(len(domains), np.float64)
    failure, detail = torch.zeros(1, dtype=torch.int64), None
    devices = [accelerator.device] if accelerator.device.type == "cuda" else []

    def predict(samples, seed, partial=False, full=True):
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed % (2**63 - 1))
            return predict_both(model, samples, partial=partial, fully_denoise=full)

    try:
        if not holdout:
            for index, label in enumerate(domains):
                records = dataset.domain_records.get(label, [])
                if not len(records):
                    raise ValueError(f"No {label} validation episodes")
                rng = np.random.default_rng(stable_seed(cfg.seed, step, rank, label))
                for j in range(int(cfg.num_eval_batch_per_device)):
                    sample = dataset.sample_episode(int(rng.choice(records)), rng=rng)
                    loss, partial, _ = predict(
                        [sample], stable_seed(cfg.seed, step, rank, label, j), partial=True, full=False
                    )
                    if not np.isfinite(loss):
                        raise FloatingPointError("Nonfinite validation objective")
                    forward[index] += [loss, 1]
                    physical = dataset.normalizer.backward(partial[0], sample["family"])
                    partial_errors.add(label, physical, sample["raw_action"], sample["action_valid_mask"])
            for slot, record in enumerate(video_selection(dataset, step)):
                if slot % world != rank:
                    continue
                rng = np.random.default_rng(stable_seed(cfg.seed, step, "video", slot))
                length = dataset.records[record][2]
                start = (
                    int(rng.integers(max(1, dataset.catalog.complete_windows(length))))
                    if dataset.mode == "fixstep"
                    else None
                )
                sample = dataset.sample_episode(record, start=start, rng=rng)
                _, _, full = predict([sample], cfg.seed)
                physical = dataset.normalizer.backward(full[0], sample["family"])
                path = (
                    Path(output)
                    / "eval"
                    / f"step_{step:08d}_{sample['family']}_slot_{slot:02d}_rank_{rank:03d}_denoise.mp4"
                )
                # Keypoint visualization uses kp108; waist has its own metrics.
                video_sample = dict(sample, action_valid_mask=sample["action_valid_mask"][..., :108])
                save_video(path, video_sample, physical[..., :108], fps=int(cfg.eval_video_fps))
                video_counts[domains.index(sample["dataset_name"])] += 1

        if run_denoise:
            denoise_set = dataset if holdout else FamilyDataset(dataset.catalog, split, dataset.normalizer)
            limit = cfg.eval_max_samples_per_domain
            jobs = evaluation_jobs(denoise_set, limit)
            counts = evaluation_counts(denoise_set)
            if limit is not None:
                counts = {k: min(v, int(limit)) for k, v in counts.items()}
            if not all(counts.values()):
                raise ValueError(f"Empty {split} domain: {counts}")
            accelerator.print(
                f"[{split}] rollouts={counts}, ranks={world}, denoise_steps={cfg.eval_num_inference_steps}"
            )
            local_jobs = (job for i, job in enumerate(jobs) if i % world == rank)
            local_total = max(0, (sum(counts.values()) + world - 1 - rank) // world)
            with tqdm(total=local_total, desc=f"{split} rank {rank}", disable=rank != 0) as progress:
                while True:
                    batch = list(islice(local_jobs, int(cfg.eval_batch_size)))
                    if not batch:
                        break
                    samples = []
                    for record, start in batch:
                        si, ep, _ = denoise_set.records[record]
                        rng = np.random.default_rng(
                            stable_seed(cfg.seed, split, str(dataset.catalog.roots[si]), ep)
                        )
                        samples.append(
                            denoise_set.sample_episode(record, start=start, rng=rng, unpadded=True)
                        )
                    _, _, full = predict(samples, cfg.seed)
                    for sample, normalized in zip(samples, full):
                        physical = dataset.normalizer.backward(normalized, sample["family"])
                        errors.add(
                            sample["dataset_name"],
                            physical,
                            sample["raw_action"],
                            sample["action_valid_mask"],
                        )
                        if holdout and sample["family"] == "egodex":
                            errors.add(
                                "egodex", physical, sample["raw_action"], sample["action_valid_mask"]
                            )
                    progress.update(len(samples))
        else:
            accelerator.print(
                "[eval] Skipping ordinary-val denoising (eval_denoise_validation=false); "
                "single-forward validation and video visualization remain enabled."
            )
    except Exception as exc:
        traceback.print_exc()
        failure[0], detail = 1, exc
    finally:
        model.train(was_training)
    if group is not None:
        dist.all_reduce(failure, group=group)
    if failure.item():
        raise RuntimeError(f"{failure.item()} rank(s) failed {split} evaluation") from detail
    for array in (
        errors.values,
        errors.samples,
        partial_errors.values,
        partial_errors.samples,
        forward,
        video_counts,
    ):
        if group is not None:
            dist.all_reduce(torch.from_numpy(array), group=group)
    elapsed = torch.tensor(time.monotonic() - started, dtype=torch.float64)
    if group is not None:
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX, group=group)
    # Omit full-denoise metrics/counts entirely when the sweep did not run.
    result = errors.metrics() if run_denoise else {}
    result["duration_seconds"] = elapsed.item()
    result["diagnostic_limit_per_domain"] = float(cfg.eval_max_samples_per_domain or 0)
    if not holdout:
        partial_metrics = partial_errors.metrics(suffix="")
        for key, value in partial_metrics.items():
            if key.startswith("action_") and key not in ("action_l1", "action_l2"):
                result[key] = value
        result["action_l1_partial"] = partial_metrics["action_l1"]
        result["action_l2_partial"] = partial_metrics["action_l2"]
        # These historical aliases mean full denoising, never partial errors.
        if run_denoise:
            result["action_l1"] = result["action_l1_denoise"]
            result["action_l2"] = result["action_l2_denoise"]
        result["val_loss"] = forward[:, 0].sum() / max(1, forward[:, 1].sum())
        result["val_loss_action"] = result["val_loss"]
        for index, label in enumerate(domains):
            result[f"val_loss_{label}"] = result[f"val_loss_action_{label}"] = forward[index, 0] / max(
                1, forward[index, 1]
            )
            result[f"videos_{label}"] = video_counts[index]
    if accelerator.is_main_process:
        metrics_name = split if run_denoise else "validation"
        atomic_json(Path(output) / prefix / f"step_{step:08d}_{metrics_name}_metrics.json", result)
    return {f"{prefix}/{key}": value for key, value in result.items()}
