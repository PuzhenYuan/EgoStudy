# Vision-language-action pretraining

The baseline encodes the current camera views and instruction with Qwen3-VL-4B-Instruct. A GR00T-style diffusion transformer conditions on those features and a 117-dimensional geometric state to predict 32 future 108-dimensional actions. Start the following commands from the repository root. [StarVLA](https://github.com/starVLA/starVLA) · [Architecture and action representation](https://arxiv.org/html/2611.30490v1)

## Install and download

Use a dedicated Python 3.10 environment on a CUDA-capable Linux machine. The example uses the CUDA 12.8 PyTorch wheels.

```bash
conda create -n egostudy-vla python=3.10 -y
conda activate egostudy-vla
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r kpvla/requirements.txt
hf download Qwen/Qwen3-VL-4B-Instruct --local-dir weights/Qwen3-VL-4B-Instruct
```

The checkpoint directory must contain the processor, chat template, tokenizer, model config and weight shards. The action head infers the conditioning width from the loaded Qwen text configuration. To reuse an existing download, export `QWEN_DIR` as the absolute path to that directory. The encoder uses FlashAttention 2 when available and PyTorch SDPA otherwise. [Official Qwen checkpoint](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)

## Prepare the data

Follow the preprocessing guide to download and convert EgoDex and RoboCasa. The default loader discovers `dataset/egodex_split_lerobot/<task>/meta/info.json` and `dataset/robocasa_gr1_split_lerobot/meta/info.json`. Use at least two exported episodes per subset for training and validation. To store the same layout elsewhere, set `DATASET_DIR`. The first launch prepares per-family normalization statistics in `dataset/.stats/`. Both training pipelines can reuse those statistics. [Data preparation and additional sources](../preprocess/README.md)

## Pretrain

```bash
bash kpvla/train.sh
```

The default single-node launch uses 8 GPUs, 24 examples per GPU and one microbatch per optimizer update, for a global batch of 192. It runs 20,000 AdamW updates in BF16 at a peak learning rate of `1e-4`, with 1,000 warmup updates, cosine decay to `1e-6`, weight decay 0.01 and gradient clipping at 1. Each example uses 33 uniformly spaced episode positions. The first provides the observation and the other 32 provide the actions. The reference VLA augmentation applies shared color jitter and crops/rotates the main view. Validation runs every 500 updates, denoised holdout evaluation every 2,000, and checkpointing every 5,000.

For a two-update installation check on one GPU, use a microbatch of one and skip checkpointing and evaluation.

```bash
GPUS=1 BATCH_SIZE=1 bash kpvla/train.sh --smoke-steps 2 \
    num_workers=0 log_every=1 save_every=0 save_final=false eval_every=0 eval_holdout_every=0
```

Set `EGO_FRACTION` to change the human-data scale, for example `EGO_FRACTION=0.1 bash kpvla/train.sh`. On a small example use the default full fraction. Set `GPUS`, `BATCH_SIZE` and `GRADIENT_ACCUMULATION_STEPS` to fit the available hardware. Their product is the effective batch. The single-node launcher uses NCCL Ring and disables shared-memory transport by default. Set `NCCL_ALGO` and `NCCL_SHM_DISABLE` to use your cluster’s communication settings. Additional `key=value` arguments override the recipe. Each run writes its configuration, normalization statistics, metrics and checkpoints under `runs/kpvla/`. To resume, pass `resume=/path/to/checkpoints/step_00005000`.

Edit the family roots, mixture weights and image augmentation in the data recipe. The task file selects the update and evaluation schedule. The backbone and action-head settings live in the base configuration. [Data recipe](configs/data/ego_all_eradh_robocasa_joint_3cam256.yaml) · [Task](configs/task/ego_all_eradh_robocasa_joint_3cam256_1e-4.yaml) · [Model and optimizer](configs/ego_all.yaml)

The released example uses two sources. RoboCasa keeps its 5% sampling probability and the available human sources share the balance. Adding the `eradh` robot family assigns it the reference 20% robot share. Holdout episode IDs are selected reproducibly for the newly exported data. The same split and seed are used by the WAM. To reuse a fixed split, set `data.train.holdout_manifest` to a YAML manifest with `version: 1` and explicit `datasets.<subset>.episodes` lists.

This implementation adapts StarVLA's Qwen-GR00T policy and includes the original source notices. [StarVLA license](LICENSE) · [NVIDIA module license](model/LICENSE-Apache-2.0)
