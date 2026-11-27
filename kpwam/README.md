# World-action pretraining

The baseline couples the native Wan2.1-I2V-14B-480P video backbone to a 40-layer action expert. The model learns to predict video latents and 32 future 108-dimensional actions from the initial view, instruction and geometric state. Start the following commands from the repository root. [Fast-WAM](https://github.com/yuantianyuan01/FastWAM) · [EgoStudy architecture](https://arxiv.org/html/2611.30490v1)

## Install and download

Use a dedicated Python 3.10 environment on Linux with NVIDIA GPUs, a compatible CUDA driver and the system `flock` command.

```bash
conda create -n egostudy-wam python=3.10 -y
conda activate egostudy-wam
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e kpwam
hf download Wan-AI/Wan2.1-I2V-14B-480P --local-dir weights/Wan2.1-I2V-14B-480P \
    --include 'config.json' 'diffusion_pytorch_model*.safetensors' 'google/umt5-xxl/*' \
    'Wan2.1_VAE.pth' 'models_t5_umt5-xxl-enc-bf16.pth' 'models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth'
```

Use the native checkpoint layout. The loader reads the DiT safetensor shards, Wan VAE, CLIP visual encoder, UMT5 text encoder and tokenizer. Set `WAN21_DIR` to reuse a local download. On first launch, the script initializes the action transformer by interpolating compatible video-transformer weights on the CPU. It writes the result under `weights/`; point `ACTION_INIT` to an existing compatible initialization to reuse it. Allow host memory for the video backbone and interpolation buffers. [Official Wan checkpoint](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P)

## Prepare the data

Follow the conversion guide to produce `dataset/egodex_split_lerobot/<task>/` and `dataset/robocasa_gr1_split_lerobot/`. Each subset needs at least two exported episodes for training and validation. A 448 × 256 main view and the available wrist views form a 576 × 256 canvas. The loader constructs 32 action targets and nine RGB observations per window. Set `DATASET_DIR` to move the dataset tree. [Download and convert the raw demonstrations](../preprocess/README.md)

## Pretrain

```bash
bash kpwam/train.sh
```

The launcher first builds or reuses the action initialization, encodes unique captions with UMT5 into `dataset/.text/`, and fits or reuses the per-family normalization in `dataset/.stats/`. Training starts after these inputs are ready.

The default launch uses 8 GPUs, microbatch 3 per GPU, and 8 accumulation steps. This gives the same effective batch of 192 as the VLA. The recipe uses BF16 and ZeRO-1. It runs 20,000 AdamW updates with learning rate `1e-4`, 1,000 warmup updates, cosine decay to `1e-6`, weight decay 0.01 and gradient clipping at 1. Video and action flow-matching losses each have weight 1. Action gradients update the video expert. Validation runs every 500 updates, denoised holdout evaluation every 2,000, and checkpointing every 5,000.

For a smaller-memory installation check, reduce the microbatch, shard gradients with ZeRO-2, and enable activation checkpointing.

```bash
GPUS=8 BATCH_SIZE=1 GRADIENT_ACCUMULATION_STEPS=1 ZERO_STAGE=2 \
    bash kpwam/train.sh max_steps=2 num_workers=0 log_every=1 \
    model.mot_checkpoint_mixed_attn=true save_every=0 eval_every=0 eval_holdout_every=0
```

Set `EGO_FRACTION` to change the human-data scale. Keep the default full fraction for a small example. Set `GPUS`, `BATCH_SIZE` and `GRADIENT_ACCUMULATION_STEPS` to fit your hardware. The single-node launcher uses NCCL Ring, socket network transport and blocking collective waits during the baseline run. Shared-memory transport is disabled. These settings completed the large ZeRO broadcasts in the installation check. Cluster-specific values of `NCCL_ALGO`, `NCCL_NET`, `NCCL_SHM_DISABLE` and `TORCH_NCCL_BLOCKING_WAIT` take precedence. Pass Hydra `key=value` overrides after the script name. Each run writes its resolved config, normalization bundle and checkpoints under `runs/kpwam/`. Set `OUTPUT_DIR` to choose a run directory. To resume optimizer and scheduler state, pass `resume=/path/to/checkpoints/state/step_005000` using the actual state directory printed by the trainer.

The data recipe defines the family roots, mixing weights and view layout. The task config selects the shared optimization and evaluation schedule. The backbone descriptor defines the video and action experts. [Data recipe](configs/data/ego_all_eradh_robocasa_joint_3cam256.yaml) · [Task](configs/task/ego_all_eradh_robocasa_joint_3cam256_1e-4.yaml) · [Backbone](configs/model/wan21.yaml)

With the example data, RoboCasa keeps a 5% sampling probability and the available human sources share the balance. Adding the `eradh` robot family restores its 20% share. To reproduce a fixed evaluation pool, supply the same explicit episode-ID manifest in `data.train.holdout_manifest` for both trainers. [Adding a dataset](../preprocess/README.md#adding-a-dataset)

This implementation adapts Fast-WAM's video/action experts, joint training loop and evaluation. [Fast-WAM license](LICENSE)
