# World-action pretraining

The EgoStudy WAM learns to predict future video and hand trajectories from an initial observation and a language instruction. Training updates the Wan2.1-I2V-14B-480P video transformer and the action expert together.

Run the commands below from the repository root. The default launch uses eight NVIDIA GPUs on one Linux machine with `flock` installed. Prepare EgoDex and RoboCasa under `dataset/` by following the [data preparation guide](../preprocess/README.md).

## Set up the environment

```bash
conda create -n egostudy-wam python=3.10 -y
conda activate egostudy-wam
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e kpwam
```

## Download the Wan checkpoint

```bash
hf download Wan-AI/Wan2.1-I2V-14B-480P --local-dir weights/Wan2.1-I2V-14B-480P
```

If you already have the checkpoint, set `WAN21_DIR` to its absolute path. [Wan2.1-I2V-14B-480P model card](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P)

## Train

Start joint training with the default `ego_all` configuration. On first launch, the script initializes the action expert from the Wan checkpoint and encodes the dataset captions before training starts.

```bash
bash kpwam/train.sh
```

Training writes checkpoints under `runs/kpwam/`. [Training configuration](configs/task/ego_all_eradh_robocasa_joint_3cam256_1e-4.yaml)
