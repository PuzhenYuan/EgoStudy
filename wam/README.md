# World-action pretraining

The EgoStudy WAM learns to predict future video and hand trajectories from an initial observation and a language instruction. Training updates the Wan2.1-I2V-14B-480P video transformer and the action expert together.

Run the commands below from the repository root. The default launch uses eight NVIDIA GPUs on one Linux machine with `flock` installed. Prepare EgoDex and RoboCasa under `dataset/` by following the [data preparation guide](../preprocess/README.md).

## Set up the environment

```bash
conda create -n egostudy-wam python=3.10 -y
conda activate egostudy-wam
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e wam
```

## Download the Wan checkpoint

```bash
hf download Wan-AI/Wan2.1-I2V-14B-480P --local-dir weights/Wan2.1-I2V-14B-480P
```

If you already have the checkpoint, set `WAN21_DIR` to its absolute path. [Wan2.1-I2V-14B-480P model card](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P)

## Train

Start joint training with the `ego_all_robocasa_joint_3cam256` configuration. Set `EGO_FRACTION` to the target share of human video duration. Use `1.0` for all available training data, `0.3` for 30%, or `0.01` for 1%. The loader keeps whole episodes, with at least one eligible training episode per human data source.

```bash
EGO_FRACTION=1.0 bash wam/train.sh
```

On first launch, the script initializes the action expert from the Wan checkpoint and encodes the dataset captions. Training writes checkpoints under `runs/wam/`. [Training configuration](configs/task/ego_all_robocasa_joint_3cam256.yaml)
