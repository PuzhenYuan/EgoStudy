# Vision-language-action pretraining

The EgoStudy VLA predicts hand trajectories from camera images, a language instruction and the current hand poses. Training fine-tunes Qwen3-VL-4B-Instruct together with the action head.

Run the commands below from the repository root. The default launch uses eight NVIDIA GPUs on one Linux machine. Prepare EgoDex and RoboCasa under `dataset/` by following the [data preparation guide](../preprocess/README.md).

## Set up the environment

```bash
conda create -n egostudy-vla python=3.10 -y
conda activate egostudy-vla
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r vla/requirements.txt
```

## Download the Qwen checkpoint

```bash
hf download Qwen/Qwen3-VL-4B-Instruct --local-dir weights/Qwen3-VL-4B-Instruct
```

If you already have the checkpoint, set `QWEN_DIR` to its absolute path. [Qwen3-VL-4B-Instruct model card](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)

## Train

Start training with the `ego_all_robocasa_joint_3cam256` configuration. Set `EGO_FRACTION` to the target share of human video duration. Use `1.0` for all available training data, `0.3` for 30%, or `0.01` for 1%. The loader keeps whole episodes, with at least one eligible training episode per human data source.

```bash
EGO_FRACTION=1.0 bash vla/train.sh
```

Training writes checkpoints under `runs/vla/`. [Training configuration](configs/task/ego_all_robocasa_joint_3cam256.yaml)

## Code attribution

The VLA policy adapts starVLA’s Qwen-GR00T implementation. The action head includes code derived from NVIDIA Isaac GR00T in `model/head.py`, `model/action_encoder.py` and `model/dit.py`. The starVLA code is licensed under MIT and the NVIDIA-derived portions under Apache 2.0. [starVLA license](LICENSE) · [Apache 2.0 license](model/LICENSE-Apache-2.0)
