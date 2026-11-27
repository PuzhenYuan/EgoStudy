# Preparing EgoStudy episodes

Run these commands from the repository root on Linux. Each converter writes RGB video, calibrated camera and hand poses, and language annotations in LeRobot v2.1 format under `dataset/`. The examples below process a few source demonstrations. Omit `--limit` to convert the whole selected task. Choose a new output directory when changing an existing conversion.

## Environment and caption model

```bash
conda create -n egostudy-data python=3.10 -y
conda activate egostudy-data
python -m pip install -r preprocess/requirements.txt 'huggingface-hub[cli]>=0.34,<1'
export RAW_DIR="$PWD/raw"
mkdir -p "$RAW_DIR"
```

Choose a vision-language service and export its key in the current shell. On compute nodes with managed outbound access, set the site-provided `HTTPS_PROXY` before launching the converter. The annotator sends timestamped images, asks for the action and main-camera motion, and caches validated responses in `dataset/.captions/`.

For EasyRouter, use the Chat Completions endpoint and a vision-enabled model available to your account. The default model for this provider is `gemini-3-flash-preview`. [EasyRouter quick start](https://docs.easyrouter.io/zh/docs/guide/quick-start) · [Chat Completions API](https://docs.easyrouter.io/zh/docs/api/ai-model/chat/openai/createchatcompletion)

```bash
read -rsp 'Caption API key: ' CAPTION_API_KEY && echo
export CAPTION_API_KEY
export CAPTION_PROVIDER=easyrouter
```

Alternatively, set `CAPTION_PROVIDER=ark` and use an enabled Volcengine Ark vision endpoint. Ark is the default provider and uses the Responses API. Override the provider's model or endpoint with `CAPTION_MODEL` or `CAPTION_BASE_URL` if needed.

For on-device inference, install PyTorch and Transformers in this environment and point `CAPTION_LOCAL_MODEL` at a Qwen3-VL-Instruct checkpoint. This option runs on an NVIDIA GPU and takes precedence over the API settings.

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install transformers==4.57.1 accelerate
hf download Qwen/Qwen3-VL-4B-Instruct --local-dir weights/Qwen3-VL-4B-Instruct
export CAPTION_LOCAL_MODEL="$PWD/weights/Qwen3-VL-4B-Instruct"
```

## EgoDex

Apple distributes `basic_pick_place` in training Part 2. Keep the matching `.hdf5` and `.mp4` files together. [Official dataset and terms](https://github.com/apple-aiml-research/ml-egodex)

```bash
curl -fL --retry 3 https://ml-site.cdn-apple.com/datasets/egodex/part2.zip -o "$RAW_DIR/part2.zip"
unzip -q "$RAW_DIR/part2.zip" '*basic_pick_place/*' -d "$RAW_DIR/egodex"
TASK_DIR=$(find "$RAW_DIR/egodex" -type d -name basic_pick_place -print -quit)
python -m preprocess.egodex "$TASK_DIR" --limit 4
```

The converter asks the VLM to locate manipulation segments and describe the hand, object, outcome and motion of the main camera. It reads camera, wrist and fingertip transforms over each half-open source-frame interval. Position interpolation, rotation SLERP and nearest-frame RGB sampling use the same 20 Hz timeline. Camera intrinsics are scaled from the source video dimensions to 448 × 256. The output is `dataset/egodex_split_lerobot/basic_pick_place/`. To convert another EgoDex task, pass its directory of paired files to the same entry point.

## RoboCasa GR1

Download the HDF5 demonstrations from NVIDIA and the matching simulator assets. This example uses the can-to-drawer task. [Teleoperation dataset and terms](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-Teleop-Sim) · [Official tabletop asset setup](https://github.com/robocasa/robocasa-gr1-tabletop-tasks)

```bash
TASK=PnPCanToDrawerClose
hf download nvidia/PhysicalAI-Robotics-GR00T-Teleop-Sim --repo-type dataset \
    --include "HDF5/$TASK.hdf5" --local-dir "$RAW_DIR/gr1"
mkdir -p "$RAW_DIR/simulator"
git clone https://github.com/ARISE-Initiative/robosuite.git "$RAW_DIR/simulator/robosuite"
git -C "$RAW_DIR/simulator/robosuite" checkout 51cc01785bab80ffeed20da15e67d7dd4140e76a
git clone https://github.com/robocasa/robocasa-gr1-tabletop-tasks.git "$RAW_DIR/simulator/tabletop"
git -C "$RAW_DIR/simulator/tabletop" checkout 4840e671596f93ca03651524b9f72ffb1aadfeff
python -m pip install -e "$RAW_DIR/simulator/robosuite" -e "$RAW_DIR/simulator/tabletop"
(cd "$RAW_DIR/simulator/tabletop" && python robocasa/scripts/download_tabletop_assets.py -y)
export MUJOCO_GL=egl
python -m preprocess.robocasa "$RAW_DIR/gr1/HDF5/$TASK.hdf5" \
    --robocasa "$RAW_DIR/simulator/tabletop/robocasa" \
    --robosuite "$RAW_DIR/simulator/robosuite/robosuite" --limit 2
```

The converter replays the saved MuJoCo states. It uses the scene MJCF embedded in the HDF5 file, robosuite's GR1 body and gripper meshes, and RoboCasa's tabletop assets. It measures wrist and fingertip transforms by forward kinematics and renders a 448 × 256 head view plus two 128 × 128 wrist views. For integrations using a URDF, Fourier distributes the GR1 robot descriptions and meshes in its model repository. [GR1 simulator model](https://github.com/ARISE-Initiative/robosuite/tree/51cc01785bab80ffeed20da15e67d7dd4140e76a/robosuite/models/assets/robots/gr1) · [Fourier GR1 URDF models](https://github.com/FFTAI/Wiki-GRx-Models)

For the six pick-place-and-close tasks the VLM chooses the transition from placement to closing, then captions the two clips separately. The segments cover every source frame exactly once. Other tasks retain the full demonstration. Output goes to `dataset/robocasa_gr1_split_lerobot/`. Pass multiple HDF5 files in one invocation to build one dataset. If a scene references an unavailable background book, the replay can use the reference pipeline's `book_3` mesh when present and records each substitution in the episode metadata. [Asset issue](https://github.com/robocasa/robocasa-gr1-tabletop-tasks/issues/17)

## Adding a dataset

1. Group demonstrations into episodes with time-aligned RGB, camera calibration and metric hand poses. Choose segment boundaries around complete actions. Give each clip its own instruction describing the manipulation and camera motion.
2. Write episodes with `preprocess.lerobot.new_dataset` and `DatasetWriter.append`. Each numeric row and all camera views must refer to the same time. Store the observed camera in `observation.state` as world-from-camera. Express hand poses in the same world frame. Each pose uses XYZ in metres followed by a row-major 3 × 3 rotation. Order the 12 points left then right, each wrist followed by thumb, index, middle, ring and little fingertip. The stored action has 144 values. The trainers transform it into 108 camera-relative wrist and wrist-local fingertip targets.
3. Provide the main video under `observation.images.image`, row-major 3 × 3 intrinsics under `observation.state.camera_intrinsics`, and synchronized wrist views when available. For a missing hand, supply finite placeholder poses and set the corresponding `observation.state.hand_valid` entry to false. Each subset has its own `meta/info.json`, `episodes.jsonl`, `tasks.jsonl`, video directory and episode Parquet files.
4. Add the same family name and root to `family_roots` in each trainer's `configs/data/ego_all*.yaml`. A root may be a single dataset or a directory containing one dataset per task. New human family names get their own normalization statistics. The robot family identifiers are `eradh` and `robocasa`. For another robot embodiment, define its robot domain and mixture weight in both loaders. Inspect a decoded episode and its wrist/finger trajectories before starting a long run.

In the study, greater diversity of objects, tasks, scenes and hand motions made human-to-robot transfer and scaling trends clearer. The two example converters provide a starting point for building a broader mixture. [EgoStudy paper](https://arxiv.org/abs/2611.30490)
