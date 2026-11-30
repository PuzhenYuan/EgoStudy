# Preparing EgoStudy episodes

Run these commands in Bash from the repository root on Linux. Each converter writes all demonstrations from the selected task to `dataset/` in LeRobot v2.1 format, with RGB video, camera calibration, hand poses and language annotations. Both trainers read this directory by default. To train on a copy stored elsewhere, set `DATASET_DIR` in your training shell.

## Environment and caption API

```bash
conda create -n egostudy-data python=3.10 -y
conda activate egostudy-data
python -m pip install -r preprocess/requirements.txt 'huggingface-hub[cli]>=0.34,<1'
export RAW_DIR="$PWD/raw"
mkdir -p "$RAW_DIR"
```

Both converters send ordered video frames to a vision API to describe the action and the motion of the main camera. Use an endpoint that accepts multimodal Chat Completions requests and a bearer API key. Enter its base URL, including any version path. If the service requires a model or deployment ID, include `?model=YOUR_MODEL_ID` in the base URL. The converter sends that ID in the request body.

```bash
read -rp 'Caption API base URL: ' CAPTION_BASE_URL
read -rsp 'Caption API key: ' CAPTION_API_KEY && echo
export CAPTION_BASE_URL CAPTION_API_KEY
```

Workers and reruns reuse validated annotations from `dataset/.captions/` when the input images, prompt and API settings match. Both converters use up to 32 processes by default. Each process handles one EgoDex recording or one RoboCasa demonstration at a time. Change `--workers` to fit your machine, or use `--workers 1` for serial conversion.

Use `--caption-workers` to match your API's concurrency limit. EgoDex allows up to 8 requests at once by default. RoboCasa allows one request per active worker, up to 64.

## EgoDex

Apple distributes `basic_pick_place` in training Part 2. Keep the matching `.hdf5` and `.mp4` files together. [Official dataset and terms](https://github.com/apple-aiml-research/ml-egodex)

```bash
curl -fL --retry 3 https://ml-site.cdn-apple.com/datasets/egodex/part2.zip -o "$RAW_DIR/part2.zip"
unzip -q "$RAW_DIR/part2.zip" '*basic_pick_place/*' -d "$RAW_DIR/egodex"
TASK_DIR=$(find "$RAW_DIR/egodex" -type d -name basic_pick_place -print -quit)
python -m preprocess.egodex "$TASK_DIR" --workers 32
```

The converter splits each recording into manipulation segments, captions the action and camera motion, and synchronizes video with the wrist and fingertip poses at 20 Hz. It writes `dataset/egodex_split_lerobot/basic_pick_place/`. To convert another EgoDex task, pass its directory of paired files to the same command.

## RoboCasa GR1

Download the HDF5 demonstrations from NVIDIA and the matching simulator assets. This example uses the can-to-drawer task. [Teleoperation dataset and terms](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-Teleop-Sim) · [Official tabletop asset setup](https://github.com/robocasa/robocasa-gr1-tabletop-tasks)

```bash
TASK=PnPCanToDrawerClose
hf download nvidia/PhysicalAI-Robotics-GR00T-Teleop-Sim --repo-type dataset \
    --include "HDF5/$TASK.hdf5" --local-dir "$RAW_DIR/gr1"
```

Install the simulator and download its tabletop assets.

```bash
mkdir -p "$RAW_DIR/simulator"
git clone https://github.com/ARISE-Initiative/robosuite.git "$RAW_DIR/simulator/robosuite"
git -C "$RAW_DIR/simulator/robosuite" checkout 51cc01785bab80ffeed20da15e67d7dd4140e76a
git clone https://github.com/robocasa/robocasa-gr1-tabletop-tasks.git "$RAW_DIR/simulator/tabletop"
git -C "$RAW_DIR/simulator/tabletop" checkout 4840e671596f93ca03651524b9f72ffb1aadfeff
python -m pip install -e "$RAW_DIR/simulator/robosuite" -e "$RAW_DIR/simulator/tabletop"
(cd "$RAW_DIR/simulator/tabletop" && python robocasa/scripts/download_tabletop_assets.py -y)
```

Convert the demonstrations using the asset directories from that installation. If you have multiple rendering GPUs, add `--gpus 0 1` to distribute workers across those EGL devices.

```bash
export MUJOCO_GL=egl
python -m preprocess.robocasa "$RAW_DIR/gr1/HDF5/$TASK.hdf5" \
    --workers 32 \
    --robocasa "$RAW_DIR/simulator/tabletop/robocasa" \
    --robosuite "$RAW_DIR/simulator/robosuite/robosuite"
```

The converter replays each demonstration in MuJoCo to recover wrist and fingertip poses and render the head and wrist camera views. It uses the scene embedded in the HDF5 file and the simulator assets installed above. If you need URDFs for another tool, download the GR1 descriptions and meshes from Fourier. [GR1 simulator model](https://github.com/ARISE-Initiative/robosuite/tree/51cc01785bab80ffeed20da15e67d7dd4140e76a/robosuite/models/assets/robots/gr1) · [Fourier GR1 URDF models](https://github.com/FFTAI/Wiki-GRx-Models)

For tasks that end by closing a drawer, cabinet or microwave, the converter separates placement and closing using the synchronized head and wrist views. It captions the actions visible in each clip and uses the head view to describe camera motion. It writes the episodes to `dataset/robocasa_gr1_split_lerobot/`. To combine tasks, pass their HDF5 files to the converter in one invocation.

## Adding a dataset

1. Align the main camera video, camera calibration and hand poses at 20 Hz. Include synchronized wrist views when available. Split recordings around complete actions and caption the manipulation and camera motion in each clip.
2. Express the camera, wrists and fingertips in a shared world frame. Record the left hand first, then the right, with each wrist followed by the thumb through the little finger. Mark missing hands with `observation.state.hand_valid`. The EgoDex converter shows how to arrange the poses and camera intrinsics. [EgoDex converter](egodex/convert.py)
3. Have your per-recording converter call `writer.append` for each clip. Open the destination with `new_dataset`, then pass the ordered source list, converter and writer to `convert_sources` to process recordings in parallel. [Episode writer](lerobot.py) · [Process pool](parallel.py)
4. Add the same family name and root directory to `family_roots` in both trainers. The root can point to one dataset or to a directory with one dataset per task. For a new robot family, add its name and automatic sampling share to `AUTO_ROBOT_SHARES` in the [shared episode loader](episodes.py).
5. Set the training mixture in `family_probabilities`. The example samples EgoDex 75% of the time and RoboCasa 25%. For a different mixture, set the shares to sum to one or use `null` for automatic weighting. [VLA data configuration](../vla/configs/data/ego_all_robocasa_joint_3cam256.yaml) · [WAM data configuration](../wam/configs/data/ego_all_robocasa_joint_3cam256.yaml)

In the study, greater diversity of objects, tasks, scenes and hand motions made human-to-robot transfer and scaling trends clearer. The two example converters provide a starting point for building a broader mixture. [EgoStudy paper](https://arxiv.org/abs/2611.30490)
