"""Launch the ego_all trainer with the reference ZeRO communication settings."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from omegaconf import OmegaConf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, required=True)
    parser.add_argument("--zero-stage", type=int, choices=(1, 2), default=1)
    args, overrides = parser.parse_known_args()
    if args.gpus < 1:
        parser.error("--gpus must be positive")
    here = Path(__file__).resolve().parent
    accelerator = OmegaConf.load(here / "accelerate_configs/accelerate_zero1_ds.yaml")
    deepspeed = json.loads((here / "ds_configs/ds_zero1_config.json").read_text())
    deepspeed["zero_optimization"]["stage"] = args.zero_stage
    with TemporaryDirectory(prefix="kpwam-launch-") as directory:
        root = Path(directory)
        (root / "deepspeed.json").write_text(json.dumps(deepspeed))
        accelerator.deepspeed_config.deepspeed_config_file = str(root / "deepspeed.json")
        OmegaConf.save(accelerator, root / "accelerate.yaml")
        command = [
            sys.executable,
            "-m",
            "accelerate.commands.launch",
            "--config_file",
            str(root / "accelerate.yaml"),
            "--num_processes",
            str(args.gpus),
            str(here / "train.py"),
            *overrides,
        ]
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
