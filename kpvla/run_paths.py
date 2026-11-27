from datetime import datetime
from pathlib import Path
import re


def append_name_suffix(value):
    if value and not re.fullmatch(r"[a-zA-Z0-9_.-]+", value):
        raise ValueError("APPEND_NAME may contain only letters, digits, _, - and .")
    return f"_{value}" if value else ""


def create_run_directory(output_root, experiment_name, now=None, append_name=""):
    """Use local server time, with an atomic suffix on same-second collisions."""
    stamp = (now or datetime.now()).strftime("%Y-%m-%d_%H-%M-%S") + append_name_suffix(append_name)
    parent = Path(output_root) / experiment_name
    parent.mkdir(parents=True, exist_ok=True)
    number = 0
    while True:
        output = parent / (stamp if number == 0 else f"{stamp}_{number:03d}")
        try:
            output.mkdir()
            return output
        except FileExistsError:
            number += 1


def create_run_identity(output_root, experiment_name, append_name="", now=None):
    display_name = experiment_name + append_name_suffix(append_name)
    output = create_run_directory(output_root, experiment_name, now, append_name)
    return [display_name, str(output)]
