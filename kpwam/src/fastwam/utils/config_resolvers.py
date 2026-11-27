from omegaconf import OmegaConf

from fastwam.datasets.lerobot.episode_scale import scale_tag
from fastwam.datasets.lerobot.family_keypoint_dataset import discover_family_datasets


def register_default_resolvers():
    OmegaConf.register_new_resolver("family_datasets", discover_family_datasets, replace=True)
    OmegaConf.register_new_resolver("egodex_scale_tag", scale_tag, replace=True)
