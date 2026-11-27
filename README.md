# EgoStudy: How Does Scaling Egocentric Data Affect VLA and WAM Pretraining?

[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://puzhenyuan.github.io/EgoStudy-website/) [![arXiv 2611.30490](assets/arxiv.svg)](https://arxiv.org/abs/2611.30490)

![EgoStudy teaser showing the human-to-robot transfer study and scaling results](assets/teaser.png)

EgoStudy studies how the scale and diversity of first-person human demonstrations affect dexterous robot learning. Both models predict wrist motion and fingertip poses in the same 108-dimensional action space. The released example pairs human pick-and-place recordings from EgoDex with simulated Fourier GR1 demonstrations from RoboCasa.

## Code

| Directory | Contents | Start here |
| --- | --- | --- |
| [preprocess](preprocess/) | Convert raw demonstrations to calibrated, captioned, 20 Hz LeRobot episodes. | [Download data and convert a task](preprocess/README.md) |
| [kpvla](kpvla/) | Pretrain a Qwen3-VL model with a GR00T-style flow-matching action head. | [Install, download weights and train](kpvla/README.md) |
| [kpwam](kpwam/) | Pretrain a Wan image-to-video model jointly on future video and actions. | [Install, download weights and train](kpwam/README.md) |

```text
EgoStudy/
├── preprocess/      # EgoDex and RoboCasa GR1 converters
├── kpvla/           # Vision-language-action pretraining
├── kpwam/           # World-action pretraining
├── dataset/         # Created by the converters
├── weights/         # Downloaded backbone weights
└── runs/            # Training outputs and checkpoints
```

Start with the converters, then follow either training guide. The two trainers use the same episode layout, evaluation splits and normalization statistics. The example includes two data sources. The paper's full mixture also includes additional egocentric sources and real robot demonstrations. [Adding a dataset](preprocess/README.md#adding-a-dataset)

## License

Original EgoStudy code is released under the MIT license. Adapted training components retain their upstream notices. [EgoStudy](LICENSE) · [StarVLA](kpvla/LICENSE) · [NVIDIA GR00T modules](kpvla/model/LICENSE-Apache-2.0) · [Fast-WAM](kpwam/LICENSE)

## Citation

```bibtex
@article{yuan2026egostudy,
  title={{EgoStudy}: How Does Scaling Egocentric Data Affect {VLA} and {WAM} Pretraining?},
  author={Yuan, Puzhen and Guo, Yanjiang and Liu, Yichen and Zhu, Xiang and
          Lu, Qingzhou and Liu, Chenxin and Ban, Tun and Yan, Haodong and
          Zhong, Zhide and Chen, Jianyu},
  journal={arXiv preprint arXiv:2611.30490},
  year={2026},
  url={https://arxiv.org/abs/2611.30490}
}
```
