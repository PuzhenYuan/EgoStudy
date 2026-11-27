# EgoStudy: How Does Scaling Egocentric Data Affect VLA and WAM Pretraining?

[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://puzhenyuan.github.io/EgoStudy-website/) [![arXiv 2611.30490](assets/arxiv.svg)](https://arxiv.org/abs/2611.30490)

![EgoStudy teaser showing the human-to-robot transfer study and scaling results](assets/teaser.png)

EgoStudy studies how the scale of ego-centric human demonstrations affect dexterous robot foundation model pretraining, including three main questions:

- Which data processing and pretraining choices most effectively exploit egocentric data?
- Which components of robot action prediction benefit most from scaling these data?
- How do egocentric scaling effects differ between VLAs and WAMs?

The released pretraining example pairs human pick-and-place recordings from EgoDex with simulated Fourier GR1 demonstrations from RoboCasa.

## Code

| Directory | Contents | Start here |
| --- | --- | --- |
| [preprocess](preprocess/) | Convert raw demonstrations to calibrated, captioned, 20 Hz LeRobot episodes. | [Install, download data, split and caption episodes](preprocess/README.md) |
| [vla](vla/) | Pretrain a Qwen3-VL model with a flow-matching action head. | [Install, download weights and train](vla/README.md) |
| [wam](wam/) | Pretrain a Wan image-to-video model jointly on future video and actions. | [Install, download weights and train](wam/README.md) |

```text
EgoStudy/
├── preprocess/      # Shared captioning and LeRobot utilities
│   ├── egodex/      # EgoDex converter
│   └── robocasa/    # RoboCasa GR1 converter
├── vla/             # Vision-language-action pretraining
├── wam/             # World-action pretraining
├── dataset/         # Created by the converters
├── weights/         # Downloaded backbone weights
└── runs/            # Training outputs and checkpoints
```

Please start with the converters, then follow either training guide. The two trainers use the same episode layout, evaluation splits and normalization statistics. The example includes two data sources. The paper's full mixture also includes additional egocentric sources and real robot demonstrations.

Some of the datasets used in our study are difficult to redistribute, so this release includes our main training code and the preprocessing scripts for EgoDex and RoboCasa. To see clearer human-to-robot transfer effects or reproduce results reported in other papers, use a similar pipeline to prepare additional datasets with hand pose annotations across a range of tasks and scenes. (Data diversity and alignment really matters!) [Adding a dataset](preprocess/README.md#adding-a-dataset)

## Acknowledgement

We thank the [FastWAM](https://github.com/yuantianyuan01/FastWAM) and [starVLA](https://github.com/starVLA/starVLA) teams for open-sourcing their training code.

## Citation

If you find our work helpful, please leave us a star and cite our paper. Thank you!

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
