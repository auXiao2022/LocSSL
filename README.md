# LocSSL

**Dual-Path Self-Supervised Pretraining for Label-Efficient Camera Relocalization**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.7](https://img.shields.io/badge/PyTorch-2.7-ee4c2c.svg)](https://pytorch.org/)
[![CI](https://github.com/auXiao2022/LocSSL/actions/workflows/ci.yml/badge.svg)](https://github.com/auXiao2022/LocSSL/actions/workflows/ci.yml)
[![Paper: The Visual Computer](https://img.shields.io/badge/Paper-The%20Visual%20Computer-2c5cba.svg)](#citation)
<!-- DOI badge will be added at v1.0.0 release. -->

LocSSL is a label-efficient self-supervised pretraining framework for 6-DoF
camera relocalization. From unlabeled scene images, LocSSL learns a
relocalization-oriented representation by jointly modeling **global semantic
structure** and **local geometric relations** through a dual-path
teacher–student design, then adapts the pretrained encoder to downstream pose
regression with only a small fraction of pose labels.

<p align="center">
  <img src="docs/assets/fig1.png" alt="LocSSL teaser" width="85%">
</p>

## Key features

- **Dual-path SSL pretraining.** A *global semantic path* (visible-token
  alignment + masked-token reconstruction in the teacher feature space) and a
  *local geometric path* (shallow feature alignment + relation-matrix
  consistency) are optimized jointly.
- **EMA teacher.** Stable targets via cosine-scheduled exponential moving
  average from student to teacher.
- **KoLeo regularization.** Encourages a dispersed, non-collapsing embedding
  space.
- **Label-efficient pose head.** A two-layer MLP pose head (translation +
  quaternion) is fine-tuned end-to-end with limited pose supervision.
- **Reference results on three benchmarks.** RIO10, Oxford RobotCar, and
  7-Scenes.

<p align="center">
  <img src="docs/assets/pipe.png" alt="LocSSL pipeline" width="92%">
  <br>
  <em>Dual-path self-supervised pretraining (global + local) followed by
  limited-label pose regression fine-tuning.</em>
</p>

## Repository layout

```
locssl/                 # installable Python package
├── models/             # ViT-S/16 student, EMA teacher, masking, projections, pose head
├── losses/             # global-path, local-path, KoLeo losses
├── data/               # RIO10, Oxford RobotCar, 7-Scenes datasets and transforms
├── engine/             # pretrain / finetune / evaluate entry points
└── utils/              # logging, checkpoints, distributed helpers, seeds
configs/
├── pretrain/           # SSL pretraining configs
└── finetune/           # per-dataset fine-tuning configs
scripts/                # dataset preparation + init-weight downloader
docs/                   # INSTALL, DATA, REPRODUCE, MODEL_ZOO, ALGORITHM, PAPER_TO_CODE, assets/
tests/                  # unit tests for masking / EMA / losses / pose head
paper/                  # manuscript source (LaTeX) for transparency
.github/workflows/      # CI: pytest + ruff on every push
```

## Installation

LocSSL is developed and tested on **NVIDIA RTX 5090 (Blackwell, sm_120)** with
**CUDA 12.8** and **PyTorch 2.7**. See [`docs/INSTALL.md`](docs/INSTALL.md) for
alternative GPUs.

```bash
git clone https://github.com/auXiao2022/LocSSL.git
cd LocSSL

# Recommended: conda environment from the pinned spec.
conda env create -f environment.yml
conda activate locssl

# Install the package in editable mode.
pip install -e ".[dev]"
```

## Data preparation

LocSSL is evaluated on three public benchmarks:

| Dataset           | Domain         | Preparation script                |
|-------------------|----------------|------------------------------------|
| 7-Scenes          | Indoor         | `scripts/prepare_7scenes.py`       |
| RIO10             | Indoor (cross-time) | `scripts/prepare_rio10.py`    |
| Oxford RobotCar   | Outdoor (cross-condition) | `scripts/prepare_robotcar.py` |

Each script writes a canonical layout under `datasets/<name>/` and is
documented in [`docs/DATA.md`](docs/DATA.md). Per-dataset README files
(license terms, download URLs, citation) live under
`datasets/<name>/README.md` after preparation.

## Quick start

### 1. Self-supervised pretraining

```bash
python -m locssl.engine.pretrain \
  --config configs/pretrain/locssl_vits16.yaml \
  --data-root datasets/ \
  --output runs/pretrain_vits16
```

This produces `runs/pretrain_vits16/checkpoint_best.pth` containing the
pretrained ViT-S/16 encoder + projection heads.

### 2. Fine-tuning the pose head

```bash
# RIO10
python -m locssl.engine.finetune \
  --config configs/finetune/rio10.yaml \
  --pretrained runs/pretrain_vits16/checkpoint_best.pth \
  --output runs/finetune_rio10

# 7-Scenes
python -m locssl.engine.finetune \
  --config configs/finetune/7scenes.yaml \
  --pretrained runs/pretrain_vits16/checkpoint_best.pth \
  --output runs/finetune_7scenes

# Oxford RobotCar
python -m locssl.engine.finetune \
  --config configs/finetune/robotcar.yaml \
  --pretrained runs/pretrain_vits16/checkpoint_best.pth \
  --output runs/finetune_robotcar
```

### 3. Evaluation

```bash
python -m locssl.engine.evaluate \
  --config configs/finetune/rio10.yaml \
  --checkpoint runs/finetune_rio10/checkpoint_best.pth \
  --output runs/finetune_rio10/eval.json
```

Reported metrics: median translation error (m), median rotation error
(degrees) and, for RIO10, dense correspondence reprojection consistency
(DCRE). Exact commands that reproduce every table in the manuscript are
documented in [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

## Pretrained models

The initial code release does **not** bundle LocSSL-pretrained checkpoints.
The full training pipeline runs end-to-end in roughly one day on a single
24 GB GPU, and official checkpoints will be added after the independent
validation run completes (see
[`docs/MODEL_ZOO.md`](docs/MODEL_ZOO.md) for the roadmap).

For the SSL pretraining stage, `scripts/download_pretrained_init.py` fetches
the DINO v1 ViT-S/16 weights (83 MB) from the Facebook public CDN as a
standard encoder warm-start:

```bash
python scripts/download_pretrained_init.py --source dino_v1 --verify
```

## Algorithm ↔ code mapping

Every equation and algorithm step in the manuscript is mapped to a specific
function/class in this repository in
[`docs/PAPER_TO_CODE.md`](docs/PAPER_TO_CODE.md), so reviewers and
re-implementers can audit the implementation against the paper. A higher
level narrative of the algorithm, including the pseudocode, is in
[`docs/ALGORITHM.md`](docs/ALGORITHM.md).

## Reproducing the manuscript

End-to-end commands that reproduce every reported number, plus the actual
values we obtained from this codebase, are in
[`docs/REPRODUCE.md`](docs/REPRODUCE.md).

## Tests

```bash
pytest -q
```

Unit tests cover the EMA momentum schedule, masking statistics, KoLeo
gradient sign, loss reduction on synthetic batches, and pose-head shape
invariants.

## Citation

If you find LocSSL useful for your research, please cite our article in
**The Visual Computer**:

```bibtex
@article{xiao2026locssl,
  title   = {LocSSL: Dual-Path Self-Supervised Pretraining for Label-Efficient Camera Relocalization},
  author  = {Xiao, Zhendong and Yin, Jun and Wen, Ziling and Wei, Wu},
  journal = {The Visual Computer},
  year    = {2026},
  publisher = {Springer}
}
```

A machine-readable citation is also available in [`CITATION.cff`](CITATION.cff)
(GitHub will offer a "Cite this repository" button automatically).

## Code & data availability

- **Source code**: <https://github.com/auXiao2022/LocSSL>
- **Pretrained checkpoints**: Hugging Face Hub (linked from `MODEL_ZOO.md` at
  the v1.0.0 release).
- **Archived snapshot with DOI**: Zenodo (DOI link will be added to this
  README and to the manuscript at v1.0.0 release).

## License

This project is released under the [MIT License](LICENSE). Datasets are not
redistributed; please obtain them from the original providers and respect
their respective licenses.

## Acknowledgements

We thank the authors of [DINOv2](https://github.com/facebookresearch/dinov2),
[iBOT](https://github.com/bytedance/ibot), [MAE](https://github.com/facebookresearch/mae),
[timm](https://github.com/huggingface/pytorch-image-models),
the [7-Scenes](https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/)
dataset, the [RIO10](https://waldjohannau.github.io/RIO10/) benchmark, and
the [Oxford RobotCar](https://robotcar-dataset.robots.ox.ac.uk/) dataset for
making their work available.
