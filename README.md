# LocSSL: Dual-Path Self-Supervised Pretraining for Label-Efficient Camera Relocalization

Official implementation associated with the manuscript
*"LocSSL: Dual-Path Self-Supervised Pretraining for Label-Efficient Camera Relocalization"*,
submitted to **The Visual Computer**.

If you use this code or find it helpful for your research, please cite the corresponding manuscript.

**Authors**

- Zhendong Xiao¹
- Jun Yin¹
- Ziling Wen¹
- Wu Wei¹\*

¹ South China University of Technology &nbsp;&nbsp;·&nbsp;&nbsp; \* Corresponding author

<p align="center">
  <img src="fig1.png" alt="LocSSL teaser" width="90%">
</p>

## Overview

Camera relocalization estimates the 6-DoF pose of a query image in a known scene and is a core task for AR/VR, robotics and autonomous navigation. Existing methods rely heavily on dense pose annotations, while generic self-supervised learning fails to preserve geometric cues critical for localization.

**LocSSL** is a dual-path self-supervised pretraining framework that unifies global semantic structure and local geometric relations into a single backbone tailored for camera relocalization:

- **Global path** — captures scene layout via structured masking and teacher-guided alignment.
- **Local path** — preserves fine-grained geometry through shallow feature alignment and relation-matrix alignment.

Trained without pose labels, LocSSL features serve as a label-efficient encoder for downstream relocalization pipelines. Under limited labels, LocSSL reduces average translation error to **0.76 m on RIO10** and **0.18 m on 7-Scenes**, outperforming state-of-the-art baselines.

<p align="center">
  <img src="pipe.png" alt="LocSSL pipeline" width="90%">
  <br>
  <em>Overview of the LocSSL pipeline: dual-path self-supervised pretraining (global + local) followed by downstream relocalization.</em>
</p>

## News

- TODO: Code release for The Visual Computer submission.
- TODO: Pretrained LocSSL encoder weights on Hugging Face Hub.
- TODO: Zenodo DOI for code + pretrained weights snapshot.

## Installation

LocSSL is developed and tested on the **NVIDIA RTX 5090 (Blackwell, sm_120)**. The following toolchain is recommended:

- **GPU**: NVIDIA RTX 5090 (or any sm_120 Blackwell card)
- **CUDA**: 12.8
- **PyTorch**: ≥ 2.7 (cu128 wheels)
- **Python**: ≥ 3.10

Example environment (exact versions will be pinned at camera-ready release):

```bash
# TODO: finalize environment for RTX 5090 / CUDA 12.8
conda create -n locssl python=3.10 -y
conda activate locssl

# TODO: pin torch / torchvision versions
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

pip install -r requirements.txt

# Manually fetch the two upstream submodules
mkdir -p submodules
git clone https://github.com/nerfstudio-project/gsplat.git submodules/gsplat
git clone https://github.com/facebookresearch/Mask2Former.git submodules/Mask2Former

# Build CUDA extensions
pip install ./simple-knn
pip install submodules/gsplat  # TODO: verify gsplat build for sm_120
```

> Note: the exact package versions that reproduce the manuscript results will be frozen and published together with the camera-ready code release.

## Data Preparation

LocSSL is evaluated on two public camera relocalization benchmarks:

- [Microsoft 7-Scenes](https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/)
- [RIO10](https://waldjohannau.github.io/RIO10/)

Expected folder layout:

```
datasets/
├── 7scenes/
│   ├── chess/
│   ├── fire/
│   ├── heads/
│   ├── office/
│   ├── pumpkin/
│   ├── redkitchen/
│   └── stairs/
└── rio10/
    ├── scene01/
    ├── scene02/
    └── ...
```

Detailed preprocessing scripts (image lists, train/val/test splits, intrinsics conversion) will be released together with the camera-ready code.

## Running LocSSL

### 1. Self-Supervised Pretraining

LocSSL pretrains a unified encoder via two complementary objectives:
the **global path** with structured masking and teacher-guided alignment, and
the **local path** with shallow feature and relation-matrix alignment.

```bash
# TODO: command for dual-path pretraining
python pretrain.py \
  --config configs/locssl_pretrain.yaml \
  --data datasets/<pretrain_corpus> \
  --output checkpoints/locssl_pretrain
```

Outputs:

- `checkpoints/locssl_pretrain/encoder.pth` — backbone weights consumable by the downstream relocalization pipeline.

### 2. Downstream Relocalization

LocSSL features are plugged into a Feature Gaussian relocalization pipeline (this repository) as a drop-in dense-feature encoder.

```bash
# TODO: train the downstream Feature Gaussian scene with LocSSL features
bash scripts/train_7scenes_locssl.sh

# TODO: train on RIO10
bash scripts/train_rio10_locssl.sh
```

### Evaluation

```bash
# TODO: evaluate on 7-Scenes
bash scripts/evaluate_7scenes_locssl.sh

# TODO: evaluate on RIO10
bash scripts/evaluate_rio10_locssl.sh
```

Reported metrics: median translation / rotation error per scene and overall average, following the protocols used in prior 7-Scenes and RIO10 benchmarks.

## Pretrained Models

We will release the following checkpoints together with the camera-ready code:

- LocSSL pretrained encoder (single unified backbone).
- Per-scene Feature Gaussian + scene-specific detector for 7-Scenes (7 scenes) and RIO10 (10 scenes).

Hosting plan (TODO):

- Encoder + per-scene checkpoints on **Hugging Face Hub**.
- Mirror snapshot with DOI on **Zenodo**.

## Citation

If you find LocSSL useful for your research, please cite:

```bibtex
@article{xiao2025locssl,
  title   = {LocSSL: Dual-Path Self-Supervised Pretraining for Label-Efficient Camera Relocalization},
  author  = {Xiao, Zhendong and Wen, Ziling and Yin, Jun and Wei, Wu},
  journal = {The Visual Computer (under review)},
  year    = {2025}
}
```

