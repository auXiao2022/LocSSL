# Data preparation

LocSSL is evaluated on three publicly available camera relocalization
benchmarks. We do **not** redistribute any image data. Please obtain each
dataset from its original provider and respect the corresponding license.

After running the preparation scripts below, your `datasets/` directory
should look like this:

```
datasets/
├── 7scenes/
│   ├── README.md
│   ├── chess/{rgb/, poses.npz, intrinsics.json}
│   ├── fire/...
│   └── ...
├── rio10/
│   ├── README.md
│   ├── scene01/{rgb/, poses.npz, intrinsics.json, splits/{train,val,test}.txt}
│   └── ...
└── robotcar/
    ├── README.md
    ├── overcast/...
    └── ...
```

Each scene/sequence directory contains:

- `rgb/` &mdash; undistorted RGB frames (`*.png` or `*.jpg`).
- `poses.npz` &mdash; per-frame 4×4 camera-to-world matrices keyed by image stem.
- `intrinsics.json` &mdash; per-frame or per-scene intrinsics (focal lengths, principal point, image size).
- `splits/{train,val,test}.txt` &mdash; image stems for each split.

## 7-Scenes

- **Source**: <https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/>
- **License**: Microsoft Research License (research only).
- **Splits**: official train/test split shipped with the dataset.

```bash
# 1. Download and unzip each scene under datasets/7scenes_raw/
# 2. Run preparation:
python scripts/prepare_7scenes.py \
  --raw-root datasets/7scenes_raw \
  --output-root datasets/7scenes
```

## RIO10

- **Source**: <https://waldjohannau.github.io/RIO10/>
- **License**: research-only, registration required.
- **Splits**: train/val/test follow the RIO10 benchmark protocol.

```bash
# 1. Register for RIO10 and download scene01..scene10 to datasets/rio10_raw/
# 2. Run preparation:
python scripts/prepare_rio10.py \
  --raw-root datasets/rio10_raw \
  --output-root datasets/rio10
```

## Oxford RobotCar

- **Source**: <https://robotcar-dataset.robots.ox.ac.uk/>
- **License**: Creative Commons Attribution-NonCommercial-ShareAlike 4.0
  International. Cite the original paper.
- **Splits**: we follow the AtLoc protocol; see `docs/REPRODUCE.md` for the
  list of training and test traversals.

```bash
# 1. Download the centre camera images and INS data for the selected
#    traversals to datasets/robotcar_raw/.
# 2. (Optional) install the RobotCar SDK helpers:
pip install -e ".[robotcar]"
# 3. Run preparation:
python scripts/prepare_robotcar.py \
  --raw-root datasets/robotcar_raw \
  --output-root datasets/robotcar
```

## Pretraining corpus

The SSL pretraining stage uses the **union of unlabeled training images**
across the three datasets. The default config
(`configs/pretrain/locssl_vits16.yaml`) lists the relative paths that the
preparation scripts produce.
