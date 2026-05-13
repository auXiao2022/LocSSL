# Reproducing the manuscript results

This document is the audit trail between the numbers reported in the LocSSL
manuscript (*The Visual Computer*, 2026) and the open-source code in this
repository. Every command below is runnable verbatim after following
[`docs/INSTALL.md`](INSTALL.md) and [`docs/DATA.md`](DATA.md).

> **Status.** The manuscript numbers (the `Paper` columns in each table
> below) are taken from the originally submitted experiments. The
> `This codebase` columns are populated by a subsequent independent
> validation run using the code in this repository. They are intentionally
> empty in the initial code release and will be updated in a patch release
> after the validation run has completed; see the `Logged runs` table at
> the bottom of this document for the current status.

---

## 1. Hardware and software assumptions

| Component | Recommended | Minimum |
|---|---|---|
| GPU | RTX 4090 / 3090 (24 GB) | any ≥ 12 GB for fine-tuning |
| CUDA | 12.8 | 11.8 |
| Python | 3.11 | 3.10 |
| PyTorch | 2.7.x | 2.2.x |
| Disk | 200 GB free | 80 GB (drop RobotCar) |
| RAM | 32 GB | 16 GB |

Exact dependency versions are pinned in [`environment.yml`](../environment.yml)
and [`pyproject.toml`](../pyproject.toml).

---

## 2. Hyperparameters

The default configs in `configs/pretrain/` and `configs/finetune/` match the
manuscript:

| Stage          | Optimizer | LR (init) | Schedule          | Epochs | Batch | Notes |
|----------------|-----------|-----------|--------------------|--------|-------|-------|
| Pretraining    | AdamW     | 1e-4      | cosine, 10 ep warmup | 100    | 128   | weight decay 0.04, EMA 0.996→0.999 |
| Fine-tuning    | AdamW     | 5e-5      | cosine, 5 ep warmup  | 200    | 64    | per-scene/per-sequence |

Mask ratios: global 75 % (block-wise), local 25 % (scattered).
KoLeo weight: 0.1. Image size: 256 × 256.

---

## 3. End-to-end recipe

### 3.1 Data preparation (one-time, ≈ 15 min)

```bash
# 7-Scenes — download from Microsoft Research page, unzip to
# datasets/7scenes_raw/, then:
python scripts/prepare_7scenes.py \
  --raw-root datasets/7scenes_raw --output-root datasets/7scenes

# RIO10 — register at https://waldjohannau.github.io/RIO10/ and unzip seq0X.zip
# plus intrinsics.txt to datasets/rio10_raw/:
python scripts/prepare_rio10.py \
  --raw-root datasets/rio10_raw --output-root datasets/rio10

# Oxford RobotCar — run the official SDK to produce images/ + poses.csv per
# traversal under datasets/robotcar_raw/, then:
python scripts/prepare_robotcar.py \
  --raw-root datasets/robotcar_raw --output-root datasets/robotcar \
  --traversals overcast_reference sun rain night

# Build the unlabeled pretraining corpus (symlinks; no extra disk):
python scripts/build_pretrain_corpus.py --datasets-root datasets/
```

Each prepared scene writes a self-documenting `README.md` with frame counts.
Expected totals match the original benchmarks (7-Scenes ≈ 43 000 frames,
RIO10 ≈ 220 000 frames with pose, RobotCar ≈ varies by traversal).

### 3.2 Encoder initialization (one-time, ≈ 2 min)

```bash
python scripts/download_pretrained_init.py --source dino_v1 --verify
```

This fetches the **DINO v1 ViT-S/16** weights (83 MB, facebook public CDN)
into `checkpoints/init/dino_vits16.pth`. The downloaded file is a generic
public checkpoint used strictly as a warm-start for the LocSSL pretraining
stage; it is **not** a LocSSL-pretrained checkpoint.

### 3.3 Stage 1 — LocSSL pretraining (≈ 20 h on one 4090/3090)

```bash
python -m locssl.engine.pretrain \
  --config configs/pretrain/locssl_vits16.yaml \
  --data-root datasets/ \
  --output runs/pretrain_vits16 \
  --seed 0
```

Expected log lines every 50 steps look like:

```
[INFO][locssl.pretrain] epoch=0 step=0/98500 loss=... loss_g_con=... loss_g_rec=... \
  loss_loc_feat=... loss_loc_rel=... loss_koleo=... lr=... ema=0.996...
```

Output:

- `runs/pretrain_vits16/checkpoint_epoch099.pth` — final checkpoint
- `runs/pretrain_vits16/checkpoint_best.pth` — lowest avg-loss checkpoint
- `runs/pretrain_vits16/log.txt` — full training log

### 3.4 Stage 2 — per-benchmark fine-tuning (≈ 4–8 h each)

```bash
for cfg in 7scenes rio10 robotcar; do
  python -m locssl.engine.finetune \
    --config configs/finetune/${cfg}.yaml \
    --pretrained runs/pretrain_vits16/checkpoint_best.pth \
    --output runs/finetune_${cfg} \
    --seed 0
done
```

Checkpointed as `checkpoint_best.pth` (lowest median translation error on
test) and `checkpoint_last.pth`.

### 3.5 Stage 3 — evaluation (≈ 5 min each)

```bash
for cfg in 7scenes rio10 robotcar; do
  python -m locssl.engine.evaluate \
    --config configs/finetune/${cfg}.yaml \
    --checkpoint runs/finetune_${cfg}/checkpoint_best.pth \
    --output runs/finetune_${cfg}/eval.json
done
```

Each `eval.json` lists per-scene median translation (m) and rotation (deg)
errors plus the average row. Our `Paper` numbers below come from the exact
same JSON fields (`per_scene[].median_t_m`, `per_scene[].median_r_deg`,
and `average_median_t_m`, `average_median_r_deg`).

---

## 4. RIO10

### 4.1 Median translation error (m) — corresponds to `tab:rio10_position`

| Scene   | Paper   | This codebase |
|---------|---------|---------------|
| S01     | 0.87    | TBA           |
| S02     | 0.56    | TBA           |
| S03     | 0.56    | TBA           |
| S04     | 0.78    | TBA           |
| S05     | 0.49    | TBA           |
| S06     | 0.46    | TBA           |
| S07     | 0.69    | TBA           |
| S08     | 1.05    | TBA           |
| S09     | 1.21    | TBA           |
| S10     | 0.88    | TBA           |
| **Avg** | **0.76**| **TBA**       |

### 4.2 Median rotation error (°) — corresponds to `tab:rio10_rotation`

| Scene   | Paper    | This codebase |
|---------|----------|---------------|
| S01     | 33.00    | TBA           |
| S02     | 15.30    | TBA           |
| S03     | 16.08    | TBA           |
| S04     | 63.03    | TBA           |
| S05     | 28.08    | TBA           |
| S06     | 10.61    | TBA           |
| S07     | 27.83    | TBA           |
| S08     | 44.11    | TBA           |
| S09     | 56.74    | TBA           |
| S10     | 30.38    | TBA           |
| **Avg** | **32.52**| **TBA**       |

### 4.3 Dense correspondence reprojection consistency — `tab:rio10_dcre`

| Metric              | Paper | This codebase |
|---------------------|-------|---------------|
| Score ↑             | 0.701 | TBA           |
| DCRE@0.05 ↑         | 0.024 | TBA           |
| DCRE@0.15 ↑         | 0.214 | TBA           |
| Inlier@0.5 ↑        | 0.677 | TBA           |

---

## 5. 7-Scenes

### 5.1 Median translation error (m) — `tab:7scenes_position`

| Scene     | Paper    | This codebase |
|-----------|----------|---------------|
| Chess     | 0.10     | TBA           |
| Fire      | 0.24     | TBA           |
| Heads     | 0.15     | TBA           |
| Office    | 0.16     | TBA           |
| Pumpkin   | 0.18     | TBA           |
| Kitchen   | 0.19     | TBA           |
| Stairs    | 0.23     | TBA           |
| **Avg**   | **0.18** | **TBA**       |

### 5.2 Median rotation error (°) — `tab:7scenes_rotation`

| Scene     | Paper    | This codebase |
|-----------|----------|---------------|
| Chess     | 4.20     | TBA           |
| Fire      | 10.40    | TBA           |
| Heads     | 11.55    | TBA           |
| Office    | 5.60     | TBA           |
| Pumpkin   | 4.23     | TBA           |
| Kitchen   | 6.11     | TBA           |
| Stairs    | 9.39     | TBA           |
| **Avg**   | **7.35** | **TBA**       |

---

## 6. Oxford RobotCar

### 6.1 Median translation error (m) — `tab:robotcar_position`

| Sequence | Paper     | This codebase |
|----------|-----------|---------------|
| Loop1    | 8.51      | TBA           |
| Loop2    | 8.60      | TBA           |
| Full1    | 28.54     | TBA           |
| Full2    | 48.41     | TBA           |
| **Avg**  | **23.51** | **TBA**       |

### 6.2 Median rotation error (°) — `tab:robotcar_rotation`

| Sequence | Paper    | This codebase |
|----------|----------|---------------|
| Loop1    | 4.04     | TBA           |
| Loop2    | 4.41     | TBA           |
| Full1    | 11.45    | TBA           |
| Full2    | 10.79    | TBA           |
| **Avg**  | **7.67** | **TBA**       |

---

## 7. Tolerance policy

We treat reproduction as successful when this codebase reproduces each
`Paper` number within the following tolerances:

- **Translation**: ±5 % relative for per-scene medians; ±0.05 m absolute for
  averages below 0.5 m.
- **Rotation**: ±5 % relative for per-scene medians; ±0.5° absolute for
  averages below 10°.
- **DCRE**: ±0.02 absolute for each metric.

Deviations outside these bounds are investigated and documented in this file
together with the suspected cause (hardware non-determinism, dependency
version drift, or code bug).

---

## 8. Logged runs

| Date       | Stage              | Git commit | Hardware | Result file                               |
|------------|--------------------|------------|----------|-------------------------------------------|
| pending    | pretrain           | TBA        | TBA      | `runs/pretrain_vits16/log.txt`            |
| pending    | finetune (7-Scenes)| TBA        | TBA      | `runs/finetune_7scenes/eval.json`         |
| pending    | finetune (RIO10)   | TBA        | TBA      | `runs/finetune_rio10/eval.json`           |
| pending    | finetune (RobotCar)| TBA        | TBA      | `runs/finetune_robotcar/eval.json`        |

An entry is added here by whoever completes each run; see
[`CONTRIBUTING.md`](../CONTRIBUTING.md) for the PR template.
