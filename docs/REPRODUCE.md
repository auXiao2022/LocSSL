# Reproducing the manuscript results

This document is the audit trail between the numbers reported in the LocSSL
manuscript (*The Visual Computer*) and the open-source code in this
repository. Every command below should be runnable verbatim after following
[`docs/INSTALL.md`](INSTALL.md) and [`docs/DATA.md`](DATA.md).

> **Status.** Reproduction runs are tracked in this file. Each row notes
> the commit hash, hardware, and the resulting numbers. Numbers from the
> camera-ready manuscript are filled in once the v1.0.0 reproduction runs
> on RTX 5090 are completed and archived on Zenodo.

## Hyperparameters

The default configs match the paper:

| Stage          | Optimizer | LR (init) | Schedule          | Epochs | Batch | Notes |
|----------------|-----------|-----------|--------------------|--------|-------|-------|
| Pretraining    | AdamW     | 1e-4      | cosine, 10 ep warmup | 100    | 128   | weight decay 0.04, EMA 0.996→0.999 |
| Fine-tuning    | AdamW     | 5e-5      | cosine             | 200    | 64    | per-scene/per-sequence |

Mask ratios: global 75%, local 25%. KoLeo weight: 0.1. Image size: 256×256.

## End-to-end recipe

```bash
# 1. Pretrain ViT-S/16 once on the union pretraining corpus.
python -m locssl.engine.pretrain \
  --config configs/pretrain/locssl_vits16.yaml \
  --data-root datasets/ \
  --output runs/pretrain_vits16 \
  --seed 0

# 2. Fine-tune per dataset, then evaluate.
for cfg in rio10 7scenes robotcar; do
  python -m locssl.engine.finetune \
    --config configs/finetune/${cfg}.yaml \
    --pretrained runs/pretrain_vits16/checkpoint_best.pth \
    --output runs/finetune_${cfg} \
    --seed 0

  python -m locssl.engine.evaluate \
    --config configs/finetune/${cfg}.yaml \
    --checkpoint runs/finetune_${cfg}/checkpoint_best.pth \
    --output runs/finetune_${cfg}/eval.json
done
```

## RIO10 — translation (m), median per scene

| Scene | Paper | This codebase |
|-------|-------|----------------|
| S01 | 0.87 | TBA |
| S02 | 0.56 | TBA |
| S03 | 0.56 | TBA |
| S04 | 0.78 | TBA |
| S05 | 0.49 | TBA |
| S06 | 0.46 | TBA |
| S07 | 0.69 | TBA |
| S08 | 1.05 | TBA |
| S09 | 1.21 | TBA |
| S10 | 0.88 | TBA |
| **Average** | **0.76** | **TBA** |

## RIO10 — rotation (°), median per scene

To be filled at v1.0.0 from `runs/finetune_rio10/eval.json`.

## 7-Scenes

To be filled at v1.0.0 from `runs/finetune_7scenes/eval.json`. Manuscript
target: 0.18 m average median translation error.

## Oxford RobotCar

To be filled at v1.0.0 from `runs/finetune_robotcar/eval.json`.

## Tolerance policy

We treat reproduction as successful when the codebase reproduces every
manuscript number within ±5% (relative) for translation and ±0.5° (absolute)
for rotation. Any deviation outside these bounds is reported in this file
together with the suspected cause.

## Logged commit hashes

| Date | Stage | Commit | Hardware | Result file |
|------|-------|--------|----------|-------------|
| TBA  | pretrain | TBA | RTX 5090 | `runs/pretrain_vits16/log.txt` |
| TBA  | finetune (RIO10) | TBA | RTX 5090 | `runs/finetune_rio10/eval.json` |
| TBA  | finetune (7-Scenes) | TBA | RTX 5090 | `runs/finetune_7scenes/eval.json` |
| TBA  | finetune (RobotCar) | TBA | RTX 5090 | `runs/finetune_robotcar/eval.json` |
