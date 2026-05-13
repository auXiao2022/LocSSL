# Model Zoo

## Release status

The initial LocSSL code release (v1.0.0) **does not bundle pretrained or
fine-tuned LocSSL checkpoints in the repository** (files exceed GitHub size limits).
The full training pipeline can be run end-to-end on a single 24 GB GPU in roughly
one day. See below for available checkpoint paths.

### Available checkpoints (local paths)

| Checkpoint | Description | Path |
|------------|-------------|------|
| `locssl_vits16_pretrain` | ViT-S/16 pretraining checkpoint | `checkpoints/init/locssl_vits16_pretrain` |
| `locssl_vits16_finetune.pth` | ViT-S/16 fine-tuned checkpoint | `checkpoints/init/locssl_vits16_finetune.pth` |

These checkpoints are excluded from Git via `.gitignore` due to file size.
Contact the authors for checkpoint access or run the training pipeline to
generate your own.

| Artifact                           | Description                                    | Status    |
|------------------------------------|------------------------------------------------|-----------|
| `locssl_vits16_pretrain.pth`       | ViT-S/16 encoder + projection + KoLeo heads    | Not included |
| `locssl_rio10_finetune.pth`        | ViT-S/16 encoder + pose head, RIO10            | Not included |
| `locssl_7scenes_finetune.pth`      | ViT-S/16 encoder + pose head, 7-Scenes         | Not included |
| `locssl_robotcar_finetune.pth`     | ViT-S/16 encoder + pose head, Oxford RobotCar  | Not included |

In the meantime, the pretraining pipeline only needs a generic ViT-S/16
warm-start (see below). Users who do not want to re-run the full LocSSL
pretraining can still exercise the fine-tuning and evaluation paths on
their own hardware.

---

## Encoder initialization weights (downloadable)

LocSSL pretraining starts from a publicly available ViT-S checkpoint. The
helper `scripts/download_pretrained_init.py` fetches these from the
Facebook public CDN (reliably reachable from mainland China).

| Source          | Filename                            | Backbone          | SHA256 (first 12)   | Size   | Notes                                                          |
|-----------------|-------------------------------------|-------------------|----------------------|--------|----------------------------------------------------------------|
| DINO v1         | `checkpoints/init/dino_vits16.pth`  | ViT-S/16 (patch 16)| `1566d50496f2`       | 83 MB  | Recommended default — matches our backbone exactly.             |
| DINOv2          | `checkpoints/init/dinov2_vits14.pth`| ViT-S/14 (patch 14)| `b938bf1bc15c`       | 85 MB  | Included for reference; patch 14 so not directly loadable into `vit_small_patch16_224`. |

Download with:

```bash
python scripts/download_pretrained_init.py --source dino_v1 dinov2 --verify
```

The `--verify` flag recomputes SHA256 on any file already on disk and
refuses to re-download if the hash matches the expected value.

> **Provenance:** These files are produced by Facebook AI / Meta AI and
> distributed from `dl.fbaipublicfiles.com` under their respective
> licenses. We redistribute **nothing** here — the script only downloads
> from the original URLs. They are exclusively used to **initialize** the
> LocSSL student encoder before SSL pretraining; they are not
> LocSSL-pretrained weights and must not be described as such.

---

## Loading a LocSSL checkpoint (when available)

Each LocSSL checkpoint produced by `locssl.engine.pretrain` or
`locssl.engine.finetune` is a plain PyTorch `dict`:

```python
import torch

state = torch.load("locssl_rio10_finetune.pth", map_location="cpu")
# state keys: "epoch", "config", "encoder", "pose_head", and the training metadata.
```

You can load into LocSSL's modules as follows:

```python
from locssl.models import PoseHead, ViTConfig, ViTStudent

encoder = ViTStudent(ViTConfig(
    model_name=state["config"]["backbone"],
    img_size=state["config"]["image_size"],
    pretrained=False,
    shallow_layer=state["config"]["shallow_layer"],
))
encoder.load_state_dict(state["encoder"], strict=False)

head = PoseHead(in_dim=encoder.deep_dim, hidden_dim=state["config"]["hidden_dim"])
head.load_state_dict(state["pose_head"])
```

A minimal evaluation-only wrapper is available via
`locssl.engine.evaluate`.

---

## Checksums and reproducibility

If LocSSL checkpoints are made available in the future, each entry in the table
above would be accompanied by:

- the exact `git` commit used to produce it,
- the SHA256 of the `.pth` file,
- a JSON model card with training data, compute, and evaluation numbers,
- a link to the reproducible run log (`log.txt` and `eval.json`).

---

## License

- **LocSSL checkpoints** (once released): MIT, same as the source code.
- **Encoder-initialization weights** downloaded by the helper script:
  governed by the original Facebook/Meta licenses (DINO v1: Apache 2.0;
  DINOv2: Apache 2.0 as of 2023). This repository does not redistribute
  these files.
- **Dataset license implications:** fine-tuned checkpoints embed
  information about the training data. Downstream redistribution of
  fine-tuned LocSSL checkpoints must respect Microsoft Research (7-Scenes),
  RIO10 research-only, and CC BY-NC-SA 4.0 (Oxford RobotCar) terms.
