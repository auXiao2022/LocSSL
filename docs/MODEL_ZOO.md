# Model Zoo

All LocSSL checkpoints are published on the Hugging Face Hub and mirrored on
Zenodo with a permanent DOI for v1.0.0.

| Model                          | Backbone   | Stage              | File                          | Link            |
|--------------------------------|-----------|--------------------|--------------------------------|-----------------|
| `locssl_vits16_pretrain.pth`   | ViT-S/16  | SSL pretraining    | encoder + projection heads     | (HF Hub TBA)    |
| `locssl_rio10_finetune.pth`    | ViT-S/16  | Fine-tuned, RIO10  | encoder + pose head            | (HF Hub TBA)    |
| `locssl_7scenes_finetune.pth`  | ViT-S/16  | Fine-tuned, 7-Scenes | encoder + pose head          | (HF Hub TBA)    |
| `locssl_robotcar_finetune.pth` | ViT-S/16  | Fine-tuned, RobotCar | encoder + pose head          | (HF Hub TBA)    |

> Hugging Face Hub model identifiers will be filled in when the
> corresponding repository is published. Each checkpoint is accompanied by
> a model card describing intended use, training data, training compute,
> and evaluation results.

## Loading a checkpoint

```python
import torch
from locssl.models.vit import ViTStudent
from locssl.models.pose_head import PoseHead

state = torch.load("locssl_rio10_finetune.pth", map_location="cpu")
encoder = ViTStudent.from_state(state["encoder"])
pose_head = PoseHead.from_state(state["pose_head"])
```

The exact loading API is defined in `locssl/models/__init__.py` and is
covered by `tests/test_serialization.py`.

## Hashes

Each released checkpoint has a `sha256` checksum recorded in
`docs/checksums.txt` so that the file can be verified after download.

## License

Pretrained checkpoints are released under the same MIT License as the source
code. Note that fine-tuned checkpoints embed information about the
respective training datasets; downstream redistribution should respect
the corresponding dataset licenses (Microsoft Research, RIO10, Oxford
RobotCar).
