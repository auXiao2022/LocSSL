# Algorithm ↔ code mapping

This file maps every equation in the LocSSL manuscript (*The Visual
Computer*) to a specific function or class in this repository. Reviewers
and re-implementers can use it to audit the implementation against the
paper.

> Section / equation references follow the manuscript source in
> [`paper/sn-article.tex`](../paper/sn-article.tex). Code citations point
> at the public Python package under [`locssl/`](../locssl).

## Notation

- $f_{\theta_S}$, $f_{\theta_T}$ — student / teacher ViT-S/16 encoders.
- $P$ — number of patch tokens. With ViT-S/16 at 256×256, $P = 16 \times 16 = 256$.
- $D_l$, $D_s$ — deep / shallow feature dimensions.
- $\mathbf{M}^{g} \in \{0,1\}^{P}$ — global mask (75% masked).
- $\mathbf{M}^{\mathrm{loc}} \in \{0,1\}^{P}$ — local mask (25% masked).
- $\tau(t)$ — EMA momentum schedule.

## Models

| Concept                         | Code                                              |
|---------------------------------|----------------------------------------------------|
| ViT-S/16 student backbone       | `locssl.models.vit.ViTStudent`                     |
| EMA teacher + momentum schedule | `locssl.models.teacher.EMATeacher`, `cosine_momentum_schedule` |
| Global / local masking          | `locssl.models.masking.build_global_mask`, `build_local_mask` |
| Projection $\pi_l$              | `locssl.models.projection.DeepProjection`          |
| Projection $\pi_s$              | `locssl.models.projection.ShallowProjection`       |
| KoLeo head $q(\cdot)$           | `locssl.models.projection.KoLeoHead`               |
| Pose head MLP                   | `locssl.models.pose_head.PoseHead`                 |

## Losses

| Equation in manuscript | Symbol                               | Code                                |
|------------------------|--------------------------------------|--------------------------------------|
| Eq. (Lg,con)           | $\mathcal{L}_{\mathrm{g,con}}^{l}$   | `locssl.losses.global_path.global_consistency_loss` |
| Eq. (Lg,rec)           | $\mathcal{L}_{\mathrm{g,rec}}^{l}$   | `locssl.losses.global_path.global_reconstruction_loss` |
| Eq. (Lg)               | $\mathcal{L}_{\mathrm{g}}^{l}$       | `locssl.losses.global_path.global_path_loss` |
| Eq. (Lloc,feat)        | $\mathcal{L}_{\mathrm{loc,feat}}^{s}$ | `locssl.losses.local_path.local_feature_loss` |
| Eq. (Lloc,rel)         | $\mathcal{L}_{\mathrm{loc,rel}}^{s}$ | `locssl.losses.local_path.local_relation_loss` |
| Eq. (Lloc)             | $\mathcal{L}_{\mathrm{loc}}^{s}$     | `locssl.losses.local_path.local_path_loss` |
| Eq. (KoLeo)            | $\mathcal{L}_{\mathrm{KoLeo}}$       | `locssl.losses.koleo.koleo_loss`     |
| Eq. (joint)            | $\mathcal{L}$                        | `locssl.engine.pretrain.compute_total_loss` |

## EMA teacher update

| Equation               | Code                                            |
|------------------------|-------------------------------------------------|
| $\theta_T^{(t)} = \tau(t)\theta_T^{(t-1)} + (1-\tau(t))\theta_S^{(t)}$ | `EMATeacher.update` |
| $\tau(t) = \tau_1 - (\tau_1-\tau_0)\frac{1+\cos(\pi t/T_{\max})}{2}$  | `cosine_momentum_schedule` |

## Algorithm 1 (manuscript)

The pseudocode in *Algorithm 1* of the manuscript is implemented end-to-end
by `locssl.engine.pretrain.PretrainEngine.train_one_epoch`. The order of
operations matches the manuscript line-by-line:

1. Sample mini-batch and generate teacher / student views — handled by the
   dataloader / `transforms`.
2. Build $\mathbf{M}^{g}$ and $\mathbf{M}^{\mathrm{loc}}$ — `build_global_mask`, `build_local_mask`.
3. Compute deep features $\mathbf{F}_l^T, \mathbf{F}_l^S$.
4. Compute $\mathcal{L}_{\mathrm{g,con}}^{l}, \mathcal{L}_{\mathrm{g,rec}}^{l}$.
5. Compute shallow features $\mathbf{F}_s^T, \mathbf{F}_s^S$.
6. Compute $\mathcal{L}_{\mathrm{loc,feat}}^{s}, \mathcal{L}_{\mathrm{loc,rel}}^{s}$.
7. Compute $\mathcal{L}_{\mathrm{KoLeo}}$.
8. Optimize student with the joint loss (Eq. (joint)).
9. Update teacher via EMA (Eqs. (ema_teacher), (ema_schedule)).

## Fine-tuning

The two-layer pose head (hidden 1024, translation + unit-quaternion
rotation) and the AdamW + cosine schedule for 200 epochs match
Section *Experimental Setup* of the manuscript and are implemented in
`locssl.engine.finetune.FinetuneEngine`.
