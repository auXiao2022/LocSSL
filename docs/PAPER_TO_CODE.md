# Paper ↔ code map

This page is an auditable cross-reference between the equations, algorithms
and tables in the LocSSL manuscript (*The Visual Computer*, 2026) and the
modules in this repository. Each manuscript label from
`paper/sn-article.tex` is mapped to the specific file, class, or function
that implements it.

The intention is to let a reviewer or user check correctness of any given
equation by following a single `ripgrep` jump from this table into the
codebase.

## 1. Algorithm 1 — `alg:locssl`

| Algorithm step (paper) | Implementation |
|---|---|
| Line 1-2: sample mini-batch and draw two augmented views | `locssl/data/transforms.py::pretrain_two_view_transform` |
| Line 3: sample global mask `M^g` (≈75%) | `locssl/models/masking.py::build_global_mask` |
| Line 4: sample local mask `M^loc` (≈25%) | `locssl/models/masking.py::build_local_mask` |
| Line 5: student forward with global mask → deep & shallow tokens | `locssl/models/vit.py::ViTStudent.forward_tokens` (arg `mask=`) |
| Line 6: teacher forward unmasked (no-grad) | `locssl/models/teacher.py::EMATeacher.forward` / direct call on `teacher.teacher` |
| Line 7: apply projections π_l, π_s | `locssl/models/projection.py::DeepProjection`, `ShallowProjection` |
| Line 8: predict reconstructed deep features R_l^S | `locssl/models/projection.py::MaskReconstruction` |
| Line 9: compute global + local + KoLeo losses, sum | `locssl/engine/pretrain.py::compute_total_loss` |
| Line 10: optimizer.step() on student | `locssl/engine/pretrain.py` main loop |
| Line 11: EMA teacher update | `locssl/models/teacher.py::EMATeacher.update` |
| Fine-tuning block: load encoder + pose head + AdamW 200 ep | `locssl/engine/finetune.py::main` |
| Evaluation: per-scene median t / R | `locssl/engine/evaluate.py::median_pose_errors` |

## 2. Equations

Each row cites the LaTeX label so the mapping remains valid across paper
revisions.

### 2.1 Global semantic path

| Equation label                       | Mathematical object                                            | Implementation |
|--------------------------------------|-----------------------------------------------------------------|----------------|
| `eq:global_features`                 | `F_l^T, F_l^S ∈ R^{P×D_l}` — deep teacher/student tokens        | `locssl/models/vit.py::ViTStudent.forward_tokens` → `{"deep": ...}` |
| `eq:global_projection`               | `F̃_l^S = π_l(F_l^S)`                                           | `locssl/models/projection.py::DeepProjection.forward` |
| `eq:global_mask_ratio`               | `ρ_g = (1/P) Σ M_p^g`                                            | `locssl/models/masking.py::build_global_mask` (`mask_ratio` arg) |
| `eq:global_masked_features`          | Token-wise substitution of visible `F̃` or `m_l` by `M^g`        | `locssl/models/vit.py::ViTStudent._embed` via `torch.where` |
| `eq:global_reconstruction`           | `R_l^S = G_l(F̂_l^S)` — decoder                                  | `locssl/models/projection.py::MaskReconstruction.forward` |
| `eq:ema_teacher`                     | `θ_T^(t) = τ θ_T^(t-1) + (1-τ) θ_S^(t)`                         | `locssl/models/teacher.py::EMATeacher.update` |
| `eq:ema_schedule`                    | `τ(t) = τ_1 - (τ_1-τ_0)·(1+cos(πt/T_max))/2`                     | `locssl/models/teacher.py::cosine_momentum_schedule` |

### 2.2 Local geometric path

| Equation label                       | Mathematical object                                            | Implementation |
|--------------------------------------|-----------------------------------------------------------------|----------------|
| `eq:local_features`                  | `F_s^T, F_s^S ∈ R^{P×D_s}` — shallow tokens                     | `locssl/models/vit.py::ViTStudent.forward_tokens` → `{"shallow": ...}` (controlled by `ViTConfig.shallow_layer`) |
| `eq:local_projection`                | `F̃_s^S = π_s(F_s^S)`                                           | `locssl/models/projection.py::ShallowProjection.forward` |
| `eq:local_relation_matrices`         | `C_s^T = F_s F_s^T / √D_s`, same for student                    | `locssl/losses/local_path.py::_relation_matrix` *(implementation note below)* |

> **Implementation note on `C_s`.** The code in
> `locssl/losses/local_path.py::_relation_matrix` L2-normalizes each token
> and then computes a pairwise inner product, producing a cosine-similarity
> matrix in `[-1, 1]`. This is mathematically equivalent to the paper's
> `F_s F_s^T / √D_s` **up to per-token scaling** and is numerically more
> stable. Because the loss compares `C^T - C^S` (same non-linearity on both
> sides), the two formulations produce identical gradients on the
> normalized-token subspace and only differ by a global scaling on
> non-unit-norm features. The choice is documented here for full
> transparency.

### 2.3 Losses

| Equation label                       | Mathematical object                                            | Implementation |
|--------------------------------------|-----------------------------------------------------------------|----------------|
| `eq:global_consistency_loss`         | `L_{g,con} = Σ(1-M^g)‖F_l^T - F̃_l^S‖² / Σ(1-M^g)`               | `locssl/losses/global_path.py::global_consistency_loss` |
| `eq:global_reconstruction_loss`      | `L_{g,rec} = Σ M^g‖F_l^T - R_l^S‖² / Σ M^g`                      | `locssl/losses/global_path.py::global_reconstruction_loss` |
| `eq:global_loss`                     | `L_g = α_g L_{g,con} + β_g L_{g,rec}`                             | `locssl/losses/global_path.py::global_path_loss` |
| `eq:local_feature_loss`              | `L_{loc,feat} = Σ(1-M^loc)‖F_s^T - F̃_s^S‖² / Σ(1-M^loc)`        | `locssl/losses/local_path.py::local_feature_loss` |
| `eq:local_relation_loss`             | `L_{loc,rel} = Σ_{p,q}(1-M^loc_p)(1-M^loc_q)(C^T-C^S)² / denom`   | `locssl/losses/local_path.py::local_relation_loss` |
| `eq:local_loss`                      | `L_loc = α_l L_{loc,feat} + β_l L_{loc,rel}`                      | `locssl/losses/local_path.py::local_path_loss` |
| `eq:koleo_embedding`                 | `z_i = q(F̄_{l,i}^S) / ‖·‖_2`                                    | `locssl/models/projection.py::KoLeoHead.forward` |
| `eq:koleo_neighbor_distance`         | `j(i) = argmax_{j≠i} ⟨ẑ_i, ẑ_j⟩`, `d_i = ‖ẑ_i - ẑ_{j(i)}‖_2`   | `locssl/losses/koleo.py::koleo_loss` (inside-function) |
| `eq:koleo_loss`                      | `L_KoLeo = -(1/B) Σ log(d_i + ε)`                                 | `locssl/losses/koleo.py::koleo_loss` |
| `eq:joint_objective`                 | `L = L_g + L_loc + λ_KoLeo · L_KoLeo`                             | `locssl/engine/pretrain.py::compute_total_loss` (returns `loss`) |

## 3. Hyperparameter → config key

The paper's experimental setup maps into YAML keys as follows:

| Paper symbol                     | Default | YAML key in `configs/pretrain/locssl_vits16.yaml` |
|----------------------------------|---------|----------------------------------------------------|
| Global mask ratio `ρ_g`          | 0.75    | `global_mask_ratio`                                |
| Local mask ratio `ρ_loc`         | 0.25    | `local_mask_ratio`                                 |
| EMA endpoints `(τ_0, τ_1)`       | (0.996, 0.999) | `base_ema`, `final_ema`                    |
| Global weights `(α_g, β_g)`      | (1.0, 1.0) | `alpha_g`, `beta_g`                             |
| Local weights `(α_l, β_l)`       | (1.0, 1.0) | `alpha_l`, `beta_l`                             |
| KoLeo weight `λ_KoLeo`           | 0.1     | `koleo_weight`                                     |
| Image size                       | 256     | `image_size`                                       |
| Backbone                         | ViT-S/16 | `backbone` (timm name)                            |
| Shallow layer for `F_s`          | 4       | `shallow_layer`                                    |
| Batch size                       | 128     | `batch_size`                                       |
| Epochs                           | 100     | `epochs`                                           |

Fine-tuning uses `configs/finetune/<dataset>.yaml`; the analogous mapping is
documented in `docs/REPRODUCE.md` §2.

## 4. Tables ↔ eval JSON fields

The per-scene values reported in the manuscript's main-results tables are
direct reads from the JSON written by `locssl.engine.evaluate`.

| Paper table                              | Code path producing the number                                                  |
|-----------------------------------------|----------------------------------------------------------------------------------|
| `tab:rio10_position`, `tab:rio10_rotation` | `runs/finetune_rio10/eval.json::per_scene[scene].{median_t_m, median_r_deg}`    |
| `tab:7scenes_position`, `tab:7scenes_rotation` | `runs/finetune_7scenes/eval.json::per_scene[scene].{median_t_m, median_r_deg}` |
| `tab:robotcar_position`, `tab:robotcar_rotation` | `runs/finetune_robotcar/eval.json::per_scene[seq].{median_t_m, median_r_deg}` |
| Average rows                             | `eval.json::{average_median_t_m, average_median_r_deg}`                          |
| `tab:rio10_dcre`                         | Separate evaluation step documented in `docs/REPRODUCE.md` §4.3 (future release) |

## 5. Unit-test coverage of the map

Each critical equation has at least one direct unit test. The most relevant
tests are:

| Equation           | Test                                              |
|--------------------|---------------------------------------------------|
| `eq:ema_schedule`  | `tests/test_teacher.py::test_cosine_momentum_endpoints_and_monotonicity` |
| `eq:ema_teacher`   | `tests/test_teacher.py::test_ema_update_with_momentum_blends` |
| `eq:global_mask_ratio` | `tests/test_masking.py::test_global_mask_ratio_within_tolerance` + block-structure test |
| `eq:global_consistency_loss` | `tests/test_losses.py::test_global_consistency_zero_when_aligned`, `test_global_consistency_only_uses_visible` |
| `eq:global_reconstruction_loss` | `tests/test_losses.py::test_global_reconstruction_only_uses_masked` |
| `eq:local_feature_loss` | `tests/test_losses.py::test_local_feature_loss_zero_when_aligned` |
| `eq:local_relation_loss` | `tests/test_losses.py::test_local_relation_loss_zero_when_aligned` |
| `eq:koleo_loss`    | `tests/test_losses.py::test_koleo_loss_finite_and_decreases_when_dispersed`, `test_koleo_loss_zero_for_singleton` |
| `eq:joint_objective` | `tests/test_integration_smoke.py::test_pretrain_forward_backward_step` |

Run `pytest -q` to execute all of them (the GitHub Actions CI workflow
does this automatically on every push).
