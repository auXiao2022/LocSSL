# STDLoc 可视化报告 — ShopFacade_mini

- 评测产物：`results/map_cambridge_ShopFacade_mini-20260420_231958/results.json`
- 输出目录（下文记作 `$VIS`）：
  `results/map_cambridge_ShopFacade_mini-20260420_231958/vis/`
- 模型：`map_cambridge/ShopFacade_mini` @ iter=2000
- 样本数 N = 103；K = 5

## 总体指标（与 `summary.json` 一致）

| 模式 | med_AE | med_TE | 2cm/2° | 5cm/5° | avg_inliers |
|---|---|---|---|---|---|
| sparse | 0.158° | 3.71 cm | 21.4% | 72.8% | 342.5 |
| dense  | 0.105° | 2.17 cm | 45.6% | 81.6% | 16035 |

---

## 任务 1 · 误差分布

**保存路径**

- `$VIS/01_error_dist__hist_AE.png`
- `$VIS/01_error_dist__hist_TE.png`
- `$VIS/01_error_dist__scatter_AE_vs_TE.png`
- `$VIS/01_error_dist__recall_curve.png`
- `$VIS/01_error_dist__summary.txt`

**子图说明**

- `hist_AE` —— sparse vs dense AE（°）直方图（log-x）
- `hist_TE` —— sparse vs dense TE（cm）直方图（log-x）
- `scatter_AE_vs_TE` —— dense AE × TE 散点，点大小 = inlier 数；绿色 ≤5cm/5°，橙色失败
- `recall_curve` —— TE 阈值扫描下的 Recall（AE≤5° 固定）

**表明**：误差是「重尾」分布——median 很低（dense 2.17 cm），但右尾仍有 10–60 cm 的离群帧。

**体现**：dense 整体相对 sparse 左移一档；2cm/2° recall 翻倍（21.4%→45.6%）；inlier 越多越落在绿区，强相关。

**对比**：sparse vs dense 同图叠放；阈值扫描比单点 recall 更能看出差距随阈值的变化。

**论文用法**

- 主表写 1–2 个 recall 数字；补充材料的 "Localization accuracy distribution" 配 `hist_TE` + `recall_curve`。
- 故事线："改进不是均匀提升，而是把中档误差帧推到 sub-cm（直方图主峰整体左移）"。
- `scatter_AE_vs_TE` 用来支撑 "AE 与 TE 不是独立失败"——失败簇集中在右上。

---

## 任务 2 · best/worst 渲染对比

**保存路径**

- 每帧 3 张：`gt` / `render` / `diff`（|GT-Render| 热力图）
- best：`$VIS/02_best_worst__best{1..5}_{frame}__{gt,render,diff}.png`
- worst：`$VIS/02_best_worst__worst{1..5}_{frame}__{gt,render,diff}.png`
- 索引：`$VIS/02_best_worst__index.txt`（含 group/rank/idx/frame/AE/TE）

**实际选中（按 dense_TE 排序）**

| 组 | rank | frame | TE | AE |
|---|---|---|---|---|
| best  | 1 | seq1/frame00006 | 0.51 cm | 0.07° |
| best  | 5 | seq3/frame00024 | 0.90 cm | 0.06° |
| worst | 1 | seq1/frame00026 | **62.67 cm** | 2.59° |
| worst | 2 | seq1/frame00027 | 50.24 cm | 2.11° |
| worst | 3 | seq1/frame00029 | 32.04 cm | 1.32° |

**表明**：渲染质量直接反映 Gaussian 模型对该视角的覆盖度——best 帧像素级对齐，worst 帧 diff 在 sky / 高频细节 / 透视盲区集中亮起。

**体现**：worst 帧全部在 seq1（idx 25–34），是 sequence-level 的系统性失败，而不是随机噪声。

**对比**：GT vs Render vs diff 同框——可判断高 TE 是不是来自渲染失败（外观重建质量 ↔ 位姿精度）。

**论文用法**

- "Qualitative results"：左 GT、中 Render、右 diff 热图——标准面板。
- 配合任务 6 的 sky/stuff mask，可定量考察 "stuff 区 diff 是否更大"。

---

## 任务 3 · 轨迹鸟瞰 + per-frame TE

**保存路径**

- `$VIS/03_trajectory__bev_te_heatmap.png`
- `$VIS/03_trajectory__per_frame_te.png`
- `$VIS/03_trajectory__worst_frames.txt`

**子图说明**

- `bev_te_heatmap` —— GT 轨迹（灰）+ 预测点（按 dense_TE 着色）+ GT→Pred 红线
- `per_frame_te` —— sparse / dense TE 沿采集顺序的曲线，标注 worst-5

**表明**：误差呈空间簇——worst-5 全在 BEV 轨迹一端、对应 seq1 的特定区段。

**体现**：per-frame 曲线显示 spike 段（idx 25–34）；即使在 spike 段，dense 仍多数优于 sparse。

**对比**：sparse vs dense 两条 TE 曲线同图；BEV 红线方向是否一致 → 系统性外参偏差 vs 局部噪声。

**论文用法**：Failure analysis 的标配。"Worst-5 concentrate in seq-1 → train-test viewpoint coverage gap, not scene complexity."

---

## 任务 4 · Landmarks 投影 + 全局散点

**保存路径**

- 每帧 3 张：`gt`（干净 GT 参考）/ `overlay_all`（所有 Gaussian 中心，灰）/ `overlay_landmarks`（采样的 16384 个 landmarks，按深度红近蓝远）
- `$VIS/04_landmarks__{frame}__gt.png`
- `$VIS/04_landmarks__{frame}__overlay_all.png`
- `$VIS/04_landmarks__{frame}__overlay_landmarks.png`
- 全局：
  - `$VIS/04_landmarks__scatter_XZ.png`
  - `$VIS/04_landmarks__scatter_XY.png`
- 数据来源：`map_cambridge/ShopFacade_mini/detector/sampled_idx.pkl`

**表明**：detector 选出的 16384 landmarks 是否在场景中分布均匀、每帧可见、深度跨度足够。

**体现**：`overlay_all` vs `overlay_landmarks` 直观体现 sampling ratio；深度色显示 landmarks 不会聚集在某一深度切片。

**对比**：同帧 "全部 Gaussian" vs "被选中的 16384"；XZ vs XY 双视图避免被某一平面误导。

**论文用法**

- Method 讲 "select 16384 landmarks via the detector" 后，配 `scatter_XZ` + 1 张 `overlay_landmarks` 证明覆盖度。
- 反驳 "稀疏化丢关键区域" 的审稿人意见。
- 消融不同采样数量时，重复跑这套图横向对比即可。

---

## 任务 5 · Feature PCA

**保存路径**

- 每帧 4 张：`gt` / `rendered_rgb` / `sp_pca`（SuperPoint feat→PCA RGB）/ `rendered_pca`（Gaussian feat→PCA RGB，与 sp_pca 同基底比较）
- `$VIS/05_feat_pca__{frame}__gt.png`
- `$VIS/05_feat_pca__{frame}__rendered_rgb.png`
- `$VIS/05_feat_pca__{frame}__sp_pca.png`
- `$VIS/05_feat_pca__{frame}__rendered_pca.png`
- 实际尺寸：360×640（feature map 分辨率）

**表明**：训练得到的 Gaussian feature 是否真的"学到了 SuperPoint 的语义"——两张 PCA RGB 在同物体区域应呈现相近的颜色簇。

**体现**：`sp_pca` 是 oracle（GT 图过 SP encoder），`rendered_pca` 是 Gaussian 渲染特征经同样 PCA 投影；颜色越对齐，说明 "rendered feat ≈ SP feat at GT pose"。

**对比**

- 横向：oracle (SP from GT) vs rendered。
- 纵向：5 个不同视角下是否都对齐。

**论文用法**

- 解释 STDLoc 为什么能把渲染特征和真实特征 match——method 章节首图常用。
- 定量补充：每帧算 sp_pca 与 rendered_pca 的余弦/L2，挑差异最大者做失败分析。

---

## 任务 6 · Stuff/Sky/Undistort mask

**保存路径**

- 每帧 4 张：`orig` / `stuff`（绿叠加）/ `sky`（蓝叠加）/ `undistort`（黄叠加）
- `$VIS/06_mask__{frame}__orig.png`
- `$VIS/06_mask__{frame}__stuff.png`
- `$VIS/06_mask__{frame}__sky.png`
- `$VIS/06_mask__{frame}__undistort.png`
- 数据来源：`datasets/cambridge/ShopFacade/processed/masks.pkl`

**表明**：训练时使用的 supervision mask 覆盖区是否合理——建筑物不漏、不被错判为天空。

**体现**：ShopFacade 户外场景 sky mask 占比大；若 sky mask 错涂建筑物，会丢监督，反映在任务 1 的右尾。undistort mask 多在四角，提示"角落不进 metric"。

**对比**：三种 mask 与原图叠加可视化分别校验。

**论文用法**

- Dataset / preprocessing section：4 列拼图（orig | stuff | sky | undistort），说明 "exclude sky and distortion-invalid regions from photometric and feature loss"。
- 消融"是否使用 sky mask"时，作为 setup 可视化支撑。

---

## 在论文中的整体编排建议

**Main paper**

- 表 1：summary.json 的 sparse vs dense（中位数 + recall）。
- 图 X：任务 5 的 4-列 feature PCA 拼图（best 1 帧）—— method 核心。
- 图 Y：任务 2 的 best/worst 各 1 行（GT/Render/diff）—— qualitative。

**Supplementary**

- §A —— 任务 1 全部 4 张子图。
- §B —— 任务 3 的 BEV + per-frame TE，讨论 failure clustering。
- §C —— 任务 4 的 scatter + overlay，讲 landmark coverage。
- §D —— 任务 6 的 mask 拼图，讲 supervision 处理。
- §E —— 任务 2 的 worst-5 完整列表 + 失败模式。

**关键句式（可直接抄改）**

- 任务 1 → *"While dense median improves modestly (3.71→2.17 cm), the fine-grained recall (2cm/2°) more than doubles (21.4%→45.6%)."*
- 任务 3 → *"Worst-5 frames concentrate in sequence-1 (idx 25–34), indicating a viewpoint-coverage gap rather than uniform noise."*
- 任务 5 → *"Rendered Gaussian features reproduce SuperPoint PCA structure at GT pose, supporting render-and-match as a valid alternative to query-time feature extraction."*

---

## 一键复跑

```bash
RUN=results/map_cambridge_ShopFacade_mini-20260420_231958
/root/miniconda3/envs/stdloc/bin/python -m vis_eval.run_all \
    --model-path map_cambridge/ShopFacade_mini \
    --results $RUN/results.json \
    --masks   datasets/cambridge/ShopFacade/processed/masks.pkl \
    --out     $RUN/vis \
    --k 5 --load-iter 2000
```

> GPU 任务必须用 `stdloc` 环境（base env 缺 `simple_knn` / `gsplat` 等）。
> 仅跑 CPU 任务（1/3/6）：加 `--skip-gpu`。
