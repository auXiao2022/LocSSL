# STDLoc 可视化报告 — chess_mini (7Scenes)

- 评测产物：`results/map_7scenes_chess_mini-20260420_175102/results.json`
- 输出目录（下文记作 `$VIS`）：
  `results/map_7scenes_chess_mini-20260420_175102/vis/`
- 模型：`map_7scenes/chess_mini` @ iter=2000
- 样本数 N = 2000；K = 5
- 数据集类型：**室内 RGB-D 序列**（无 sky/stuff mask 概念，故 task 6 不适用）

## 总体指标（与 `summary.json` 一致）

| 模式 | med_AE | med_TE | 2cm/2° | 5cm/5° | avg_inliers |
|---|---|---|---|---|---|
| sparse | 0.202° | 0.890 cm | 97.8% | 100% | 739 |
| dense  | 0.143° | 0.501 cm | **99.1%** | **100%** | 13053 |

> 这是一个"几乎已饱和"的场景：dense 5cm/5° = 100%，2cm/2° = 99.1%，证明 STDLoc 在 7Scenes/chess 这种小尺度、轨迹密集的室内场景上几乎不出错。

---

## 任务 1 · 误差分布

**保存路径**

- `$VIS/01_error_dist__hist_AE.png`
- `$VIS/01_error_dist__hist_TE.png`
- `$VIS/01_error_dist__scatter_AE_vs_TE.png`
- `$VIS/01_error_dist__recall_curve.png`
- `$VIS/01_error_dist__summary.txt`

**子图说明**

- `hist_AE` —— sparse vs dense AE（°）log-x 直方图
- `hist_TE` —— sparse vs dense TE（cm）log-x 直方图
- `scatter_AE_vs_TE` —— dense AE × TE 散点，点大小 = inlier 数
- `recall_curve` —— TE 阈值扫描下的 Recall（AE≤5° 固定）

**表明**：分布极度集中在 sub-cm，dense 直方图主峰显著左移；右尾极薄（最大 ~3.7 cm，没有 ShopFacade 那种 60 cm 的 outlier）。

**体现**

- dense 把 sparse 的中位数从 0.89 cm 推到 0.50 cm；
- 2cm/2° recall 从 97.8% → 99.1%，剩下不到 1% 的"难帧"（约 18/2000）；
- inlier 平均数 17.6× 提升（739 → 13053），与精度提升一致。

**对比**：sparse vs dense 同图叠放，差异比 ShopFacade 小但更稳定。

**论文用法**

- 7Scenes 几乎是基线饱和场景，主表上不易拉差距；用 `recall_curve` 在 sub-cm 段（TE<0.5cm）的差异讲 "**fine-grained accuracy**"（dense 在 0.5 cm 阈值附近 recall 仍明显高于 sparse）。
- `scatter_AE_vs_TE` 用对数轴展示低误差簇形态——可以呼应 "render-and-match 在精细对齐上的优势"。

---

## 任务 2 · best/worst 渲染对比

**保存路径**

- 每帧 3 张：`gt` / `render` / `diff`（|GT-Render| 热力图）
- best：`$VIS/02_best_worst__best{1..5}_{frame}__{gt,render,diff}.png`
- worst：`$VIS/02_best_worst__worst{1..5}_{frame}__{gt,render,diff}.png`
- 索引：`$VIS/02_best_worst__index.txt`

**实际选中（按 dense_TE 排序）**

| 组 | rank | frame | TE | AE |
|---|---|---|---|---|
| best  | 1 | seq-03/frame-000844 | **0.046 cm** | 0.088° |
| best  | 2 | seq-03/frame-000020 | 0.055 cm | 0.077° |
| best  | 5 | seq-03/frame-000013 | 0.073 cm | 0.073° |
| worst | 1 | seq-03/frame-000905 | **3.737 cm** | 1.190° |
| worst | 2 | seq-03/frame-000301 | 2.777 cm | 0.609° |
| worst | 5 | seq-03/frame-000222 | 2.628 cm | 0.508° |

**表明**：best 帧子毫米级对齐；worst 帧仅 3 cm 量级、无明显失败模式。

**体现**

- 最坏 5 帧 **全部来自 seq-03**（chess 的标准测试序列之一），但最大 TE 仅 3.7 cm；与 ShopFacade 的 62 cm worst 形成强烈对比。
- diff 热力图普遍很暗（室内 chess 场景几乎无动态物体、无 sky 区，diff 接近 0）；这恰好回避了 ShopFacade 的 "diff 被动态物体污染" 问题。

**对比**：

- 内部：best vs worst — 都很好，worst 也只是相对差，不是失败。
- 跨数据集：和 ShopFacade 的 worst（62 cm，集中在 seq1）对照，证明 7Scenes 已是饱和 benchmark。

**论文用法**

- 主文 qualitative 一行（best 1 + worst 1）即可；副图 `diff` 用同一色阶（vmin=0, vmax=0.5）和 ShopFacade 比，可视化 "indoor 比 outdoor 更稳定"。
- 在 7Scenes 这种饱和场景，worst-K 的故事是 "**没有失败模式**"——diff 仍很暗，体现训练覆盖完备。

---

## 任务 3 · 轨迹鸟瞰 + per-frame TE

**保存路径**

- `$VIS/03_trajectory__bev_te_heatmap.png`
- `$VIS/03_trajectory__per_frame_te.png`
- `$VIS/03_trajectory__worst_frames.txt`

**子图说明**

- `bev_te_heatmap` —— GT 轨迹（灰，2000 个测试帧形成一团）+ 预测点（按 dense_TE 着色）+ GT→Pred 红线
- `per_frame_te` —— sparse / dense TE 沿采集顺序的曲线，标注 worst-5

**表明**

- chess 的相机轨迹是**稠密、围绕同一物体扫拍**，BEV 上是一个紧密的体积；
- per-frame TE 大部分时间 < 1 cm，零星 spike < 4 cm；和 ShopFacade 的 spike-cluster 不同，这里 spike 是**孤立**而非连续。

**体现**

- worst-5 仍集中在 seq-03 的某些 frame，但 frame index 不相邻（905/301/491/299/222），说明问题是**单帧偶发**而不是轨迹段失败；
- BEV 看不到 GT→Pred 的明显红线，因为偏差小于轨迹尺度的 1%。

**对比**：sparse vs dense 两条曲线几乎贴在一起，dense 略低；和 ShopFacade 的明显差距形成对比。

**论文用法**

- "**failure mode 不是空间簇而是单帧噪声**"——可以在 supplementary 一句话写完。
- BEV 颜色集中在低 TE（绿端），可作为"模型在轨迹上整体均匀准确"的支撑。

---

## 任务 4 · Landmarks 投影 + 全局散点

**保存路径**

- 每帧 3 张（5 帧 × 3）：`gt`（干净 GT 参考）/ `overlay_all` / `overlay_landmarks`
  - `$VIS/04_landmarks__{frame}__gt.png`
  - `$VIS/04_landmarks__{frame}__overlay_all.png`
  - `$VIS/04_landmarks__{frame}__overlay_landmarks.png`
- 全局：
  - `$VIS/04_landmarks__scatter_XZ.png`
  - `$VIS/04_landmarks__scatter_XY.png`
- 数据来源：`map_7scenes/chess_mini/detector/sampled_idx.pkl`

**实际数字**

- 总 Gaussian：301571
- 选中 landmarks：16384（5.4%）
- 每帧可见 landmarks：4692 ~ 10351（视角不同覆盖度差异）

**表明**：detector 选出的 16384 landmark 在 chess 桌面 / 棋盘 / 周边墙角都有分布。

**体现**

- `overlay_all` 是稠密的灰云，`overlay_landmarks` 是稀疏但层次分明的彩色点（红近蓝远）；
- 不同视角下 landmark 可见数差异（4692 vs 10351）反映视角扫到的物体面积差异，但没有出现"某个视角完全没 landmark"的情况——监督覆盖均衡。

**对比**：同帧 all vs landmarks；XZ vs XY 双视图。

**论文用法**

- 论 "**采样压缩 18.4× 仍保留场景结构**"——配 `scatter_XZ` + 1 张 `overlay_landmarks`。
- 7Scenes 是 sub-cm benchmark，能在压缩 18× 的 landmark 上做到 99% 2cm/2° recall，是个有力证据。

---

## 任务 5 · Feature PCA

**保存路径**

- 每帧 4 张（5 帧 × 4）：
  - `$VIS/05_feat_pca__{frame}__gt.png`
  - `$VIS/05_feat_pca__{frame}__rendered_rgb.png`
  - `$VIS/05_feat_pca__{frame}__sp_pca.png`
  - `$VIS/05_feat_pca__{frame}__rendered_pca.png`
- 实际尺寸：480×640（feature map 分辨率）

**表明**：训练得到的 Gaussian feature 是否复现了 SuperPoint 的语义结构。

**体现**：room-scale 场景下纹理边缘（棋盘格、桌面边）在 sp_pca 与 rendered_pca 上颜色对齐良好；rendered_rgb 与 GT 几乎一致（再次印证 task 2 的 sub-cm 对齐质量）。

**对比**

- 横向：oracle (SP from GT) vs rendered。
- 纵向：5 个 chess 视角下都对齐稳定。

**论文用法**

- 主文 method 章节首图候选——chess 因为没有动态/天空干扰，**特征对齐效果直观，作图比 ShopFacade 更适合放主文**。
- 可在副图算每帧 sp_pca vs rendered_pca 的 cosine 平均值作为定量补充。

---

## 任务 6 · Stuff/Sky/Undistort mask

**未跑**：7Scenes/chess 是室内 RGB-D，没有 `masks.pkl`（不需要 sky/stuff 监督屏蔽）。`run_all.py` 已自动跳过，输出 `[skip 06] no masks.pkl provided or not found`。

如果要做 indoor segmentation overlay，需要单独流水线（不在 STDLoc preprocessing 里）。

---

## chess vs ShopFacade 关键对比

| 指标 | ShopFacade | chess |
|---|---|---|
| 类型 | 室外、单建筑 | 室内、桌面物体 |
| N | 103 | 2000 |
| dense med_TE | 2.17 cm | **0.50 cm** |
| dense med_AE | 0.105° | 0.143° |
| 2cm/2° recall | 45.6% | **99.1%** |
| 5cm/5° recall | 81.6% | **100%** |
| dense worst-1 TE | 62.7 cm | 3.74 cm |
| 失败模式 | sequence-level cluster (seq1 idx 25-34) | 孤立单帧 spike |
| diff 主导噪声 | 行人/天空 | 几乎无（建议主文用 chess 做 qualitative） |

---

## 论文中的整体编排建议（chess）

**Main paper**

- 表 1：`summary.json` 的两数据集 sparse vs dense 数字对照。
- 图 X：**chess** 任务 5 的 4-列 feature PCA 拼图（best 1 帧）—— method 核心；建议优先用 chess 而非 ShopFacade，因为没有动态干扰更"干净"。
- 图 Y：chess 任务 2 best 1 + worst 1（GT/Render/diff）—— 展示 sub-cm 对齐质量。

**Supplementary**

- §A —— chess 任务 1 全部子图 + ShopFacade 同步对照。
- §B —— chess 任务 3 BEV 显示"无 cluster failure"，和 ShopFacade 的 cluster 形成对比。
- §C —— chess 任务 4 landmark coverage（16384/301571 = 5.4%）。
- §D —— chess 任务 5 feature PCA 多视角对齐稳定。

**句式（可直接抄改）**

- 任务 1 → *"On 7Scenes/chess, dense already saturates 5cm/5° (100%), with median TE further halved (0.89→0.50 cm) and 2cm/2° recall reaching 99.1%."*
- 任务 3 → *"Worst-5 frames are isolated singletons (no spatial cluster), distinct from outdoor ShopFacade where failures concentrate in a single capture sequence."*
- 任务 5 → *"Indoor chess provides a clean substrate for feature-PCA visualization since no transient or sky regions contaminate the diff signal."*

---

## 一键复跑

```bash
RUN=results/map_7scenes_chess_mini-20260420_175102
/root/miniconda3/envs/stdloc/bin/python -m vis_eval.run_all \
    --model-path map_7scenes/chess_mini \
    --results   $RUN/results.json \
    --out       $RUN/vis \
    --k 5 --load-iter 2000
```

> 7Scenes/chess 没有 `masks.pkl`，task 6 自动跳过。
> 仅跑 CPU 任务（1/3）：加 `--skip-gpu`。
