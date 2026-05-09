"""Task 3: bird-eye trajectory + per-frame TE.

Each panel is its own PNG:
  03_trajectory__bev_te_heatmap.png
  03_trajectory__per_frame_te.png
  03_trajectory__worst_frames.txt
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .io_utils import (
    auto_birdview_axes,
    ensure_dir,
    extract_arrays,
    load_results,
    run_label_from_path,
    w2c_to_camera_center,
)

AXIS_NAME = ["X", "Y", "Z"]
PREFIX = "03_trajectory"


def _save(fig, out_path):
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"saved: {out_path}")


def _bev(arr, out_path, run_label, top_k):
    gt_c = w2c_to_camera_center(arr.gt_w2c)
    pd_c = w2c_to_camera_center(arr.pred_dense_w2c)
    a, b = auto_birdview_axes(gt_c)

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.plot(gt_c[:, a], gt_c[:, b], "-", color="lightgray", lw=1.0,
            zorder=1, label="GT path")
    ax.scatter(gt_c[:, a], gt_c[:, b], s=12, c="dimgray", zorder=2, label="GT cam")
    for i in range(len(gt_c)):
        ax.plot([gt_c[i, a], pd_c[i, a]], [gt_c[i, b], pd_c[i, b]],
                "-", color="lightcoral", lw=0.6, alpha=0.7, zorder=3)
    sc = ax.scatter(pd_c[:, a], pd_c[:, b], c=arr.dense_te, cmap="viridis",
                    s=24, zorder=4, edgecolors="black", linewidths=0.3,
                    label="dense pred")
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("dense TE (cm)")

    worst = np.argsort(-arr.dense_te)[:top_k]
    for idx in worst:
        ax.annotate(f"#{idx} {arr.dense_te[idx]:.1f}cm",
                    (pd_c[idx, a], pd_c[idx, b]), fontsize=7,
                    xytext=(4, 4), textcoords="offset points", color="crimson")

    ax.set_xlabel(f"{AXIS_NAME[a]} (m)")
    ax.set_ylabel(f"{AXIS_NAME[b]} (m)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title(f"BEV trajectory ({AXIS_NAME[a]}-{AXIS_NAME[b]}) — {run_label}")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    _save(fig, out_path)
    return worst


def _per_frame(arr, worst, out_path, run_label, top_k):
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(arr.dense_te))
    ax.plot(x, arr.sparse_te, "-", color="#d95f02", lw=1.0, alpha=0.8, label="sparse TE")
    ax.plot(x, arr.dense_te, "-", color="#1b9e77", lw=1.4, label="dense TE")
    ax.scatter(worst, arr.dense_te[worst], color="crimson", s=40, zorder=5,
               label=f"worst-{top_k}")
    ax.axhline(2.0, color="gray", lw=0.5, ls=":")
    ax.axhline(5.0, color="gray", lw=0.7, ls="--")
    ax.set_xlabel("frame index")
    ax.set_ylabel("TE (cm)")
    ax.set_yscale("log")
    ax.set_title(f"Per-frame TE — {run_label}")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    _save(fig, out_path)


def make_plots(results_json: str, out_dir: str, run_label: str | None = None,
               top_k: int = 5):
    res = load_results(results_json)
    arr = extract_arrays(res)
    ensure_dir(out_dir)
    if run_label is None:
        run_label = run_label_from_path(results_json)

    worst = _bev(arr, os.path.join(out_dir, f"{PREFIX}__bev_te_heatmap.png"),
                 run_label, top_k)
    _per_frame(arr, worst,
               os.path.join(out_dir, f"{PREFIX}__per_frame_te.png"),
               run_label, top_k)

    lines = ["rank\tidx\tdense_TE_cm\tdense_AE_deg\tsparse_TE_cm\tsparse_AE_deg"]
    for r, i in enumerate(worst):
        lines.append(
            f"{r}\t{int(i)}\t{arr.dense_te[i]:.3f}\t{arr.dense_ae[i]:.3f}\t"
            f"{arr.sparse_te[i]:.3f}\t{arr.sparse_ae[i]:.3f}"
        )
    with open(os.path.join(out_dir, f"{PREFIX}__worst_frames.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"worst-{top_k} frame indices: {[int(i) for i in worst]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args()
    make_plots(args.results, args.out, top_k=args.top_k)


if __name__ == "__main__":
    main()
