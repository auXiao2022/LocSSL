"""Task 1: AE/TE error distribution + scatter + recall curves.

Each panel is saved as its own PNG (no overwriting):
  01_error_dist__hist_AE.png
  01_error_dist__hist_TE.png
  01_error_dist__scatter_AE_vs_TE.png
  01_error_dist__recall_curve.png
  01_error_dist__summary.txt
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .io_utils import EvalArrays, ensure_dir, extract_arrays, load_results, run_label_from_path


RECALL_LEVELS = [
    (2.0, 2.0, "2cm/2deg"),
    (5.0, 5.0, "5cm/5deg"),
    (200.0, 5.0, "2m/5deg"),
    (500.0, 10.0, "5m/10deg"),
]

PREFIX = "01_error_dist"


def _save(fig, out_path):
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"saved: {out_path}")


def _hist(sparse_vals, dense_vals, xlabel, title, out_path, log=True):
    fig, ax = plt.subplots(figsize=(7, 5))
    lo = min(sparse_vals.min(), dense_vals.min())
    hi = max(sparse_vals.max(), dense_vals.max())
    if log:
        lo = max(float(lo), 1e-3)
        bins = np.logspace(np.log10(lo), np.log10(float(hi) + 1e-6), 40)
        ax.set_xscale("log")
    else:
        bins = np.linspace(lo, hi, 40)
    ax.hist(sparse_vals, bins=bins, alpha=0.55,
            label=f"sparse (med={np.median(sparse_vals):.3g})", color="#d95f02")
    ax.hist(dense_vals, bins=bins, alpha=0.55,
            label=f"dense (med={np.median(dense_vals):.3g})", color="#1b9e77")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    _save(fig, out_path)


def _scatter(arr: EvalArrays, out_path, run_label):
    fig, ax = plt.subplots(figsize=(7, 6))
    ae, te, inl = arr.dense_ae, arr.dense_te, arr.dense_inliers
    ok = (te <= 5.0) & (ae <= 5.0)
    sizes = 8 + 60 * (inl / max(int(inl.max()), 1))
    ax.scatter(te[ok], ae[ok], s=sizes[ok], c="#1b9e77", alpha=0.75,
               label=f"<=5cm/5deg ({int(ok.sum())}/{len(ok)})", edgecolors="none")
    ax.scatter(te[~ok], ae[~ok], s=sizes[~ok], c="#d95f02", alpha=0.75,
               label=f"fail ({int((~ok).sum())})", edgecolors="none")
    for v in (2.0, 5.0):
        ax.axvline(v, color="gray", lw=0.5, ls=":" if v == 2 else "--")
        ax.axhline(v, color="gray", lw=0.5, ls=":" if v == 2 else "--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("dense TE (cm)")
    ax.set_ylabel("dense AE (deg)")
    ax.set_title(f"dense AE vs TE — {run_label} (size=inliers)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="upper left")
    _save(fig, out_path)


def _recall(arr: EvalArrays, out_path, run_label):
    fig, ax = plt.subplots(figsize=(7, 5))
    te_thr = np.logspace(np.log10(0.1), np.log10(max(float(arr.dense_te.max()), 100.0)), 100)
    for vals_te, vals_ae, name, color in [
        (arr.sparse_te, arr.sparse_ae, "sparse", "#d95f02"),
        (arr.dense_te, arr.dense_ae, "dense", "#1b9e77"),
    ]:
        rec = [((vals_te <= t) & (vals_ae <= 5.0)).mean() for t in te_thr]
        ax.plot(te_thr, rec, color=color, lw=1.8, label=name)
    ax.set_xscale("log")
    ax.set_xlabel("TE threshold (cm), AE<=5deg")
    ax.set_ylabel("recall")
    ax.set_ylim(0, 1.02)
    for thr in (2.0, 5.0):
        ax.axvline(thr, color="gray", lw=0.5, ls="--")
    ax.set_title(f"Recall curve — {run_label}")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    _save(fig, out_path)


def _summary_text(arr: EvalArrays) -> str:
    lines = ["[summary]"]
    for mode, ae, te in [
        ("sparse", arr.sparse_ae, arr.sparse_te),
        ("dense", arr.dense_ae, arr.dense_te),
    ]:
        line = f"  {mode:6s}  med_AE={np.median(ae):.3f}deg  med_TE={np.median(te):.3f}cm"
        for te_thr, ae_thr, label in RECALL_LEVELS:
            r = ((te <= te_thr) & (ae <= ae_thr)).mean()
            line += f"  {label}={r*100:.1f}%"
        lines.append(line)
    return "\n".join(lines)


def make_plots(results_json: str, out_dir: str, run_label: str | None = None):
    res = load_results(results_json)
    arr = extract_arrays(res)
    ensure_dir(out_dir)
    if run_label is None:
        run_label = run_label_from_path(results_json)

    _hist(arr.sparse_ae, arr.dense_ae, "AE (deg)",
          f"Angular error — {run_label}",
          os.path.join(out_dir, f"{PREFIX}__hist_AE.png"), log=True)
    _hist(arr.sparse_te, arr.dense_te, "TE (cm)",
          f"Translation error — {run_label}",
          os.path.join(out_dir, f"{PREFIX}__hist_TE.png"), log=True)
    _scatter(arr, os.path.join(out_dir, f"{PREFIX}__scatter_AE_vs_TE.png"), run_label)
    _recall(arr, os.path.join(out_dir, f"{PREFIX}__recall_curve.png"), run_label)

    summary = _summary_text(arr)
    with open(os.path.join(out_dir, f"{PREFIX}__summary.txt"), "w") as f:
        f.write(f"run: {run_label}\nN: {len(res)}\n{summary}\n")
    print(summary)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    make_plots(args.results, args.out)


if __name__ == "__main__":
    main()
