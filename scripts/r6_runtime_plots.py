from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_run(run_dir: Path):
    summary = json.loads((run_dir / "summary.json").read_text())
    results = json.loads((run_dir / "results.json").read_text())
    runtimes = [r["runtime"] for r in results if "runtime" in r]
    total = np.array([r["total_ms"] for r in runtimes], dtype=float)
    feature = np.array([r["feature_ms"] for r in runtimes], dtype=float)
    sparse = np.array([r["sparse_ms"] for r in runtimes], dtype=float)
    dense = np.array([r["dense_ms"] for r in runtimes], dtype=float)
    te = np.array([r.get("dense_TE", np.nan) for r in results], dtype=float)
    return summary, results, feature, sparse, dense, total, te


def label_from_summary(summary, run_dir: Path):
    model = summary.get("model_path", run_dir.name)
    return model.replace("map_7scenes/", "7Scenes/").replace("map_cambridge/", "Cambridge/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("runs", nargs="+")
    args = ap.parse_args()

    run_root = Path(args.run_root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    plot_items = []
    for run in args.runs:
        run_dir = Path(run)
        if not run_dir.is_absolute():
            run_dir = run_root / run_dir
        summary, results, feature, sparse, dense, total, te = load_run(run_dir)
        label = label_from_summary(summary, run_dir)
        rt = summary["runtime"]
        rows.append({
            "scene": label,
            "num_queries": rt["num_queries"],
            "mean_feature_ms": rt["mean_feature_ms"],
            "mean_sparse_ms": rt["mean_sparse_ms"],
            "mean_dense_ms": rt["mean_dense_ms"],
            "mean_total_ms": rt["mean_total_ms"],
            "median_total_ms": rt["median_total_ms"],
            "fps": rt["fps"],
        })
        plot_items.append((label, feature, sparse, dense, total, te))

    csv_path = out_dir / "runtime_summary.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    labels = [r["scene"] for r in rows]
    feature_means = np.array([r["mean_feature_ms"] for r in rows])
    sparse_means = np.array([r["mean_sparse_ms"] for r in rows])
    dense_means = np.array([r["mean_dense_ms"] for r in rows])
    x = np.arange(len(rows))

    plt.figure(figsize=(8, 4.2))
    plt.bar(x, feature_means, label="Feature", color="#4C78A8")
    plt.bar(x, sparse_means, bottom=feature_means, label="Sparse", color="#F58518")
    plt.bar(x, dense_means, bottom=feature_means + sparse_means, label="Dense", color="#54A24B")
    totals = feature_means + sparse_means + dense_means
    for i, total in enumerate(totals):
        plt.text(i, total + max(totals) * 0.02, f"{total:.1f} ms", ha="center", va="bottom", fontsize=9)
    plt.xticks(x, labels, rotation=12, ha="right")
    plt.ylabel("Runtime per query (ms)")
    plt.title("LoFG Online Runtime Breakdown")
    plt.legend(frameon=False, ncol=3)
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_dir / "runtime_breakdown.png", dpi=220)
    plt.close()

    for label, feature, sparse, dense, total, te in plot_items:
        safe = label.replace("/", "_").replace(" ", "_")
        frames = np.arange(len(total))
        plt.figure(figsize=(9, 3.6))
        plt.plot(frames, total, lw=1.2, color="#4C78A8", label="Total")
        plt.axhline(np.mean(total), color="#E45756", ls="--", lw=1.0, label=f"Mean {np.mean(total):.1f} ms")
        plt.xlabel("Query index")
        plt.ylabel("Runtime (ms)")
        plt.title(f"Per-frame Online Runtime: {label}")
        plt.grid(alpha=0.25)
        plt.legend(frameon=False)
        plt.tight_layout()
        plt.savefig(out_dir / f"runtime_per_frame_{safe}.png", dpi=220)
        plt.close()

        plt.figure(figsize=(5.5, 4.2))
        plt.scatter(total, te, s=28, c=np.arange(len(total)), cmap="viridis", alpha=0.85, edgecolors="none")
        plt.xlabel("Total runtime (ms)")
        plt.ylabel("Translation error (cm)")
        plt.title(f"Runtime vs. Error: {label}")
        plt.grid(alpha=0.25)
        cb = plt.colorbar()
        cb.set_label("Query index")
        plt.tight_layout()
        plt.savefig(out_dir / f"runtime_vs_error_{safe}.png", dpi=220)
        plt.close()

    print(f"Wrote {csv_path}")
    print(f"Wrote figures to {out_dir}")


if __name__ == "__main__":
    main()
