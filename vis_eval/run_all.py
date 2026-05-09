"""Run all 6 visualization tasks for one eval run.

Usage:
  python -m vis_eval.run_all \
      --model-path map_cambridge/ShopFacade_mini \
      --results results/map_cambridge_ShopFacade_mini-20260420_231958/results.json \
      --masks datasets/cambridge/ShopFacade/processed/masks.pkl \
      --out results/map_cambridge_ShopFacade_mini-20260420_231958/vis \
      --k 5 --load-iter 2000

Each task is fenced in try/except so a single failure does not stop the rest.
"""
from __future__ import annotations

import argparse
import os
import traceback


def _run(label, fn, *a, **kw):
    print(f"\n========== {label} ==========")
    try:
        fn(*a, **kw)
    except Exception as e:
        print(f"[ERROR] {label} failed: {e}")
        traceback.print_exc()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--masks", default=None,
                    help="masks.pkl path (task 6); skip if not given/missing")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--load-iter", type=int, default=2000)
    ap.add_argument("--task2-target-height", type=int, default=None,
                    help="task 2: resize gt/render/diff to this height for cross-dataset layout")
    ap.add_argument("--skip-gpu", action="store_true",
                    help="only run CPU-only tasks (1, 3, 6)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    from . import plot_error_dist, plot_trajectory, plot_mask_overlay
    _run("01 error_dist", plot_error_dist.make_plots, args.results, args.out)
    _run("03 trajectory", plot_trajectory.make_plots, args.results, args.out, top_k=args.k)
    if args.masks and os.path.exists(args.masks):
        _run("06 mask_overlay", plot_mask_overlay.make_plots, args.masks, args.out, k=args.k)
    else:
        print("[skip 06] no masks.pkl provided or not found")

    if args.skip_gpu:
        print("\n[skip-gpu] done CPU tasks only.")
        return

    from . import plot_best_worst, plot_landmarks, plot_feature_pca
    _run("02 best_worst", plot_best_worst.make_plots,
         args.model_path, args.results, args.out, k=args.k, load_iter=args.load_iter,
         target_height=args.task2_target_height)
    _run("04 landmarks", plot_landmarks.make_plots,
         args.model_path, args.out, k=args.k, load_iter=args.load_iter)
    _run("05 feature_pca", plot_feature_pca.make_plots,
         args.model_path, args.out, k=args.k, load_iter=args.load_iter)

    print(f"\nALL DONE -> {args.out}")


if __name__ == "__main__":
    main()
