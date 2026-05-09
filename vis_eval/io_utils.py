"""IO helpers for parsing STDLoc eval results.json (CPU-only)."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class EvalArrays:
    sparse_ae: np.ndarray   # (N,) deg
    sparse_te: np.ndarray   # (N,) cm
    dense_ae: np.ndarray    # (N,) deg
    dense_te: np.ndarray    # (N,) cm
    dense_inliers: np.ndarray  # (N,) int
    sparse_inliers: np.ndarray  # (N,) int
    gt_w2c: np.ndarray      # (N, 4, 4)
    pred_dense_w2c: np.ndarray  # (N, 4, 4)
    pred_sparse_w2c: np.ndarray  # (N, 4, 4)


def load_results(json_path: str) -> List[dict]:
    with open(json_path, "r") as f:
        return json.load(f)


def _pick_dense_entry(entry: dict) -> dict:
    """results.json 'dense' 字段可能是 list（多档）也可能是 dict。取第一个。"""
    d = entry["dense"]
    if isinstance(d, list):
        return d[0]
    return d


def extract_arrays(results: List[dict]) -> EvalArrays:
    n = len(results)
    sparse_ae = np.zeros(n, dtype=np.float32)
    sparse_te = np.zeros(n, dtype=np.float32)
    dense_ae = np.zeros(n, dtype=np.float32)
    dense_te = np.zeros(n, dtype=np.float32)
    dense_in = np.zeros(n, dtype=np.int64)
    sparse_in = np.zeros(n, dtype=np.int64)
    gt = np.zeros((n, 4, 4), dtype=np.float32)
    pd = np.zeros((n, 4, 4), dtype=np.float32)
    ps = np.zeros((n, 4, 4), dtype=np.float32)
    for i, e in enumerate(results):
        sparse_ae[i] = e["sparse_AE"]
        sparse_te[i] = e["sparse_TE"]
        dense_ae[i] = e["dense_AE"]
        dense_te[i] = e["dense_TE"]
        gt[i] = np.array(e["gt_pose_w2c"], dtype=np.float32)
        ps[i] = np.array(e["sparse"]["pose_w2c"], dtype=np.float32)
        sparse_in[i] = int(e["sparse"].get("inliers", 0))
        de = _pick_dense_entry(e)
        pd[i] = np.array(de["pose_w2c"], dtype=np.float32)
        dense_in[i] = int(de.get("inliers", 0))
    return EvalArrays(
        sparse_ae=sparse_ae, sparse_te=sparse_te,
        dense_ae=dense_ae, dense_te=dense_te,
        dense_inliers=dense_in, sparse_inliers=sparse_in,
        gt_w2c=gt, pred_dense_w2c=pd, pred_sparse_w2c=ps,
    )


def w2c_to_camera_center(w2c: np.ndarray) -> np.ndarray:
    """w2c: (..., 4, 4) -> cam center in world: -R^T t. Returns (..., 3)."""
    R = w2c[..., :3, :3]
    t = w2c[..., :3, 3]
    # C = -R^T @ t
    Rt = np.swapaxes(R, -1, -2)
    C = -np.einsum("...ij,...j->...i", Rt, t)
    return C


def auto_birdview_axes(points: np.ndarray) -> Tuple[int, int]:
    """Pick the two axes with the largest variance for a 2D bird-eye view."""
    var = points.reshape(-1, 3).var(axis=0)
    order = np.argsort(-var)
    a, b = sorted([int(order[0]), int(order[1])])
    return a, b


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def run_label_from_path(results_json_path: str) -> str:
    """results/<run_dir>/results.json -> <run_dir>"""
    return os.path.basename(os.path.dirname(os.path.abspath(results_json_path)))
