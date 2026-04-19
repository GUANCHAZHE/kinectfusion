#!/usr/bin/env python3
"""
Process first N aligned depth frames with:
1) Range filtering
2) Mask-normalized bilateral denoising
3) Per-pixel temporal Bayesian fusion (1D Kalman-style)
Then export filtered depth PNG + per-frame ASCII PCD.
"""

import argparse
import glob
import json
import os
import time
from typing import Dict, List, Tuple

import cv2
import numpy as np


DEFAULT_DEPTH_DIR = "/home/cooper/kinectfusion/data/depth_aligned"
DEFAULT_STATS_JSON = "/home/cooper/kinectfusion/data/export_stats.json"
DEFAULT_NUM_FRAMES = 50
DEFAULT_MIN_DEPTH_M = 0.3
DEFAULT_MAX_DEPTH_M = 4.0
DEFAULT_OUT_DEPTH_DIR = "/home/cooper/kinectfusion/data/depth_filtered_50"
DEFAULT_OUT_PCD_DIR = "/home/cooper/kinectfusion/data/pcd_filtered_50"
DEFAULT_MANIFEST = "/home/cooper/kinectfusion/data/filtered50_manifest.txt"
DEFAULT_STATS_OUT = "/home/cooper/kinectfusion/data/filtered50_stats.json"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Range-filter + bilateral + temporal Bayes on first N depth frames, then export PNG+PCD",
    )
    p.add_argument("--depth-dir", default=DEFAULT_DEPTH_DIR)
    p.add_argument("--stats-json", default=DEFAULT_STATS_JSON)
    p.add_argument("--num-frames", type=int, default=DEFAULT_NUM_FRAMES)
    p.add_argument("--min-depth-m", type=float, default=DEFAULT_MIN_DEPTH_M)
    p.add_argument("--max-depth-m", type=float, default=DEFAULT_MAX_DEPTH_M)
    p.add_argument("--out-depth-dir", default=DEFAULT_OUT_DEPTH_DIR)
    p.add_argument("--out-pcd-dir", default=DEFAULT_OUT_PCD_DIR)
    p.add_argument("--manifest-out", default=DEFAULT_MANIFEST)
    p.add_argument("--stats-out", default=DEFAULT_STATS_OUT)
    p.add_argument("--bilateral-d", type=int, default=5)
    p.add_argument("--bilateral-sigma-color-m", type=float, default=0.04)
    p.add_argument("--bilateral-sigma-space", type=float, default=3.0)
    p.add_argument("--bayes-process-noise-m", type=float, default=0.01)
    p.add_argument("--bayes-measurement-noise-m", type=float, default=0.02)
    p.add_argument("--glob", default="*.png", dest="glob_pattern")
    return p.parse_args()


def load_color_intrinsics(stats_json_path: str) -> Dict[str, object]:
    with open(stats_json_path, "r", encoding="utf-8") as f:
        stats = json.load(f)
    color = stats["camera_params"]["color"]
    K = np.array(color["K"], dtype=np.float64).reshape(3, 3)
    return {
        "frame_id": str(color["frame_id"]),
        "width": int(color["width"]),
        "height": int(color["height"]),
        "K": K,
    }


def build_normalized_rays(width: int, height: int, K: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    u = np.arange(width, dtype=np.float32)
    v = np.arange(height, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)
    x_norm = ((uu - cx) / fx).reshape(-1)
    y_norm = ((vv - cy) / fy).reshape(-1)
    return x_norm, y_norm


def depth_mm_to_xyz(depth_mm: np.ndarray, x_norm: np.ndarray, y_norm: np.ndarray) -> np.ndarray:
    z = depth_mm.reshape(-1).astype(np.float32) / 1000.0
    valid = z > 0.0
    if not np.any(valid):
        return np.zeros((0, 3), dtype=np.float32)
    zv = z[valid]
    xv = x_norm[valid] * zv
    yv = y_norm[valid] * zv
    return np.column_stack((xv, yv, zv)).astype(np.float32, copy=False)


def write_pcd_ascii(path: str, points: np.ndarray) -> None:
    n = int(points.shape[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write("# .PCD v0.7 - Point Cloud Data file format\n")
        f.write("VERSION 0.7\n")
        f.write("FIELDS x y z\n")
        f.write("SIZE 4 4 4\n")
        f.write("TYPE F F F\n")
        f.write("COUNT 1 1 1\n")
        f.write(f"WIDTH {n}\n")
        f.write("HEIGHT 1\n")
        f.write("VIEWPOINT 0 0 0 1 0 0 0\n")
        f.write(f"POINTS {n}\n")
        f.write("DATA ascii\n")
        if n > 0:
            np.savetxt(f, points, fmt="%.6f %.6f %.6f")


def cleanup_ext_files(dir_path: str, ext: str) -> int:
    os.makedirs(dir_path, exist_ok=True)
    removed = 0
    for name in os.listdir(dir_path):
        if name.lower().endswith(ext.lower()):
            os.remove(os.path.join(dir_path, name))
            removed += 1
    return removed


def range_gate(depth_m: np.ndarray, min_depth_m: float, max_depth_m: float) -> np.ndarray:
    valid = (depth_m >= min_depth_m) & (depth_m <= max_depth_m) & np.isfinite(depth_m)
    out = np.zeros_like(depth_m, dtype=np.float32)
    out[valid] = depth_m[valid]
    return out


def masked_bilateral(
    depth_m: np.ndarray,
    mask: np.ndarray,
    d: int,
    sigma_color_m: float,
    sigma_space: float,
) -> np.ndarray:
    num = cv2.bilateralFilter(depth_m, d=d, sigmaColor=sigma_color_m, sigmaSpace=sigma_space)
    den = cv2.bilateralFilter(mask.astype(np.float32), d=d, sigmaColor=0.1, sigmaSpace=sigma_space)
    out = np.zeros_like(depth_m, dtype=np.float32)
    eps = 1e-6
    valid = den > eps
    out[valid] = num[valid] / den[valid]
    out[~np.isfinite(out)] = 0.0
    return out


def main() -> None:
    args = parse_args()
    if args.num_frames <= 0:
        raise ValueError("--num-frames must be > 0")
    if args.min_depth_m <= 0 or args.max_depth_m <= 0 or args.min_depth_m >= args.max_depth_m:
        raise ValueError("Invalid range: require 0 < min-depth-m < max-depth-m")

    if not os.path.isdir(args.depth_dir):
        raise FileNotFoundError(f"Depth directory not found: {args.depth_dir}")
    if not os.path.isfile(args.stats_json):
        raise FileNotFoundError(f"Stats json not found: {args.stats_json}")

    intr = load_color_intrinsics(args.stats_json)
    frame_id = intr["frame_id"]
    width = int(intr["width"])
    height = int(intr["height"])
    K = intr["K"]

    depth_files_all = sorted(glob.glob(os.path.join(args.depth_dir, args.glob_pattern)))
    if not depth_files_all:
        raise RuntimeError(f"No depth files matched: {os.path.join(args.depth_dir, args.glob_pattern)}")
    depth_files = depth_files_all[: args.num_frames]

    removed_depth = cleanup_ext_files(args.out_depth_dir, ".png")
    removed_pcd = cleanup_ext_files(args.out_pcd_dir, ".pcd")

    x_norm, y_norm = build_normalized_rays(width, height, K)
    q2 = float(args.bayes_process_noise_m) ** 2
    r2 = float(args.bayes_measurement_noise_m) ** 2

    mu = np.zeros((height, width), dtype=np.float32)
    var = np.full((height, width), r2, dtype=np.float32)
    has_state = np.zeros((height, width), dtype=bool)

    manifest_rows: List[Tuple[int, str, str, str, int]] = []
    point_counts: List[int] = []
    t0 = time.time()

    print(f"[info] selected depth frames: {len(depth_files)} / {len(depth_files_all)}")
    print(f"[info] removed old output files: depth_png={removed_depth}, pcd={removed_pcd}")

    for idx, in_path in enumerate(depth_files):
        in_name = os.path.basename(in_path)
        stem, _ = os.path.splitext(in_name)
        filtered_name = f"{stem}.png"
        pcd_name = f"{stem}.pcd"
        out_depth_path = os.path.join(args.out_depth_dir, filtered_name)
        out_pcd_path = os.path.join(args.out_pcd_dir, pcd_name)

        depth_mm = cv2.imread(in_path, cv2.IMREAD_UNCHANGED)
        if depth_mm is None:
            raise RuntimeError(f"Failed to read depth image: {in_path}")
        if depth_mm.dtype != np.uint16:
            raise RuntimeError(f"Depth image must be uint16, got {depth_mm.dtype} for {in_path}")
        if depth_mm.shape != (height, width):
            raise RuntimeError(f"Depth shape mismatch for {in_path}: got {depth_mm.shape}, expected {(height, width)}")

        depth_m = depth_mm.astype(np.float32) / 1000.0
        depth_range = range_gate(depth_m, args.min_depth_m, args.max_depth_m)

        valid_mask = (depth_range > 0.0).astype(np.float32)
        depth_bilateral = masked_bilateral(
            depth_m=depth_range,
            mask=valid_mask,
            d=args.bilateral_d,
            sigma_color_m=args.bilateral_sigma_color_m,
            sigma_space=args.bilateral_sigma_space,
        )
        depth_bilateral = range_gate(depth_bilateral, args.min_depth_m, args.max_depth_m)

        observed = depth_bilateral > 0.0
        state_before = has_state.copy()

        # Predict for existing states.
        var[state_before] = var[state_before] + q2

        # Update existing states with observations.
        update_mask = observed & state_before
        if np.any(update_mask):
            var_pred = var[update_mask]
            gain = var_pred / (var_pred + r2)
            mu_prev = mu[update_mask]
            z_obs = depth_bilateral[update_mask]
            mu[update_mask] = mu_prev + gain * (z_obs - mu_prev)
            var[update_mask] = (1.0 - gain) * var_pred

        # Initialize new states where observation exists but no history.
        init_mask = observed & (~state_before)
        if np.any(init_mask):
            mu[init_mask] = depth_bilateral[init_mask]
            var[init_mask] = r2
            has_state[init_mask] = True

        # Output predicted/updated state with final range gate.
        depth_fused = np.zeros((height, width), dtype=np.float32)
        depth_fused[has_state] = mu[has_state]
        depth_fused = range_gate(depth_fused, args.min_depth_m, args.max_depth_m)

        # Drop states outside final range to avoid stale invalid state propagation.
        drop_mask = has_state & (depth_fused <= 0.0)
        if np.any(drop_mask):
            has_state[drop_mask] = False
            mu[drop_mask] = 0.0
            var[drop_mask] = r2

        out_mm = np.zeros((height, width), dtype=np.uint16)
        out_valid = depth_fused > 0.0
        out_mm[out_valid] = np.clip(np.rint(depth_fused[out_valid] * 1000.0), 1, 65535).astype(np.uint16)

        ok = cv2.imwrite(out_depth_path, out_mm)
        if not ok:
            raise RuntimeError(f"Failed to write filtered depth image: {out_depth_path}")

        points = depth_mm_to_xyz(out_mm, x_norm, y_norm)
        write_pcd_ascii(out_pcd_path, points)

        n_points = int(points.shape[0])
        manifest_rows.append((idx, in_name, filtered_name, pcd_name, n_points))
        point_counts.append(n_points)

        if (idx + 1) % 10 == 0 or (idx + 1) == len(depth_files):
            print(f"[progress] {idx + 1}/{len(depth_files)}")

    with open(args.manifest_out, "w", encoding="utf-8") as f:
        f.write("# idx input_png filtered_png pcd_file points_nonzero_after_filter\n")
        for idx, in_name, filtered_name, pcd_name, n_points in manifest_rows:
            f.write(f"{idx:06d} {in_name} {filtered_name} {pcd_name} {n_points}\n")

    elapsed_sec = time.time() - t0
    stats = {
        "inputs": {
            "depth_dir": args.depth_dir,
            "stats_json": args.stats_json,
            "selected_frames": len(depth_files),
            "selected_from_total": len(depth_files_all),
            "glob": args.glob_pattern,
        },
        "params": {
            "num_frames": args.num_frames,
            "min_depth_m": args.min_depth_m,
            "max_depth_m": args.max_depth_m,
            "bilateral_d": args.bilateral_d,
            "bilateral_sigma_color_m": args.bilateral_sigma_color_m,
            "bilateral_sigma_space": args.bilateral_sigma_space,
            "bayes_process_noise_m": args.bayes_process_noise_m,
            "bayes_measurement_noise_m": args.bayes_measurement_noise_m,
        },
        "camera": {
            "frame_id": frame_id,
            "width": width,
            "height": height,
            "color_k": K.reshape(-1).tolist(),
        },
        "outputs": {
            "out_depth_dir": args.out_depth_dir,
            "out_pcd_dir": args.out_pcd_dir,
            "manifest_out": args.manifest_out,
            "stats_out": args.stats_out,
        },
        "files_written": {
            "depth_png": len(manifest_rows),
            "pcd": len(manifest_rows),
        },
        "points": {
            "total_points": int(np.sum(point_counts)),
            "points_per_frame_min": int(np.min(point_counts)),
            "points_per_frame_max": int(np.max(point_counts)),
            "points_per_frame_mean": float(np.mean(point_counts)),
        },
        "elapsed_sec": float(elapsed_sec),
    }

    with open(args.stats_out, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print("=== Done ===")
    print(f"depth_png_written: {len(manifest_rows)}")
    print(f"pcd_written: {len(manifest_rows)}")
    print(f"total_points: {stats['points']['total_points']}")
    print(
        "points_per_frame(min/mean/max): "
        f"{stats['points']['points_per_frame_min']}/"
        f"{stats['points']['points_per_frame_mean']:.2f}/"
        f"{stats['points']['points_per_frame_max']}"
    )
    print(f"elapsed_sec: {elapsed_sec:.3f}")
    print(f"manifest: {args.manifest_out}")
    print(f"stats: {args.stats_out}")


if __name__ == "__main__":
    main()
