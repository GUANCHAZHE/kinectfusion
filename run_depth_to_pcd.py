#!/usr/bin/env python3
"""
Convert aligned depth PNGs (uint16, mm) into per-frame ASCII PCD files.

No filtering/denoising/downsampling is applied.
Each frame is projected independently in camera_color_optical_frame.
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
DEFAULT_OUT_DIR = "/home/cooper/kinectfusion/data/pcd"
DEFAULT_MANIFEST = "/home/cooper/kinectfusion/data/pcd_manifest.txt"
DEFAULT_PCD_STATS = "/home/cooper/kinectfusion/data/pcd_stats.json"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Convert depth_aligned PNGs to per-frame ASCII PCD files",
    )
    p.add_argument("--depth-dir", default=DEFAULT_DEPTH_DIR, help="Directory with depth PNG files")
    p.add_argument("--stats-json", default=DEFAULT_STATS_JSON, help="Input export_stats.json path")
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Output directory for .pcd files")
    p.add_argument("--glob", default="*.png", dest="glob_pattern", help="Depth image glob pattern")
    p.add_argument("--manifest-out", default=DEFAULT_MANIFEST, help="Output manifest txt path")
    p.add_argument("--pcd-stats-out", default=DEFAULT_PCD_STATS, help="Output pcd stats json path")
    return p.parse_args()


def load_color_intrinsics(stats_json_path: str) -> Dict[str, object]:
    with open(stats_json_path, "r", encoding="utf-8") as f:
        stats = json.load(f)

    color = stats["camera_params"]["color"]
    K = np.array(color["K"], dtype=np.float64).reshape(3, 3)
    return {
        "frame_id": color["frame_id"],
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


def cleanup_pcd_files(out_dir: str) -> int:
    os.makedirs(out_dir, exist_ok=True)
    removed = 0
    for name in os.listdir(out_dir):
        if name.lower().endswith(".pcd"):
            os.remove(os.path.join(out_dir, name))
            removed += 1
    return removed


def main() -> None:
    args = parse_args()
    t0 = time.time()

    if not os.path.isdir(args.depth_dir):
        raise FileNotFoundError(f"Depth directory not found: {args.depth_dir}")
    if not os.path.isfile(args.stats_json):
        raise FileNotFoundError(f"Stats json not found: {args.stats_json}")

    intr = load_color_intrinsics(args.stats_json)
    width = int(intr["width"])
    height = int(intr["height"])
    K = intr["K"]
    frame_id = str(intr["frame_id"])

    pattern = os.path.join(args.depth_dir, args.glob_pattern)
    depth_files = sorted(glob.glob(pattern))
    if not depth_files:
        raise RuntimeError(f"No depth files matched: {pattern}")

    removed_old = cleanup_pcd_files(args.out_dir)
    x_norm, y_norm = build_normalized_rays(width, height, K)

    manifest_rows: List[Tuple[int, str, str, int]] = []
    point_counts: List[int] = []

    print(f"[info] depth files: {len(depth_files)}")
    print(f"[info] removed old pcd files: {removed_old}")
    for idx, depth_path in enumerate(depth_files):
        depth_name = os.path.basename(depth_path)
        stem, _ = os.path.splitext(depth_name)
        pcd_name = f"{stem}.pcd"
        pcd_path = os.path.join(args.out_dir, pcd_name)

        depth_mm = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        if depth_mm is None:
            raise RuntimeError(f"Failed to read depth image: {depth_path}")
        if depth_mm.dtype != np.uint16:
            raise RuntimeError(f"Depth image must be uint16, got {depth_mm.dtype} for {depth_path}")
        if depth_mm.shape != (height, width):
            raise RuntimeError(
                f"Depth shape mismatch for {depth_path}: got {depth_mm.shape}, expected {(height, width)}"
            )

        points = depth_mm_to_xyz(depth_mm, x_norm, y_norm)
        write_pcd_ascii(pcd_path, points)

        n_points = int(points.shape[0])
        manifest_rows.append((idx, depth_name, pcd_name, n_points))
        point_counts.append(n_points)

        if (idx + 1) % 100 == 0 or idx == len(depth_files) - 1:
            print(f"[progress] {idx + 1}/{len(depth_files)}")

    with open(args.manifest_out, "w", encoding="utf-8") as f:
        f.write("# idx depth_png pcd_file points_count\n")
        for idx, depth_name, pcd_name, n_points in manifest_rows:
            f.write(f"{idx:06d} {depth_name} {pcd_name} {n_points}\n")

    elapsed_sec = time.time() - t0
    total_points = int(np.sum(point_counts))
    pcd_stats = {
        "depth_dir": args.depth_dir,
        "out_dir": args.out_dir,
        "manifest_file": args.manifest_out,
        "frame_id": frame_id,
        "glob": args.glob_pattern,
        "files_processed": len(depth_files),
        "pcd_files_written": len(manifest_rows),
        "total_points": total_points,
        "points_per_frame_min": int(np.min(point_counts)),
        "points_per_frame_max": int(np.max(point_counts)),
        "points_per_frame_mean": float(np.mean(point_counts)),
        "image_width": width,
        "image_height": height,
        "intrinsics_color_k": K.reshape(-1).tolist(),
        "elapsed_sec": float(elapsed_sec),
    }

    with open(args.pcd_stats_out, "w", encoding="utf-8") as f:
        json.dump(pcd_stats, f, indent=2)

    print("=== Done ===")
    print(f"pcd_files_written: {len(manifest_rows)}")
    print(f"total_points: {total_points}")
    print(
        "points_per_frame(min/mean/max): "
        f"{pcd_stats['points_per_frame_min']}/"
        f"{pcd_stats['points_per_frame_mean']:.2f}/"
        f"{pcd_stats['points_per_frame_max']}"
    )
    print(f"elapsed_sec: {elapsed_sec:.3f}")
    print(f"manifest: {args.manifest_out}")
    print(f"pcd_stats: {args.pcd_stats_out}")


if __name__ == "__main__":
    main()
