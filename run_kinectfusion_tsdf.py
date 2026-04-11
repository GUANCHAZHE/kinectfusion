#!/usr/bin/env python3
"""
KinectFusion-style offline reconstruction from ROS bag depth stream.

Pipeline:
1) Depth ICP odometry (OpenCV rgbd::ICPOdometry)
2) TSDF fusion in a fixed voxel volume
3) Surface point extraction from near-zero TSDF voxels
"""

import argparse
import json
import math
import os
import time
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np
import rosbag


def parse_dims(text: str) -> Tuple[int, int, int]:
    parts = [p.strip() for p in text.split(',')]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("--volume-dims must be x,y,z (e.g. 96,96,96)")
    dims = tuple(int(p) for p in parts)
    if any(d <= 0 for d in dims):
        raise argparse.ArgumentTypeError("volume dimensions must be > 0")
    return dims


def read_depth_intrinsics(bag_path: str, camera_info_topic: str) -> np.ndarray:
    with rosbag.Bag(bag_path, 'r') as bag:
        for _, msg, _ in bag.read_messages(topics=[camera_info_topic]):
            k = np.array(msg.K, dtype=np.float32).reshape(3, 3)
            return k
    raise RuntimeError(f"No camera_info found on topic: {camera_info_topic}")


def depth_msg_to_meters(msg, max_depth: float) -> np.ndarray:
    enc = msg.encoding.lower()
    if enc == '16uc1':
        depth = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.width).astype(np.float32) / 1000.0
    elif enc == '32fc1':
        depth = np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width)
    else:
        raise RuntimeError(f"Unsupported depth encoding: {msg.encoding}")

    depth[(depth <= 0.0) | (~np.isfinite(depth)) | (depth > max_depth)] = 0.0
    return depth


def invert_se3(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    Ti = np.eye(4, dtype=np.float64)
    Rt = R.T
    Ti[:3, :3] = Rt
    Ti[:3, 3] = -Rt @ t
    return Ti


def rot_to_quat_xyzw(R: np.ndarray) -> Tuple[float, float, float, float]:
    # Robust conversion from rotation matrix to quaternion (x, y, z, w)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        S = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * S
        qx = (R[2, 1] - R[1, 2]) / S
        qy = (R[0, 2] - R[2, 0]) / S
        qz = (R[1, 0] - R[0, 1]) / S
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        S = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        qw = (R[2, 1] - R[1, 2]) / S
        qx = 0.25 * S
        qy = (R[0, 1] + R[1, 0]) / S
        qz = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        qw = (R[0, 2] - R[2, 0]) / S
        qx = (R[0, 1] + R[1, 0]) / S
        qy = 0.25 * S
        qz = (R[1, 2] + R[2, 1]) / S
    else:
        S = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        qw = (R[1, 0] - R[0, 1]) / S
        qx = (R[0, 2] + R[2, 0]) / S
        qy = (R[1, 2] + R[2, 1]) / S
        qz = 0.25 * S
    return qx, qy, qz, qw


@dataclass
class TSDFConfig:
    dims: Tuple[int, int, int]
    voxel_size: float
    trunc_dist: float
    max_weight: float
    min_weight: float
    surface_thresh: float


class TSDFVolume:
    def __init__(self, cfg: TSDFConfig):
        self.cfg = cfg
        self.dims = np.array(cfg.dims, dtype=np.int32)

        # World frame initialized as first camera frame.
        # Keep a front-facing volume: x/y centered around camera, z starts at 0.
        self.origin = np.array(
            [
                -self.dims[0] * cfg.voxel_size / 2.0,
                -self.dims[1] * cfg.voxel_size / 2.0,
                0.0,
            ],
            dtype=np.float32,
        )

        n = int(np.prod(self.dims))
        self.tsdf = np.ones(n, dtype=np.float32)
        self.weight = np.zeros(n, dtype=np.float32)

        ix, iy, iz = np.meshgrid(
            np.arange(self.dims[0]),
            np.arange(self.dims[1]),
            np.arange(self.dims[2]),
            indexing='ij',
        )
        self.points_world = np.stack(
            [
                self.origin[0] + (ix.reshape(-1) + 0.5) * cfg.voxel_size,
                self.origin[1] + (iy.reshape(-1) + 0.5) * cfg.voxel_size,
                self.origin[2] + (iz.reshape(-1) + 0.5) * cfg.voxel_size,
            ],
            axis=1,
        ).astype(np.float32)

    def integrate(
        self,
        depth_m: np.ndarray,
        K: np.ndarray,
        T_world_from_cam: np.ndarray,
        min_depth: float,
        max_depth: float,
    ) -> int:
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

        T_cam_from_world = invert_se3(T_world_from_cam)
        R = T_cam_from_world[:3, :3].astype(np.float32)
        t = T_cam_from_world[:3, 3].astype(np.float32)

        Xc = self.points_world @ R.T + t
        z = Xc[:, 2]
        valid = z > max(1e-4, min_depth)
        if not np.any(valid):
            return 0

        idx = np.where(valid)[0]
        X = Xc[idx]
        zc = X[:, 2]

        u = np.rint(fx * X[:, 0] / zc + cx).astype(np.int32)
        v = np.rint(fy * X[:, 1] / zc + cy).astype(np.int32)

        inside = (u >= 0) & (u < depth_m.shape[1]) & (v >= 0) & (v < depth_m.shape[0])
        if not np.any(inside):
            return 0

        idx = idx[inside]
        zc = zc[inside]
        u = u[inside]
        v = v[inside]

        d = depth_m[v, u]
        valid_depth = (d >= min_depth) & (d <= max_depth)
        if not np.any(valid_depth):
            return 0

        idx = idx[valid_depth]
        zc = zc[valid_depth]
        d = d[valid_depth]

        sdf = d - zc
        near_surface = sdf >= -self.cfg.trunc_dist
        if not np.any(near_surface):
            return 0

        idx = idx[near_surface]
        sdf = sdf[near_surface]
        tsdf_val = np.minimum(1.0, sdf / self.cfg.trunc_dist)

        w_old = self.weight[idx]
        w_new = np.minimum(w_old + 1.0, self.cfg.max_weight)
        self.tsdf[idx] = (self.tsdf[idx] * w_old + tsdf_val) / w_new
        self.weight[idx] = w_new
        return int(idx.size)

    def extract_surface_points(self, max_points: int) -> np.ndarray:
        mask = (self.weight >= self.cfg.min_weight) & (np.abs(self.tsdf) <= self.cfg.surface_thresh)
        pts = self.points_world[mask]
        if pts.shape[0] > max_points:
            ids = np.random.default_rng(0).choice(pts.shape[0], size=max_points, replace=False)
            pts = pts[ids]
        return pts


def write_ascii_ply(path: str, points: np.ndarray) -> None:
    with open(path, 'w', encoding='utf-8') as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {points.shape[0]}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("end_header\n")
        for p in points:
            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")


def run(args: argparse.Namespace) -> None:
    os.makedirs(args.output_dir, exist_ok=True)

    K = read_depth_intrinsics(args.bag, args.camera_info_topic)

    tsdf_cfg = TSDFConfig(
        dims=args.volume_dims,
        voxel_size=args.voxel_size,
        trunc_dist=args.trunc_dist,
        max_weight=args.max_weight,
        min_weight=args.min_weight,
        surface_thresh=args.surface_thresh,
    )
    volume = TSDFVolume(tsdf_cfg)

    odo = cv2.rgbd_ICPOdometry.create(K.astype(np.float32))
    odo.setMinDepth(args.min_depth)
    odo.setMaxDepth(args.max_depth)
    odo.setMaxDepthDiff(args.max_depth_diff)
    odo.setMaxPointsPart(args.max_points_part)

    T_world_from_cam = np.eye(4, dtype=np.float64)
    prev_depth = None

    poses: List[np.ndarray] = []
    timestamps: List[float] = []

    frame_idx = 0
    odom_ok = 0
    odom_fail = 0
    integrated_frames = 0
    integrated_voxels_total = 0

    t0 = time.time()

    with rosbag.Bag(args.bag, 'r') as bag:
        for _, msg, _ in bag.read_messages(topics=[args.depth_topic]):
            depth_m = depth_msg_to_meters(msg, args.max_depth)

            if prev_depth is not None:
                ok, Rt = odo.compute(
                    np.empty((0, 0), dtype=np.uint8),
                    prev_depth,
                    np.empty((0, 0), dtype=np.uint8),
                    np.empty((0, 0), dtype=np.uint8),
                    depth_m,
                    np.empty((0, 0), dtype=np.uint8),
                )
                if ok:
                    odom_ok += 1
                    T_world_from_cam = T_world_from_cam @ invert_se3(Rt)
                else:
                    odom_fail += 1

            prev_depth = depth_m
            poses.append(T_world_from_cam.copy())
            timestamps.append(msg.header.stamp.to_sec())

            if frame_idx % args.integration_stride == 0:
                n_updated = volume.integrate(
                    depth_m,
                    K,
                    T_world_from_cam,
                    args.min_depth,
                    args.max_depth,
                )
                integrated_frames += 1
                integrated_voxels_total += n_updated

            frame_idx += 1
            if args.max_frames > 0 and frame_idx >= args.max_frames:
                break

            if frame_idx % args.log_every == 0:
                print(
                    f"[frame={frame_idx}] odom_ok={odom_ok} odom_fail={odom_fail} "
                    f"integrated_frames={integrated_frames}"
                )

    elapsed = time.time() - t0

    points = volume.extract_surface_points(args.max_surface_points)

    cloud_path = os.path.join(args.output_dir, 'tsdf_surface_points.ply')
    write_ascii_ply(cloud_path, points)

    traj_path = os.path.join(args.output_dir, 'camera_trajectory_tum.txt')
    with open(traj_path, 'w', encoding='utf-8') as f:
        for ts, T in zip(timestamps, poses):
            qx, qy, qz, qw = rot_to_quat_xyzw(T[:3, :3])
            tx, ty, tz = T[:3, 3]
            f.write(f"{ts:.6f} {tx:.6f} {ty:.6f} {tz:.6f} {qx:.8f} {qy:.8f} {qz:.8f} {qw:.8f}\n")

    stats = {
        'bag': args.bag,
        'depth_topic': args.depth_topic,
        'camera_info_topic': args.camera_info_topic,
        'volume_dims': list(args.volume_dims),
        'voxel_size': args.voxel_size,
        'trunc_dist': args.trunc_dist,
        'max_depth': args.max_depth,
        'min_depth': args.min_depth,
        'integration_stride': args.integration_stride,
        'frames_processed': frame_idx,
        'odometry_success': odom_ok,
        'odometry_fail': odom_fail,
        'integrated_frames': integrated_frames,
        'integrated_voxel_updates_total': int(integrated_voxels_total),
        'surface_points': int(points.shape[0]),
        'elapsed_sec': elapsed,
        'outputs': {
            'point_cloud': cloud_path,
            'trajectory': traj_path,
        },
    }

    stats_path = os.path.join(args.output_dir, 'run_stats.json')
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2)

    print("=== Done ===")
    print(f"frames_processed: {frame_idx}")
    print(f"odometry_success/fail: {odom_ok}/{odom_fail}")
    print(f"surface_points: {points.shape[0]}")
    print(f"elapsed_sec: {elapsed:.2f}")
    print(f"point_cloud: {cloud_path}")
    print(f"trajectory: {traj_path}")
    print(f"stats: {stats_path}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='KinectFusion-style ICP + TSDF on ROS bag depth stream')
    p.add_argument('--bag', required=True, help='Input ROS bag path')
    p.add_argument('--depth-topic', default='/camera/depth/image_rect_raw')
    p.add_argument('--camera-info-topic', default='/camera/depth/camera_info')
    p.add_argument('--output-dir', required=True)

    p.add_argument('--max-frames', type=int, default=0, help='0 means all frames')
    p.add_argument('--integration-stride', type=int, default=4)
    p.add_argument('--log-every', type=int, default=50)

    p.add_argument('--volume-dims', type=parse_dims, default=(96, 96, 96))
    p.add_argument('--voxel-size', type=float, default=0.04)
    p.add_argument('--trunc-dist', type=float, default=0.08)
    p.add_argument('--max-weight', type=float, default=32.0)
    p.add_argument('--min-weight', type=float, default=3.0)
    p.add_argument('--surface-thresh', type=float, default=0.12)
    p.add_argument('--max-surface-points', type=int, default=300000)

    p.add_argument('--min-depth', type=float, default=0.2)
    p.add_argument('--max-depth', type=float, default=4.0)
    p.add_argument('--max-depth-diff', type=float, default=0.1)
    p.add_argument('--max-points-part', type=float, default=0.1)

    return p


if __name__ == '__main__':
    run(build_parser().parse_args())
