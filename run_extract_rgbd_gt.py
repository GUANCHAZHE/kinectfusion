#!/usr/bin/env python3
"""
Extract paired RGB + depth-aligned-to-RGB frames and odometry trajectory from a ROS bag.

Outputs in --out-dir:
- rgb/*.png
- depth_aligned/*.png (uint16, millimeters, projected into color camera frame)
- rgbd_pairs.txt
- robot_trajectory_odom_tum.txt
- export_stats.json
- task_plan_and_result.txt
"""

import argparse
import bisect
import json
import os
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np
import rosbag


DEFAULT_BAG = "/home/cooper/rtab_ws/data/2019-10-24-17-51-58.bag"
DEFAULT_OUT_DIR = "/home/cooper/kinectfusion/data"


@dataclass
class CameraInfoData:
    topic: str
    frame_id: str
    width: int
    height: int
    distortion_model: str
    K: np.ndarray
    D: np.ndarray
    bag_time: float


@dataclass
class ExtrinsicsData:
    topic: str
    R: np.ndarray
    t: np.ndarray
    bag_time: float


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Extract aligned RGB-D pairs + odom trajectory from ROS bag",
    )
    p.add_argument("--bag", default=DEFAULT_BAG, help="Input bag path")
    p.add_argument("--rgb-topic", default="/camera/color/image_raw")
    p.add_argument("--depth-topic", default="/camera/depth/image_rect_raw")
    p.add_argument("--color-info-topic", default="/camera/color/camera_info")
    p.add_argument("--depth-info-topic", default="/camera/depth/camera_info")
    p.add_argument("--extr-topic", default="/camera/extrinsics/depth_to_color")
    p.add_argument("--odom-topic", default="/odom")
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument(
        "--max-pair-dt-ms",
        type=float,
        default=50.0,
        help="Max |t_rgb - t_depth| for nearest-neighbor pairing",
    )
    return p.parse_args()


def read_first_camera_info(bag_path: str, topic: str) -> CameraInfoData:
    with rosbag.Bag(bag_path, "r") as bag:
        for _, msg, t in bag.read_messages(topics=[topic]):
            return CameraInfoData(
                topic=topic,
                frame_id=msg.header.frame_id,
                width=int(msg.width),
                height=int(msg.height),
                distortion_model=msg.distortion_model,
                K=np.array(msg.K, dtype=np.float64).reshape(3, 3),
                D=np.array(msg.D, dtype=np.float64),
                bag_time=t.to_sec(),
            )
    raise RuntimeError(f"No message found on camera info topic: {topic}")


def read_first_extrinsics(bag_path: str, topic: str) -> ExtrinsicsData:
    with rosbag.Bag(bag_path, "r") as bag:
        for _, msg, t in bag.read_messages(topics=[topic]):
            R = np.array(msg.rotation, dtype=np.float64).reshape(3, 3)
            tv = np.array(msg.translation, dtype=np.float64).reshape(3)
            return ExtrinsicsData(topic=topic, R=R, t=tv, bag_time=t.to_sec())
    raise RuntimeError(f"No message found on extrinsics topic: {topic}")


def collect_rgb_depth_times(
    bag_path: str,
    rgb_topic: str,
    depth_topic: str,
) -> Tuple[List[float], List[float]]:
    rgb_times: List[float] = []
    depth_times: List[float] = []
    with rosbag.Bag(bag_path, "r") as bag:
        for topic, _, t in bag.read_messages(topics=[rgb_topic, depth_topic]):
            ts = t.to_sec()
            if topic == rgb_topic:
                rgb_times.append(ts)
            else:
                depth_times.append(ts)
    return rgb_times, depth_times


def compute_pairs(
    rgb_times: List[float],
    depth_times: List[float],
    max_pair_dt_ms: float,
) -> List[Dict[str, float]]:
    if not rgb_times:
        raise RuntimeError("No RGB frames found")
    if not depth_times:
        raise RuntimeError("No depth frames found")

    pairs: List[Dict[str, float]] = []
    depth_sorted = depth_times

    for rgb_idx, rgb_t in enumerate(rgb_times):
        i = bisect.bisect_left(depth_sorted, rgb_t)
        candidates = []
        if i < len(depth_sorted):
            candidates.append(i)
        if i > 0:
            candidates.append(i - 1)
        if not candidates:
            continue

        best_depth_idx = min(candidates, key=lambda j: abs(depth_sorted[j] - rgb_t))
        dt_ms = abs(depth_sorted[best_depth_idx] - rgb_t) * 1000.0
        if dt_ms <= max_pair_dt_ms:
            pairs.append(
                {
                    "rgb_idx": rgb_idx,
                    "depth_idx": int(best_depth_idx),
                    "rgb_bag_t": rgb_t,
                    "depth_bag_t": depth_sorted[best_depth_idx],
                    "pair_dt_ms": dt_ms,
                }
            )
    return pairs


def fmt_ts_for_name(ts: float) -> str:
    return f"{ts:.6f}".replace(".", "_")


def cleanup_pngs(dir_path: str) -> int:
    os.makedirs(dir_path, exist_ok=True)
    removed = 0
    for name in os.listdir(dir_path):
        if name.lower().endswith(".png"):
            os.remove(os.path.join(dir_path, name))
            removed += 1
    return removed


def decode_color_bgr(msg) -> np.ndarray:
    enc = msg.encoding.lower()
    h, w = int(msg.height), int(msg.width)

    if enc in ("rgb8", "bgr8"):
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(h, w, 3)
        if enc == "rgb8":
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        return arr
    if enc in ("rgba8", "bgra8"):
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(h, w, 4)
        if enc == "rgba8":
            return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    if enc in ("mono8", "8uc1"):
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(h, w)
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)

    raise RuntimeError(f"Unsupported RGB encoding: {msg.encoding}")


def decode_depth_meters(msg) -> np.ndarray:
    enc = msg.encoding.lower()
    h, w = int(msg.height), int(msg.width)

    if enc == "16uc1":
        depth_mm = np.frombuffer(msg.data, dtype=np.uint16).reshape(h, w)
        return depth_mm.astype(np.float32) / 1000.0
    if enc == "32fc1":
        return np.frombuffer(msg.data, dtype=np.float32).reshape(h, w)

    raise RuntimeError(f"Unsupported depth encoding: {msg.encoding}")


def build_depth_rays(depth_K: np.ndarray, width: int, height: int) -> Tuple[np.ndarray, np.ndarray]:
    u = np.arange(width, dtype=np.float32)
    v = np.arange(height, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)
    fx = float(depth_K[0, 0])
    fy = float(depth_K[1, 1])
    cx = float(depth_K[0, 2])
    cy = float(depth_K[1, 2])
    x_norm = ((uu - cx) / fx).reshape(-1)
    y_norm = ((vv - cy) / fy).reshape(-1)
    return x_norm, y_norm


def align_depth_to_color_mm(
    depth_m: np.ndarray,
    depth_x_norm: np.ndarray,
    depth_y_norm: np.ndarray,
    color_K: np.ndarray,
    depth_to_color_R: np.ndarray,
    depth_to_color_t: np.ndarray,
    color_width: int,
    color_height: int,
) -> Tuple[np.ndarray, int]:
    z = depth_m.reshape(-1)
    valid = np.isfinite(z) & (z > 0.0)
    aligned_flat = np.zeros(color_width * color_height, dtype=np.uint16)
    if not np.any(valid):
        return aligned_flat.reshape(color_height, color_width), 0

    zv = z[valid]
    x = depth_x_norm[valid] * zv
    y = depth_y_norm[valid] * zv
    pts_d = np.vstack((x, y, zv))

    pts_c = depth_to_color_R @ pts_d + depth_to_color_t.reshape(3, 1)
    zc = pts_c[2]
    front = zc > 0.0
    if not np.any(front):
        return aligned_flat.reshape(color_height, color_width), 0

    pts_c = pts_c[:, front]
    zc = zc[front]

    u = np.rint(color_K[0, 0] * pts_c[0] / zc + color_K[0, 2]).astype(np.int32)
    v = np.rint(color_K[1, 1] * pts_c[1] / zc + color_K[1, 2]).astype(np.int32)

    inside = (u >= 0) & (u < color_width) & (v >= 0) & (v < color_height)
    if not np.any(inside):
        return aligned_flat.reshape(color_height, color_width), 0

    u = u[inside]
    v = v[inside]
    zc = zc[inside]
    z_mm = np.clip(np.rint(zc * 1000.0), 1, 65535).astype(np.uint16)
    flat_idx = v * color_width + u

    # z-buffer: keep nearest depth per projected pixel.
    order = np.argsort(z_mm, kind="mergesort")
    flat_idx = flat_idx[order]
    z_mm = z_mm[order]
    unique_idx, first_pos = np.unique(flat_idx, return_index=True)
    aligned_flat[unique_idx] = z_mm[first_pos]
    return aligned_flat.reshape(color_height, color_width), int(unique_idx.size)


def export_rgb_images(
    bag_path: str,
    rgb_topic: str,
    pairs: List[Dict[str, float]],
    rgb_dir: str,
) -> int:
    rgb_idx_to_pair = {int(p["rgb_idx"]): p for p in pairs}
    exported = 0
    rgb_idx = 0
    with rosbag.Bag(bag_path, "r") as bag:
        for _, msg, _ in bag.read_messages(topics=[rgb_topic]):
            pair = rgb_idx_to_pair.get(rgb_idx)
            if pair is not None:
                img = decode_color_bgr(msg)
                out_path = os.path.join(rgb_dir, pair["rgb_file"])
                ok = cv2.imwrite(out_path, img)
                if not ok:
                    raise RuntimeError(f"Failed to write RGB image: {out_path}")
                exported += 1
            rgb_idx += 1
    return exported


def export_aligned_depth_images(
    bag_path: str,
    depth_topic: str,
    pairs: List[Dict[str, float]],
    depth_dir: str,
    depth_K: np.ndarray,
    depth_width: int,
    depth_height: int,
    color_K: np.ndarray,
    depth_to_color_R: np.ndarray,
    depth_to_color_t: np.ndarray,
    color_width: int,
    color_height: int,
) -> Tuple[int, float]:
    depth_idx_to_pairs: Dict[int, List[Dict[str, float]]] = defaultdict(list)
    for pair in pairs:
        depth_idx_to_pairs[int(pair["depth_idx"])].append(pair)

    depth_x_norm, depth_y_norm = build_depth_rays(depth_K, width=depth_width, height=depth_height)
    projected_pixels_acc = 0
    projected_frames = 0
    depth_idx = 0
    exported = 0

    with rosbag.Bag(bag_path, "r") as bag:
        for _, msg, _ in bag.read_messages(topics=[depth_topic]):
            interested_pairs = depth_idx_to_pairs.get(depth_idx)
            if interested_pairs:
                depth_m = decode_depth_meters(msg)
                h, w = depth_m.shape
                if (h != depth_height) or (w != depth_width):
                    depth_x_norm, depth_y_norm = build_depth_rays(depth_K, width=w, height=h)

                aligned_mm, projected = align_depth_to_color_mm(
                    depth_m=depth_m,
                    depth_x_norm=depth_x_norm,
                    depth_y_norm=depth_y_norm,
                    color_K=color_K,
                    depth_to_color_R=depth_to_color_R,
                    depth_to_color_t=depth_to_color_t,
                    color_width=color_width,
                    color_height=color_height,
                )
                projected_pixels_acc += projected
                projected_frames += 1
                for pair in interested_pairs:
                    out_path = os.path.join(depth_dir, pair["depth_aligned_file"])
                    ok = cv2.imwrite(out_path, aligned_mm)
                    if not ok:
                        raise RuntimeError(f"Failed to write aligned depth image: {out_path}")
                    exported += 1
            depth_idx += 1

    avg_projected = projected_pixels_acc / max(1, projected_frames)
    return exported, float(avg_projected)


def export_odom_tum(bag_path: str, odom_topic: str, out_path: str) -> Dict[str, float]:
    count = 0
    first_t = None
    last_t = None
    header_frame = ""
    child_frame = ""
    with rosbag.Bag(bag_path, "r") as bag:
        with open(out_path, "w", encoding="utf-8") as f:
            for _, msg, t in bag.read_messages(topics=[odom_topic]):
                ts = t.to_sec()
                p = msg.pose.pose.position
                q = msg.pose.pose.orientation
                f.write(
                    f"{ts:.6f} {p.x:.6f} {p.y:.6f} {p.z:.6f} "
                    f"{q.x:.8f} {q.y:.8f} {q.z:.8f} {q.w:.8f}\n"
                )
                if count == 0:
                    header_frame = msg.header.frame_id
                    child_frame = msg.child_frame_id
                    first_t = ts
                last_t = ts
                count += 1

    if count == 0:
        raise RuntimeError(f"No odometry messages found on topic: {odom_topic}")

    return {
        "count": count,
        "first_bag_t": first_t,
        "last_bag_t": last_t,
        "header_frame_id": header_frame,
        "child_frame_id": child_frame,
    }


def write_pairs_file(path: str, pairs: List[Dict[str, float]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("# idx rgb_bag_time depth_bag_time pair_dt_ms rgb_file depth_aligned_file\n")
        for i, pair in enumerate(pairs):
            f.write(
                f"{i:06d} {pair['rgb_bag_t']:.6f} {pair['depth_bag_t']:.6f} "
                f"{pair['pair_dt_ms']:.3f} rgb/{pair['rgb_file']} depth_aligned/{pair['depth_aligned_file']}\n"
            )


def write_task_plan_and_result(
    path: str,
    args: argparse.Namespace,
    color_info: CameraInfoData,
    depth_info: CameraInfoData,
    extr: ExtrinsicsData,
    stats: Dict[str, float],
) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("任务计划（执行版）\n")
        f.write("1) 从 ROS bag 读取 RGB、Depth、CameraInfo、Extrinsics、Odom。\n")
        f.write("2) 使用 bag time 对 RGB 和 Depth 做最近邻配对，阈值 50ms。\n")
        f.write("3) 将深度投影到彩色相机平面，输出 16-bit 对齐深度图并做 z-buffer。\n")
        f.write("4) 导出 /odom 为 TUM 轨迹文本。\n")
        f.write("5) 保存配对清单、统计结果和相机参数。\n\n")

        f.write("执行配置\n")
        f.write(f"- bag: {args.bag}\n")
        f.write(f"- rgb_topic: {args.rgb_topic}\n")
        f.write(f"- depth_topic: {args.depth_topic}\n")
        f.write(f"- odom_topic: {args.odom_topic}\n")
        f.write(f"- out_dir: {args.out_dir}\n")
        f.write(f"- max_pair_dt_ms: {args.max_pair_dt_ms}\n\n")

        f.write("相机参数（来自 bag 首条消息）\n")
        f.write(
            f"- color_info ({color_info.topic}) frame={color_info.frame_id} "
            f"size={color_info.width}x{color_info.height} model={color_info.distortion_model}\n"
        )
        f.write(f"- color K: {color_info.K.reshape(-1).tolist()}\n")
        f.write(f"- color D: {color_info.D.tolist()}\n")
        f.write(
            f"- depth_info ({depth_info.topic}) frame={depth_info.frame_id} "
            f"size={depth_info.width}x{depth_info.height} model={depth_info.distortion_model}\n"
        )
        f.write(f"- depth K: {depth_info.K.reshape(-1).tolist()}\n")
        f.write(f"- depth D: {depth_info.D.tolist()}\n")
        f.write(f"- extrinsics ({extr.topic}) R: {extr.R.reshape(-1).tolist()}\n")
        f.write(f"- extrinsics ({extr.topic}) t: {extr.t.tolist()}\n\n")

        f.write("执行结果\n")
        f.write(f"- rgb_frames_total: {stats['rgb_frames_total']}\n")
        f.write(f"- depth_frames_total: {stats['depth_frames_total']}\n")
        f.write(f"- pairs_exported: {stats['pairs_exported']}\n")
        f.write(f"- pair_dt_ms_mean: {stats['pair_dt_ms_mean']:.3f}\n")
        f.write(f"- pair_dt_ms_p95: {stats['pair_dt_ms_p95']:.3f}\n")
        f.write(f"- pair_dt_ms_max: {stats['pair_dt_ms_max']:.3f}\n")
        f.write(f"- rgb_png_exported: {stats['rgb_png_exported']}\n")
        f.write(f"- depth_aligned_png_exported: {stats['depth_aligned_png_exported']}\n")
        f.write(f"- odom_poses_exported: {stats['odom_poses_exported']}\n")
        f.write(f"- elapsed_sec: {stats['elapsed_sec']:.3f}\n")
        f.write(f"- outputs.rgb_dir: {stats['outputs']['rgb_dir']}\n")
        f.write(f"- outputs.depth_aligned_dir: {stats['outputs']['depth_aligned_dir']}\n")
        f.write(f"- outputs.pairs_file: {stats['outputs']['pairs_file']}\n")
        f.write(f"- outputs.trajectory_file: {stats['outputs']['trajectory_file']}\n")


def main() -> None:
    args = parse_args()
    if not os.path.isfile(args.bag):
        raise FileNotFoundError(f"Bag not found: {args.bag}")

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    rgb_dir = os.path.join(args.out_dir, "rgb")
    depth_dir = os.path.join(args.out_dir, "depth_aligned")
    pairs_file = os.path.join(args.out_dir, "rgbd_pairs.txt")
    trajectory_file = os.path.join(args.out_dir, "robot_trajectory_odom_tum.txt")
    stats_file = os.path.join(args.out_dir, "export_stats.json")
    plan_result_file = os.path.join(args.out_dir, "task_plan_and_result.txt")

    print("[1/8] Reading camera intrinsics/extrinsics ...")
    color_info = read_first_camera_info(args.bag, args.color_info_topic)
    depth_info = read_first_camera_info(args.bag, args.depth_info_topic)
    extr = read_first_extrinsics(args.bag, args.extr_topic)

    print("[2/8] Collecting RGB/Depth bag timestamps ...")
    rgb_times, depth_times = collect_rgb_depth_times(args.bag, args.rgb_topic, args.depth_topic)

    print("[3/8] Pairing RGB to nearest Depth by bag time ...")
    pairs = compute_pairs(rgb_times, depth_times, args.max_pair_dt_ms)
    if not pairs:
        raise RuntimeError("No RGB-Depth pairs found under max_pair_dt_ms threshold")

    for i, pair in enumerate(pairs):
        ts_name = fmt_ts_for_name(pair["rgb_bag_t"])
        pair["rgb_file"] = f"{i:06d}_{ts_name}.png"
        pair["depth_aligned_file"] = f"{i:06d}_{ts_name}.png"

    removed_rgb = cleanup_pngs(rgb_dir)
    removed_depth = cleanup_pngs(depth_dir)
    print(f"[4/8] Cleared old PNGs: rgb={removed_rgb}, depth_aligned={removed_depth}")

    print("[5/8] Exporting paired RGB PNGs ...")
    rgb_exported = export_rgb_images(args.bag, args.rgb_topic, pairs, rgb_dir)

    print("[6/8] Exporting depth-aligned PNGs ...")
    depth_exported, avg_projected_pixels = export_aligned_depth_images(
        bag_path=args.bag,
        depth_topic=args.depth_topic,
        pairs=pairs,
        depth_dir=depth_dir,
        depth_K=depth_info.K,
        depth_width=depth_info.width,
        depth_height=depth_info.height,
        color_K=color_info.K,
        depth_to_color_R=extr.R,
        depth_to_color_t=extr.t,
        color_width=color_info.width,
        color_height=color_info.height,
    )
    if rgb_exported != len(pairs):
        raise RuntimeError(f"RGB export count mismatch: exported={rgb_exported}, pairs={len(pairs)}")
    if depth_exported != len(pairs):
        raise RuntimeError(f"Depth export count mismatch: exported={depth_exported}, pairs={len(pairs)}")

    print("[7/8] Writing pair list and odometry trajectory ...")
    write_pairs_file(pairs_file, pairs)
    odom_stats = export_odom_tum(args.bag, args.odom_topic, trajectory_file)

    dt_ms = np.array([p["pair_dt_ms"] for p in pairs], dtype=np.float64)
    elapsed_sec = time.time() - t0
    stats = {
        "bag": args.bag,
        "topics": {
            "rgb_topic": args.rgb_topic,
            "depth_topic": args.depth_topic,
            "color_info_topic": args.color_info_topic,
            "depth_info_topic": args.depth_info_topic,
            "extr_topic": args.extr_topic,
            "odom_topic": args.odom_topic,
        },
        "rgb_frames_total": len(rgb_times),
        "depth_frames_total": len(depth_times),
        "pairs_exported": len(pairs),
        "pair_dt_ms_mean": float(np.mean(dt_ms)),
        "pair_dt_ms_p95": float(np.percentile(dt_ms, 95)),
        "pair_dt_ms_max": float(np.max(dt_ms)),
        "rgb_png_exported": rgb_exported,
        "depth_aligned_png_exported": depth_exported,
        "avg_projected_pixels_per_depth_frame": avg_projected_pixels,
        "odom_poses_exported": int(odom_stats["count"]),
        "odom_header_frame_id": odom_stats["header_frame_id"],
        "odom_child_frame_id": odom_stats["child_frame_id"],
        "elapsed_sec": float(elapsed_sec),
        "outputs": {
            "rgb_dir": rgb_dir,
            "depth_aligned_dir": depth_dir,
            "pairs_file": pairs_file,
            "trajectory_file": trajectory_file,
            "task_plan_and_result_file": plan_result_file,
        },
        "camera_params": {
            "color": {
                "frame_id": color_info.frame_id,
                "width": color_info.width,
                "height": color_info.height,
                "distortion_model": color_info.distortion_model,
                "K": color_info.K.reshape(-1).tolist(),
                "D": color_info.D.tolist(),
            },
            "depth": {
                "frame_id": depth_info.frame_id,
                "width": depth_info.width,
                "height": depth_info.height,
                "distortion_model": depth_info.distortion_model,
                "K": depth_info.K.reshape(-1).tolist(),
                "D": depth_info.D.tolist(),
            },
            "depth_to_color_extrinsics": {
                "R": extr.R.reshape(-1).tolist(),
                "t": extr.t.tolist(),
            },
        },
    }

    with open(stats_file, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print("[8/8] Writing task_plan_and_result.txt ...")
    write_task_plan_and_result(
        path=plan_result_file,
        args=args,
        color_info=color_info,
        depth_info=depth_info,
        extr=extr,
        stats=stats,
    )

    print("=== Done ===")
    print(f"pairs_exported: {len(pairs)}")
    print(f"rgb_png_exported: {rgb_exported}")
    print(f"depth_aligned_png_exported: {depth_exported}")
    print(f"odom_poses_exported: {int(odom_stats['count'])}")
    print(f"pair_dt_ms(mean/p95/max): {stats['pair_dt_ms_mean']:.3f}/{stats['pair_dt_ms_p95']:.3f}/{stats['pair_dt_ms_max']:.3f}")
    print(f"elapsed_sec: {elapsed_sec:.3f}")
    print(f"stats: {stats_file}")


if __name__ == "__main__":
    main()
