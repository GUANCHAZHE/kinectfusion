# C++ Teaching KinFu: Pipeline Walkthrough

This document explains how the C++ teaching implementation in this repository executes a KinectFusion-style pipeline.

## 1. End-to-End Flow

1. Read input depth sequence from `data/rgbd_pairs.txt` (or directly from a depth directory).
2. Parse color intrinsics `fx, fy, cx, cy` from `data/export_stats.json`.
3. For each depth frame:
   - Convert `16UC1` depth (mm) to `float` depth (m).
   - Build a multi-level depth pyramid.
   - Build vertex + normal maps per pyramid level.
   - Run projective point-to-plane ICP against previous frame.
   - Update global pose `T_world_cam`.
   - Integrate depth into TSDF volume (every `integration_stride` frames).
4. Extract TSDF near-zero surface points and export to PLY.
5. Export trajectory (TUM), per-iteration ICP stats CSV, and run stats JSON.

Main executable: `build/kinfu_teaching`

## 2. Tracking (ICP)

Implementation files:

- `include/kinfu/tracking/icp.hpp`
- `src/tracking/icp.cpp`

### Correspondence model

- Source: current frame vertex/normal map.
- Target: previous frame vertex/normal map.
- For each source point `p_s`, transform with current estimate `T_target_source`:

`p_t = R * p_s + t`

- Project `p_t` into target image.
- Fetch target point `q` and target normal `n` at projected pixel.
- Reject correspondence if:
  - projected pixel is out of image,
  - invalid depth/normal,
  - normal angle too large,
  - point-to-plane residual too large.

### Residual and Jacobian

Residual:

`r = n^T (p_t - q)`

Jacobian (6 DoF twist order `[wx wy wz tx ty tz]`):

`J = [p_t x n, n]`

Normal equations:

`A = Σ J J^T`

`b = Σ J r`

`xi = -A^{-1} b`

Update:

`T <- exp(xi^) * T`

Multi-resolution loop runs from coarse to fine pyramid levels.

## 3. TSDF Fusion

Implementation files:

- `include/kinfu/fusion/tsdf_volume.hpp`
- `src/fusion/tsdf_volume.cpp`

Each voxel stores:

- `tsdf` (initialized to `+1`)
- `weight` (initialized to `0`)

For each voxel center `p_world`:

1. Transform into camera frame:

`p_cam = T_cam_world * p_world`

2. Project to depth image, fetch measured depth `d`.
3. Signed distance:

`sdf = d - p_cam.z`

4. Truncated signed distance:

`tsdf_meas = min(1, sdf / trunc_dist)`

(only integrate when `sdf >= -trunc_dist`)

5. Weighted fusion:

`w_new = min(max_weight, w_old + 1)`

`tsdf_new = (w_old * tsdf_old + tsdf_meas) / w_new`

Surface extraction picks voxels with:

- `weight >= min_weight`
- `abs(tsdf) <= surface_threshold`

## 4. Outputs and How to Read Them

- `tsdf_surface_points.ply`
  - Near-zero crossing points from TSDF volume.
  - Good for checking reconstruction coverage and global shape.
- `camera_trajectory_tum.txt`
  - Pose per processed frame in TUM format.
- `icp_iteration_stats.csv`
  - Per-level/per-iteration diagnostics:
    - correspondence count,
    - rmse,
    - delta rotation,
    - delta translation.
- `run_stats.json`
  - Run summary and key parameters.

## 5. PCL ICP Baseline vs Teaching ICP

- `build/icp_pair_demo`: custom ICP implementation (transparent, inspectable).
- `build/pcl_icp_baseline`: PCL black-box ICP baseline.

Use both on same frame pair to compare convergence behavior and transform estimates.

## 6. CUDA Path (Current State)

Implementation files:

- `include/kinfu/cuda/backend.hpp`
- `src/cuda/cuda_backend_stub.cpp`
- `src/cuda/cuda_backend_skeleton.cu` (compiled only when CUDA is enabled and available)

Current behavior:

- `--backend cpu`: full CPU pipeline.
- `--backend cuda`: checks backend availability.
  - In current environment, no CUDA compiler/driver is available.
  - Program prints reason and falls back to CPU.

Design intent:

- Keep `IcpBackend` / `TsdfBackend` interfaces stable.
- Later, replace stub with real CUDA kernels without changing main pipeline orchestration.
