# CLAUDE.md

本文件为 Claude Code (claude.ai/code) 在本仓库中工作时提供指引。

## 构建

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
```

可选编译选项：

- `-DKINFU_BUILD_TESTS=OFF` — 跳过测试二进制
- `-DKINFU_ENABLE_CUDA=ON` — 启用 CUDA 后端（需要 nvcc；当前环境无 CUDA，会自动回退 CPU）

## 测试

```bash
cd build && ctest --output-on-failure
# 或单独运行：
./build/test_se3
./build/test_tsdf
```

## 架构

本项目是一个 **KinectFusion 风格**的 CPU 流水线（C++17），附带 Python 预处理层。

### C++ 库：`kinfu_teaching_lib`

| 模块 | 路径 | 作用 |
|---|---|---|
| 核心类型 / SE(3) 数学 | `include/kinfu/core/` | `CameraIntrinsics`、`PoseRecord`、李代数运算（`ExpSO3`、`ExpSE3`、`Skew`） |
| I/O | `include/kinfu/io/` | 读取 `rgbd_pairs.txt` 和 `export_stats.json` |
| 深度金字塔 | `include/kinfu/tracking/frame_pyramid.hpp` | 多分辨率深度图/顶点图/法线图 |
| Point-to-plane ICP | `include/kinfu/tracking/icp.hpp` | 投影对应点 + 6-DoF 旋量更新（法方程求解） |
| TSDF 体素体 | `include/kinfu/fusion/tsdf_volume.hpp` | 固定网格体素融合；提取表面点并导出 PLY |
| CUDA stub | `include/kinfu/cuda/backend.hpp` | 仅保留接口；当前环境 `--backend cuda` 会自动回退 CPU |

### 流水线流程（`build/kinfu_teaching`）

1. 加载 `rgbd_pairs.txt` → 读取 16UC1 深度 PNG（mm → float m）
2. 构建 `FramePyramid`（每层深度图 + 顶点图 + 法线图）
3. 对前一帧运行 `PointToPlaneICP::Align()`（从粗到细）
4. 累积全局位姿 `T_world_cam`
5. 每隔 `--integration-stride` 帧融合一次 `TsdfVolume`
6. 提取表面点 → `tsdf_surface_points.ply`

### 可执行文件

- `build/kinfu_teaching` — 完整 KinFu 流水线
- `build/icp_pair_demo` — 调试单对深度帧 ICP，打印每次迭代残差
- `build/pcl_icp_baseline` — 用 PCL 黑盒 ICP 对同一帧对做基线对比

### Python 脚本（预处理 / 工具）

- `run_extract_rgbd_gt.py` — 从 ROS bag 提取对齐 RGB-D + 里程计真实轨迹 → `data/`
- `run_depth_to_pcd.py` — 将深度 PNG 反投影为逐帧 ASCII PCD 文件
- `run_depth_filter_bayes_pcd.py` — 对前 50 帧做深度范围过滤 + 双边滤波 + 时序贝叶斯去噪

### 数据文件

- `data/rgbd_pairs.txt` — C++ 可执行文件的输入帧列表
- `data/export_stats.json` — 相机内参与运行元数据（投影使用 color K）
- `data/depth_aligned/*.png` — 16-bit 深度图（mm），已对齐到彩色帧平面
- 彩色相机内参：fx=617.16，fy=617.23，cx=329.21，cy=245.23

## `kinfu_teaching` 主要参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--pairs` | 必填 | `rgbd_pairs.txt` 路径 |
| `--export-stats` | 必填 | `export_stats.json` 路径 |
| `--output-dir` | 必填 | 输出目录 |
| `--levels` | 3 | 金字塔层数 |
| `--iters` | 10,5,4 | 每层 ICP 迭代次数（从粗到细） |
| `--min-corr` | 120 | ICP 成功所需最少对应点数 |
| `--volume-dims` | 96,96,96 | TSDF 体素网格维度 |
| `--voxel-size` | 0.04 | 体素边长（米） |
| `--trunc` | 0.08 | TSDF 截断距离（米） |
| `--integration-stride` | 4 | 每隔 N 帧融合一次 |
| `--backend` | cpu | `cpu` 或 `cuda`（cuda 自动回退 cpu） |
