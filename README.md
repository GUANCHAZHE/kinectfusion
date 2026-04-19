<!--
 * @Author: cooper 2624000766@qq.com
 * @Date: 2026-04-11 19:44:03
 * @LastEditors: cooper 2624000766@qq.com
 * @LastEditTime: 2026-04-12 00:29:25
 * @FilePath: /kinectfusion/README.md
 * @Description: 这是默认设置,请设置`customMade`, 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
-->
# KinectFusion (ICP + TSDF) in This Folder

这个目录已经配置为可离线跑同一份 ROS bag 数据集的 KinectFusion 风格流程。

## C++ 教学版 KinFu（新）

仓库已新增一个面向学习的 C++ 工程，默认走 CPU 路径，完整串联：

1. 深度帧读入与金字塔构建  
2. 多层 `point-to-plane` ICP（projective correspondence）  
3. 位姿累计（`T_world_cam`）  
4. TSDF 融合（固定体素网格）  
5. 表面点云提取（可选网格导出）

并额外提供：

- `icp_pair_demo`：单对深度帧逐层 ICP 调试（看每次迭代的对应点和残差）
- `pcl_icp_baseline`：PCL 黑盒 ICP 对照（便于理解“自己实现”和“库调用”的差异）
- CUDA 后端接口预留：支持 `--backend cuda` 参数，但当前环境会自动回退 CPU（并打印原因）

### 工程结构

- `include/kinfu/core`：SE(3) 数学、基础类型
- `include/kinfu/io`：`rgbd_pairs.txt` / `export_stats.json` 读取
- `include/kinfu/tracking`：深度金字塔、法线图、ICP
- `include/kinfu/fusion`：TSDF 体素融合与表面提取
- `include/kinfu/cuda`：后端抽象与 CUDA stub 接口
- `apps/`：主程序与演示程序
- `tests/`：最小单测（SE3、TSDF）

详细流程说明见：`docs/kinfu_cpp_teaching.md`

### 构建

```bash
cd /home/cooper/kinectfusion
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
```

运行单测：

```bash
cd /home/cooper/kinectfusion/build
ctest --output-on-failure
```

### 运行主流程（C++）

```bash
/home/cooper/kinectfusion/build/kinfu_teaching \
  --pairs /home/cooper/kinectfusion/data/rgbd_pairs.txt \
  --export-stats /home/cooper/kinectfusion/data/export_stats.json \
  --output-dir /home/cooper/kinectfusion/output/kinfu_teaching_cpp \
  --max-frames 0 \
  --integration-stride 4 \
  --levels 3 \
  --iters 10,5,4 \
  --min-corr 120 \
  --volume-dims 96,96,96 \
  --voxel-size 0.04 \
  --trunc 0.08 \
  --backend cpu
```

输出文件：

- `tsdf_surface_points.ply`：TSDF 近零交叉表面点云
- `camera_trajectory_tum.txt`：轨迹（TUM）
- `icp_iteration_stats.csv`：每层每轮 ICP 统计
- `run_stats.json`：本次参数与运行统计

可选网格导出：

```bash
/home/cooper/kinectfusion/build/kinfu_teaching ... --export-mesh 1
```

### ICP 演示

教学版 ICP（自实现）：

```bash
/home/cooper/kinectfusion/build/icp_pair_demo \
  --pairs /home/cooper/kinectfusion/data/rgbd_pairs.txt \
  --export-stats /home/cooper/kinectfusion/data/export_stats.json \
  --idx-a 0 \
  --idx-b 1
```

PCL ICP 基线：

```bash
/home/cooper/kinectfusion/build/pcl_icp_baseline \
  --pairs /home/cooper/kinectfusion/data/rgbd_pairs.txt \
  --export-stats /home/cooper/kinectfusion/data/export_stats.json \
  --idx-target 0 \
  --idx-source 1
```

### CUDA 说明

- 当前机器无可用 `nvcc / NVIDIA driver`，所以 CUDA 仅保留接口与 kernel skeleton。
- 运行 `--backend cuda` 时会提示不可用原因并自动回退 `cpu`。
- 若后续环境具备 CUDA，可开启：

```bash
cmake -S . -B build -DKINFU_ENABLE_CUDA=ON
```

## 说明

当前机器上的 OpenCV `kinfu`/`dynafu` 模块因 `OPENCV_ENABLE_NONFREE` 未开启而不可用，因此这里采用：

1. `cv2.rgbd.ICPOdometry` 做深度帧间位姿估计（tracking）
2. 固定体素 TSDF 融合（fusion）
3. 从近零交叉 TSDF 提取表面点云（surface points）

这是一套可运行的 **KinectFusion-style** 管线，且直接用你的同一 bag 数据集。

## 同一数据集一键运行

```bash
cd /home/cooper/kinectfusion
./run_same_dataset.sh
```

默认数据集：

- `/home/cooper/rtab_ws/data/2019-10-24-17-51-58.bag`

## 输出文件

默认输出目录：

- `/home/cooper/kinectfusion/output/2019-10-24-17-51-58_kinectfusion_tsdf`

包含：

- `tsdf_surface_points.ply`：融合后的表面点云
- `camera_trajectory_tum.txt`：轨迹（TUM 格式）
- `run_stats.json`：运行统计与参数

## 手动运行（可调参数）

```bash
python3 /home/cooper/kinectfusion/run_kinectfusion_tsdf.py \
  --bag /home/cooper/rtab_ws/data/2019-10-24-17-51-58.bag \
  --depth-topic /camera/depth/image_rect_raw \
  --camera-info-topic /camera/depth/camera_info \
  --output-dir /home/cooper/kinectfusion/output/my_run \
  --integration-stride 3 \
  --volume-dims 96,96,96 \
  --voxel-size 0.04 \
  --trunc-dist 0.08
```

## 提取对齐 RGB-D + 真实机器人轨迹（已实现）

执行脚本：

```bash
python3 /home/cooper/kinectfusion/run_extract_rgbd_gt.py
```

默认输入与输出：

- 输入 bag：`/home/cooper/rtab_ws/data/2019-10-24-17-51-58.bag`
- 输出目录：`/home/cooper/kinectfusion/data`
- 时间基准：`bag time`（用于图像文件名、配对表、轨迹时间戳）
- 真实轨迹来源：`/odom`（`odom -> base_footprint`）

生成文件：

- `data/rgb/*.png`：RGB 图像（PNG）
- `data/depth_aligned/*.png`：对齐到 RGB 平面的深度图（16-bit, mm）
- `data/rgbd_pairs.txt`：RGB-Depth 配对清单（含时间戳和配对时间差）
- `data/robot_trajectory_odom_tum.txt`：真实机器人轨迹（TUM 文本）
- `data/task_plan_and_result.txt`：本次任务计划与执行结果文本
- `data/export_stats.json`：机器可读统计与相机参数

相机参数（来自 bag 首条消息）：

- Color K：`[617.162109375, 0.0, 329.2086486816406, 0.0, 617.2300415039062, 245.2332763671875, 0.0, 0.0, 1.0]`
- Depth K：`[385.7864990234375, 0.0, 317.01055908203125, 0.0, 385.7864990234375, 242.7740020751953, 0.0, 0.0, 1.0]`
- Depth->Color R：`[0.999626874923706, 0.026520270854234695, -0.006544497329741716, -0.026507003232836723, 0.9996464252471924, 0.0021057045087218285, 0.0065980274230241776, -0.0019314436940476298, 0.9999763369560242]`
- Depth->Color t：`[0.014813809655606747, 0.0005315231974236667, 0.0005116678075864911]`

本次执行结果（2026-04-12）：

- RGB 总帧数：`912`
- Depth 总帧数：`916`
- 成功配对导出：`912` 对
- 配对时间差：mean=`8.629 ms`，p95=`15.863 ms`，max=`36.440 ms`
- 真实轨迹点数：`602`（与 `/odom` 消息数量一致）
- 运行耗时：`67.919 s`

## 深度图转逐帧 PCD（已实现）

执行脚本：

```bash
python3 /home/cooper/kinectfusion/run_depth_to_pcd.py
```

默认输入与输出：

- 输入深度图：`/home/cooper/kinectfusion/data/depth_aligned/*.png`
- 内参来源：`/home/cooper/kinectfusion/data/export_stats.json` 的 `camera_params.color.K`
- 输出目录：`/home/cooper/kinectfusion/data/pcd`
- 输出格式：逐帧 `ASCII PCD`，字段仅 `x y z`，单位米
- 坐标系：`camera_color_optical_frame`

生成文件：

- `data/pcd/*.pcd`：每张深度图对应一个 PCD
- `data/pcd_manifest.txt`：`idx depth_png pcd_file points_count`
- `data/pcd_stats.json`：总量与统计信息

反投影公式（无任何后处理）：

- `z = depth_mm / 1000.0`
- `x = (u - cx) / fx * z`
- `y = (v - cy) / fy * z`
- 跳过 `z <= 0` 的像素

本次执行结果（2026-04-12）：

- 深度图数量：`912`
- 生成 PCD 数量：`912`
- 总点数：`107,213,282`
- 每帧点数：min=`103,015`，mean=`117,558.42`，max=`120,930`
- 运行耗时：`494.464 s`
- 输出目录大小：约 `2.9G`

## 前 50 帧量程过滤 + 双边贝叶斯去噪 + PCD（已实现）

执行脚本：

```bash
python3 /home/cooper/kinectfusion/run_depth_filter_bayes_pcd.py
```

默认输入与参数：

- 输入深度图：`/home/cooper/kinectfusion/data/depth_aligned/*.png`（按文件名排序前 50 帧）
- 内参来源：`/home/cooper/kinectfusion/data/export_stats.json` 的 `camera_params.color.K`
- 深度范围：`0.3m ~ 4.0m`（超出置 0）
- 双边参数：`d=5`, `sigma_color=0.04m`, `sigma_space=3.0`
- 时序贝叶斯参数：`process_noise=0.01m`, `measurement_noise=0.02m`

生成文件：

- `data/depth_filtered_50/*.png`：过滤 + 去噪后的深度图（16-bit, mm）
- `data/pcd_filtered_50/*.pcd`：对应逐帧 ASCII PCD
- `data/filtered50_manifest.txt`：`idx input_png filtered_png pcd_file points_nonzero_after_filter`
- `data/filtered50_stats.json`：统计与参数

本次执行结果（2026-04-12）：

- 处理帧数：`50`
- 输出深度图：`50`
- 输出 PCD：`50`
- 总点数：`6,218,225`
- 每帧点数：min=`59,815`，mean=`124,364.50`，max=`164,000`
- 深度范围校验（非零）：min=`718 mm`，max=`4000 mm`
- 运行耗时：`28.604 s`
