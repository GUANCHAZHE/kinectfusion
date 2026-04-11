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

