#include <iostream>

#include <opencv2/core.hpp>

#include "kinfu/fusion/tsdf_volume.hpp"

int main() {
  kinfu::TsdfVolumeConfig cfg;
  cfg.dim_x = 16;
  cfg.dim_y = 16;
  cfg.dim_z = 16;
  cfg.voxel_size_m = 0.05f;
  cfg.truncation_distance_m = 0.10f;
  cfg.max_weight = 10.0f;
  cfg.origin_world = Eigen::Vector3f(-0.4f, -0.4f, 0.8f);

  kinfu::TsdfVolume volume(cfg);

  kinfu::CameraIntrinsics intr;
  intr.width = 64;
  intr.height = 64;
  intr.fx = 100.0f;
  intr.fy = 100.0f;
  intr.cx = 32.0f;
  intr.cy = 32.0f;

  cv::Mat depth(64, 64, CV_32FC1, cv::Scalar(1.0f));

  const auto stats = volume.Integrate(depth, intr, Eigen::Matrix4f::Identity(), 0.2f, 4.0f);
  if (stats.updated_voxels <= 0) {
    std::cerr << "TSDF integration updated no voxels\n";
    return 1;
  }

  kinfu::TsdfExtractionConfig extract_cfg;
  extract_cfg.min_weight = 1.0f;
  extract_cfg.surface_threshold = 0.30f;
  extract_cfg.max_points = 10000;

  const auto cloud = volume.ExtractSurfacePoints(extract_cfg);
  if (cloud->empty()) {
    std::cerr << "Surface extraction returned empty cloud\n";
    return 2;
  }

  std::cout << "test_tsdf passed\n";
  return 0;
}
