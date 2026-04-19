#pragma once

#include <Eigen/Core>
#include <cmath>
#include <string>

namespace kinfu {

struct CameraIntrinsics {
  int width = 0;
  int height = 0;
  float fx = 0.0f;
  float fy = 0.0f;
  float cx = 0.0f;
  float cy = 0.0f;
};

struct DepthFrameEntry {
  int index = -1;
  double timestamp_sec = 0.0;
  std::string depth_path;
};

struct PoseRecord {
  double timestamp_sec = 0.0;
  Eigen::Matrix4f T_world_cam = Eigen::Matrix4f::Identity();
};

inline bool IsFinitePoint(const Eigen::Vector3f& p) {
  return std::isfinite(p.x()) && std::isfinite(p.y()) && std::isfinite(p.z());
}

}  // namespace kinfu
