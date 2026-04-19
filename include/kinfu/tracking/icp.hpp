#pragma once

#include <string>
#include <vector>

#include "kinfu/core/se3.hpp"
#include "kinfu/tracking/frame_pyramid.hpp"

namespace kinfu {

struct IcpParams {
  std::vector<int> iterations_per_level = {10, 5, 4};
  float max_correspondence_distance_m = 0.1f;
  float max_normal_angle_deg = 30.0f;
  int min_correspondences = 200;
  float rotation_eps_rad = 1e-4f;
  float translation_eps_m = 1e-4f;
};

struct IcpIterationStat {
  int level = 0;
  int iteration = 0;
  int correspondences = 0;
  float rmse = 0.0f;
  float delta_rotation_rad = 0.0f;
  float delta_translation_m = 0.0f;
};

struct IcpResult {
  bool success = false;
  Eigen::Matrix4f T_target_source = Eigen::Matrix4f::Identity();
  float rmse = 0.0f;
  int correspondences = 0;
  int total_iterations = 0;
  std::string failure_reason;
  std::vector<IcpIterationStat> stats;
};

class PointToPlaneICP {
 public:
  explicit PointToPlaneICP(IcpParams params) : params_(std::move(params)) {}

  IcpResult Align(
      const FramePyramid& target,
      const FramePyramid& source,
      const Eigen::Matrix4f& init_T_target_source = Eigen::Matrix4f::Identity()) const;

 private:
  IcpParams params_;
};

}  // namespace kinfu
