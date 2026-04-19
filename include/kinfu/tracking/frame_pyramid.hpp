#pragma once

#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "kinfu/core/types.hpp"

namespace kinfu {

struct FrameLevel {
  cv::Mat depth_m;   // CV_32FC1
  cv::Mat vertex;    // CV_32FC3
  cv::Mat normal;    // CV_32FC3
  CameraIntrinsics intr;
};

class FramePyramid {
 public:
  bool Build(const cv::Mat& depth_m, const CameraIntrinsics& intr, int levels, std::string* error_message);

  const FrameLevel& Level(int level) const { return levels_.at(level); }
  int NumLevels() const { return static_cast<int>(levels_.size()); }

 private:
  std::vector<FrameLevel> levels_;
};

cv::Mat Depth16UToMeters(const cv::Mat& depth_raw, float min_depth_m, float max_depth_m);

}  // namespace kinfu
