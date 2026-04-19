#include "kinfu/tracking/frame_pyramid.hpp"

#include <cmath>

#include <opencv2/imgproc.hpp>

namespace kinfu {
namespace {

inline bool ValidDepth(float z) {
  return std::isfinite(z) && z > 0.0f;
}

cv::Mat DownsampleDepth(const cv::Mat& depth) {
  const int rows = depth.rows / 2;
  const int cols = depth.cols / 2;
  cv::Mat out(rows, cols, CV_32FC1, cv::Scalar(0.0f));

  for (int y = 0; y < rows; ++y) {
    for (int x = 0; x < cols; ++x) {
      const int y0 = 2 * y;
      const int x0 = 2 * x;

      float sum = 0.0f;
      int count = 0;
      for (int dy = 0; dy < 2; ++dy) {
        for (int dx = 0; dx < 2; ++dx) {
          const float z = depth.at<float>(y0 + dy, x0 + dx);
          if (ValidDepth(z)) {
            sum += z;
            ++count;
          }
        }
      }
      if (count > 0) {
        out.at<float>(y, x) = sum / static_cast<float>(count);
      }
    }
  }

  return out;
}

cv::Mat BuildVertexMap(const cv::Mat& depth, const CameraIntrinsics& intr) {
  cv::Mat vertex(depth.rows, depth.cols, CV_32FC3, cv::Scalar(0.0f, 0.0f, 0.0f));

  for (int y = 0; y < depth.rows; ++y) {
    for (int x = 0; x < depth.cols; ++x) {
      const float z = depth.at<float>(y, x);
      if (!ValidDepth(z)) {
        continue;
      }

      cv::Vec3f p;
      p[2] = z;
      p[0] = (static_cast<float>(x) - intr.cx) * z / intr.fx;
      p[1] = (static_cast<float>(y) - intr.cy) * z / intr.fy;
      vertex.at<cv::Vec3f>(y, x) = p;
    }
  }

  return vertex;
}

cv::Mat BuildNormalMap(const cv::Mat& vertex) {
  cv::Mat normal(vertex.rows, vertex.cols, CV_32FC3, cv::Scalar(0.0f, 0.0f, 0.0f));

  for (int y = 0; y < vertex.rows - 1; ++y) {
    for (int x = 0; x < vertex.cols - 1; ++x) {
      const cv::Vec3f p = vertex.at<cv::Vec3f>(y, x);
      const cv::Vec3f px = vertex.at<cv::Vec3f>(y, x + 1);
      const cv::Vec3f py = vertex.at<cv::Vec3f>(y + 1, x);

      if (!ValidDepth(p[2]) || !ValidDepth(px[2]) || !ValidDepth(py[2])) {
        continue;
      }

      const cv::Vec3f dx = px - p;
      const cv::Vec3f dy = py - p;
      cv::Vec3f n = dx.cross(dy);
      const float norm = std::sqrt(n.dot(n));
      if (norm < 1e-12f) {
        continue;
      }
      n /= norm;
      normal.at<cv::Vec3f>(y, x) = n;
    }
  }

  return normal;
}

}  // namespace

cv::Mat Depth16UToMeters(const cv::Mat& depth_raw, float min_depth_m, float max_depth_m) {
  cv::Mat depth_m;

  if (depth_raw.type() == CV_16UC1) {
    depth_m = cv::Mat(depth_raw.rows, depth_raw.cols, CV_32FC1, cv::Scalar(0.0f));
    for (int y = 0; y < depth_raw.rows; ++y) {
      for (int x = 0; x < depth_raw.cols; ++x) {
        const uint16_t raw = depth_raw.at<uint16_t>(y, x);
        const float z = static_cast<float>(raw) * 0.001f;
        if (z >= min_depth_m && z <= max_depth_m) {
          depth_m.at<float>(y, x) = z;
        }
      }
    }
    return depth_m;
  }

  if (depth_raw.type() == CV_32FC1) {
    depth_m = depth_raw.clone();
    for (int y = 0; y < depth_m.rows; ++y) {
      for (int x = 0; x < depth_m.cols; ++x) {
        float& z = depth_m.at<float>(y, x);
        if (!std::isfinite(z) || z < min_depth_m || z > max_depth_m) {
          z = 0.0f;
        }
      }
    }
    return depth_m;
  }

  return cv::Mat();
}

bool FramePyramid::Build(const cv::Mat& depth_m, const CameraIntrinsics& intr, int levels, std::string* error_message) {
  if (levels <= 0) {
    if (error_message) {
      *error_message = "Pyramid levels must be > 0";
    }
    return false;
  }
  if (depth_m.type() != CV_32FC1) {
    if (error_message) {
      *error_message = "Depth image must be CV_32FC1 meters";
    }
    return false;
  }

  levels_.clear();
  levels_.reserve(levels);

  std::vector<cv::Mat> depth_levels;
  depth_levels.reserve(levels);
  depth_levels.push_back(depth_m);

  for (int level = 1; level < levels; ++level) {
    if (depth_levels.back().rows < 2 || depth_levels.back().cols < 2) {
      if (error_message) {
        *error_message = "Depth pyramid became smaller than 2x2";
      }
      return false;
    }
    depth_levels.push_back(DownsampleDepth(depth_levels.back()));
  }

  for (int level = 0; level < levels; ++level) {
    const float scale = static_cast<float>(1 << level);

    FrameLevel frame_level;
    frame_level.depth_m = depth_levels[level];
    frame_level.intr = intr;
    frame_level.intr.width = depth_levels[level].cols;
    frame_level.intr.height = depth_levels[level].rows;
    frame_level.intr.fx = intr.fx / scale;
    frame_level.intr.fy = intr.fy / scale;
    frame_level.intr.cx = intr.cx / scale;
    frame_level.intr.cy = intr.cy / scale;
    frame_level.vertex = BuildVertexMap(frame_level.depth_m, frame_level.intr);
    frame_level.normal = BuildNormalMap(frame_level.vertex);

    levels_.push_back(std::move(frame_level));
  }

  return true;
}

}  // namespace kinfu
