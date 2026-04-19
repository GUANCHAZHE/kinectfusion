#include "kinfu/tracking/icp.hpp"

#include <cmath>
#include <Eigen/Cholesky>
#include <Eigen/Geometry>

namespace kinfu {
namespace {

inline bool ValidDepth(float z) {
  return std::isfinite(z) && z > 0.0f;
}

inline bool ValidNormal(const cv::Vec3f& n) {
  const float s = n.dot(n);
  return std::isfinite(s) && s > 0.5f;
}

Eigen::Vector3f ToEigen(const cv::Vec3f& v) {
  return Eigen::Vector3f(v[0], v[1], v[2]);
}

int IterationsForLevel(const IcpParams& params, int level) {
  if (params.iterations_per_level.empty()) {
    return 0;
  }
  if (level < static_cast<int>(params.iterations_per_level.size())) {
    return params.iterations_per_level[level];
  }
  return params.iterations_per_level.back();
}

}  // namespace

IcpResult PointToPlaneICP::Align(
    const FramePyramid& target,
    const FramePyramid& source,
    const Eigen::Matrix4f& init_T_target_source) const {
  IcpResult result;

  if (target.NumLevels() != source.NumLevels()) {
    result.failure_reason = "Target and source pyramids use different number of levels";
    return result;
  }

  const int num_levels = target.NumLevels();
  if (num_levels == 0) {
    result.failure_reason = "Pyramid has zero levels";
    return result;
  }

  constexpr float kPi = 3.14159265358979323846f;
  const float cos_angle = std::cos(params_.max_normal_angle_deg * kPi / 180.0f);
  Eigen::Matrix4f T = init_T_target_source;

  for (int level = num_levels - 1; level >= 0; --level) {
    const FrameLevel& tgt = target.Level(level);
    const FrameLevel& src = source.Level(level);
    const int max_iter = IterationsForLevel(params_, level);

    for (int iter = 0; iter < max_iter; ++iter) {
      Matrix6f A = Matrix6f::Zero();
      Vector6f b = Vector6f::Zero();

      float residual_sq_sum = 0.0f;
      int correspondences = 0;

      const Eigen::Matrix3f R = T.topLeftCorner<3, 3>();
      const Eigen::Vector3f t = T.topRightCorner<3, 1>();

      for (int y = 0; y < src.vertex.rows; ++y) {
        for (int x = 0; x < src.vertex.cols; ++x) {
          const cv::Vec3f p_src_cv = src.vertex.at<cv::Vec3f>(y, x);
          if (!ValidDepth(p_src_cv[2])) {
            continue;
          }

          const Eigen::Vector3f p_src = ToEigen(p_src_cv);
          const Eigen::Vector3f p_t = R * p_src + t;
          if (!ValidDepth(p_t.z())) {
            continue;
          }

          const float uf = tgt.intr.fx * p_t.x() / p_t.z() + tgt.intr.cx;
          const float vf = tgt.intr.fy * p_t.y() / p_t.z() + tgt.intr.cy;

          const int u = static_cast<int>(std::lround(uf));
          const int v = static_cast<int>(std::lround(vf));
          if (u < 0 || u >= tgt.vertex.cols || v < 0 || v >= tgt.vertex.rows) {
            continue;
          }

          const cv::Vec3f q_cv = tgt.vertex.at<cv::Vec3f>(v, u);
          const cv::Vec3f n_cv = tgt.normal.at<cv::Vec3f>(v, u);
          if (!ValidDepth(q_cv[2]) || !ValidNormal(n_cv)) {
            continue;
          }

          const cv::Vec3f n_src_cv = src.normal.at<cv::Vec3f>(y, x);
          if (!ValidNormal(n_src_cv)) {
            continue;
          }

          const Eigen::Vector3f q = ToEigen(q_cv);
          Eigen::Vector3f n = ToEigen(n_cv);
          n.normalize();

          Eigen::Vector3f n_src = ToEigen(n_src_cv);
          n_src.normalize();
          const float normal_dot = n.dot(R * n_src);
          if (normal_dot < cos_angle) {
            continue;
          }

          const float residual = n.dot(p_t - q);
          if (std::abs(residual) > params_.max_correspondence_distance_m) {
            continue;
          }

          Vector6f J;
          J.head<3>() = p_t.cross(n);
          J.tail<3>() = n;

          A += J * J.transpose();
          b += J * residual;
          residual_sq_sum += residual * residual;
          ++correspondences;
        }
      }

      if (correspondences < params_.min_correspondences) {
        result.failure_reason = "Too few correspondences: " + std::to_string(correspondences);
        return result;
      }

      const Vector6f xi = A.ldlt().solve(-b);
      if (!xi.allFinite()) {
        result.failure_reason = "ICP linear solve produced non-finite increment";
        return result;
      }

      const float delta_rot = xi.head<3>().norm();
      const float delta_trans = xi.tail<3>().norm();
      const float rmse = std::sqrt(residual_sq_sum / static_cast<float>(correspondences));

      T = ExpSE3(xi) * T;

      IcpIterationStat stat;
      stat.level = level;
      stat.iteration = iter;
      stat.correspondences = correspondences;
      stat.rmse = rmse;
      stat.delta_rotation_rad = delta_rot;
      stat.delta_translation_m = delta_trans;
      result.stats.push_back(stat);

      result.total_iterations += 1;
      result.correspondences = correspondences;
      result.rmse = rmse;

      if (delta_rot < params_.rotation_eps_rad && delta_trans < params_.translation_eps_m) {
        break;
      }
    }
  }

  result.success = true;
  result.T_target_source = T;
  return result;
}

}  // namespace kinfu
