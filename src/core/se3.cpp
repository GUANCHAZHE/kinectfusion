#include "kinfu/core/se3.hpp"

#include <cmath>

namespace kinfu {

Eigen::Matrix3f Skew(const Eigen::Vector3f& v) {
  Eigen::Matrix3f m;
  m << 0.0f, -v.z(), v.y(),
       v.z(), 0.0f, -v.x(),
      -v.y(), v.x(), 0.0f;
  return m;
}

Eigen::Matrix3f ExpSO3(const Eigen::Vector3f& w) {
  const float theta = w.norm();
  const Eigen::Matrix3f W = Skew(w);
  const Eigen::Matrix3f W2 = W * W;
  const Eigen::Matrix3f I = Eigen::Matrix3f::Identity();

  if (theta < 1e-6f) {
    return I + W + 0.5f * W2;
  }

  const float a = std::sin(theta) / theta;
  const float b = (1.0f - std::cos(theta)) / (theta * theta);
  return I + a * W + b * W2;
}

Eigen::Matrix4f ExpSE3(const Vector6f& xi) {
  const Eigen::Vector3f w = xi.head<3>();
  const Eigen::Vector3f v = xi.tail<3>();

  const float theta = w.norm();
  const Eigen::Matrix3f W = Skew(w);
  const Eigen::Matrix3f W2 = W * W;
  const Eigen::Matrix3f I = Eigen::Matrix3f::Identity();

  Eigen::Matrix3f R;
  Eigen::Matrix3f V;
  if (theta < 1e-6f) {
    R = I + W + 0.5f * W2;
    V = I + 0.5f * W + (1.0f / 6.0f) * W2;
  } else {
    const float theta2 = theta * theta;
    const float theta3 = theta2 * theta;
    const float sin_theta = std::sin(theta);
    const float cos_theta = std::cos(theta);
    R = I + (sin_theta / theta) * W + ((1.0f - cos_theta) / theta2) * W2;
    V = I + ((1.0f - cos_theta) / theta2) * W + ((theta - sin_theta) / theta3) * W2;
  }

  Eigen::Matrix4f T = Eigen::Matrix4f::Identity();
  T.topLeftCorner<3, 3>() = R;
  T.topRightCorner<3, 1>() = V * v;
  return T;
}

}  // namespace kinfu
