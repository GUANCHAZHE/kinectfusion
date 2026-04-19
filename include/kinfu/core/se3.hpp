#pragma once

#include <Eigen/Core>

namespace kinfu {

using Vector6f = Eigen::Matrix<float, 6, 1>;
using Matrix6f = Eigen::Matrix<float, 6, 6>;

Eigen::Matrix3f Skew(const Eigen::Vector3f& v);
Eigen::Matrix3f ExpSO3(const Eigen::Vector3f& w);
Eigen::Matrix4f ExpSE3(const Vector6f& xi);

}  // namespace kinfu
