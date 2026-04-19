#include <cmath>
#include <iostream>

#include "kinfu/core/se3.hpp"

namespace {

bool NearlyEqual(float a, float b, float eps = 1e-4f) {
  return std::abs(a - b) <= eps;
}

}  // namespace

int main() {
  {
    kinfu::Vector6f xi = kinfu::Vector6f::Zero();
    xi.tail<3>() = Eigen::Vector3f(1.0f, -2.0f, 0.5f);
    const Eigen::Matrix4f T = kinfu::ExpSE3(xi);
    if (!NearlyEqual(T(0, 3), 1.0f) || !NearlyEqual(T(1, 3), -2.0f) || !NearlyEqual(T(2, 3), 0.5f)) {
      std::cerr << "Translation-only exp failed\n";
      return 1;
    }
  }

  {
    kinfu::Vector6f xi = kinfu::Vector6f::Zero();
    xi(2) = 1.57079632679f;
    const Eigen::Matrix4f T = kinfu::ExpSE3(xi);
    const Eigen::Vector3f ex = T.topLeftCorner<3, 3>() * Eigen::Vector3f::UnitX();
    if (!NearlyEqual(ex.x(), 0.0f, 1e-3f) || !NearlyEqual(ex.y(), 1.0f, 1e-3f)) {
      std::cerr << "SO3 rotation exp failed\n";
      return 2;
    }
  }

  std::cout << "test_se3 passed\n";
  return 0;
}
