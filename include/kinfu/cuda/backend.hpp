#pragma once

#include <memory>
#include <string>

#include "kinfu/fusion/tsdf_volume.hpp"
#include "kinfu/tracking/icp.hpp"

namespace kinfu {

enum class BackendType {
  kCpu,
  kCuda,
};

struct BackendStatus {
  bool available = true;
  std::string message;
};

class IcpBackend {
 public:
  virtual ~IcpBackend() = default;
  virtual BackendType Type() const = 0;
  virtual BackendStatus Status() const = 0;
  virtual IcpResult Align(
      const FramePyramid& target,
      const FramePyramid& source,
      const Eigen::Matrix4f& init_T_target_source) const = 0;
};

class TsdfBackend {
 public:
  virtual ~TsdfBackend() = default;
  virtual BackendType Type() const = 0;
  virtual BackendStatus Status() const = 0;
  virtual TsdfIntegrationStats Integrate(
      TsdfVolume* volume,
      const cv::Mat& depth_m,
      const CameraIntrinsics& intr,
      const Eigen::Matrix4f& T_world_cam,
      float min_depth_m,
      float max_depth_m) const = 0;
};

std::unique_ptr<IcpBackend> CreateIcpBackend(BackendType backend, const IcpParams& params);
std::unique_ptr<TsdfBackend> CreateTsdfBackend(BackendType backend);

BackendType ParseBackendType(const std::string& text, std::string* error_message);
std::string BackendTypeName(BackendType type);

}  // namespace kinfu
