#include "kinfu/cuda/backend.hpp"

#include <algorithm>
#include <cctype>

namespace kinfu {
namespace {

class CpuIcpBackend final : public IcpBackend {
 public:
  explicit CpuIcpBackend(IcpParams params) : icp_(std::move(params)) {}

  BackendType Type() const override { return BackendType::kCpu; }

  BackendStatus Status() const override {
    return BackendStatus{true, "CPU ICP backend"};
  }

  IcpResult Align(
      const FramePyramid& target,
      const FramePyramid& source,
      const Eigen::Matrix4f& init_T_target_source) const override {
    return icp_.Align(target, source, init_T_target_source);
  }

 private:
  PointToPlaneICP icp_;
};

class CudaIcpBackendStub final : public IcpBackend {
 public:
  BackendType Type() const override { return BackendType::kCuda; }

  BackendStatus Status() const override {
#if KINFU_WITH_CUDA
    return BackendStatus{false, "CUDA backend is compiled but kernel implementation is not wired in this teaching build."};
#else
    return BackendStatus{false, "CUDA backend unavailable (project built without CUDA compiler)."};
#endif
  }

  IcpResult Align(
      const FramePyramid&,
      const FramePyramid&,
      const Eigen::Matrix4f& init_T_target_source) const override {
    IcpResult result;
    result.success = false;
    result.T_target_source = init_T_target_source;
    result.failure_reason = Status().message;
    return result;
  }
};

class CpuTsdfBackend final : public TsdfBackend {
 public:
  BackendType Type() const override { return BackendType::kCpu; }

  BackendStatus Status() const override {
    return BackendStatus{true, "CPU TSDF backend"};
  }

  TsdfIntegrationStats Integrate(
      TsdfVolume* volume,
      const cv::Mat& depth_m,
      const CameraIntrinsics& intr,
      const Eigen::Matrix4f& T_world_cam,
      float min_depth_m,
      float max_depth_m) const override {
    return volume->Integrate(depth_m, intr, T_world_cam, min_depth_m, max_depth_m);
  }
};

class CudaTsdfBackendStub final : public TsdfBackend {
 public:
  BackendType Type() const override { return BackendType::kCuda; }

  BackendStatus Status() const override {
#if KINFU_WITH_CUDA
    return BackendStatus{false, "CUDA backend is compiled but TSDF kernel integration is not wired in this teaching build."};
#else
    return BackendStatus{false, "CUDA backend unavailable (project built without CUDA compiler)."};
#endif
  }

  TsdfIntegrationStats Integrate(
      TsdfVolume* volume,
      const cv::Mat& depth_m,
      const CameraIntrinsics& intr,
      const Eigen::Matrix4f& T_world_cam,
      float min_depth_m,
      float max_depth_m) const override {
    // Fallback keeps the run usable while exposing the backend abstraction.
    return volume->Integrate(depth_m, intr, T_world_cam, min_depth_m, max_depth_m);
  }
};

std::string NormalizeLower(std::string text) {
  std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return text;
}

}  // namespace

std::unique_ptr<IcpBackend> CreateIcpBackend(BackendType backend, const IcpParams& params) {
  if (backend == BackendType::kCuda) {
    return std::make_unique<CudaIcpBackendStub>();
  }
  return std::make_unique<CpuIcpBackend>(params);
}

std::unique_ptr<TsdfBackend> CreateTsdfBackend(BackendType backend) {
  if (backend == BackendType::kCuda) {
    return std::make_unique<CudaTsdfBackendStub>();
  }
  return std::make_unique<CpuTsdfBackend>();
}

BackendType ParseBackendType(const std::string& text, std::string* error_message) {
  const std::string lower = NormalizeLower(text);
  if (lower == "cpu") {
    return BackendType::kCpu;
  }
  if (lower == "cuda") {
    return BackendType::kCuda;
  }

  if (error_message) {
    *error_message = "Unsupported backend: " + text + " (expected cpu or cuda)";
  }
  return BackendType::kCpu;
}

std::string BackendTypeName(BackendType type) {
  switch (type) {
    case BackendType::kCpu:
      return "cpu";
    case BackendType::kCuda:
      return "cuda";
  }
  return "unknown";
}

}  // namespace kinfu
