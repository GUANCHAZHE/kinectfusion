#pragma once

#include <string>
#include <vector>

#include <Eigen/Core>
#include <opencv2/core.hpp>
#include <pcl/PolygonMesh.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include "kinfu/core/types.hpp"

namespace kinfu {

struct TsdfVolumeConfig {
  int dim_x = 96;
  int dim_y = 96;
  int dim_z = 96;
  float voxel_size_m = 0.04f;
  float truncation_distance_m = 0.08f;
  float max_weight = 32.0f;
  Eigen::Vector3f origin_world = Eigen::Vector3f(-1.92f, -1.92f, 0.0f);
};

struct TsdfExtractionConfig {
  float min_weight = 3.0f;
  float surface_threshold = 0.10f;
  int max_points = 300000;
};

struct TsdfIntegrationStats {
  int updated_voxels = 0;
  int projected_voxels = 0;
  int valid_depth_hits = 0;
};

class TsdfVolume {
 public:
  explicit TsdfVolume(TsdfVolumeConfig config);

  const TsdfVolumeConfig& Config() const { return config_; }

  TsdfIntegrationStats Integrate(
      const cv::Mat& depth_m,
      const CameraIntrinsics& intr,
      const Eigen::Matrix4f& T_world_cam,
      float min_depth_m,
      float max_depth_m);

  pcl::PointCloud<pcl::PointXYZ>::Ptr ExtractSurfacePoints(const TsdfExtractionConfig& cfg) const;

  bool SaveSurfacePointsAsPly(
      const TsdfExtractionConfig& cfg,
      const std::string& path,
      std::string* error_message) const;

  bool SaveApproxMeshFromSurfacePoints(
      const TsdfExtractionConfig& cfg,
      const std::string& path,
      std::string* error_message) const;

 private:
  struct Voxel {
    float tsdf = 1.0f;
    float weight = 0.0f;
  };

  int Flatten(int x, int y, int z) const;

  TsdfVolumeConfig config_;
  std::vector<Voxel> voxels_;
};

}  // namespace kinfu
