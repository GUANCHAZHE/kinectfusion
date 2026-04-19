#include "kinfu/fusion/tsdf_volume.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

#include <opencv2/core.hpp>
#include <pcl/common/io.h>
#include <pcl/features/normal_3d.h>
#include <pcl/io/ply_io.h>
#include <pcl/search/kdtree.h>
#include <pcl/surface/marching_cubes_hoppe.h>

namespace kinfu {

TsdfVolume::TsdfVolume(TsdfVolumeConfig config) : config_(std::move(config)) {
  if (config_.origin_world.isZero(0.0f)) {
    config_.origin_world = Eigen::Vector3f(
        -0.5f * static_cast<float>(config_.dim_x) * config_.voxel_size_m,
        -0.5f * static_cast<float>(config_.dim_y) * config_.voxel_size_m,
        0.0f);
  }

  const int total_voxels = config_.dim_x * config_.dim_y * config_.dim_z;
  voxels_.assign(total_voxels, Voxel{});
}

int TsdfVolume::Flatten(int x, int y, int z) const {
  return (z * config_.dim_y + y) * config_.dim_x + x;
}

TsdfIntegrationStats TsdfVolume::Integrate(
    const cv::Mat& depth_m,
    const CameraIntrinsics& intr,
    const Eigen::Matrix4f& T_world_cam,
    float min_depth_m,
    float max_depth_m) {
  TsdfIntegrationStats stats;

  if (depth_m.empty() || depth_m.type() != CV_32FC1) {
    return stats;
  }

  const Eigen::Matrix4f T_cam_world = T_world_cam.inverse();
  const Eigen::Matrix3f R = T_cam_world.topLeftCorner<3, 3>();
  const Eigen::Vector3f t = T_cam_world.topRightCorner<3, 1>();

  for (int z = 0; z < config_.dim_z; ++z) {
    for (int y = 0; y < config_.dim_y; ++y) {
      for (int x = 0; x < config_.dim_x; ++x) {
        const int idx = Flatten(x, y, z);

        const Eigen::Vector3f p_world(
            config_.origin_world.x() + (static_cast<float>(x) + 0.5f) * config_.voxel_size_m,
            config_.origin_world.y() + (static_cast<float>(y) + 0.5f) * config_.voxel_size_m,
            config_.origin_world.z() + (static_cast<float>(z) + 0.5f) * config_.voxel_size_m);

        const Eigen::Vector3f p_cam = R * p_world + t;
        if (!std::isfinite(p_cam.z()) || p_cam.z() <= min_depth_m) {
          continue;
        }

        const int u = static_cast<int>(std::lround(intr.fx * p_cam.x() / p_cam.z() + intr.cx));
        const int v = static_cast<int>(std::lround(intr.fy * p_cam.y() / p_cam.z() + intr.cy));
        if (u < 0 || u >= depth_m.cols || v < 0 || v >= depth_m.rows) {
          continue;
        }

        ++stats.projected_voxels;

        const float d = depth_m.at<float>(v, u);
        if (!std::isfinite(d) || d < min_depth_m || d > max_depth_m) {
          continue;
        }

        ++stats.valid_depth_hits;

        const float sdf = d - p_cam.z();
        if (sdf < -config_.truncation_distance_m) {
          continue;
        }

        const float tsdf_measurement = std::min(1.0f, sdf / config_.truncation_distance_m);
        const float w_old = voxels_[idx].weight;
        const float w_new = std::min(config_.max_weight, w_old + 1.0f);

        voxels_[idx].tsdf = (voxels_[idx].tsdf * w_old + tsdf_measurement) / w_new;
        voxels_[idx].weight = w_new;
        ++stats.updated_voxels;
      }
    }
  }

  return stats;
}

pcl::PointCloud<pcl::PointXYZ>::Ptr TsdfVolume::ExtractSurfacePoints(const TsdfExtractionConfig& cfg) const {
  auto cloud = pcl::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
  cloud->reserve(static_cast<size_t>(config_.dim_x) * config_.dim_y);

  for (int z = 0; z < config_.dim_z; ++z) {
    for (int y = 0; y < config_.dim_y; ++y) {
      for (int x = 0; x < config_.dim_x; ++x) {
        const Voxel& voxel = voxels_[Flatten(x, y, z)];
        if (voxel.weight < cfg.min_weight || std::abs(voxel.tsdf) > cfg.surface_threshold) {
          continue;
        }

        pcl::PointXYZ p;
        p.x = config_.origin_world.x() + (static_cast<float>(x) + 0.5f) * config_.voxel_size_m;
        p.y = config_.origin_world.y() + (static_cast<float>(y) + 0.5f) * config_.voxel_size_m;
        p.z = config_.origin_world.z() + (static_cast<float>(z) + 0.5f) * config_.voxel_size_m;
        cloud->push_back(p);
      }
    }
  }

  if (cfg.max_points > 0 && static_cast<int>(cloud->size()) > cfg.max_points) {
    std::vector<int> indices(cloud->size());
    std::iota(indices.begin(), indices.end(), 0);
    std::mt19937 rng(0);
    std::shuffle(indices.begin(), indices.end(), rng);

    auto sampled = pcl::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
    sampled->reserve(cfg.max_points);
    for (int i = 0; i < cfg.max_points; ++i) {
      sampled->push_back((*cloud)[indices[i]]);
    }
    sampled->width = static_cast<uint32_t>(sampled->size());
    sampled->height = 1;
    sampled->is_dense = false;
    return sampled;
  }

  cloud->width = static_cast<uint32_t>(cloud->size());
  cloud->height = 1;
  cloud->is_dense = false;
  return cloud;
}

bool TsdfVolume::SaveSurfacePointsAsPly(
    const TsdfExtractionConfig& cfg,
    const std::string& path,
    std::string* error_message) const {
  const auto cloud = ExtractSurfacePoints(cfg);
  if (cloud->empty()) {
    if (error_message) {
      *error_message = "Surface cloud is empty";
    }
    return false;
  }

  if (pcl::io::savePLYFileBinary(path, *cloud) != 0) {
    if (error_message) {
      *error_message = "Failed to save PLY point cloud to: " + path;
    }
    return false;
  }
  return true;
}

bool TsdfVolume::SaveApproxMeshFromSurfacePoints(
    const TsdfExtractionConfig& cfg,
    const std::string& path,
    std::string* error_message) const {
  const auto cloud = ExtractSurfacePoints(cfg);
  if (cloud->size() < 100) {
    if (error_message) {
      *error_message = "Not enough surface points for mesh export";
    }
    return false;
  }

  auto tree = pcl::make_shared<pcl::search::KdTree<pcl::PointXYZ>>();
  tree->setInputCloud(cloud);

  auto normals = pcl::make_shared<pcl::PointCloud<pcl::Normal>>();
  pcl::NormalEstimation<pcl::PointXYZ, pcl::Normal> ne;
  ne.setInputCloud(cloud);
  ne.setSearchMethod(tree);
  ne.setRadiusSearch(2.5 * config_.voxel_size_m);
  ne.compute(*normals);

  auto cloud_with_normals = pcl::make_shared<pcl::PointCloud<pcl::PointNormal>>();
  pcl::concatenateFields(*cloud, *normals, *cloud_with_normals);

  pcl::MarchingCubesHoppe<pcl::PointNormal> mc;
  mc.setInputCloud(cloud_with_normals);
  mc.setGridResolution(config_.dim_x, config_.dim_y, config_.dim_z);
  mc.setIsoLevel(0.0f);
  mc.setPercentageExtendGrid(0.0f);

  pcl::PolygonMesh mesh;
  mc.reconstruct(mesh);

  if (mesh.polygons.empty()) {
    if (error_message) {
      *error_message = "Marching cubes generated an empty mesh";
    }
    return false;
  }

  if (pcl::io::savePLYFileBinary(path, mesh) != 0) {
    if (error_message) {
      *error_message = "Failed to save mesh to: " + path;
    }
    return false;
  }
  return true;
}

}  // namespace kinfu
