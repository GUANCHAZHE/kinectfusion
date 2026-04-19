#include <iostream>
#include <cmath>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <pcl/filters/voxel_grid.h>
#include <pcl/registration/icp.h>

#include "kinfu/io/dataset_reader.hpp"
#include "kinfu/tracking/frame_pyramid.hpp"

namespace kinfu {
namespace {

struct Options {
  std::string pairs_file = "data/rgbd_pairs.txt";
  std::string export_stats = "data/export_stats.json";
  int idx_target = 0;
  int idx_source = 1;
  float min_depth_m = 0.2f;
  float max_depth_m = 4.0f;
  float voxel_leaf_m = 0.03f;
  float max_corr_dist_m = 0.2f;
  int max_iters = 60;
};

std::map<std::string, std::string> ParseArgMap(int argc, char** argv) {
  std::map<std::string, std::string> args;
  for (int i = 1; i < argc; ++i) {
    const std::string key(argv[i]);
    if (key == "--help" || key == "-h") {
      args["help"] = "1";
      continue;
    }
    if (key.rfind("--", 0) != 0 || i + 1 >= argc) {
      continue;
    }
    args[key.substr(2)] = argv[++i];
  }
  return args;
}

void PrintUsage() {
  std::cout
      << "Usage: pcl_icp_baseline [options]\n"
      << "  --pairs <path>\n"
      << "  --export-stats <path>\n"
      << "  --idx-target <int>\n"
      << "  --idx-source <int>\n"
      << "  --min-depth <float>\n"
      << "  --max-depth <float>\n"
      << "  --voxel-leaf <float>\n"
      << "  --max-corr-dist <float>\n"
      << "  --max-iters <int>\n";
}

bool FillOptions(const std::map<std::string, std::string>& arg_map, Options* opt) {
  auto read = [&](const std::string& key) -> const std::string* {
    auto it = arg_map.find(key);
    return it == arg_map.end() ? nullptr : &it->second;
  };

  if (const auto* v = read("pairs")) opt->pairs_file = *v;
  if (const auto* v = read("export-stats")) opt->export_stats = *v;
  if (const auto* v = read("idx-target")) opt->idx_target = std::stoi(*v);
  if (const auto* v = read("idx-source")) opt->idx_source = std::stoi(*v);
  if (const auto* v = read("min-depth")) opt->min_depth_m = std::stof(*v);
  if (const auto* v = read("max-depth")) opt->max_depth_m = std::stof(*v);
  if (const auto* v = read("voxel-leaf")) opt->voxel_leaf_m = std::stof(*v);
  if (const auto* v = read("max-corr-dist")) opt->max_corr_dist_m = std::stof(*v);
  if (const auto* v = read("max-iters")) opt->max_iters = std::stoi(*v);
  return true;
}

pcl::PointCloud<pcl::PointXYZ>::Ptr DepthToCloud(const cv::Mat& depth_m, const CameraIntrinsics& intr) {
  auto cloud = pcl::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
  cloud->reserve(depth_m.rows * depth_m.cols / 2);

  for (int y = 0; y < depth_m.rows; ++y) {
    for (int x = 0; x < depth_m.cols; ++x) {
      const float z = depth_m.at<float>(y, x);
      if (!std::isfinite(z) || z <= 0.0f) {
        continue;
      }
      pcl::PointXYZ p;
      p.z = z;
      p.x = (static_cast<float>(x) - intr.cx) * z / intr.fx;
      p.y = (static_cast<float>(y) - intr.cy) * z / intr.fy;
      cloud->push_back(p);
    }
  }

  cloud->width = static_cast<uint32_t>(cloud->size());
  cloud->height = 1;
  cloud->is_dense = false;
  return cloud;
}

pcl::PointCloud<pcl::PointXYZ>::Ptr VoxelDownsample(const pcl::PointCloud<pcl::PointXYZ>::Ptr& input, float leaf) {
  pcl::VoxelGrid<pcl::PointXYZ> vg;
  vg.setInputCloud(input);
  vg.setLeafSize(leaf, leaf, leaf);

  auto out = pcl::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
  vg.filter(*out);
  return out;
}

}  // namespace
}  // namespace kinfu

int main(int argc, char** argv) {
  using namespace kinfu;

  const auto arg_map = ParseArgMap(argc, argv);
  if (arg_map.count("help") > 0) {
    PrintUsage();
    return 0;
  }

  Options opt;
  FillOptions(arg_map, &opt);

  std::string error;
  CameraIntrinsics intr;
  if (!LoadColorIntrinsicsFromExportStats(opt.export_stats, &intr, &error)) {
    std::cerr << "Failed to parse intrinsics: " << error << "\n";
    return 2;
  }

  const auto frames = LoadDepthSequenceFromPairsFile(opt.pairs_file, &error);
  if (frames.empty()) {
    std::cerr << "Failed to read frame pairs: " << error << "\n";
    return 3;
  }
  if (opt.idx_target < 0 || opt.idx_source < 0 || opt.idx_target >= static_cast<int>(frames.size()) ||
      opt.idx_source >= static_cast<int>(frames.size())) {
    std::cerr << "Frame index out of range\n";
    return 4;
  }

  const cv::Mat depth_target_raw = cv::imread(frames[opt.idx_target].depth_path, cv::IMREAD_UNCHANGED);
  const cv::Mat depth_source_raw = cv::imread(frames[opt.idx_source].depth_path, cv::IMREAD_UNCHANGED);
  if (depth_target_raw.empty() || depth_source_raw.empty()) {
    std::cerr << "Failed to read depth images\n";
    return 5;
  }

  const cv::Mat depth_target = Depth16UToMeters(depth_target_raw, opt.min_depth_m, opt.max_depth_m);
  const cv::Mat depth_source = Depth16UToMeters(depth_source_raw, opt.min_depth_m, opt.max_depth_m);

  auto target = DepthToCloud(depth_target, intr);
  auto source = DepthToCloud(depth_source, intr);

  target = VoxelDownsample(target, opt.voxel_leaf_m);
  source = VoxelDownsample(source, opt.voxel_leaf_m);

  pcl::IterativeClosestPoint<pcl::PointXYZ, pcl::PointXYZ> icp;
  icp.setInputTarget(target);
  icp.setInputSource(source);
  icp.setMaxCorrespondenceDistance(opt.max_corr_dist_m);
  icp.setMaximumIterations(opt.max_iters);
  icp.setTransformationEpsilon(1e-8);
  icp.setEuclideanFitnessEpsilon(1e-7);

  pcl::PointCloud<pcl::PointXYZ> aligned;
  icp.align(aligned);

  std::cout << "PCL ICP converged: " << (icp.hasConverged() ? "true" : "false") << "\n";
  std::cout << "fitness_score: " << icp.getFitnessScore() << "\n";
  std::cout << "final_transformation:\n" << icp.getFinalTransformation() << "\n";
  std::cout << "target_points: " << target->size() << "\n";
  std::cout << "source_points: " << source->size() << "\n";

  return icp.hasConverged() ? 0 : 6;
}
