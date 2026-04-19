#include <algorithm>
#include <cctype>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>

#include "kinfu/io/dataset_reader.hpp"
#include "kinfu/tracking/frame_pyramid.hpp"
#include "kinfu/tracking/icp.hpp"

namespace kinfu {
namespace {

struct Options {
  std::string pairs_file = "data/rgbd_pairs.txt";
  std::string export_stats = "data/export_stats.json";
  int idx_a = 0;
  int idx_b = 1;
  int levels = 3;
  std::vector<int> iters = {10, 5, 4};
  float min_depth_m = 0.2f;
  float max_depth_m = 4.0f;
  float dist_thresh_m = 0.1f;
  float angle_thresh_deg = 30.0f;
  int min_corr = 120;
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

bool ParseCsvInts(const std::string& text, std::vector<int>* values) {
  std::stringstream ss(text);
  std::string tok;
  values->clear();
  while (std::getline(ss, tok, ',')) {
    if (tok.empty()) continue;
    values->push_back(std::stoi(tok));
  }
  return !values->empty();
}

void PrintUsage() {
  std::cout
      << "Usage: icp_pair_demo [options]\n"
      << "  --pairs <path>\n"
      << "  --export-stats <path>\n"
      << "  --idx-a <int>\n"
      << "  --idx-b <int>\n"
      << "  --levels <int>\n"
      << "  --iters <csv>\n"
      << "  --min-depth <float>\n"
      << "  --max-depth <float>\n"
      << "  --dist-thresh <float>\n"
      << "  --angle-thresh-deg <float>\n"
      << "  --min-corr <int>\n";
}

bool FillOptions(const std::map<std::string, std::string>& arg_map, Options* opt, std::string* err) {
  auto read = [&](const std::string& key) -> const std::string* {
    auto it = arg_map.find(key);
    return it == arg_map.end() ? nullptr : &it->second;
  };

  if (const auto* v = read("pairs")) opt->pairs_file = *v;
  if (const auto* v = read("export-stats")) opt->export_stats = *v;
  if (const auto* v = read("idx-a")) opt->idx_a = std::stoi(*v);
  if (const auto* v = read("idx-b")) opt->idx_b = std::stoi(*v);
  if (const auto* v = read("levels")) opt->levels = std::stoi(*v);
  if (const auto* v = read("iters")) {
    if (!ParseCsvInts(*v, &opt->iters)) {
      *err = "Invalid --iters";
      return false;
    }
  }
  if (const auto* v = read("min-depth")) opt->min_depth_m = std::stof(*v);
  if (const auto* v = read("max-depth")) opt->max_depth_m = std::stof(*v);
  if (const auto* v = read("dist-thresh")) opt->dist_thresh_m = std::stof(*v);
  if (const auto* v = read("angle-thresh-deg")) opt->angle_thresh_deg = std::stof(*v);
  if (const auto* v = read("min-corr")) opt->min_corr = std::stoi(*v);

  if (opt->idx_a < 0 || opt->idx_b < 0 || opt->levels <= 0 || opt->min_corr <= 0) {
    *err = "Invalid indices or levels";
    return false;
  }
  return true;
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
  std::string error;
  if (!FillOptions(arg_map, &opt, &error)) {
    std::cerr << error << "\n";
    PrintUsage();
    return 2;
  }

  CameraIntrinsics intr;
  if (!LoadColorIntrinsicsFromExportStats(opt.export_stats, &intr, &error)) {
    std::cerr << "Failed to parse intrinsics: " << error << "\n";
    return 3;
  }

  const auto frames = LoadDepthSequenceFromPairsFile(opt.pairs_file, &error);
  if (frames.empty()) {
    std::cerr << "Failed to read frame pairs: " << error << "\n";
    return 4;
  }
  if (opt.idx_a >= static_cast<int>(frames.size()) || opt.idx_b >= static_cast<int>(frames.size())) {
    std::cerr << "Index out of range. frames: " << frames.size() << "\n";
    return 5;
  }

  const cv::Mat depth_a_raw = cv::imread(frames[opt.idx_a].depth_path, cv::IMREAD_UNCHANGED);
  const cv::Mat depth_b_raw = cv::imread(frames[opt.idx_b].depth_path, cv::IMREAD_UNCHANGED);
  if (depth_a_raw.empty() || depth_b_raw.empty()) {
    std::cerr << "Failed to load depth images\n";
    return 6;
  }

  const cv::Mat depth_a = Depth16UToMeters(depth_a_raw, opt.min_depth_m, opt.max_depth_m);
  const cv::Mat depth_b = Depth16UToMeters(depth_b_raw, opt.min_depth_m, opt.max_depth_m);

  FramePyramid pyr_a;
  FramePyramid pyr_b;
  if (!pyr_a.Build(depth_a, intr, opt.levels, &error) || !pyr_b.Build(depth_b, intr, opt.levels, &error)) {
    std::cerr << "Failed to build pyramids: " << error << "\n";
    return 7;
  }

  IcpParams params;
  params.iterations_per_level = opt.iters;
  params.max_correspondence_distance_m = opt.dist_thresh_m;
  params.max_normal_angle_deg = opt.angle_thresh_deg;
  params.min_correspondences = opt.min_corr;

  PointToPlaneICP icp(params);
  const IcpResult result = icp.Align(pyr_a, pyr_b, Eigen::Matrix4f::Identity());

  if (!result.success) {
    std::cerr << "ICP failed: " << result.failure_reason << "\n";
    return 8;
  }

  std::cout << "ICP success\n";
  std::cout << "target frame index: " << opt.idx_a << "\n";
  std::cout << "source frame index: " << opt.idx_b << "\n";
  std::cout << "correspondences: " << result.correspondences << "\n";
  std::cout << "rmse: " << result.rmse << "\n";
  std::cout << "iterations: " << result.total_iterations << "\n";
  std::cout << "T_target_source:\n" << result.T_target_source << "\n";

  std::cout << "\nPer-iteration stats:\n";
  for (const auto& s : result.stats) {
    std::cout << "  level=" << s.level << " iter=" << s.iteration << " corr=" << s.correspondences
              << " rmse=" << s.rmse << " d_rot=" << s.delta_rotation_rad << " d_trans=" << s.delta_translation_m
              << "\n";
  }

  return 0;
}
