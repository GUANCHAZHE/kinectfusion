#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <Eigen/Geometry>
#include <opencv2/imgcodecs.hpp>

#include "kinfu/core/types.hpp"
#include "kinfu/cuda/backend.hpp"
#include "kinfu/fusion/tsdf_volume.hpp"
#include "kinfu/io/dataset_reader.hpp"
#include "kinfu/tracking/frame_pyramid.hpp"

namespace kinfu {
namespace {

struct Options {
  std::string pairs_file = "data/rgbd_pairs.txt";
  std::string depth_dir = "";
  std::string export_stats = "data/export_stats.json";
  std::string output_dir = "output/kinfu_teaching_cpp";

  int max_frames = 0;
  int integration_stride = 4;
  int log_every = 50;

  int pyramid_levels = 3;
  std::vector<int> iterations_per_level = {10, 5, 4};
  float min_depth_m = 0.2f;
  float max_depth_m = 4.0f;
  float max_correspondence_distance_m = 0.1f;
  float max_normal_angle_deg = 30.0f;
  int min_correspondences = 120;

  int vol_x = 96;
  int vol_y = 96;
  int vol_z = 96;
  float voxel_size_m = 0.04f;
  float truncation_m = 0.08f;
  float max_weight = 32.0f;
  float min_weight = 3.0f;
  float surface_thresh = 0.10f;
  int max_surface_points = 300000;

  std::string backend = "cpu";
  bool export_mesh = false;
};

struct FrameIterationStat {
  int frame_index = 0;
  IcpIterationStat stat;
};

std::vector<std::string> SplitCsv(const std::string& text) {
  std::vector<std::string> out;
  std::stringstream ss(text);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) {
      out.push_back(item);
    }
  }
  return out;
}

bool ParseCsvInts(const std::string& text, std::vector<int>* values) {
  auto tokens = SplitCsv(text);
  if (tokens.empty()) {
    return false;
  }
  values->clear();
  for (const auto& t : tokens) {
    values->push_back(std::stoi(t));
  }
  return true;
}

bool ParseDims3(const std::string& text, int* x, int* y, int* z) {
  std::vector<int> dims;
  if (!ParseCsvInts(text, &dims) || dims.size() != 3) {
    return false;
  }
  *x = dims[0];
  *y = dims[1];
  *z = dims[2];
  return (*x > 0 && *y > 0 && *z > 0);
}

bool ParseBool(const std::string& text, bool* value) {
  std::string lower = text;
  std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  if (lower == "1" || lower == "true" || lower == "yes" || lower == "on") {
    *value = true;
    return true;
  }
  if (lower == "0" || lower == "false" || lower == "no" || lower == "off") {
    *value = false;
    return true;
  }
  return false;
}

std::map<std::string, std::string> ParseArgMap(int argc, char** argv) {
  std::map<std::string, std::string> args;
  for (int i = 1; i < argc; ++i) {
    const std::string key(argv[i]);
    if (key == "--help" || key == "-h") {
      args["help"] = "1";
      continue;
    }
    if (key.rfind("--", 0) != 0) {
      continue;
    }
    if (i + 1 >= argc) {
      continue;
    }
    args[key.substr(2)] = argv[++i];
  }
  return args;
}

void PrintUsage() {
  std::cout
      << "Usage: kinfu_teaching [options]\n"
      << "  --pairs <path>                rgbd_pairs.txt path (default: data/rgbd_pairs.txt)\n"
      << "  --depth-dir <path>            depth PNG directory (fallback input)\n"
      << "  --export-stats <path>         export_stats.json with intrinsics\n"
      << "  --output-dir <path>           output directory\n"
      << "  --max-frames <int>            max frames, 0 = all\n"
      << "  --integration-stride <int>    integrate every N frames\n"
      << "  --levels <int>                pyramid levels\n"
      << "  --iters <csv>                 ICP iterations per level, e.g. 10,5,4\n"
      << "  --min-depth <float>           minimum valid depth (m)\n"
      << "  --max-depth <float>           maximum valid depth (m)\n"
      << "  --dist-thresh <float>         ICP max point-plane residual (m)\n"
      << "  --angle-thresh-deg <float>    ICP normal-angle threshold (deg)\n"
      << "  --min-corr <int>              ICP minimum correspondence count\n"
      << "  --volume-dims <x,y,z>         TSDF dimensions\n"
      << "  --voxel-size <float>          TSDF voxel size (m)\n"
      << "  --trunc <float>               TSDF truncation distance (m)\n"
      << "  --max-weight <float>          TSDF max weight\n"
      << "  --min-weight <float>          TSDF extraction min weight\n"
      << "  --surface-thresh <float>      TSDF extraction |tsdf| threshold\n"
      << "  --max-surface-points <int>    max extracted points\n"
      << "  --backend <cpu|cuda>          backend selection\n"
      << "  --export-mesh <0|1>           export optional mesh\n";
}

bool FillOptionsFromArgs(const std::map<std::string, std::string>& arg_map, Options* opt, std::string* error) {
  auto read = [&](const std::string& key) -> const std::string* {
    auto it = arg_map.find(key);
    return (it == arg_map.end()) ? nullptr : &it->second;
  };

  if (const auto* v = read("pairs")) opt->pairs_file = *v;
  if (const auto* v = read("depth-dir")) opt->depth_dir = *v;
  if (const auto* v = read("export-stats")) opt->export_stats = *v;
  if (const auto* v = read("output-dir")) opt->output_dir = *v;
  if (const auto* v = read("backend")) opt->backend = *v;

  if (const auto* v = read("max-frames")) opt->max_frames = std::stoi(*v);
  if (const auto* v = read("integration-stride")) opt->integration_stride = std::stoi(*v);
  if (const auto* v = read("log-every")) opt->log_every = std::stoi(*v);
  if (const auto* v = read("levels")) opt->pyramid_levels = std::stoi(*v);
  if (const auto* v = read("iters")) {
    if (!ParseCsvInts(*v, &opt->iterations_per_level)) {
      *error = "Invalid --iters, expected csv integers";
      return false;
    }
  }

  if (const auto* v = read("min-depth")) opt->min_depth_m = std::stof(*v);
  if (const auto* v = read("max-depth")) opt->max_depth_m = std::stof(*v);
  if (const auto* v = read("dist-thresh")) opt->max_correspondence_distance_m = std::stof(*v);
  if (const auto* v = read("angle-thresh-deg")) opt->max_normal_angle_deg = std::stof(*v);
  if (const auto* v = read("min-corr")) opt->min_correspondences = std::stoi(*v);

  if (const auto* v = read("volume-dims")) {
    if (!ParseDims3(*v, &opt->vol_x, &opt->vol_y, &opt->vol_z)) {
      *error = "Invalid --volume-dims, expected x,y,z";
      return false;
    }
  }
  if (const auto* v = read("voxel-size")) opt->voxel_size_m = std::stof(*v);
  if (const auto* v = read("trunc")) opt->truncation_m = std::stof(*v);
  if (const auto* v = read("max-weight")) opt->max_weight = std::stof(*v);
  if (const auto* v = read("min-weight")) opt->min_weight = std::stof(*v);
  if (const auto* v = read("surface-thresh")) opt->surface_thresh = std::stof(*v);
  if (const auto* v = read("max-surface-points")) opt->max_surface_points = std::stoi(*v);
  if (const auto* v = read("export-mesh")) {
    if (!ParseBool(*v, &opt->export_mesh)) {
      *error = "Invalid --export-mesh, expected bool";
      return false;
    }
  }

  if (opt->pyramid_levels <= 0 || opt->integration_stride <= 0 || opt->max_depth_m <= opt->min_depth_m ||
      opt->min_correspondences <= 0) {
    *error = "Invalid numeric options: check levels/integration-stride/min-depth/max-depth";
    return false;
  }

  return true;
}

Eigen::Quaternionf RotationToQuaternion(const Eigen::Matrix3f& R) {
  Eigen::Quaternionf q(R);
  q.normalize();
  return q;
}

bool WriteTrajectoryTUM(const std::vector<PoseRecord>& poses, const std::string& path, std::string* error_message) {
  std::ofstream ofs(path);
  if (!ofs.is_open()) {
    if (error_message) {
      *error_message = "Failed to open trajectory output: " + path;
    }
    return false;
  }

  ofs << std::fixed << std::setprecision(6);
  for (const auto& p : poses) {
    const Eigen::Quaternionf q = RotationToQuaternion(p.T_world_cam.topLeftCorner<3, 3>());
    const Eigen::Vector3f t = p.T_world_cam.topRightCorner<3, 1>();
    ofs << p.timestamp_sec << ' ' << t.x() << ' ' << t.y() << ' ' << t.z() << ' ' << q.x() << ' ' << q.y() << ' '
        << q.z() << ' ' << q.w() << '\n';
  }
  return true;
}

bool WriteIcpStatsCsv(const std::vector<FrameIterationStat>& stats, const std::string& path, std::string* error_message) {
  std::ofstream ofs(path);
  if (!ofs.is_open()) {
    if (error_message) {
      *error_message = "Failed to write ICP stats csv: " + path;
    }
    return false;
  }

  ofs << "frame,level,iteration,correspondences,rmse,delta_rot_rad,delta_trans_m\n";
  ofs << std::fixed << std::setprecision(7);
  for (const auto& item : stats) {
    ofs << item.frame_index << ',' << item.stat.level << ',' << item.stat.iteration << ','
        << item.stat.correspondences << ',' << item.stat.rmse << ',' << item.stat.delta_rotation_rad << ','
        << item.stat.delta_translation_m << '\n';
  }
  return true;
}

bool WriteRunStatsJson(
    const Options& opt,
    const BackendType backend_requested,
    const BackendType backend_used,
    int frames_processed,
    int odom_ok,
    int odom_fail,
    int integrated_frames,
    int integrated_voxel_updates,
    int surface_points,
    double elapsed_sec,
    const std::string& trajectory_path,
    const std::string& points_path,
    const std::string& mesh_path,
    const std::string& icp_csv_path,
    const std::string& out_path,
    std::string* error_message) {
  std::ofstream ofs(out_path);
  if (!ofs.is_open()) {
    if (error_message) {
      *error_message = "Failed to write stats json: " + out_path;
    }
    return false;
  }

  ofs << std::fixed << std::setprecision(6);
  ofs << "{\n";
  ofs << "  \"backend_requested\": \"" << BackendTypeName(backend_requested) << "\",\n";
  ofs << "  \"backend_used\": \"" << BackendTypeName(backend_used) << "\",\n";
  ofs << "  \"frames_processed\": " << frames_processed << ",\n";
  ofs << "  \"odometry_success\": " << odom_ok << ",\n";
  ofs << "  \"odometry_fail\": " << odom_fail << ",\n";
  ofs << "  \"integrated_frames\": " << integrated_frames << ",\n";
  ofs << "  \"integrated_voxel_updates\": " << integrated_voxel_updates << ",\n";
  ofs << "  \"surface_points\": " << surface_points << ",\n";
  ofs << "  \"elapsed_sec\": " << elapsed_sec << ",\n";
  ofs << "  \"config\": {\n";
  ofs << "    \"pairs_file\": \"" << opt.pairs_file << "\",\n";
  ofs << "    \"depth_dir\": \"" << opt.depth_dir << "\",\n";
  ofs << "    \"export_stats\": \"" << opt.export_stats << "\",\n";
  ofs << "    \"volume_dims\": [" << opt.vol_x << ", " << opt.vol_y << ", " << opt.vol_z << "],\n";
  ofs << "    \"icp_min_correspondences\": " << opt.min_correspondences << ",\n";
  ofs << "    \"icp_dist_thresh_m\": " << opt.max_correspondence_distance_m << ",\n";
  ofs << "    \"icp_angle_thresh_deg\": " << opt.max_normal_angle_deg << ",\n";
  ofs << "    \"voxel_size_m\": " << opt.voxel_size_m << ",\n";
  ofs << "    \"truncation_m\": " << opt.truncation_m << ",\n";
  ofs << "    \"integration_stride\": " << opt.integration_stride << "\n";
  ofs << "  },\n";
  ofs << "  \"outputs\": {\n";
  ofs << "    \"trajectory\": \"" << trajectory_path << "\",\n";
  ofs << "    \"surface_points\": \"" << points_path << "\",\n";
  ofs << "    \"mesh\": \"" << mesh_path << "\",\n";
  ofs << "    \"icp_stats_csv\": \"" << icp_csv_path << "\"\n";
  ofs << "  }\n";
  ofs << "}\n";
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
  if (!FillOptionsFromArgs(arg_map, &opt, &error)) {
    std::cerr << "Argument error: " << error << "\n";
    PrintUsage();
    return 2;
  }

  std::filesystem::create_directories(opt.output_dir);

  CameraIntrinsics intr;
  if (!LoadColorIntrinsicsFromExportStats(opt.export_stats, &intr, &error)) {
    std::cerr << "Failed to load intrinsics: " << error << "\n";
    return 3;
  }

  std::vector<DepthFrameEntry> frames;
  if (!opt.depth_dir.empty()) {
    frames = LoadDepthSequenceFromDirectory(opt.depth_dir, &error);
  } else {
    frames = LoadDepthSequenceFromPairsFile(opt.pairs_file, &error);
  }
  if (frames.empty()) {
    std::cerr << "No frames to process: " << error << "\n";
    return 4;
  }

  if (opt.max_frames > 0 && static_cast<int>(frames.size()) > opt.max_frames) {
    frames.resize(static_cast<size_t>(opt.max_frames));
  }

  IcpParams icp_params;
  icp_params.iterations_per_level = opt.iterations_per_level;
  icp_params.max_correspondence_distance_m = opt.max_correspondence_distance_m;
  icp_params.max_normal_angle_deg = opt.max_normal_angle_deg;
  icp_params.min_correspondences = opt.min_correspondences;

  std::string backend_parse_error;
  const BackendType backend_requested = ParseBackendType(opt.backend, &backend_parse_error);
  if (!backend_parse_error.empty()) {
    std::cerr << backend_parse_error << "\n";
    return 5;
  }

  auto icp_backend = CreateIcpBackend(backend_requested, icp_params);
  auto tsdf_backend = CreateTsdfBackend(backend_requested);
  BackendType backend_used = backend_requested;

  const BackendStatus icp_status = icp_backend->Status();
  const BackendStatus tsdf_status = tsdf_backend->Status();
  if (!icp_status.available || !tsdf_status.available) {
    std::cerr << "Requested backend '" << BackendTypeName(backend_requested)
              << "' is not fully available.\n"
              << "  ICP: " << icp_status.message << "\n"
              << "  TSDF: " << tsdf_status.message << "\n"
              << "Falling back to CPU backend.\n";
    backend_used = BackendType::kCpu;
    icp_backend = CreateIcpBackend(backend_used, icp_params);
    tsdf_backend = CreateTsdfBackend(backend_used);
  }

  TsdfVolumeConfig volume_cfg;
  volume_cfg.dim_x = opt.vol_x;
  volume_cfg.dim_y = opt.vol_y;
  volume_cfg.dim_z = opt.vol_z;
  volume_cfg.voxel_size_m = opt.voxel_size_m;
  volume_cfg.truncation_distance_m = opt.truncation_m;
  volume_cfg.max_weight = opt.max_weight;
  TsdfVolume volume(volume_cfg);

  TsdfExtractionConfig extract_cfg;
  extract_cfg.min_weight = opt.min_weight;
  extract_cfg.surface_threshold = opt.surface_thresh;
  extract_cfg.max_points = opt.max_surface_points;

  const auto t0 = std::chrono::steady_clock::now();

  FramePyramid prev_pyramid;
  bool have_prev = false;
  Eigen::Matrix4f T_world_cam = Eigen::Matrix4f::Identity();

  int odom_ok = 0;
  int odom_fail = 0;
  int integrated_frames = 0;
  int integrated_voxel_updates = 0;

  std::vector<PoseRecord> poses;
  poses.reserve(frames.size());

  std::vector<FrameIterationStat> icp_iter_stats;

  for (size_t i = 0; i < frames.size(); ++i) {
    const DepthFrameEntry& frame = frames[i];

    const cv::Mat depth_raw = cv::imread(frame.depth_path, cv::IMREAD_UNCHANGED);
    if (depth_raw.empty()) {
      std::cerr << "[WARN] Failed to read depth image: " << frame.depth_path << "\n";
      ++odom_fail;
      continue;
    }

    const cv::Mat depth_m = Depth16UToMeters(depth_raw, opt.min_depth_m, opt.max_depth_m);
    if (depth_m.empty()) {
      std::cerr << "[WARN] Unsupported depth image type: " << frame.depth_path << "\n";
      ++odom_fail;
      continue;
    }

    FramePyramid curr_pyramid;
    if (!curr_pyramid.Build(depth_m, intr, opt.pyramid_levels, &error)) {
      std::cerr << "[WARN] Failed to build frame pyramid: " << error << "\n";
      ++odom_fail;
      continue;
    }

    if (have_prev) {
      const IcpResult icp = icp_backend->Align(prev_pyramid, curr_pyramid, Eigen::Matrix4f::Identity());
      if (icp.success) {
        T_world_cam = T_world_cam * icp.T_target_source;
        ++odom_ok;
        for (const auto& stat : icp.stats) {
          icp_iter_stats.push_back(FrameIterationStat{static_cast<int>(i), stat});
        }
      } else {
        ++odom_fail;
      }
    }

    if ((static_cast<int>(i) % opt.integration_stride) == 0) {
      const TsdfIntegrationStats stats = tsdf_backend->Integrate(
          &volume,
          depth_m,
          intr,
          T_world_cam,
          opt.min_depth_m,
          opt.max_depth_m);
      integrated_voxel_updates += stats.updated_voxels;
      ++integrated_frames;
    }

    poses.push_back(PoseRecord{frame.timestamp_sec, T_world_cam});
    prev_pyramid = std::move(curr_pyramid);
    have_prev = true;

    if (opt.log_every > 0 && (static_cast<int>(i) + 1) % opt.log_every == 0) {
      std::cout << "[frame=" << (i + 1) << "] odom_ok=" << odom_ok << " odom_fail=" << odom_fail
                << " integrated_frames=" << integrated_frames << "\n";
    }
  }

  const auto t1 = std::chrono::steady_clock::now();
  const double elapsed_sec = std::chrono::duration<double>(t1 - t0).count();

  const std::string points_path = opt.output_dir + "/tsdf_surface_points.ply";
  const std::string trajectory_path = opt.output_dir + "/camera_trajectory_tum.txt";
  const std::string icp_csv_path = opt.output_dir + "/icp_iteration_stats.csv";
  const std::string mesh_path = opt.export_mesh ? (opt.output_dir + "/tsdf_surface_mesh.ply") : "";

  if (!volume.SaveSurfacePointsAsPly(extract_cfg, points_path, &error)) {
    std::cerr << "Failed to save surface points: " << error << "\n";
    return 6;
  }

  if (opt.export_mesh) {
    if (!volume.SaveApproxMeshFromSurfacePoints(extract_cfg, mesh_path, &error)) {
      std::cerr << "[WARN] Mesh export failed: " << error << "\n";
    }
  }

  if (!WriteTrajectoryTUM(poses, trajectory_path, &error)) {
    std::cerr << "Failed to save trajectory: " << error << "\n";
    return 7;
  }

  if (!WriteIcpStatsCsv(icp_iter_stats, icp_csv_path, &error)) {
    std::cerr << "Failed to save ICP stats: " << error << "\n";
    return 8;
  }

  const auto surface_cloud = volume.ExtractSurfacePoints(extract_cfg);
  const std::string stats_path = opt.output_dir + "/run_stats.json";
  if (!WriteRunStatsJson(
          opt,
          backend_requested,
          backend_used,
          static_cast<int>(poses.size()),
          odom_ok,
          odom_fail,
          integrated_frames,
          integrated_voxel_updates,
          static_cast<int>(surface_cloud->size()),
          elapsed_sec,
          trajectory_path,
          points_path,
          mesh_path,
          icp_csv_path,
          stats_path,
          &error)) {
    std::cerr << "Failed to save run stats: " << error << "\n";
    return 9;
  }

  std::cout << "=== kinfu_teaching done ===\n";
  std::cout << "frames_processed: " << poses.size() << "\n";
  std::cout << "odometry_success/fail: " << odom_ok << '/' << odom_fail << "\n";
  std::cout << "surface_points: " << surface_cloud->size() << "\n";
  std::cout << "elapsed_sec: " << std::fixed << std::setprecision(3) << elapsed_sec << "\n";
  std::cout << "point_cloud: " << points_path << "\n";
  std::cout << "trajectory: " << trajectory_path << "\n";
  std::cout << "icp_stats: " << icp_csv_path << "\n";
  std::cout << "stats: " << stats_path << "\n";
  if (opt.export_mesh) {
    std::cout << "mesh: " << mesh_path << "\n";
  }

  return 0;
}
