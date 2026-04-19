#include "kinfu/io/dataset_reader.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace kinfu {
namespace {

bool ReadAllText(const std::string& path, std::string* text, std::string* error_message) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    if (error_message) {
      *error_message = "Failed to open file: " + path;
    }
    return false;
  }

  std::ostringstream oss;
  oss << ifs.rdbuf();
  *text = oss.str();
  return true;
}

size_t FindMatchingBrace(const std::string& text, size_t open_pos) {
  int depth = 0;
  for (size_t i = open_pos; i < text.size(); ++i) {
    if (text[i] == '{') {
      ++depth;
    } else if (text[i] == '}') {
      --depth;
      if (depth == 0) {
        return i;
      }
    }
  }
  return std::string::npos;
}

bool ExtractNumberAfterKey(
    const std::string& text,
    const std::string& key,
    size_t start_pos,
    double* value) {
  const size_t key_pos = text.find(key, start_pos);
  if (key_pos == std::string::npos) {
    return false;
  }
  const size_t colon_pos = text.find(':', key_pos);
  if (colon_pos == std::string::npos) {
    return false;
  }

  size_t value_start = colon_pos + 1;
  while (value_start < text.size() && std::isspace(static_cast<unsigned char>(text[value_start]))) {
    ++value_start;
  }

  size_t value_end = value_start;
  while (value_end < text.size()) {
    const char c = text[value_end];
    if (!(std::isdigit(static_cast<unsigned char>(c)) || c == '.' || c == '-' || c == '+' || c == 'e' || c == 'E')) {
      break;
    }
    ++value_end;
  }

  if (value_end == value_start) {
    return false;
  }

  *value = std::stod(text.substr(value_start, value_end - value_start));
  return true;
}

bool ExtractArrayAfterKey(
    const std::string& text,
    const std::string& key,
    size_t start_pos,
    std::vector<double>* values) {
  const size_t key_pos = text.find(key, start_pos);
  if (key_pos == std::string::npos) {
    return false;
  }
  const size_t lbracket = text.find('[', key_pos);
  if (lbracket == std::string::npos) {
    return false;
  }
  const size_t rbracket = text.find(']', lbracket);
  if (rbracket == std::string::npos) {
    return false;
  }

  std::string payload = text.substr(lbracket + 1, rbracket - lbracket - 1);
  std::replace(payload.begin(), payload.end(), ',', ' ');

  std::istringstream iss(payload);
  std::vector<double> out;
  double v = 0.0;
  while (iss >> v) {
    out.push_back(v);
  }

  if (out.empty()) {
    return false;
  }

  *values = std::move(out);
  return true;
}

double ParseTimestampFromStem(const std::string& stem, int fallback_index) {
  // Expected format: idx_seconds_useconds
  const size_t first = stem.find('_');
  if (first == std::string::npos) {
    return static_cast<double>(fallback_index);
  }
  const size_t second = stem.find('_', first + 1);
  if (second == std::string::npos) {
    return static_cast<double>(fallback_index);
  }

  const std::string sec_part = stem.substr(first + 1, second - first - 1);
  const std::string usec_part = stem.substr(second + 1);

  if (sec_part.empty() || usec_part.empty()) {
    return static_cast<double>(fallback_index);
  }

  return std::stod(sec_part) + std::stod(usec_part) * 1e-6;
}

}  // namespace

bool LoadColorIntrinsicsFromExportStats(
    const std::string& export_stats_json,
    CameraIntrinsics* intrinsics,
    std::string* error_message) {
  if (!intrinsics) {
    if (error_message) {
      *error_message = "intrinsics output pointer is null";
    }
    return false;
  }

  std::string text;
  if (!ReadAllText(export_stats_json, &text, error_message)) {
    return false;
  }

  const size_t color_key_pos = text.find("\"color\"");
  if (color_key_pos == std::string::npos) {
    if (error_message) {
      *error_message = "Could not find camera_params.color in: " + export_stats_json;
    }
    return false;
  }

  const size_t color_block_start = text.find('{', color_key_pos);
  const size_t color_block_end = (color_block_start == std::string::npos)
      ? std::string::npos
      : FindMatchingBrace(text, color_block_start);

  if (color_block_start == std::string::npos || color_block_end == std::string::npos) {
    if (error_message) {
      *error_message = "Malformed color block in export_stats.json";
    }
    return false;
  }

  const std::string block = text.substr(color_block_start, color_block_end - color_block_start + 1);

  double width = 0.0;
  double height = 0.0;
  std::vector<double> k;

  if (!ExtractNumberAfterKey(block, "\"width\"", 0, &width) ||
      !ExtractNumberAfterKey(block, "\"height\"", 0, &height) ||
      !ExtractArrayAfterKey(block, "\"K\"", 0, &k) ||
      k.size() < 9) {
    if (error_message) {
      *error_message = "Failed to parse width/height/K from camera_params.color";
    }
    return false;
  }

  intrinsics->width = static_cast<int>(width);
  intrinsics->height = static_cast<int>(height);
  intrinsics->fx = static_cast<float>(k[0]);
  intrinsics->fy = static_cast<float>(k[4]);
  intrinsics->cx = static_cast<float>(k[2]);
  intrinsics->cy = static_cast<float>(k[5]);
  return true;
}

std::vector<DepthFrameEntry> LoadDepthSequenceFromPairsFile(
    const std::string& pairs_file,
    std::string* error_message) {
  std::ifstream ifs(pairs_file);
  if (!ifs.is_open()) {
    if (error_message) {
      *error_message = "Failed to open pairs file: " + pairs_file;
    }
    return {};
  }

  const std::filesystem::path base_dir = std::filesystem::path(pairs_file).parent_path();
  std::vector<DepthFrameEntry> frames;
  std::string line;

  while (std::getline(ifs, line)) {
    if (line.empty() || line[0] == '#') {
      continue;
    }

    std::istringstream iss(line);
    std::string idx_text;
    double rgb_ts = 0.0;
    double depth_ts = 0.0;
    double pair_dt_ms = 0.0;
    std::string rgb_rel;
    std::string depth_rel;

    if (!(iss >> idx_text >> rgb_ts >> depth_ts >> pair_dt_ms >> rgb_rel >> depth_rel)) {
      continue;
    }

    DepthFrameEntry entry;
    entry.index = std::stoi(idx_text);
    (void)depth_ts;
    (void)pair_dt_ms;
    entry.timestamp_sec = rgb_ts;
    entry.depth_path = (base_dir / depth_rel).string();
    frames.push_back(std::move(entry));
  }

  if (frames.empty() && error_message) {
    *error_message = "No valid frame entries found in pairs file: " + pairs_file;
  }
  return frames;
}

std::vector<DepthFrameEntry> LoadDepthSequenceFromDirectory(
    const std::string& depth_dir,
    std::string* error_message) {
  std::vector<std::filesystem::path> png_paths;
  for (const auto& entry : std::filesystem::directory_iterator(depth_dir)) {
    if (!entry.is_regular_file()) {
      continue;
    }
    if (entry.path().extension() == ".png") {
      png_paths.push_back(entry.path());
    }
  }

  std::sort(png_paths.begin(), png_paths.end());

  std::vector<DepthFrameEntry> frames;
  frames.reserve(png_paths.size());
  for (size_t i = 0; i < png_paths.size(); ++i) {
    DepthFrameEntry frame;
    frame.index = static_cast<int>(i);
    frame.depth_path = png_paths[i].string();
    frame.timestamp_sec = ParseTimestampFromStem(png_paths[i].stem().string(), static_cast<int>(i));
    frames.push_back(std::move(frame));
  }

  if (frames.empty() && error_message) {
    *error_message = "No PNG depth frames found in directory: " + depth_dir;
  }
  return frames;
}

}  // namespace kinfu
