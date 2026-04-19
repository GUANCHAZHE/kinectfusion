#pragma once

#include <string>
#include <vector>

#include "kinfu/core/types.hpp"

namespace kinfu {

bool LoadColorIntrinsicsFromExportStats(
    const std::string& export_stats_json,
    CameraIntrinsics* intrinsics,
    std::string* error_message);

std::vector<DepthFrameEntry> LoadDepthSequenceFromPairsFile(
    const std::string& pairs_file,
    std::string* error_message);

std::vector<DepthFrameEntry> LoadDepthSequenceFromDirectory(
    const std::string& depth_dir,
    std::string* error_message);

}  // namespace kinfu
