#!/usr/bin/env bash
set -euo pipefail

BAG_PATH="${1:-/home/cooper/rtab_ws/data/2019-10-24-17-51-58.bag}"
OUT_DIR="${2:-/home/cooper/kinectfusion/output/2019-10-24-17-51-58_kinectfusion_tsdf}"

if [ ! -f "$BAG_PATH" ]; then
  echo "ERROR: bag not found: $BAG_PATH"
  exit 1
fi

mkdir -p "$OUT_DIR"

python3 /home/cooper/kinectfusion/run_kinectfusion_tsdf.py \
  --bag "$BAG_PATH" \
  --depth-topic /camera/depth/image_rect_raw \
  --camera-info-topic /camera/depth/camera_info \
  --output-dir "$OUT_DIR" \
  --integration-stride 3 \
  --volume-dims 96,96,96 \
  --voxel-size 0.04 \
  --trunc-dist 0.08 \
  --min-depth 0.2 \
  --max-depth 4.0 \
  --max-depth-diff 0.1 \
  --log-every 100

echo "\n=== Output files ==="
ls -lh "$OUT_DIR"
