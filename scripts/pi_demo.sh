#!/usr/bin/env bash
# Run the camera node on the Pi against a recorded video and send alerts to a hub on another computer.
#
#   ./scripts/pi_demo.sh <hub-ip> <video file in footage/> [camera-id]
#   ./scripts/pi_demo.sh 192.168.1.20 site.mp4
#
# The first run builds the node image (10-20 minutes on a Pi 5); later runs start at once.
set -euo pipefail

HUB_IP="${1:?usage: pi_demo.sh <hub-ip> <video in footage/> [camera-id]}"
VIDEO="${2:?usage: pi_demo.sh <hub-ip> <video in footage/> [camera-id]}"
CAMERA_ID="${3:-cam1}"
IMAGE=site-safety-node:demo
cd "$(dirname "$0")/.."

[ -f "footage/$VIDEO" ] || { echo "footage/$VIDEO not found. Copy the video into the footage folder first."; exit 1; }
[ -f weights/detector/export/yoloe26n_v2_800_ncnn_model/model.ncnn.param ] || { echo "Detector model missing in weights/."; exit 1; }
[ -f weights/ppe/chd.onnx ] || { echo "PPE model missing in weights/."; exit 1; }

echo "Checking the hub at http://$HUB_IP:8000 ..."
if ! curl -fsS --max-time 5 "http://$HUB_IP:8000/health" >/dev/null; then
  echo "The hub does not answer. Is it running on the computer, on the same Wi-Fi, with port 8000 allowed?"
  exit 1
fi

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "Building the node image (first time only)..."
  docker build -f edge_camera/Dockerfile --target final -t "$IMAGE" .
fi

mkdir -p runs
echo "Running the model on footage/$VIDEO as camera $CAMERA_ID; alerts go to http://$HUB_IP:8000/site"
docker run --rm --name site-safety-demo \
  -v "$PWD/weights:/app/weights:ro" \
  -v "$PWD/configs:/app/configs:ro" \
  -v "$PWD/footage:/footage:ro" \
  -v "$PWD/runs:/data" \
  --entrypoint python "$IMAGE" -m edge_camera.node \
  --video "/footage/$VIDEO" \
  --config configs/default.yaml \
  --camera-id "$CAMERA_ID" \
  --output /data/runs --new-run \
  --start-at "$(date -Iseconds)" \
  --hub-url "http://$HUB_IP:8000"
