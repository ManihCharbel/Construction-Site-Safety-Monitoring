#!/usr/bin/env bash
# Run the camera node on a Pi without Docker (for small Pis such as a Pi 3 with 1 GB)
# against a recorded video, sending alerts to a hub on another computer.
#
#   ./scripts/pi_demo_native.sh <hub-ip> <video file in footage/> [camera-id]
#   ./scripts/pi_demo_native.sh 192.168.1.20 site.mp4
#
# Uses configs/pi3.yaml unless NODE_CONFIG is set, e.g. NODE_CONFIG=configs/default.yaml on a Pi 5.
# The first run installs FFmpeg, a Python environment and swap (asks for the sudo password once).
# scripts/pi_demo.sh does the same in Docker.
set -euo pipefail

HUB_IP="${1:?usage: pi_demo_native.sh <hub-ip> <video in footage/> [camera-id]}"
VIDEO="${2:?usage: pi_demo_native.sh <hub-ip> <video in footage/> [camera-id]}"
CAMERA_ID="${3:-cam1}"
CONFIG="${NODE_CONFIG:-configs/pi3.yaml}"
cd "$(dirname "$0")/.."

if [ "$(uname -m)" != "aarch64" ]; then
  echo "This needs 64-bit Raspberry Pi OS (found $(uname -m)). The AI libraries do not install on 32-bit."
  exit 1
fi
[ -f "footage/$VIDEO" ] || { echo "footage/$VIDEO not found. Copy the video into the footage folder first."; exit 1; }

# One-time setup.
if [ ! -x .venv/bin/python ] || ! command -v ffmpeg >/dev/null; then
  echo "First run: installing FFmpeg and the Python environment (about 10 minutes)..."
  sudo apt-get update
  sudo apt-get install -y python3-venv ffmpeg curl
  python3 -m venv .venv
  .venv/bin/python -m pip install -q --upgrade pip
  .venv/bin/python -m pip install --only-binary=:all: -e ".[onnx]" "ncnn>=1.0.20240410"
fi
swap_mb=$(free -m | awk '/^Swap:/ {print $2}')
mem_mb=$(free -m | awk '/^Mem:/ {print $2}')
if [ "$mem_mb" -lt 2000 ] && [ "$swap_mb" -lt 1000 ] && [ -f /etc/dphys-swapfile ]; then
  echo "Only ${mem_mb} MB of memory: turning on 2 GB of swap on the SD card..."
  sudo sed -i 's/^#\?CONF_SWAPSIZE=.*/CONF_SWAPSIZE=2048/; s/^#\?CONF_MAXSWAP=.*/CONF_MAXSWAP=2048/' /etc/dphys-swapfile
  sudo dphys-swapfile setup && sudo dphys-swapfile swapon
fi

# The models named in the config must be present.
model=$(.venv/bin/python -c "from edge_camera.config import load_config as l; c=l('$CONFIG'); print(c['detector']['model'])")
ppe=$(.venv/bin/python -c "from edge_camera.config import load_config as l; c=l('$CONFIG'); print(c['ppe']['model'])")
if [ ! -f "$model" ] || [ ! -f "$ppe" ]; then
  echo "Models missing ($model, $ppe). Download them with:"
  echo "  .venv/bin/python -m scripts.fetch_release --only node detector"
  exit 1
fi

echo "Checking the hub at http://$HUB_IP:8000 ..."
if ! curl -fsS --max-time 5 "http://$HUB_IP:8000/health" >/dev/null; then
  echo "The hub does not answer. Is it running on the computer, on the same Wi-Fi, with port 8000 allowed?"
  exit 1
fi

mkdir -p runs
echo "Running the model on footage/$VIDEO as camera $CAMERA_ID with $CONFIG"
echo "Alerts go to http://$HUB_IP:8000/site. A Pi 3 is slower than the video: expect several minutes."
exec .venv/bin/python -m edge_camera.node \
  --video "footage/$VIDEO" \
  --config "$CONFIG" \
  --camera-id "$CAMERA_ID" \
  --output runs --new-run \
  --queue-dir runs/queue \
  --start-at "$(date -Iseconds)" \
  --hub-url "http://$HUB_IP:8000"
