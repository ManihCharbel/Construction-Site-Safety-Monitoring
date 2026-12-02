# Full node and local phone alerts

<!-- reader-summary:start -->

## Summary

How to run the complete camera pipeline: detector, quality gate, PPE model and rule, geometry, persistence vote, event rules, evidence and uploads. It lists the files needed, how to run on a recorded video, a USB or Pi camera, how to run it in Docker together with the hub, how to check the phone alert and what the checks do and do not prove.

## Definitions

| Term | Meaning |
| --- | --- |
| Camera node | A small computer attached to one camera. It runs the whole analysis by itself, with no cloud and no server. |
| Hub | A second small computer on the site's local Wi-Fi. It receives events from the camera nodes, stores them and serves a web page to the safety officer. |
| Detector | A neural network that looks at an image and draws a box around every object it recognises (here people and construction machines), with a class name and a confidence. |
| Quality gate | A filter that drops detections that are too small, too hidden or too unsure to judge fairly. |
| PPE model | A second detector that runs on each worker's crop and looks for helmets and vests (or their absence). It is an existing public model; the project does not train it (decision D9). |
| CHD | Construction-Hazard-Detection: a published PPE detector (YOLO26n) by a third party. It is the PPE model the system uses. |
| Tri-state rule | For every worker and item the system answers wearing, not wearing or can't tell. Only 'not wearing' can raise an alarm. |
| Persistence vote | A violation must appear in several of the last few checks (for example 4 of 5) at the same place before it counts, so one bad frame cannot raise an alert. |
| Rules engine | Turns confirmed violations into events: one alert per violation at a place, a cooldown (30 seconds) before the same one can alert again, a severity level and an escalation if it continues. |
| Event | One confirmed violation, sent as a short message with three highlighted photos and a short video clip. |
| Homography | A mapping from image pixels to positions on the ground plane, fitted from at least four points whose ground positions are known. It lets the system measure distances in metres. |
| Docker | Packages a program with everything it needs into a container that runs the same on any computer. Docker Compose starts several containers together. |
| NCNN and ONNX | File formats a trained model is exported to so it can run without PyTorch. NCNN is the fastest on the Raspberry Pi; ONNX Runtime is the portable alternative. |
| H.264 and FFmpeg | H.264 is the video format phones play. FFmpeg is the program that encodes it. The Pi 5 has no hardware encoder, so a clip is encoded in software only after a violation is confirmed. |
| Store and forward | If the Wi-Fi drops, the node keeps its events in a local queue and sends them when the link returns, so none is lost or duplicated. |
| Raspberry Pi 5 | A credit-card-sized computer used as the camera node and as the hub. The target has 4 GB of memory and no graphics card, so everything runs on its processor (CPU), at about 5 frames per second per camera. |

<!-- reader-summary:end -->

---














`python -m edge_camera.node` connects the existing exported detector, quality gate,
PPE model/rule, geometry, persistence vote, event rules, evidence and durable uploads.
The node uses the team's selected PPE checkpoint and decision rules. `edge_camera.run`
remains the separate detection/marked-demo tool for reproducible foundation checks.

## Inputs and required files

Prepare the current exports outside the Pi and copy them, with their checksum JSON
manifests, into `weights/`. The default detector is the trained YOLOE-26n v2 at 800 px
(NCNN `.param` plus `.bin` plus manifest); the selected PPE model is CHD ONNX plus its
PPE manifest. A Git pull supplies neither weights nor manifests. Do not substitute
the older Vinayakmane export/manifest: its format and selected model are different.

Settings come from `configs/default.yaml`. `node.camera_size` selects capture size;
`node.max_pending_events` bounds collected and queued evidence. The 4 GB configuration
also limits completed clips waiting on the encoder with `node.max_queued_clips: 2`.
Collection shares frame references between overlapping events. If the encoder queue
fills, capture waits for a slot and logs the wait. This protects memory during a burst
but can reduce live processing rate. On a slow live stream, encoded samples repeat
to preserve elapsed clip duration while votes continue to count actual judgements.

Without `--camera-geometry`, the node evaluates PPE only. Supply a calibrated
per-camera YAML through `--camera-geometry` to enable zone facts and machine-danger
rules. The frame dimensions must match that camera configuration. Image-space
fallback uses the existing config switch and does not establish metre distances.

## Native recorded-video check

Install the normal project runtime, the ONNX extra/NCNN as needed, and system FFmpeg
with libx264. Use an approved clip. To save real PPE events locally:

```bash
python -m edge_camera.node --video footage/input.mp4 --output data/full-node --new-run
```

This is the full pipeline, not `--demo-event`. To enable uploads, supply the local hub
address and the video's actual timezone-aware capture time:

```bash
python -m edge_camera.node --video footage/input.mp4 --output data/full-node --new-run --hub-url http://PI_LAN_IP:8000 --queue-dir data/queue --start-at ACTUAL_CAPTURE_TIME_WITH_TIMEZONE
```

Replace both placeholders; a timestamp has the form `2026-01-01T10:00:00+02:00`.
`--seconds` optionally limits the run. Results include per-frame `judgements.jsonl`,
event folders with three highlighted JPEGs, H.264 MP4 and event JSON, and `run.json`.
Use a fresh output folder or `--new-run`. The reported processing rate includes
shutdown/encoding and is a run measurement, not an established Pi FPS claim.
Add `--profile` to record interval processing FPS, Linux memory counters, temperature,
collecting events, queued clips and encoder waits in `metrics.jsonl`.

## USB and CSI camera choices

USB camera on Linux/Pi:

```bash
python -m edge_camera.node --camera 0 --output data/live --new-run --profile --hub-url http://PI_LAN_IP:8000 --queue-dir data/queue
```

Ctrl+C or SIGTERM flushes collected evidence and stops workers. A disconnected camera
is an error and must not be interpreted as "no violations". Retry uses the existing
durable queue. On shutdown, unsent items remain on disk. A separate retry process
can continue after a recorded run or application restart:

```bash
python -m scripts.retry_uploads --watch --hub-url http://PI_LAN_IP:8000 --queue-dir data/queue
```

For a ribbon/CSI camera, use native Raspberry Pi OS Picamera2 (OS-supported camera
packages, with system site packages visible to the Python environment), then select
`--csi` instead of `--camera 0`. Camera installation and device behavior require the
actual Pi. `CSICapture` requests RGB888, whose array byte order is BGR for OpenCV;
see the [official Picamera2 format mapping](https://github.com/raspberrypi/picamera2/blob/main/picamera2/request.py).
The generic Docker image does not claim CSI/libcamera support. The supplied Docker
device profile is for a USB `/dev/video0` camera only; it does not require privileged
container access. Camera selection was undecided when this integration was prepared.

## Connected Docker deployment

The existing `compose.node.yaml` is the network-disabled detection test. For the
connected application, combine the existing hub stack with `compose.pi.yaml`:

1. Copy `.env.pi.example` to `.env.pi` and set `PI_LAN_IP` to the actual Pi Wi-Fi IP.
   Its example address is not a discovered device. `SITE_SAFETY_BIND_IP` follows that
   LAN address, allowing the phone to reach the hub/ntfy ports. Keep this on the
   local trusted network; do not configure router internet port forwarding.
2. Copy model files/manifests into `weights/`, and prepare `configs/` and `footage/`.
   The USB camera size and geometry YAML must agree. For recorded uploads, fill in
   `CAPTURE_START` and `NODE_VIDEO` in `.env.pi`.
3. Build/load images for the target architecture before an offline test. On the Pi,
   an online build is native ARM64. A laptop cross-build must explicitly use
   `--platform linux/arm64`. See `docs/pi-setup.md` for buildx and image transfer.
4. Choose exactly one input profile:

```bash
# Recorded video, including real PPE, evidence and uploads:
docker compose --env-file .env.pi -f docker-compose.yml -f compose.pi.yaml --profile video up --build
# Or the live USB camera (Linux/Pi):
docker compose --env-file .env.pi -f docker-compose.yml -f compose.pi.yaml --profile usb up -d --build
```

The hub, local ntfy and retry worker run with either profile. The node can reach
`http://hub:8000` over the Compose network; a named volume keeps evidence and queue
paths stable across restarts. USB capture and the retry worker use `unless-stopped`;
each node start creates a fresh run folder. Models/configs/footage are read-only.
Do not enable both input profiles for the same camera.

For offline transfer, prepare and save all three ARM64 images: `site-safety-node:pi`,
`site-safety-hub:pi`, and the exact ntfy tag in `docker-compose.yml`. The hub build uses
`site_server/Dockerfile`. Load all archives on the Pi, then use `up --no-build` (without
`--build`) so no build dependencies or base images need downloading. Container image
availability and correct architecture still need to be verified before field use.
The ARM64 CI job prepares a downloadable offline bundle after its checks pass;
see [Pi handoff](pi-handoff.md) for its contents, required external files and commands.

For calibrated geometry in the container, add `--camera-geometry
/app/configs/cameras/YOUR_CAMERA.yaml` to the chosen node service's command in a local
Compose override. No example calibration is presented as a real camera measurement.

## Phone check

Connect an Android phone to the same Wi-Fi as the Pi. In the ntfy Android app,
subscribe to topic `site-alerts` on server `http://PI_LAN_IP:8080`. Open
`http://PI_LAN_IP:8000/health` in the phone browser first. The public event URLs in
notifications use the LAN address, never the Docker-internal hostname `hub`.
The notification opens `/events/<id>/view`, with the photos and clip. No CDN,
cloud inference or internet connection is needed by the runtime.

Confirm these on hardware: real PPE event arrives, image/clip open on the phone,
notification still arrives with internet disabled, and Wi-Fi outage/reconnect loses
no event. Keep the uploader running while testing recovery. The existing hub outbox
retries failed notifications; the node queue retries failed evidence uploads.

## Verification and limits

Automated integration tests exercise the unchanged decision pipeline with controlled
perception outputs, actual H.264 evidence, the real hub HTTP multipart API, a local
HTTP notification receiver, photo/video/page retrieval and offline/restart retry.
The Docker smoke also runs the full CLI with tiny synthetic ONNX models and manifests.
These are software checks, not measured field accuracy or proof of a physical phone
push, live Pi camera capture, power-cut recovery or target FPS. Buzzer/GPIO and camera
health remain separate work. Existing officer review/dashboard branches are separate
from this event viewer and are not overwritten by the integration.

The isolated no-PyTorch synthetic ONNX smoke uses the full node CLI under a
3 GiB container limit to leave headroom on the 4 GB device.
Docker Compose validation confirmed the configured LAN port binding, phone-facing
event URL, full-node USB entrypoint and connected node/hub network. Docker's Linux
engine was not running locally, so image execution remains unverified. The current
USB/CSI adapters and Android delivery still require actual device acceptance.
