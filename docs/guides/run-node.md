# Run the node and the hub

How to install and test the project, export the detector, run the full camera node on a recorded
video or a camera, start the hub, run everything in Docker and check the alert on a phone.
What these runs achieved is in [offline edge deployment](../06-offline-edge-deployment.md).

## Install and test

Use Python 3.11 as specified by the project. On a laptop:

Install FFmpeg with libx264 before the media tests or evidence demonstration.
On Debian/Pi OS use the distribution's `ffmpeg` package. On Windows install an
FFmpeg build and add it to PATH, or set `FFMPEG_BINARY` to the executable's
absolute path. Check `ffmpeg -encoders` for `libx264`. Encoding is software-only
after confirmation. Detection-only mode needs no encoder.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,export-check]"
python -m pytest
python -m ruff check .
python -m ruff format --check .
```

On Linux activate with `source .venv/bin/activate`. The node runtime imports
neither PyTorch nor Ultralytics. The `onnx` extra installs CPU ONNX Runtime;
the existing `pi` extra installs the NCNN bindings on ARM64.

## Export the detector (off the Pi)

Do this in the training environment, where Ultralytics and conversion tools are
available. Supply a local checkpoint, use a new filename for every version,
and keep all artifacts outside Git. This does not train the model.

```bash
python -m training.export --weights /path/to/detector_v2.pt --format onnx
python -m training.export --weights /path/to/detector_v2.pt --format ncnn
```

The exporter writes a JSON manifest next to each model. Copy both the model and
its manifest to the node; for NCNN copy the `.param`, `.bin` and JSON together.
The manifest contains the original ordered labels, input size, output layout,
blob names and SHA-256 checksums. Never substitute `detector.classes` for that
ordered map: person is class 11 in the current trained detector, not class 0.
The configured classes remain an allow-list. This work does not decide whether
the node should act on `truck` or `cement_truck`.

Copy the new detector runtime and clip-encoding keys from the shipped config
into older local configs. Missing keys fail early with an update message.
Existing PPE thresholds and model choices are not changed.

Both raw one-to-many outputs and NMS-free Nx6 outputs are supported. Raw outputs
use class-aware NMS; Nx6 outputs receive confidence filtering without another
suppression pass. Export and parity select the same inference head. NCNN can
fall back to the one-to-many head, so its results must be measured rather than
assumed identical to another head. See the official
[Ultralytics export documentation](https://docs.ultralytics.com/modes/export/)
and [output-layout guide](https://docs.ultralytics.com/guides/end2end-detection/).

The export head may differ from the head used for the recorded training results.
Passing parity does not transfer those accuracy scores: run the existing machine
and tuning-video diagnostics for the selected exported artifact too.

Create a text file listing exactly 20 distinct development image paths, not
held-out footage, and run:

```bash
python -m training.parity_check --weights /path/to/detector_v2.pt \
  --exported /path/to/detector_v2.onnx --images /path/to/development-images.txt \
  --output /path/to/parity-onnx.json
```

Run again for the NCNN `.param` on a machine with NCNN available. Missing or extra
boxes fail the check; matched same-class boxes need IoU at least 0.9. All-empty
comparisons do not count as successful validation. No real parity result is
claimed until these commands have run with the team's checkpoint.

## The full node

`python -m edge_camera.node` connects the existing exported detector, quality gate,
PPE model/rule, geometry, persistence vote, event rules, evidence and durable uploads.
The node uses the team's selected PPE checkpoint and decision rules. `edge_camera.run`
remains the separate detection and marked-demo tool ([below](#detection-only-and-the-marked-demo)).

### Inputs and required files

Download the exports with `python -m scripts.fetch_release --only node` (or copy them, with
their checksum JSON manifests, into `weights/`). The default detector is the trained YOLOE-26n v2 at 800 px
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

### Native recorded-video check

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

### USB and CSI camera choices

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

### Connected Docker deployment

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
   `--platform linux/arm64`. See [the Pi setup guide](pi-setup.md) for buildx and image transfer.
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

### Phone check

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

### Verification and limits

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

## Detection only and the marked demo

Use permitted tuning footage only. Missing models fail locally without any
automatic download. Configure writable evidence and queue directories in a local
copy of `configs/default.yaml` (the shipped `/data` paths suit containers/Pi).

```bash
python -m edge_camera.run --config configs/default.yaml \
  --model /path/to/detector_v2.onnx --video /path/to/permitted-tune.mp4 \
  --output /path/to/new-run
```

Normal mode writes `detections.jsonl` and `run.json`. It produces no violation
events because PPE and zone decisions have not run. Video processing samples at
`node.target_fps`; timestamps are based on video time, not processing latency.
The run directory cannot be reused accidentally.

For the S0-4a transport demonstration only, add `--demo-event --demo-at 3`.
The runner uses a detected person at or after that source-video time to make
one `no_helmet` stand-in, as the plan specifies. It prefixes the camera with
`demo-`, visibly marks all media `DEMO ONLY`, marks the notification as a demo,
and records `ppe_evaluated: false`. This is never PPE evidence or evaluation
ground truth. The box in the short demo clip is the fixed confirmation box;
future real events must supply the appropriate per-frame highlighting.

## Start the hub

For a local API check:

```bash
python -m uvicorn site_server.app:app --host 127.0.0.1 --port 8000
```

Environment settings (`HUB_DATA_DIR` and `HUB_PUBLIC_URL` from the existing hub
branch are also accepted when the corresponding `SITE_SAFETY_*` override is absent):

| Setting | Purpose |
|---|---|
| `SITE_SAFETY_DATA` | Persistent hub directory; default `data/hub` |
| `SITE_SAFETY_MAX_FILE_BYTES` | Per-file upload limit; default 32 MiB |
| `SITE_SAFETY_PUBLIC_URL` | Hub URL reachable by the phone and ntfy server |
| `NTFY_URL` | Local ntfy server base URL; empty disables notification delivery |
| `NTFY_TOPIC` | Local topic; default `site-alerts` |

`POST /events` accepts the existing named `first_photo`, `clearest_photo` and
`last_photo` multipart parts, or three repeated `photos` parts. `event` contains
the unchanged Event JSON. Photo filenames must match the declaration; mixing
the two photo conventions is rejected. An optional initial `clip` is accepted.
`POST /events/{event_id}/clip` accepts the existing multipart `clip` part;
`PUT` with a `file` part remains supported too. The uploader uses the named
photo/POST-clip protocol so it can also send to the existing hub proposal.
`GET /events/{event_id}/metadata` always returns JSON: the unchanged Event under
`event` plus hub-owned `clip_pending`. The shorter `/events/{event_id}` URL
serves HTML to browser requests and JSON to programmatic requests. The wire Event itself has no new fields.
The explicit phone page alias is `/events/{event_id}/view`; declared files are under
`/events/{event_id}/files/{filename}`.

Repeating identical metadata and files succeeds without creating another event.
Conflicting metadata or file content returns 409 instead of replacing evidence.
The persistent notification outbox retries failed ntfy publications. Delivery is
at least once: a crash after ntfy accepts a message but before SQLite records the
acknowledgement can cause a repeated notification, but not a duplicated event.

Add `--upload` to the demo runner to send the photos before encoding and sending
the clip. Network failure leaves the queue on disk. After reconnection:

```bash
python -m scripts.retry_uploads --config /path/to/local-config.yaml
```

Add `--watch` for repeated attempts at `delivery.retry_seconds`. Keep evidence
files until their retention
period ends; successful uploads remove queue entries, not the evidence.

The command prints pending-event and error counts and exits nonzero while
anything remains queued, including an unfinished clip. An OS lock prevents two
uploaders draining the same queue. A malformed entry is retained and reported
while later valid entries can still be sent. If power is lost before an
in-memory clip finishes encoding, photos may already be durable but the clip
requires recovery/re-creation. Full node power-cycle handling remains Stage 4
acceptance.

## Docker and the Android acceptance check

`docker compose up --build -d` starts the hub and ntfy on loopback by default.
For a phone on an isolated local Wi-Fi network, set `SITE_SAFETY_BIND_IP` to the
hub's LAN address, `SITE_SAFETY_PUBLIC_URL` to `http://<hub-LAN-IP>:8000` and
`NTFY_PUBLIC_URL` to `http://<hub-LAN-IP>:8080`. In PowerShell, set these using
`$env:NAME='value'` before starting Compose. The phone and ntfy container must
both be able to reach the hub URL. Do not use `localhost` as the phone's hub URL.

Subscribe in the Android ntfy app to the local server and `site-alerts` topic;
enable its persistent connection for self-hosted/offline delivery. Disconnect
internet access while preserving local Wi-Fi, send the marked demo, verify the
photo notification, and open its three photos and playable clip. Cut Wi-Fi for
two minutes, produce an event, reconnect and retry the queue. Record the result.
No Android or Wi-Fi test is claimed by the automated software tests.

Images and packages must be fetched during preparation. Use `docker save` and
`docker load` to transfer prepared images when installing without internet.
The hub and ntfy services use persistent named volumes and restart automatically.
The node ARM64 image belongs to S2-7 and is not supplied as a completed node
deployment here. See [ntfy installation](https://docs.ntfy.sh/install/).

The hub follows the design's isolated trusted-LAN, no-account model.
Anyone with access to these LAN services can access evidence or publish events;
do not expose them through router port forwarding or public hosting. Officer
review actions, history filtering and the full dashboard remain S4 work.

H.264/yuv420p is used for browser video; see the
[MDN codec guide](https://developer.mozilla.org/en-US/docs/Web/Media/Guides/Formats/Video_codecs).
The MP4 faststart option is described in the
[FFmpeg format documentation](https://ffmpeg.org/ffmpeg-formats.html).
