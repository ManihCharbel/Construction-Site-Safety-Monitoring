# Raspberry Pi preparation

<!-- reader-summary:start -->

## Summary

How to prepare a Raspberry Pi 5 (4 GB) for the system: the operating system, camera, Wi-Fi with the internet off, Python and the NCNN bindings, copying the exported models, a ten-minute detector benchmark, running the node in a container and the 4 GB acceptance run. It is a procedure, not a record of finished measurements.

## Definitions

| Term | Meaning |
| --- | --- |
| Raspberry Pi 5 | A credit-card-sized computer used as the camera node and as the hub. The target has 4 GB of memory and no graphics card, so everything runs on its processor (CPU), at about 5 frames per second per camera. |
| Pi bring-up | Setting up a new Raspberry Pi and measuring that the software runs on it: camera, speed, memory and temperature. |
| Camera node | A small computer attached to one camera. It runs the whole analysis by itself, with no cloud and no server. |
| Detector | A neural network that looks at an image and draws a box around every object it recognises (here people and construction machines), with a class name and a confidence. |
| NCNN and ONNX | File formats a trained model is exported to so it can run without PyTorch. NCNN is the fastest on the Raspberry Pi; ONNX Runtime is the portable alternative. |
| H.264 and FFmpeg | H.264 is the video format phones play. FFmpeg is the program that encodes it. The Pi 5 has no hardware encoder, so a clip is encoded in software only after a violation is confirmed. |
| Docker | Packages a program with everything it needs into a container that runs the same on any computer. Docker Compose starts several containers together. |
| Latency | How long one step takes, in milliseconds, here per frame or per batch of crops. |
| Offline | Nothing needs the internet while the system runs. Alerts travel over the site's own Wi-Fi. |

<!-- reader-summary:end -->

---














For the connected PPE/geometry service, use [Full node and phone alerts](full-node.md)
and `compose.pi.yaml` together with the hub stack. The recorded detection/demo
commands below remain available for diagnostics; they are not the full-node command.

This is the S1-7 bring-up procedure, not a record of completed hardware tests.
The deployment target is the Raspberry Pi 5 with 4 GB RAM. This supersedes the
8 GB specification in architecture v2.3. Use an actively cooled board and
[64-bit Raspberry Pi OS Lite](https://www.raspberrypi.com/software/operating-systems/).
For the native Python 3.11 path, including Picamera2, use the Bookworm (Legacy)
Lite image so the interpreter matches the OS camera packages. The container
supplies its own Python 3.11 runtime.
Record the exact OS, Python version, power supply and cooling in the benchmark notes.
Training and model conversion run on a separate machine.

Install the OS `ffmpeg` package with `libx264` before evidence encoding. There is
no hardware-encoder dependency. `rules.clip_crf` and `rules.clip_preset` control
software H.264 quality/speed. The default `rules.clip_threads: 2` bounds the
encoder and filter thread counts so clip encoding can share the CPU with
inference. Measure encoding time on the actual Pi.

1. Install the OS and camera utilities, enable the camera and verify the camera
   using the OS's supplied preview tool. Verify local Wi-Fi with internet off.
2. Prepare Python 3.11 and the runtime environment. Install the project and the
   NCNN bindings with `python -m pip install -e ".[pi]"`. Use `.[onnx]` if testing
   the CPU ONNX fallback. Install system camera bindings using the OS-supported
   route if a wheel is unavailable. Do not install the training extra or PyTorch
   on the node.
3. Copy the exported `.param`, `.bin` and JSON manifest (or ONNX and manifest)
   from the training machine into the node's external weights directory.
4. Copy a permitted tuning clip and run the recorded-video detection command
   from `docs/foundation.md`. Check labels and pixel-coordinate boxes visually.
5. Run the detector for ten minutes:

   ```bash
   python -m scripts.benchmark_node --model /path/to/model.ncnn.param \
     --video /path/to/permitted-tune.mp4 --seconds 600 \
     --output /path/to/new-benchmark.json
   ```

   This records median and p95 inference time, Linux process RSS and high-water
   mark, available system RAM, swap use, cgroup memory and OOM kills when
   available, and CPU temperature. It loops a short input if necessary, but does not duplicate
   footage for evaluation or report a full-pipeline FPS number. Preserve its
   JSON outside Git and transcribe measured values with hardware details into
   `docs/benchmarks.md`. Do not substitute a laptop result for a Pi measurement.
6. Test the stock detector and fine-tuned detector separately, with manifests
   containing their own class maps. Later, the PPE owner adds crop-model timings.
7. Prepare and transfer hub/ntfy images as described in `docs/foundation.md`.
   Verify the hub's persistent volumes and phone access. Build the node image
   as described below. Live node capture, buzzer, power-cycle acceptance and
   the integrated one-hour run remain Stage 4 deliverables.

## Recorded node container (S2-7)

Build on a machine with ARM64 support or ARM64 emulation. Transfer the image
archive to the Pi with the externally stored weights and local camera config.

```bash
docker buildx build --platform linux/arm64 --load \
  -f edge_camera/Dockerfile -t site-safety-node:arm64 .
docker save -o site-safety-node-arm64.tar site-safety-node:arm64
# On the Pi
docker load -i site-safety-node-arm64.tar
docker run --rm --network none -v "$PWD/weights:/app/weights:ro" \
  -v "$PWD/configs:/app/configs:ro" -v "$PWD/footage:/footage:ro" \
  -v "$PWD/data/docker-output:/data" site-safety-node:arm64 \
  --config configs/default.yaml --video /footage/input.mp4 --output /data/first-run
```

Set the local detector path and input size to match the export manifest.
Use a fresh run directory for every clip. On a laptop,
`docker compose -f compose.node.yaml run --rm --build node` runs the same
recorded pipeline. Set `NODE_VIDEO_DIR`, `NODE_VIDEO`, and `NODE_CONFIG` to
select local inputs. Both examples keep the recorded node off the network.
The required hub-connected upload service and live camera device mapping
belong to the live deployment.

CI builds both AMD64 and ARM64 images, checks the runtime image is under
1 GB, and runs both ONNX output layouts and the marked H.264 demonstration
with the container's network disabled. The synthetic smoke verifies the image
and codecs. Detector parity, Pi speed and live notification delivery are
measured separately.

The same smoke image also contains `scripts/docker_pipeline_smoke.py`, which
uses the current PPE implementation unchanged. Its synthetic models exercise
`PPEModel`, `ModelJudge`, `NodePipeline`, persistence votes and event rules:
compliant and unknown cases create no alert; missing helmet/vest create the
configured severity and decodable H.264 evidence. It checks fixed-batch PPE
inference on multiple crops and validates model checksum manifests. This adds
component checks to the existing detector/demo smoke; it is not an alternate
PPE implementation, real-model accuracy result or completed live node service.

```bash
docker buildx build --platform linux/arm64 --target smoke --load \
  -f edge_camera/Dockerfile -t site-safety-node:smoke .
docker run --rm --network none --entrypoint python site-safety-node:smoke \
  /app/scripts/docker_pipeline_smoke.py
```

Docker consolidation keeps the existing node Dockerfile, Compose service and
detector/demo smoke from `s2-7-node-container-integration`, based on current main.
The older local Vinayakmane PPE integration is not included. Both smoke tests run
in CI, with no image push; actual build/ARM64 acceptance requires successful job
results or an equivalent local Docker run.

Local consolidation checks: 341 regression tests, Ruff lint/format and
`git diff --check` pass. Both smoke scripts passed in an isolated Windows
environment without PyTorch, using a test-only FFmpeg executable. Container
builds, final image size, Linux/ARM64 execution and Pi performance are not
established by those local results; verify the CI jobs or run the commands above.

## 4 GB acceptance run

- Start with one camera and the current FP32 NCNN detector and CHD crop model.
  Keep the configured input sizes, 5 FPS target and evidence windows for the
  baseline. Measure again if you change the source resolution, especially for
  crowd scenes and small workers. Calibrate geometry at the capture resolution.
- Run the integrated node for an hour with representative PPE load and several
  clips encoding and uploading. Record interval FPS, peak node RSS, available
  system RAM, swap growth, temperatures, and queue recovery during a local
  network interruption. In Docker, container peak memory includes the FFmpeg
  child process. Use host `vcgencmd get_throttled` for throttling, and run the
  hub and ntfy during the check if they will share the same Pi.
- Record the results in [benchmarks](benchmarks.md). The 4 GB build still needs
  this hardware run to establish whether it sustains the 5 FPS target without
  memory pressure or thermal throttling.
