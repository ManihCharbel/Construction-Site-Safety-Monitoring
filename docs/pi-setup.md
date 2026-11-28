# Raspberry Pi preparation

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
   mark, available system RAM, swap use, cgroup v2 memory and OOM kills when
   available, and CPU temperature. It loops a short input if necessary, but does not duplicate
   footage for evaluation or report a full-pipeline FPS number. Preserve its
   JSON outside Git and transcribe measured values with hardware details into
   `docs/benchmarks.md`. Do not substitute a laptop result for a Pi measurement.
6. Test the stock detector and fine-tuned detector separately, with manifests
   containing their own class maps. Later, the PPE owner adds crop-model timings.
7. Prepare and transfer hub/ntfy images as described in `docs/foundation.md`.
   Verify the hub's persistent volumes and phone access. Live node capture,
   buzzer, ARM64 node container, power-cycle acceptance and the integrated
   one-hour run remain S2-7/S4 deliverables.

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
