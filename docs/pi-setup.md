# Raspberry Pi preparation

This is the S1-7 bring-up procedure, not a record of completed hardware tests.
Use the project-specified Pi 5, 8 GB RAM, active cooling and 64-bit OS. Record
the exact OS, Python version, power supply and cooling in the benchmark notes.
Training and model conversion run on a separate machine.

Install the OS `ffmpeg` package with `libx264` before evidence encoding. There is
no hardware-encoder dependency. `rules.clip_crf` and `rules.clip_preset` control
software H.264 quality/speed; measure encoding time on the actual Pi.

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

   This records median and p95 inference time plus sampled Linux RSS and CPU
   temperature. It loops a short input if necessary, but does not duplicate
   footage for evaluation or report a full-pipeline FPS number. Preserve its
   JSON outside Git and transcribe measured values with hardware details into
   `docs/benchmarks.md`. Do not substitute a laptop result for a Pi measurement.
6. Test the stock detector and fine-tuned detector separately, with manifests
   containing their own class maps. Later, the PPE owner adds crop-model timings.
7. Prepare and transfer hub/ntfy images as described in `docs/foundation.md`.
   Verify the hub's persistent volumes and phone access. Live node capture,
   buzzer, ARM64 node container, power-cycle acceptance and the integrated
   one-hour run remain S2-7/S4 deliverables.

No kit has been ordered, hardware setting changed, or benchmark value invented
by adding these instructions. Record the actual order and delivery details in
the existing decision entry when the team has them.
