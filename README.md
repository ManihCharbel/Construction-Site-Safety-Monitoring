# Construction Site Safety Monitoring

Offline safety monitoring for construction sites on Raspberry Pi 5 camera nodes. Course project for EECE 490/690 (Path A).

Each camera node uses the fine-tuned YOLOE-26n detector to find people and
construction equipment. The pipeline checks PPE on person crops and uses
camera calibration and frame differencing to evaluate restricted zones and
danger zones around active machines. Confirmed events are designed for
officer review on a local hub with three photos and a short clip.

## Run a recorded clip

Use Python 3.11 and approved footage from the team's private storage. Put
the detector export and its checksum manifest in `weights/`. The default
configuration uses the 800 px NCNN export. For an ONNX export, install the
`onnx` extra and pass its path with `--model`. Set `detector.input_size`
in your local config to the input size in the export manifest.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[onnx]"
python -m edge_camera.run --model weights/detector/export/yoloe26n_v2_800.onnx \
  --video footage/input.mp4 --output data/recorded-run
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.
Install the NCNN bindings for the default NCNN model. Use a fresh output folder
for each run. The recorded runner writes `detections.jsonl` and `run.json`.
Add `--camera-geometry configs/cameras/cam1.yaml` for frame-level zone facts.
Use `--demo-event` to exercise the marked evidence workflow. It requires FFmpeg
with `libx264`. [Geometry commands](docs/geometry.md)
[Evidence and local hub setup](docs/foundation.md)

## Verify the checkout

Install FFmpeg with `libx264` for the evidence tests. The test extra matches the
dependencies used by CI.

```bash
python -m pip install -e ".[dev,export-check]"
python -m pytest
ruff check .
ruff format --check .
```

Run the hub with `uvicorn site_server.app:app` and check
`http://127.0.0.1:8000/health`, or use `docker compose up --build` for the
hub and self-hosted ntfy.

## Verification status

The recorded runner, geometry replay, evidence and hub have automated checks.
The 800 px ONNX and NCNN exports matched 45 PyTorch detections on 20
development images at IoU 0.90. The activity check produced identical flags
before and after optimization across 1,060 development frames. Geometry field
acceptance still needs independent ground measurements and fixed-view machine
controls. The locked system evaluation needs the team's private truth, replay
logs and independent episode review. [Verification report](docs/REPORT.md)
[Activity benchmark](docs/benchmarks.md#machine-activity-workstation-benchmark)
[Locked evaluation commands](eval/README.md)

The consolidated node container and full capture-to-delivery runner are under
review. [Docker PR #28](https://github.com/ManihCharbel/Construction-Site-Safety-Monitoring/pull/28)
[Full-node PR #29](https://github.com/ManihCharbel/Construction-Site-Safety-Monitoring/pull/29)

## Documents

- `docs/architecture/Safety_Monitoring_Architecture_v2.3.docx`: the architecture, source of truth.
- `docs/PLAN.md`: stages, tasks, owners, acceptance checks, milestones.
- `AGENTS.md`: layout, commands, constraints and rules for AI coding agents.
- `CONTRIBUTING.md`: how the team works.
- `docs/decisions.md`: decisions made after the doc was written.

## Layout

```
edge_camera/ per-camera pipeline (runs on each Pi)
site_server/ API, event store, officer web app, dashboard, ntfy (runs on the hub Pi)
training/    pseudo-labelling, fine-tuning, export (Colab or Kaggle)
eval/        metrics harness, baselines, footage index
configs/     thresholds and per-camera calibration
scripts/     calibration and zone tools
tests/
docs/
```

## Data attribution

Detector data:

- CS_Detection (Roboflow Universe, CC BY 4.0): construction machines, for training; its test split tests machine detection.
- Construction_workers (Roboflow Universe, CC BY 4.0): workers on construction sites, for training.
- Construction-PPE (Ultralytics, AGPL-3.0): workers with and without PPE, for training; its helmet and vest labels test the PPE model choice.
- Peru Construction (Universidad de Lima, CC BY 4.0), 1,046 images from rooftop site cameras: scores reported only. Most of its workers are too small at our input size to judge, which is outside our use case.

PPE detection uses a published model chosen in Stage 2 (open decision O8). Licences are listed in `training/README.md` and `docs/decisions.md`.

## Privacy

On-device processing, no tracking, no identification. Evidence is visible only to the safety officer and supervisor. Footage used for development follows the consent and retention rules in `CONTRIBUTING.md`.
