# Construction Site Safety Monitoring

Offline safety monitoring for construction sites on Raspberry Pi 5 camera nodes. Course project for EECE 490/690 (Path A).

Each node runs one camera and the whole pipeline on its own CPU: the selected fine-tuned YOLOE-26n detector finds people and construction machines, a PPE detector checks helmets and vests on person crops, and a geometric layer checks restricted zones and danger zones around active machines. A confirmed violation becomes an event with three highlighted photos and a short clip, pushed over local Wi-Fi to a web app on the safety officer's phone. No internet, no server room, no tracking, no face recognition.

The foundation and geometry layer are available for review. Geometry includes
camera calibration, restricted polygons, machine activity and danger zones.
The recorded-video replay path and synthetic scenarios have automated checks.
See [the geometry guide](docs/geometry.md) for commands.

Field acceptance is pending. The project plan calls for distance errors within
one metre on three tuning clips and a visual machine activity check on five.
The team's shared Drive holds approved clips and detector weights. Calibration
also needs independently known distances for each scene. See [the project plan](docs/PLAN.md)
and [the footage rules](CONTRIBUTING.md#data-weights-and-footage).

The pre-PPE software foundation is described in `docs/foundation.md`: recorded-video
detection, an explicit stand-in evidence demo, the local event hub and upload queue,
Docker setup, detector export checks and the unchanged PPE integration boundary.
The [non-deployment verification report](docs/REPORT.md) records the detector
export checks, geometry evidence and remaining evaluation inputs.

See `docs/next-tasks.md` for the added components, audit fixes and independent
tasks available while the PPE module is developed.

## Documents

- [Full node and phone alerts](docs/full-node.md): run the existing PPE/geometry pipeline
  on recorded video, USB or native Picamera2 input, collect evidence and upload it to
  the local hub. Connected Docker profiles and physical-device acceptance steps are
  included. The older `edge_camera.run` detection/demo command remains available.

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

## Quick start

Install system FFmpeg with the `libx264` encoder before media tests or the evidence
demo; `docs/foundation.md` covers setup and `FFMPEG_BINARY`. Detection-only mode
does not need an encoder.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
uvicorn site_server.app:app --reload   # http://127.0.0.1:8000/health
```

Datasets, weights and footage are not in this repo. See "Data, weights and footage" in `CONTRIBUTING.md`.

## Data attribution

Detector data:

- CS_Detection (Roboflow Universe, CC BY 4.0): construction machines, for training; its test split tests machine detection.
- Construction_workers (Roboflow Universe, CC BY 4.0): workers on construction sites, for training.
- Construction-PPE (Ultralytics, AGPL-3.0): workers with and without PPE, for training; its helmet and vest labels test the PPE model choice.
- Peru Construction (Universidad de Lima, CC BY 4.0), 1,046 images from rooftop site cameras: scores reported only. Most of its workers are too small at our input size to judge, which is outside our use case.

PPE detection uses a published model chosen in Stage 2 (open decision O8). Licences are listed in `training/README.md` and `docs/decisions.md`.

## Privacy

On-device processing, no tracking, no identification. Evidence is visible only to the safety officer and supervisor. Footage used for development follows the consent and retention rules in `CONTRIBUTING.md`.
