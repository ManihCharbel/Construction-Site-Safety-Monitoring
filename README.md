# Construction Site Safety Monitoring

[![ci](https://github.com/ManihCharbel/Construction-Site-Safety-Monitoring/actions/workflows/ci.yml/badge.svg)](https://github.com/ManihCharbel/Construction-Site-Safety-Monitoring/actions/workflows/ci.yml)
[![node-container](https://github.com/ManihCharbel/Construction-Site-Safety-Monitoring/actions/workflows/node-container.yml/badge.svg)](https://github.com/ManihCharbel/Construction-Site-Safety-Monitoring/actions/workflows/node-container.yml)

<!-- reader-summary:start -->

## Summary for the reader

This project builds a safety monitor for construction sites that runs entirely offline. A small computer next to each camera finds people and machines in the video, checks whether each worker wears a helmet and a high-visibility vest, and checks whether anyone is in a restricted area or too close to a moving machine. When the same violation is seen several times in the same place, the system creates an event with three highlighted photos and a short clip and sends it over the site's local Wi-Fi to the safety officer's phone. The officer confirms it or dismisses it as a false alarm. Workers are never identified or followed, nothing is punished automatically and no internet is needed. The central question is how few false alarms the system can raise while still catching real violations, because an officer who receives too many wrong alerts stops trusting them. The repository holds the code for the cameras (`edge_camera`), the hub and the officer's web app (`site_server`), the detector training and evaluation (`training`, `eval`), and the documents that explain every decision. Below the definitions is a map of every document and a suggested reading order.

## Definitions

| Term | Meaning |
| --- | --- |
| PPE | Personal protective equipment. Here only two items: the hard hat (helmet) and the high-visibility vest. |
| Violation | A worker breaking a safety rule: no helmet, no vest, standing in a restricted zone, or too close to an active machine. These four are the only things the system reports. |
| Camera node | A small computer attached to one camera. It runs the whole analysis by itself, with no cloud and no server. |
| Raspberry Pi 5 | A credit-card-sized computer used as the camera node and as the hub. The target has 4 GB of memory and no graphics card, so everything runs on its processor (CPU), at about 5 frames per second per camera. |
| Hub | A second small computer on the site's local Wi-Fi. It receives events from the camera nodes, stores them and serves a web page to the safety officer. |
| Safety officer | The person who receives alerts on a phone, looks at the photos and confirms a real violation or dismisses a false alarm. Nothing is punished automatically. |
| Event | One confirmed violation, sent as a short message with three highlighted photos and a short video clip. |
| Offline | Nothing needs the internet while the system runs. Alerts travel over the site's own Wi-Fi. |
| ntfy | A small notification server that runs on the hub and pushes alerts to a phone over local Wi-Fi. |
| Detector | A neural network that looks at an image and draws a box around every object it recognises (here people and construction machines), with a class name and a confidence. |
| Bounding box | The rectangle around an object, given by its left, top, right and bottom pixel positions. Also just called a box. |
| Confidence | A number from 0 to 1 that a model gives each box. Boxes below a chosen threshold are ignored. |
| YOLO | 'You only look once': a family of fast object-detection networks. The letter n (as in YOLO26n) means the smallest, 'nano', size. |
| YOLOE | A variant of YOLO that can find objects named in plain text (for example 'hard hat') without being trained on them. |
| Fine-tuning | Continuing the training of an already trained network on our own data, so it keeps what it knew and learns the new task. |
| Quality gate | A filter that drops detections that are too small, too hidden or too unsure to judge fairly. |
| Crop | A cut-out of one worker from the full-resolution frame, with a little padding, handed to the PPE model. |
| PPE model | A second detector that runs on each worker's crop and looks for helmets and vests (or their absence). It is an existing public model; the project does not train it (decision D9). |
| CHD | Construction-Hazard-Detection: a published PPE detector (YOLO26n) by a third party. It is the PPE model the system uses. |
| Tri-state rule | For every worker and item the system answers wearing, not wearing or can't tell. Only 'not wearing' can raise an alarm. |
| Persistence vote | A violation must appear in several of the last few checks (for example 4 of 5) at the same place before it counts, so one bad frame cannot raise an alert. |
| Place | Two boxes are 'the same place' when they overlap enough. The system keeps no worker ID and does not follow people; it only asks whether a flagged box sits where one was flagged a moment ago. |
| Tracker and worker ID | A tracker follows each person through the video and gives them an ID. The project deliberately has none, to protect privacy. |
| Homography | A mapping from image pixels to positions on the ground plane, fitted from at least four points whose ground positions are known. It lets the system measure distances in metres. |
| Restricted zone | An area of the ground, drawn as a polygon on the camera's view, where workers must not be. |
| Danger zone | A circle of set radius around a machine that is moving. A worker inside it is flagged. A parked machine raises nothing. |
| False alarm | An alert about a violation that is not there. |
| Alarm fatigue | When an officer receives many wrong alerts, they stop trusting and checking them, and a real violation can be ignored. This is why the project aims at few false alarms. |
| Ground truth | The correct answers, written by a person who looked at the images or videos by hand (hand-labelled). Models are scored against them. |
| Baseline | A simpler or different system that ours is compared with, to show whether the extra work pays off. |
| NCNN and ONNX | File formats a trained model is exported to so it can run without PyTorch. NCNN is the fastest on the Raspberry Pi; ONNX Runtime is the portable alternative. |
| Docker | Packages a program with everything it needs into a container that runs the same on any computer. Docker Compose starts several containers together. |
| CI | Continuous integration: automatic tests and style checks that run on every proposed change before it is accepted. |
| Architecture document | The design document `docs/architecture/Safety_Monitoring_Architecture_v2.3.docx`. It fixes the design decisions D1 to D24. |
| D and O numbers | D1 to D24 are design decisions fixed in the architecture document; O1 to O8 are its open questions. New ones are logged in docs/decisions.md. |

<!-- reader-summary:end -->

---
<!-- reader-map:start -->

## Map of the documents

### Suggested reading order

1. **This README**: what the system is and how to run and re-score it.
2. [`docs/PLAN.md`](docs/PLAN.md): the work split into numbered tasks, with owners and checks.
3. [`docs/decisions.md`](docs/decisions.md): the design decisions taken, with the reasons and the rejected options.
4. [`docs/history.md`](docs/history.md): the same decisions in time order, easiest to follow.
5. **The data**: [`docs/training-data.md`](docs/training-data.md), then [`docs/data-cleaning/README.md`](docs/data-cleaning/README.md), then [`docs/data-cleaning/cs_detection_eda.md`](docs/data-cleaning/cs_detection_eda.md).
6. **The detector**: [`training/README.md`](training/README.md), then [`training/RESULTS.md`](training/RESULTS.md), then [`docs/results/README.md`](docs/results/README.md).
7. **PPE and system evaluation**: [`eval/README.md`](eval/README.md), then [`eval/RESULTS.md`](eval/RESULTS.md), then [`docs/benchmarks.md`](docs/benchmarks.md), then [`docs/REPORT.md`](docs/REPORT.md).
8. **How the system works**: [`docs/event-message.md`](docs/event-message.md), [`docs/geometry.md`](docs/geometry.md), [`docs/full-node.md`](docs/full-node.md), [`docs/foundation.md`](docs/foundation.md).
9. **Running it on hardware**: [`docs/pi-setup.md`](docs/pi-setup.md), then [`docs/pi-handoff.md`](docs/pi-handoff.md).
10. **Privacy and working rules**: [`docs/privacy.md`](docs/privacy.md), [`CONTRIBUTING.md`](CONTRIBUTING.md), [`AGENTS.md`](AGENTS.md).

### Every document in one tree

```
README.md                           start here: what the system is, how to run it, how results are reproduced
|
+-- AGENTS.md                       rules for the people and AI assistants who edit the repository
+-- CONTRIBUTING.md                 how the team works: branches, reviews, data and footage rules
+-- .github/
|   +-- pull_request_template.md    checklist filled in on every proposed change
|
+-- docs/
|   +-- PLAN.md                     the tasks, owners, checks and weekly milestones
|   +-- decisions.md                decisions taken after the architecture document, with reasons
|   +-- history.md                  the decisions told in time order
|   +-- next-tasks.md               work that could go ahead while the PPE module was built
|   |
|   +-- training-data.md            how the detector's training set was built and why
|   +-- data-cleaning/
|   |   +-- README.md               which photos of two datasets were kept or removed, and why
|   |   +-- cs_detection_eda.md     label check and charts for the CS_Detection dataset
|   |
|   +-- event-message.md            the exact format of an alert message
|   +-- geometry.md                 camera calibration and zone drawing
|   +-- geometry-prerequisites.md   what had to be in place before the geometry review
|   +-- foundation.md               the first end-to-end path: video to photos, hub, Docker, export
|   +-- full-node.md                running the complete camera pipeline
|   +-- pi-setup.md                 preparing a Raspberry Pi 5
|   +-- pi-handoff.md               running the offline bundle on a Pi
|   +-- benchmarks.md               timing tables (laptop and Pi)
|   +-- REPORT.md                   verification report with the evidence and its gaps
|   +-- privacy.md                  rules for footage and evidence
|   +-- results/
|       +-- README.md               the detector charts
|
+-- training/
|   +-- README.md                   datasets, licences and every training script
|   +-- RESULTS.md                  detector scores
|
+-- eval/
|   +-- README.md                   the evaluation harness, metrics and scoring commands
|   +-- RESULTS.md                  PPE model scores and geometry review
|
+-- (outside git) data/system_eval/reports/image_benchmark_results.md
                                    benchmark of the systems on still PPE images
```

### I want to know...

| Question | Open |
| --- | --- |
| What does the system do, in one page? | this README |
| Who does what, and what is still open? | [`docs/PLAN.md`](docs/PLAN.md) |
| Why was a model or dataset chosen? | [`docs/decisions.md`](docs/decisions.md), [`docs/history.md`](docs/history.md) |
| Where did the training images come from and how were they cleaned? | [`docs/training-data.md`](docs/training-data.md), [`docs/data-cleaning/README.md`](docs/data-cleaning/README.md) |
| How good is the detector? | [`training/RESULTS.md`](training/RESULTS.md), [`docs/results/README.md`](docs/results/README.md) |
| How good is the helmet and vest check? | [`eval/RESULTS.md`](eval/RESULTS.md) |
| How are false alarms and recall measured? | [`eval/README.md`](eval/README.md) |
| What is in an alert? | [`docs/event-message.md`](docs/event-message.md) |
| How are zones and distances computed? | [`docs/geometry.md`](docs/geometry.md) |
| How do I run it on a video or a Pi? | [`docs/full-node.md`](docs/full-node.md), [`docs/pi-setup.md`](docs/pi-setup.md) |
| How is privacy protected? | [`docs/privacy.md`](docs/privacy.md) |
| What evidence is still missing? | [`docs/REPORT.md`](docs/REPORT.md) |

<!-- reader-map:end -->

---


Offline safety monitoring for construction sites, running on Raspberry Pi 5 camera nodes.
Course project for EECE 490/690 (Path A).

Each node watches one camera and runs the whole pipeline on its own CPU. A confirmed
violation becomes an event with three highlighted photos and a short clip, pushed over local
Wi-Fi to a web app on the safety officer's phone.

**No internet. No server room. No tracking. No face recognition.**

---

## How it works

```mermaid
flowchart LR
    cam[Camera frame] --> det[YOLOE-26n detector<br/>people and machines]
    det --> gate[Quality gate]
    gate --> ppe[PPE model on<br/>person crops]
    ppe --> rule[Helmet and vest<br/>wearing / not / can't tell]
    det --> geo[Geometry<br/>restricted and danger zones]
    rule --> vote[Persistence vote<br/>by place, no IDs]
    geo --> vote
    vote --> ev[Event: 3 photos + clip]
    ev --> hub[Hub on local Wi-Fi] --> phone[Officer's phone]
```

| Stage | What it does |
| --- | --- |
| Detector | One fine-tuned YOLOE-26n finds people and construction machines in every frame. |
| Quality gate | Drops boxes too small, too hidden or too unsure to judge. |
| PPE | The Construction-Hazard-Detection model runs on full-resolution person crops. A rule decides helmet and vest. |
| Geometry | A per-camera homography maps people to the ground and checks restricted zones and danger zones around active machines. |
| Vote and rules | A violation must persist at the same place before it becomes an event. |
| Delivery | Evidence goes to the hub (FastAPI and SQLite) and to the phone through ntfy. |

The architecture is fixed in `docs/architecture/Safety_Monitoring_Architecture_v2.3.docx`.
Every threshold lives in [`configs/default.yaml`](configs/default.yaml).

## Quick start

Requires Python 3.11 or newer. Media tests and evidence clips also need system FFmpeg with
the `libx264` encoder ([setup](docs/foundation.md)). Detection-only mode does not.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev,onnx]"

pytest                             # unit tests
ruff check . && ruff format --check .
uvicorn site_server.app:app --reload   # hub on http://127.0.0.1:8000/health
```

Run the full node on a recorded video, a USB camera or the Pi camera with
[the full-node guide](docs/full-node.md). Deploy on a 4 GB Raspberry Pi 5 with
[the Pi setup guide](docs/pi-setup.md).

Datasets, weights and footage are not in this repo. They live in the team's shared Drive
folder ([rules](CONTRIBUTING.md#data-weights-and-footage)).

## Reproducing the results

Every evaluation command reads its settings from files in git and appends a line to
`data/system_eval/run_log.jsonl` with the commit and the hashes of the systems file, node
config and protocol. Each report records the same hashes. Bootstrap intervals use a fixed
seed (`statistics.bootstrap_seed` in [`eval/configs/protocol.yaml`](eval/configs/protocol.yaml)).

### 1. Inputs

Copy these from private project storage into the repo folder, keeping the paths:

| Path | Contents | Needed for |
| --- | --- | --- |
| `data/system_eval/truth/` | Hand-labelled ground truth, one JSON per clip | Every step |
| `data/system_eval/runs/test/` | Saved test replays of the frozen systems | Re-scoring (step 2) |
| `footage/` | Evaluation clips, at the paths in [`eval/configs/clips.yaml`](eval/configs/clips.yaml) | Re-running (step 3) |
| `weights/detector/export/` | `yoloe26n_v2.onnx` (640 px) and `yoloe26n_v2_800.onnx` with their manifests | Re-running |
| `data/system_eval/models/` | PPE exports with class maps: `chd`, `sh17_v9t` (B2, video tests only; left out of the image benchmark because the SH17 dataset is not made for construction sites), `yoloe26n_zs`, `yoloe26s_zs` (`.onnx` and `.json`) | Re-running |
| `data/mendeley_ppe2286/` | The [Dataset of Personal Protective Equipment](https://doi.org/10.17632/zkzghjvpn2.7) (Mendeley Data, CC BY 4.0): the 200 author photos and labels from the download, plus the GDUT-HWD images resized to 640 x 640 | Image benchmark |
| Hugging Face cache | `wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M`, downloaded by the `transformers` library on first use | Image benchmark (TinyCLIP) |

### 2. Re-score the saved test replays

This step uses no model. It checks the inputs against the frozen settings in
[`eval/configs/systems.yaml`](eval/configs/systems.yaml) and the locked clip list, then scores.

```bash
python -m eval.locked_score --truth data/system_eval/truth \
  --runs data/system_eval/runs/test --systems S2 S B1 B2 B3 B4 \
  --primary S2 --include-shake --check-only

python -m eval.locked_score --truth data/system_eval/truth \
  --runs data/system_eval/runs/test --systems S2 S B1 B2 B3 B4 \
  --primary S2 --include-shake --out data/system_eval/reports/locked_rerun
```

`--include-shake` scores the full 31-clip test set ([`test_selection.yaml`](eval/configs/test_selection.yaml)
plus [`test_selection_shake.yaml`](eval/configs/test_selection_shake.yaml)). Leave it out to score the
original 18 locked clips only. The report is written as `report.md` and `report.json`.

### 3. Re-run the systems from video

The systems run in two passes. First a cache stores the detector, gate and PPE outputs per
frame. Then each replay applies a system's rule and vote to the cache.

**S2, the node's configuration** (800 px detector, 40 px gate, CHD on the crops):

```bash
for set in dev test; do
  python -m eval.run_system cache --set $set --tag s2 --ppe chd \
    --detector weights/detector/export/yoloe26n_v2_800.onnx --input-size 800 --gate-min-height 40
done
python -m eval.run_system grid --set dev --kind S2      # tunes confidence and vote on dev
python -m eval.run_system replay --set test --tag s2 --only S2 \
  --systems eval/configs/systems.yaml --out data/system_eval/runs/test_rerun
```

**S and the baselines B1 to B4.** These were cached and replayed with the earlier node config:
640 px detector and an 80 px gate. Set `detector.input_size: 640` and
`quality_gate.min_box_height_px: 80` in `configs/default.yaml` first, then:

```bash
for set in dev test; do
  python -m eval.run_system cache --set $set --ppe chd yoloe26n_zs \
    --full-frame sh17_v9t yoloe26s_zs
done
for kind in S colour B2 B3 B4; do python -m eval.run_system grid --set dev --kind $kind; done
python -m eval.run_system replay --set test --only S B1 B2 B3 B4 \
  --systems eval/configs/systems.yaml --out data/system_eval/runs/test_rerun
```

Restore the config afterwards. Then score `data/system_eval/runs/test_rerun` with the
commands in step 2.

The dev grids write `data/system_eval/runs/grid_dev/<kind>/grid.json`. The frozen settings in
`systems.yaml` are the points those grids chose, by the most dev hits minus dev false alarms
(`tuning.selection` in the protocol). S, B1 and B2 were frozen before the test set was scored.
B3, B4 and S2 were added afterwards, as marked in `systems.yaml`.

### 4. Other results

| Result | Where it is written | How to reproduce |
| --- | --- | --- |
| Detector training and scores | [`training/RESULTS.md`](training/RESULTS.md) | Notebooks 1 to 4 and `evaluate_detector.py` in [`training/README.md`](training/README.md) |
| Detector charts | [`docs/results/`](docs/results/README.md) | "Drawing them again" in that folder's README |
| PPE candidates on Construction-PPE | [`eval/RESULTS.md`](eval/RESULTS.md) | `eval/ppe_candidates.py` and `eval/benchmark_ppe.py` ([eval README](eval/README.md)) |
| Export parity, geometry, PPE follow-up | [`docs/REPORT.md`](docs/REPORT.md) | [Geometry guide](docs/geometry.md) and `training/parity_check.py` |
| Image benchmark of S2, S, B1, B3, B4 and TinyCLIP on the PPE dataset | `data/system_eval/reports/image_benchmark_results.md` (not in git) | Scripts are not in the repo yet |
| Pi timing estimate | `data/system_eval/reports/` | `python -m eval.constraint time` and `replay` ([`eval/constraint.py`](eval/constraint.py)) |

## Repository layout

```
edge_camera/  per-camera pipeline, runs on each Pi
site_server/  API, event store, officer web app, dashboard, ntfy; runs on the hub Pi
training/     pseudo-labelling, fine-tuning, export (Colab or Kaggle)
eval/         metrics harness, baselines, frozen systems, footage index
configs/      thresholds and per-camera calibration
scripts/      calibration and zone tools
tests/        pytest
docs/         plan, decisions, guides, report
```

## Documentation

| Document | Purpose |
| --- | --- |
| [`docs/PLAN.md`](docs/PLAN.md) | Stages, tasks, owners and acceptance checks |
| [`docs/decisions.md`](docs/decisions.md) | Decisions made after the architecture doc |
| [`docs/REPORT.md`](docs/REPORT.md) | Verification report |
| [`docs/full-node.md`](docs/full-node.md) | Full node on video, USB or Picamera2, with phone alerts |
| [`docs/pi-setup.md`](docs/pi-setup.md) | Pi installation and acceptance |
| [`docs/geometry.md`](docs/geometry.md) | Calibration, zones, machine activity |
| [`docs/foundation.md`](docs/foundation.md) | Recorded-video detection, hub, upload queue, Docker |
| [`docs/event-message.md`](docs/event-message.md) | The event format shared by node, hub and eval |
| [`AGENTS.md`](AGENTS.md) | Constraints and rules for AI coding agents |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | How the team works |

## Data attribution

Detector data:

- **CS_Detection** (Roboflow Universe, CC BY 4.0): construction machines, for training. Its test split tests machine detection.
- **Construction_workers** (Roboflow Universe, CC BY 4.0): workers on construction sites, for training.
- **Construction-PPE** (Ultralytics, AGPL-3.0): workers with and without PPE, for training. Its helmet and vest labels test the PPE model choice.
- **Peru Construction** (Universidad de Lima, CC BY 4.0): 1,046 images from rooftop site cameras, scores reported only. Most of its workers are too small at our input size to judge, which is outside our use case.

The PPE model is the published Construction-Hazard-Detection YOLO26n (AGPL-3.0), recorded as
O8 in [`docs/decisions.md`](docs/decisions.md). Other licences are listed in
[`training/README.md`](training/README.md).

## Privacy

Processing stays on the device. There is no tracking and no identification. Evidence is visible
only to the safety officer and supervisor, who confirm or dismiss every event. Development
footage follows the consent and retention rules in [`CONTRIBUTING.md`](CONTRIBUTING.md) and
[`docs/privacy.md`](docs/privacy.md).
