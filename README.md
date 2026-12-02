# Construction Site Safety Monitoring

[![ci](https://github.com/ManihCharbel/Construction-Site-Safety-Monitoring/actions/workflows/ci.yml/badge.svg)](https://github.com/ManihCharbel/Construction-Site-Safety-Monitoring/actions/workflows/ci.yml)
[![node-container](https://github.com/ManihCharbel/Construction-Site-Safety-Monitoring/actions/workflows/node-container.yml/badge.svg)](https://github.com/ManihCharbel/Construction-Site-Safety-Monitoring/actions/workflows/node-container.yml)

<!-- reader-summary:start -->



## Definitions

| Term | Meaning |
| --- | --- |
| PPE | Personal protective equipment. Here only two items: the hard hat (helmet) and the high-visibility vest. |
| Violation | A worker breaking a safety rule: no helmet, no vest, standing in a restricted zone, or too close to an active machine. These four are the only things the system reports. |
| Camera node | A small computer attached to one camera. It runs the whole analysis by itself, with no cloud and no server. |
| Hub | A second small computer on the site's local Wi-Fi. It receives events from the camera nodes, stores them and serves a web page to the safety officer. |
| Safety officer | The person who receives alerts on a phone, looks at the photos and confirms a real violation or dismisses a false alarm. Nothing is punished automatically. |
| Event | One confirmed violation, sent as a short message with three highlighted photos and a short video clip. |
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
| Ground truth | The correct answers, written by a person who looked at the images or videos by hand (hand-labelled). Models are scored against them. |
| NCNN and ONNX | File formats a trained model is exported to so it can run without PyTorch. NCNN is the fastest on the Raspberry Pi; ONNX Runtime is the portable alternative. |
| Architecture document | The design document `docs/architecture/Safety_Monitoring_Architecture_v2.3.docx`. It fixes the design decisions D1 to D24. |
| D and O numbers | D1 to D24 are design decisions fixed in the architecture document; O1 to O8 are its open questions. New ones are logged in docs/decisions.md. |

<!-- reader-summary:end -->

---
<!-- reader-map:start -->

## Documentation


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
| Where did the training images come from and how were they compiled and cleaned? | [`docs/training-data.md`](docs/training-data.md), [`docs/data-cleaning/README.md`](docs/data-cleaning/README.md) |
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

## Results at a glance

Against the baselines on 1,846 hand-labelled still images of a public PPE dataset
([full results](eval/RESULTS.md)). The set is public so anyone can reproduce the comparison. S and
S2 were both fixed before this benchmark; nothing was tuned on these images. S2 catches
significantly more and raises significantly fewer false alarms than every baseline (paired tests,
Holm-corrected, p ≤ 0.013).

| System | Missing items caught | False alarms on worn items |
| --- | --- | --- |
| **S2**, the node's configuration | **1,193 (80%)** | **121 (4.8%)** |
| **S**, the same cascade with its first settings | **1,113 (75%)** | **100 (3.9%)** |
| B1 colour rule, no learned PPE model | 814 (55%) | 171 (6.7%) |
| B3 zero-shot YOLOE-26n on the worker crops | 883 (59%) | 514 (20%) |
| B4 zero-shot YOLOE-26s on the whole frame | 1,011 (53%) | 607 (18%) |
| TinyCLIP zero-shot on head and torso crops | 1,111 (74%) | 322 (13%) |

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

## Samples of the data

Every data source we used, what the cleaning removed, good pseudo-labels, the 130 hand-labelled tune frames and the test videos. All pictures and their explanations are in [`docs/samples.md`](docs/samples.md).

![One labelled sample of each data source](docs/samples/01_datasets_used.png)

![CS_Detection photos removed by the cleaning, by reason](docs/samples/02_cleaning_cs_detection_removed.png)

![Construction-PPE photos removed by the cleaning, by reason](docs/samples/02_cleaning_construction_ppe_removed.png)

![Training images with correct pseudo-labels](docs/samples/03_pseudo_labelling_good_samples.png)

![Sixteen of the 130 tune frames with their hand-drawn boxes](docs/samples/04_tune_frames_labelled_sample.png)

![Test video frames with the hand-labelled workers](docs/samples/06_test_videos_labelled_sample.png)

## Reproducing the results

Datasets and weights live in private project storage. Copy them into the repo folder, keeping
the paths:

| Path | Contents |
| --- | --- |
| `data/mendeley_ppe2286/raw/PPE2286y.zip` | The [Dataset of Personal Protective Equipment](https://doi.org/10.17632/zkzghjvpn2.7) download (Mendeley Data, CC BY 4.0): `provenance_manifest.csv`, the 200 author photos and the labels of all 1,846 images |
| `data/mendeley_ppe2286/upstream/gdut/GDUT-HWD.zip` | The GDUT-HWD images, from the Google Drive link in the [GDUT-HWD repository](https://github.com/wujixiu/helmet-detection) |
| `weights/detector/export/` | `yoloe26n_v2.onnx` (640 px) and `yoloe26n_v2_800.onnx` with their manifests |
| `data/system_eval/models/` | PPE exports with class maps: `chd`, `yoloe26n_zs`, `yoloe26s_zs` (`.onnx` and `.json`) |

### 1. Run the system and its baselines on the still-image benchmark

```bash
pip install transformers torch pillow   # TinyCLIP only
python -c "import zipfile; zipfile.ZipFile('data/mendeley_ppe2286/raw/PPE2286y.zip').extractall('data/mendeley_ppe2286/x')"
python -m eval.image_benchmark prepare --dataset data/mendeley_ppe2286/x/20261120-PPE2286y --gdut-zip data/mendeley_ppe2286/upstream/gdut/GDUT-HWD.zip --out data/mendeley_ppe2286/full
python -m eval.image_benchmark run --dataset data/mendeley_ppe2286/x/20261120-PPE2286y --gdut data/mendeley_ppe2286/full --out data/image_benchmark/raw.pkl
python -m eval.image_benchmark score --raw data/image_benchmark/raw.pkl
python -m eval.image_benchmark compare --raw data/image_benchmark/raw.pkl
python -m eval.image_benchmark time --dataset data/mendeley_ppe2286/x/20261120-PPE2286y --gdut data/mendeley_ppe2286/full
```

`prepare` resizes the 1,646 GDUT-HWD images to 640 × 640 and names them after their labels.
`run` saves every system's answer for every worker (about 35 minutes on the laptop); `score`
and `compare` read that file. `--limit 20` runs a few images as a check; `--no-clip` leaves
TinyCLIP out. `time` is the laptop time per image, not a Raspberry Pi number.

### 2. Other results

| Result | Where it is written | How to reproduce |
| --- | --- | --- |
| System against the baselines on still images | [`eval/RESULTS.md`](eval/RESULTS.md) | Step 1 |
| Detector training and scores | [`training/RESULTS.md`](training/RESULTS.md) | Notebooks 1 to 4 and `evaluate_detector.py` in [`training/README.md`](training/README.md) |
| Detector charts | [`docs/results/`](docs/results/README.md) | "Drawing them again" in that folder's README |
| PPE candidates on Construction-PPE | [`eval/RESULTS.md`](eval/RESULTS.md) | `eval/ppe_candidates.py` and `eval/benchmark_ppe.py` ([eval README](eval/README.md)) |
| Export parity, geometry, PPE follow-up | [`docs/REPORT.md`](docs/REPORT.md) | [Geometry guide](docs/geometry.md) and `training/parity_check.py` |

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
