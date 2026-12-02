# AGENTS.md

<!-- reader-summary:start -->

## Summary

Rules for the people and the AI coding assistants who edit this repository. It states the project in five lines, the folders, how to set up and test, the coding conventions, the limits of the Raspberry Pi (no PyTorch, about 5 frames per second, 4 GB of memory, offline), the rules that must never be broken (no datasets or weights in git, no tracking of workers, thresholds only in the config file) and the design decisions D1 to D24 that must not be reopened without the team.

## Definitions

| Term | Meaning |
| --- | --- |
| AI coding agent | A program such as an AI assistant that edits the repository on a developer's behalf. AGENTS.md tells such programs the project's rules. |
| Camera node | A small computer attached to one camera. It runs the whole analysis by itself, with no cloud and no server. |
| Raspberry Pi 5 | A credit-card-sized computer used as the camera node and as the hub. The target has 4 GB of memory and no graphics card, so everything runs on its processor (CPU), at about 5 frames per second per camera. |
| Detector | A neural network that looks at an image and draws a box around every object it recognises (here people and construction machines), with a class name and a confidence. |
| PPE model | A second detector that runs on each worker's crop and looks for helmets and vests (or their absence). It is an existing public model; the project does not train it (decision D9). |
| Quality gate | A filter that drops detections that are too small, too hidden or too unsure to judge fairly. |
| Homography | A mapping from image pixels to positions on the ground plane, fitted from at least four points whose ground positions are known. It lets the system measure distances in metres. |
| Restricted zone | An area of the ground, drawn as a polygon on the camera's view, where workers must not be. |
| Danger zone | A circle of set radius around a machine that is moving. A worker inside it is flagged. A parked machine raises nothing. |
| Pseudo-labelling | Letting a strong model draw the boxes that a dataset is missing and using them as training labels, instead of drawing them by hand. |
| NCNN and ONNX | File formats a trained model is exported to so it can run without PyTorch. NCNN is the fastest on the Raspberry Pi; ONNX Runtime is the portable alternative. |
| Quantization (INT8) | Storing a model's numbers as 8-bit integers instead of 32-bit decimals, which makes it smaller and faster at some risk to accuracy. |
| Tracker and worker ID | A tracker follows each person through the video and gives them an ID. The project deliberately has none, to protect privacy. |
| Persistence vote | A violation must appear in several of the last few checks (for example 4 of 5) at the same place before it counts, so one bad frame cannot raise an alert. |
| Place | Two boxes are 'the same place' when they overlap enough. The system keeps no worker ID and does not follow people; it only asks whether a flagged box sits where one was flagged a moment ago. |
| Ground truth | The correct answers, written by a person who looked at the images or videos by hand (hand-labelled). Models are scored against them. |
| D and O numbers | D1 to D24 are design decisions fixed in the architecture document; O1 to O8 are its open questions. New ones are logged in docs/decisions.md. |
| Architecture document | The design document `docs/architecture/Safety_Monitoring_Architecture_v2.3.docx`. It fixes the design decisions D1 to D24. |
| Offline | Nothing needs the internet while the system runs. Alerts travel over the site's own Wi-Fi. |
| Event | One confirmed violation, sent as a short message with three highlighted photos and a short video clip. |
| Pull request (PR) | A proposed change to the code that a second team member reviews before it is merged into the main branch. |
| H.264 and FFmpeg | H.264 is the video format phones play. FFmpeg is the program that encodes it. The Pi 5 has no hardware encoder, so a clip is encoded in software only after a violation is confirmed. |

<!-- reader-summary:end -->

---














Guidance for AI coding agents (and humans) working in this repository.

## Project in five lines

Offline construction-site safety monitoring on Raspberry Pi 5 camera nodes. One fine-tuned YOLO26n detector finds people and construction machines in every frame. An off-the-shelf PPE detector runs on full-resolution person crops and a rule decides helmet and vest: wearing, not wearing or can't tell. A geometric layer maps people to the ground with a per-camera homography and checks restricted zones and danger zones around active machines. Confirmed violations become events with three highlighted photos and a short clip, pushed over local Wi-Fi (ntfy) to a web app on the safety officer's phone. No internet, no server, no tracking, no face recognition.

The architecture is fixed in `docs/architecture/Safety_Monitoring_Architecture_v2.3.docx`. Read it before changing behaviour. The task plan is `docs/PLAN.md`.

## Repository layout

```
edge_camera/ runs on each Pi: capture, detect, gate, PPE, geometry, vote, rules, evidence, uploader
site_server/ runs on the hub Pi: FastAPI API, SQLite event store, officer web app, dashboard, ntfy
training/    Colab/Kaggle notebooks and scripts: pseudo-labelling, fine-tuning, NCNN/ONNX export
eval/        image benchmark of the systems, PPE candidate checks, detector metrics, footage index (links only)
configs/     default.yaml (all thresholds), cameras/<id>.yaml (homography and zones)
scripts/     one-off tools: calibration, zone drawing
tests/       pytest
docs/        01- to 07- the system part by part, with results, PLAN.md, decisions.md, event-message.md, guides/, architecture/
```

## Setup, run, test

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

pytest                             # unit tests
ruff check . && ruff format --check .

uvicorn site_server.app:app --reload   # hub API on http://127.0.0.1:8000
docker compose up                  # site server + ntfy (once site_server/Dockerfile exists, S0-9)
```

Node entry point (added in S0-4a): `python -m edge_camera.run --config configs/default.yaml --video <file>`.

Training runs in Colab or Kaggle, never on the Pi. Notebooks live in `training/` and read data from the shared Drive folder.

## Coding conventions

- Python 3.11 (what Raspberry Pi OS ships). Type hints on public functions. `ruff` for lint and format; CI fails on either.
- Small modules with one job each, matching the doc's components: `gate.py`, `ppe.py`, `vote.py`, `geometry.py`, `activity.py`, `rules.py`, `evidence.py`.
- Every stage reads and writes the shared types in `edge_camera/schema.py`. Do not pass raw tuples or dicts between stages.
- Pure logic (rules, voting, geometry) is separated from I/O (camera, files, network) so it can be unit-tested with synthetic boxes.
- Tests go next to the feature in `tests/`. A rule with no test is not done.
- Comments explain why, not what. No commented-out code.
- Dependencies: add to `pyproject.toml`; keep the node's runtime dependency list short (it must install on ARM64 without a compiler).

## Pi constraints

- **No PyTorch on the Pi.** Inference uses NCNN (preferred) or ONNX Runtime. Models are trained and exported off-device.
- **CPU budget:** about 5 processed frames per second per node, CPU only. YOLO26n at 640 px costs about 67 ms on the Pi 5 CPU with NCNN. One full-frame model per frame; PPE runs only on gated crops (cap 8 per frame, 256 px). INT8 NCNN models are used when their recall loss is within the limit set in `docs/PLAN.md` (S1-9). Distillation improves accuracy, not speed. An accelerator (AI HAT+) is a last resort, not a default.
- **Offline.** Nothing may require internet at run time: no cloud APIs, no CDN assets in the web app, no Firebase. Hub pages must work served from the hub Pi over local Wi-Fi.
- **No hardware video encoder** on the Pi 5. Encode clips only after a violation is confirmed, from a frame ring buffer.
- **Memory:** 4 GB Pi 5. Share full-resolution frames across stages and bound evidence and upload buffers. Use crop views where possible.
- Everything must survive a power cut and restart on its own.

## Rules agents must follow

1. **Never commit datasets, weights, footage or evidence.** `.gitignore` blocks `data/`, `weights/`, `footage/`, `*.pt`, `*.onnx`, `*.param`, `*.bin`, `*.mp4`, `*.jpg`. They live in the shared Drive folder (see `CONTRIBUTING.md`). Only links, indexes and small test fixtures (synthetic images, a few KB) go in git.
3. **No tracker and no face recognition.** Do not add ByteTrack, BoT-SORT, re-identification, embeddings or any per-worker ID. The persistence vote works by box overlap at the same place (D5, D10). Do not add any model that identifies people.
4. **Thresholds and sizes live in config, not code.** Occlusion fraction, crop cap, crop size, padding, vote window, cooldown, danger-zone radii, confidence thresholds and pseudo-label thresholds are in `configs/default.yaml`. Code reads them; it never hard-codes them.
5. **Train on original images.** Never use Roboflow's augmented or pre-rotated export copies for training.
6. **Test images are hand-labeled, never pseudo-labeled.** The held-out site is never used for training or tuning.
7. **Evidence is for the officer only.** Do not add public sharing, cloud upload by default, or any automatic sanction. The officer confirms or dismisses every event.
8. **Keep the event message stable.** Changes to `edge_camera/schema.py` or `docs/event-message.md` need a PR that updates node, hub and eval together.
9. **Do not add the deadline or personal data** (names, phone numbers, site addresses) to the repo.

## Decisions not to reopen

Section 6 of the architecture doc, D1 to D24. In short:

- D1 scope: PPE (helmet, vest) and machine or restricted danger zones only.
- D2, D3 cascade with one detector for people and machines; never two full-frame models.
- D4 detector tuned for recall.
- D5 no tracker; the officer identifies the worker from the evidence.
- D6, D7, D8 per-detection quality gate; full-resolution padded crops; tri-state PPE output.
- D9 off-the-shelf PPE detector on crops, no PPE training.
- D10 persistence vote by place, no IDs.
- D11, D12, D13 geometry as rules; machine activity by frame differencing; danger zones around active machines; no time-to-contact.
- D14, D15 severity tiers with an on-node buzzer; highlighted photos and clips in the officer app.
- D16, D17 camera health, no silent failures; feedback loop with shadow deployment (logging only in this edition).
- D18, D19, D20 Raspberry Pi edge nodes; CPU first; fully offline delivery with ntfy.
- D21 equal-weight event-level metrics.
- D23, D24 officer app served by the hub; detector fine-tuned on public construction datasets with automatic person labels.

If a task seems to need one of these changed, stop and tell the user. Do not implement the change.

## Open decisions (Section 7.1)

O1 detector framework and licence; O5 accelerator; O6 footage source; O7 web or native officer app (web app until decided); O8 which PPE model (decided in S1-8 and recorded in `docs/decisions.md`). Proposed stack defaults that are not yet D-numbers are listed in `docs/decisions.md`.
