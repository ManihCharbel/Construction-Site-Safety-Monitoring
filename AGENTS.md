# AGENTS.md

Guidance for AI coding agents (and humans) working in this repository.

## Project in five lines

Offline construction-site safety monitoring on Raspberry Pi 5 camera nodes. One fine-tuned YOLO26n detector finds people and construction machines in every frame. An off-the-shelf PPE detector runs on full-resolution person crops and a rule decides helmet and vest: wearing, not wearing or can't tell. A geometric layer maps people to the ground with a per-camera homography and checks restricted zones and danger zones around active machines. Confirmed violations become events with three highlighted photos and a short clip, pushed over local Wi-Fi (ntfy) to a web app on the safety officer's phone. No internet, no server, no tracking, no face recognition.

The architecture is fixed in `docs/architecture/Safety_Monitoring_Architecture_v2.3.docx`. Read it before changing behaviour. The task plan is `docs/PLAN.md`.

## Repository layout

```
edge_camera/ runs on each Pi: capture, detect, gate, PPE, geometry, vote, rules, evidence, uploader
site_server/ runs on the hub Pi: FastAPI API, SQLite event store, officer web app, dashboard, ntfy
training/    Colab/Kaggle notebooks and scripts: pseudo-labelling, fine-tuning, NCNN/ONNX export
eval/        evaluation harness, baselines, ground-truth format, footage index (links only)
configs/     default.yaml (all thresholds), cameras/<id>.yaml (homography and zones)
scripts/     one-off tools: calibration, zone drawing
tests/       pytest
docs/        PLAN.md, decisions.md, benchmarks.md, event-message.md, architecture/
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
- **Memory:** 8 GB. Keep the full-resolution frame once; crops are views, not copies, where possible.
- Everything must survive a power cut and restart on its own.

## Rules agents must follow

1. **Never commit datasets, weights, footage or evidence.** `.gitignore` blocks `data/`, `weights/`, `footage/`, `*.pt`, `*.onnx`, `*.param`, `*.bin`, `*.mp4`, `*.jpg`. They live in the shared Drive folder (see `CONTRIBUTING.md`). Only links, indexes and small test fixtures (synthetic images, a few KB) go in git.
2. **Respect dataset and model licences.** Detector training data is CC BY 4.0 only (CS_Detection, Peru Construction, Construction Site Safety); keep attributions in `training/README.md`. MOCS and ACID are research-only and must not be used. SH17 is CC BY-NC-SA (non-commercial). Ultralytics is AGPL-3.0; the keremberke weights have no stated licence. Record any new data or model with its licence in `docs/decisions.md` before use.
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
- D23, D24 officer app served by the hub; detector fine-tuned on CC BY 4.0 data with automatic person labels.

If a task seems to need one of these changed, stop and tell the user. Do not implement the change.

## Open decisions (Section 7.1)

O1 detector framework and licence; O5 accelerator; O6 footage source; O7 web or native officer app (web app until decided); O8 which PPE model (decided in S1-8 and recorded in `docs/decisions.md`). Proposed stack defaults that are not yet D-numbers are listed in `docs/decisions.md`.
