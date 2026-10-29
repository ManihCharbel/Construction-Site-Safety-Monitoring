# Decisions log

Decisions made after `architecture/Safety_Monitoring_Architecture_v2.3.docx` was written. The doc owner merges them into Section 6 or 7 at the next revision. D1 to D24 live in the doc and are not repeated here.

## Template

```
### D25 Title
- Decision:
- Why:
- Instead of:
- Date:
- Agreed by:
```

For closing an open decision use its O-number: `### O8 PPE model`.

## Proposed stack defaults

Choices the doc leaves open. They are defaults so work can start, not D-numbers. Change them with a PR to this file plus a note in the team chat.

| Area | Default | Why |
|---|---|---|
| Language and version | Python 3.11 | What Raspberry Pi OS ships; one language across node, hub, training and eval |
| Node inference | `ncnn` Python bindings; ONNX Runtime as fallback | Fastest YOLO export on the Pi 5 CPU (doc 3.2) |
| Image processing | OpenCV (`opencv-python-headless`) | Drawing evidence, frame differencing, homography |
| Hub | FastAPI + SQLite + plain HTML/JS templates | No front-end build step; serves from a Pi with no internet |
| Node to hub | HTTP `POST` with a local upload queue (store and forward) | Simple, inspectable, retries on reconnect |
| Push | ntfy via its official Docker image on the hub | Doc 3.3 |
| Config | YAML in `configs/`, validated at start-up | Thresholds out of code (AGENTS.md rule 4) |
| Packaging | Docker images; `docker compose` for hub + ntfy; `docker buildx` for ARM64 | Auto-restart after power cut (doc 3.1) |
| Tests and lint | pytest, ruff | Small, fast, runs in CI |
| Training | Ultralytics in Colab or Kaggle, data from Drive | Doc 4.1 |

## Open items noticed in the doc

- O2, O3, O4 are empty rows; O4 (privacy policy) is cited in the risks table.
- D22 is cited in the risks table but missing from the decisions table.
- Section 4.4 has an empty row (staged video).
- D9 (no PPE training) and Section 2.9 (fine-tune the PPE detector from feedback) disagree. This project follows D9.
- D1 is marked "TEST THIS".

## Log

### D25 Test data: public hand-labeled datasets and internet videos (proposed)
- Decision: the detector is trained on CS_Detection (machines; its few people pseudo-labelled), Construction-PPE (close-up people, missing people pseudo-labelled) and Construction_workers (workers at site distance). It is scored on all of Peru Construction, which its authors labeled by hand, and machines also on the CS_Detection test split with its original labels; neither is used for training. Peru is the main test because it comes from fixed site cameras; recall is reported by object size. If the detector does poorly on far workers, whole Peru cameras may be moved into training as a fallback, recorded here first. Event-level metrics use internet construction videos whose licence allows reuse or whose owner gave permission; the team does not film staged video. Ground distances are estimated from objects of known size, with image-space zones as the fallback.
- Why: a one-month course project cannot afford to draw boxes on hundreds of frames or to stage and film scenarios; Peru is already hand-labeled. Keeping it out of training entirely makes the test a true new-site test and avoids near-duplicate video frames on both sides of a split (Peru frames come from video of four fixed cameras). CS_Detection shows machines and few people, so the people come from the two person datasets: Construction-PPE for people without PPE (about 26% of its heads have no helmet), Construction_workers for distance.
- Instead of: a few hundred hand-labeled frames from our own cameras (doc Section 4.1) and staged video (doc Sections 4.4 and 5).
- Date: pending team agreement.
- Agreed by: pending.

### YOLOE-26n as a zero-shot detector baseline (proposed)
- Decision: add YOLOE-26n (Ultralytics, open vocabulary) as a second detector baseline next to stock YOLO26n. Our class names from `configs/default.yaml` are given as text prompts, with no training, then baked in and exported to ONNX/NCNN. It is a baseline only; the deployed detector stays the fine-tuned YOLO26n (D24) unless the team decides otherwise from the results.
- Why: a check of public models found none with people plus separate machine types, a usable licence, offline weights and a Pi-sized model. The closest, yihong1120 Construction-Hazard-Detection, has a single "machinery" class. YOLOE-26n can name each machine type without training and is about the size of YOLO26n (3.9 M parameters, 6.1 GFLOPs), so it shows whether fine-tuning is worth it.
- Source: `yoloe-26n-seg.pt` in the Ultralytics assets release v8.4.0 (github.com/ultralytics/assets); text prompts use the MobileCLIP text encoder from the same release, downloaded once on a laptop. The exported model needs no internet.
- Licence: AGPL-3.0 (Ultralytics and the upstream THU-MIG/yoloe repository), the same as YOLO26n (O1). The licences of its pre-training datasets were not checked.
- Instead of: stock YOLO26n as the only detector baseline, which finds no machines.
- Date: 2026-10-27, proposed.
- Agreed by: pending.

### O8 PPE model
- Decision: pending. Chosen in S1-8 from accuracy (S2-1) and Pi speed.
- Candidates: Vinayakmane47 PPE_detection_YOLO (MIT), keremberke yolov8n-hard-hat (no licence stated), SH17 weights (CC BY-NC-SA 4.0).

### Hardware order (S0-5)
- Parts: pending.
- Ordered on: pending.
- Expected delivery: pending.
