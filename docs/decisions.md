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
- Decision: the detector is trained on CS_Detection (machines; its few people pseudo-labelled), Construction-PPE (close-up people, missing people pseudo-labelled) and Construction_workers (workers at site distance). Machines are scored on the CS_Detection test split with its original labels, which is never used for training; recall is reported by object size. People are checked by eye on frames from the `tune` internet videos. Peru Construction is scored and reported but decides nothing (see "Peru Construction reported, not used to decide" below). Event-level metrics use internet construction videos whose licence allows reuse or whose owner gave permission; the team does not film staged video. Ground distances are estimated from objects of known size, with image-space zones as the fallback.
- Why: a one-month course project cannot afford to draw boxes on hundreds of frames or to stage and film scenarios. CS_Detection shows machines and few people, so the people come from the two person datasets: Construction-PPE for people without PPE (about 26% of its heads have no helmet), Construction_workers for distance.
- Instead of: training on CS_Detection, Peru Construction and Construction Site Safety and testing on a few hundred hand-labeled frames from our own cameras (doc Section 4.1); scoring the PPE candidates on Construction Site Safety (doc Section 4.3); staged video (doc Sections 4.4 and 5).
- Date: pending team agreement.
- Agreed by: pending.

### YOLOE-26n as a zero-shot detector baseline (proposed)
- Decision: add YOLOE-26n (Ultralytics, open vocabulary) as a second detector baseline next to stock YOLO26n. Our class names from `configs/default.yaml` are given as text prompts, with no training, then baked in and exported to ONNX/NCNN. It is a baseline only; the deployed detector stays the fine-tuned YOLO26n (D24) unless the team decides otherwise from the results.
- Why: a check of public models found none with people plus separate machine types, a usable licence, offline weights and a Pi-sized model. The closest, yihong1120 Construction-Hazard-Detection, has a single "machinery" class. YOLOE-26n can name each machine type without training and is about the size of YOLO26n (3.9 M parameters, 6.1 GFLOPs), so it shows whether fine-tuning is worth it.
- Source: `yoloe-26n-seg.pt` in the Ultralytics assets release v8.4.0 (github.com/ultralytics/assets); text prompts use the MobileCLIP text encoder from the same release, downloaded once on a laptop. The exported model needs no internet.
- Licence: AGPL-3.0 (Ultralytics and the upstream THU-MIG/yoloe repository), the same as YOLO26n (O1).
- Instead of: stock YOLO26n as the only detector baseline, which finds no machines.
- Date: 2026-10-27, proposed.
- Agreed by: pending.

### Peru Construction reported, not used to decide
- Decision: Peru Construction stays in the scoring runs and its numbers are reported next to the CS_Detection test split, but no pass or fail rule uses it, and it is never trained on. Machines are judged on the CS_Detection test split. People are checked by eye on frames from the `tune` videos: `training/video_check.py --only person` draws the fine-tuned and the stock COCO YOLO26n boxes on the same frames, the reviewer counts missed and invented people without knowing which model is which, and the fine-tuned model must miss no more people than stock (S1-5). INT8 is checked against FP32 on the same frames (S1-9).
- Why: Peru does not look like our use case, so its scores cannot judge our system; they are reported so the reader sees how the detectors do on far, high views and why that case is out of scope. Its cameras are 4K PTZ cameras on top of tall buildings, looking down over a whole block. At the node's 640 px input, 99% of its people are smaller than 32 by 32 px and the median height is about 12 px: a worker is a few dots. Even in Peru's own 4K frames that is about 70 px, below the 80 px a worker must reach before the node judges their PPE at all (`quality_gate.min_box_height_px`). So Peru mostly tests workers our system is designed to ignore. The first scoring run (2026-10-30) shows it. Person recall at 640 px was 0.017 for the fine-tuned YOLO26n, 0.009 for stock COCO YOLO26n and 0.010 for YOLOE-26n; at 1280 px the fine-tuned model still found only 0.093. Its trucks are seen almost from straight above: no model, including the YOLO26m teacher, found any of its 264 dump trucks or 278 trucks, although the labels are correct (checked by eye). With every detector near zero, Peru cannot tell a good detector from a bad one, and the S1-5 rule "person recall on Peru at least as good as stock" would pass or fail by noise. Our cameras are mounted lower, cover a smaller area and look at workers close enough to see a helmet; the `tune` videos are much closer to that.
- What we lose: a hand-labeled person test that can judge our case. Peru is still the only hand-labeled set with person boxes, but its people are out of scope; the video check gives miss and invent rates from a reviewer's counts on about 140 frames, not mAP. Machine scores come from one dataset, whose test split resembles its training split.
- Instead of: Peru as the main detector test and S1-5 person check (D25 as first written); dropping Peru entirely, which would hide the numbers; and moving Peru cameras into training if far workers were missed (also D25).
- Date: 2026-10-30.
- Agreed by: pending.

### Detector v2: people labelled at 1280 px, person images repeated, gentler fine-tune (proposed)
- Decision: the second detector run (`yolo26n_v2` on `train_set_v2`) changes three things and nothing else. The COCO labeller (`yolo26x`) reads images at 1280 px instead of 640 (`pseudo_label.input_size`). Every train image with a person is listed twice (`oversample` in `training/configs/training_set.yaml`); valid is not repeated. Training keeps v1's optimizer (MuSGD, which `optimizer: auto` chose) but starts at lr 0.001 instead of 0.01 (`training/configs/yolo26n_v2.yaml`). The machine labels, the operator rule and the review range stay as in v1.
- Why: to improve person recall, the detector's job for the danger-zone rules (D4). Workers who crouch, bend, stand half hidden in a group or in shadow are the hardest to detect, and three things in v1 could hold their recall back: the labeller at 640 px can leave such workers unlabelled, so they are learned as background; only 27% of the train images (2,388 of 9,004) show a person; and lr 0.01 on every layer for 120 epochs moves the weights far from COCO, which learned people from far more images. Test-time augmentation was also considered for the labeller, but Ultralytics does not support it for YOLO26 and falls back to plain prediction.
- Instead of: also narrowing the operator rule, hand-checking the 1,014 borderline people, copy-paste augmentation, a lower person threshold, or training on Peru Construction. These stay available for a later run.
- Date: 2026-10-30.
- Agreed by: pending.

### O8 PPE model
- Decision: pending. Chosen in S1-8 from accuracy (S2-1) and Pi speed.
- Candidates: Vinayakmane47 PPE_detection_YOLO (MIT), keremberke yolov8n-hard-hat (no licence stated), SH17 weights (CC BY-NC-SA 4.0).

### Hardware order (S0-5)
- Parts: pending.
- Ordered on: pending.
- Expected delivery: pending.
