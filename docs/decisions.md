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

### Pi 5 deployment memory

The team is implementing on the available Raspberry Pi 5 with 4 GB RAM.
Use this board for the one-hour hardware acceptance run. The original v2.3
architecture lists 8 GB. See [Pi setup](pi-setup.md) for the measurements.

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
- Why: Peru does not look like our use case, so its scores cannot judge our system; they are reported so the reader sees how the detectors do on far, high views and why that case is out of scope. Its cameras are 4K PTZ cameras on top of tall buildings, looking down over a whole block. At the node's 640 px input, 99% of its people are smaller than 32 by 32 px and the median height is about 12 px: a worker is a few dots. Even in Peru's own 4K frames that is about 70 px, below the 80 px a worker must reach before the node judges their PPE at all (`quality_gate.min_box_height_px`). So Peru mostly tests workers our system is designed to ignore. The scoring runs show it. Person recall at 640 px was 0.023 for the fine-tuned YOLO26n, 0.009 for stock COCO YOLO26n and 0.010 for YOLOE-26n; at 1280 px the fine-tuned model still found only 0.089. Its trucks are seen almost from straight above: no model, including the YOLO26m teacher, found any of its 264 dump trucks or 278 trucks, although the labels are correct (checked by eye). With every detector near zero, Peru cannot tell a good detector from a bad one, and the S1-5 rule "person recall on Peru at least as good as stock" would pass or fail by noise. Our cameras are mounted lower, cover a smaller area and look at workers close enough to see a helmet; the `tune` videos are much closer to that.
- What we lose: a hand-labeled person test that can judge our case. Peru is still the only hand-labeled set with person boxes, but its people are out of scope; the video check gives miss and invent rates from a reviewer's counts on about 140 frames, not mAP. Machine scores come from one dataset, whose test split resembles its training split.
- Instead of: Peru as the main detector test and S1-5 person check (D25 as first written); dropping Peru entirely, which would hide the numbers; and moving Peru cameras into training if far workers were missed (also D25).
- Date: 2026-10-30.
- Agreed by: pending.

### Detector run yolo26n_v1: people labelled at 1280 px, person images repeated, gentle fine-tune (proposed)
- Decision: the node detector run (`yolo26n_v1` on `train_set_v1`) is tuned for person recall in three ways. The COCO labeller (`yolo26x`) reads images at 1280 px (`pseudo_label.input_size`). Every train image with a person is listed twice (`oversample` in `training/configs/training_set.yaml`); valid is not repeated. Training uses MuSGD, which Ultralytics' automatic optimizer chooses, but starts at lr 0.001 instead of its 0.01 (`training/configs/yolo26n_v1.yaml`).
- Why: person recall is the detector's job for the PPE and danger-zone rules (D4). Workers who crouch, bend, stand half hidden in a group or in shadow are the hardest to detect, and three things hold their recall back: a labeller at 640 px can leave such workers unlabelled, so they are learned as background; only 26% of the train images (2,385 of 9,004) show a person; and lr 0.01 on every layer for 120 epochs moves the weights far from COCO, which learned people from far more images. Test-time augmentation was also considered for the labeller, but Ultralytics does not support it for YOLO26 and falls back to plain prediction.
- Result (`training/RESULTS.md`): recall 0.913 and mAP@0.5 0.916 on the CS_Detection test split; 85 of the 103 people on the 130 tune frames against stock COCO YOLO26n's 80, so S1-5 passes.
- Instead of: also narrowing the operator rule, hand-checking the 1,039 borderline people, copy-paste augmentation, a lower person threshold, or training on Peru Construction.
- Date: 2026-10-31.
- Agreed by: pending.

### Detector run yoloe26n: zero-shot's people and the fine-tuned machines in one model (chosen)
- Decision: fine-tune YOLOE-26n on `train_set_v1` with the fine-tuned YOLO26n's settings, starting from YOLOE-26n's weights instead of COCO YOLO26n and freezing the backbone (layers 0 to 10; `training/notebooks/finetune_yoloe.ipynb`). YOLOE's class head scores boxes against embeddings of class names, so our 12 names are embedded once with its text encoder, using the zero-shot baseline's prompts, and folded into its head (`training/yoloe_start.py`); training then moves those weights like any other. The training set, its labels and the augmentation are unchanged.
- Why: on the 130 tune frames YOLOE-26n zero-shot found 93% of the people against the fine-tuned YOLO26n's 83%, but only 18% of the machines by their right class against 71%. Running both on every frame would combine their strengths but more than double the node's detector cost: 108 ms per frame on the laptop instead of 46, 5.63 M parameters instead of 2.54, 17.2 MB of weights instead of 5.5, and two full-frame models where the architecture runs one (D2, D3). Fine-tuned, YOLOE-26n is the YOLO26n network (2.54 M parameters, 6.1 GFLOPs at 640), so the node's cost does not change. Its pretraining learned people from far more images than COCO; the frozen backbone keeps the features it learned people from while the neck and head learn our machines. The licence stays AGPL-3.0 (O1 still open).
- Steps: `yoloe26n_v1` at lr 0.001 (`training/configs/yoloe26n_v1.yaml`) kept YOLOE's people but found fewer machines than the fine-tuned YOLO26n (recall 0.879 against 0.913 on the CS_Detection test split); with the backbone frozen only the neck and head learn our machines. `yoloe26n_v2` (2026-11-14) raises the rate to 0.003 and changes nothing else (`training/configs/yoloe26n_v2.yaml`), so they can move further.
- Result (`training/RESULTS.md`): `yoloe26n_v2` has precision 0.836 and recall 0.895 on the CS_Detection test split (fine-tuned YOLO26n 0.825 and 0.913). On the 130 tune frames it finds 91 of the 103 people (fine-tuned YOLO26n 85) and 48 of the 52 fully visible ones (42), with 31 wrong person boxes (18), and 84 of the 126 machines by their right class (89).
- How it is judged: against the fine-tuned YOLO26n and YOLOE-26n zero-shot, on the CS_Detection test split (machines) and the 130 hand-labelled tune frames (people and machines). The held-out site is not used.
- Chosen (2026-11-18): `yoloe26n_v2` is the node detector. It is exported to NCNN and ONNX in S1-6 and quantized in S1-9 like any detector.
- Instead of: running YOLOE-26n zero-shot next to the fine-tuned YOLO26n (two full-frame models); YOLOE-26n as a second person labeller for a new training set; training every layer; starting the class weights at random.
- Date: 2026-11-13.
- Agreed by: A, B, C (2026-11-18).

### O8 PPE model: Construction-Hazard-Detection (CHD) yolo26n (proposed)
- Decision: the node's PPE model is the Construction-Hazard-Detection (CHD) yolo26n, run on the gated person crops. It replaces SH17 YOLOv9t, the front-runner in the laptop results of 2026-11-18. The node config (`configs/default.yaml`) is the proposed cascade S2: detector at 800 px, gate minimum 40 px, CHD confidence 0.25, vote 4 of 5, and a missing vest read as not wearing.
- Why: on the locked test set S2 is better than the colour rule (B1), SH17 on the whole frame (B2), zero-shot YOLOE-26n on the crops (B3) and zero-shot YOLOE-26s on the whole frame (B4): violations caught 229 against 237 for B2 (not different), PPE false alarms 95 against 254, 137 and 418. About 155 ms per frame with 8 workers on the Pi estimate, within the 200 ms budget. S2 was designed after the test set had been seen, so footage no system has seen would confirm it (`eval/docs/VERDICT.md`).
- Instead of: SH17 YOLOv9t on crops or the whole frame; Vinayakmane47 (YOLOv8l, too slow); keremberke (helmets only).
- Licence: AGPL-3.0, the same as YOLO26n (O1). Weights: `weights/baselines/chd_yihong1120/yolo26n.pt`, source https://github.com/yihong1120/Construction-Hazard-Detection.
- Agreed by: pending (A, B, C).

### Hardware order (S0-5)
- Parts: pending.
- Ordered on: pending.
- Expected delivery: pending.
