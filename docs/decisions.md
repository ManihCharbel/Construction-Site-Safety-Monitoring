# Decisions and timeline

The decision log (what was decided, why, what it replaced and who agreed) and, at the end, the
[timeline](#timeline) of how the project got here.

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
architecture lists 8 GB. See [Pi setup](guides/pi-setup.md) for the measurements.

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
- Result ([detector](02-detector.md)): recall 0.913 and mAP@0.5 0.916 on the CS_Detection test split; 85 of the 103 people on the 130 tune frames against stock COCO YOLO26n's 80, so S1-5 passes.
- Instead of: also narrowing the operator rule, hand-checking the 1,039 borderline people, copy-paste augmentation, a lower person threshold, or training on Peru Construction.
- Date: 2026-10-31.
- Agreed by: pending.

### Detector run yoloe26n: zero-shot's people and the fine-tuned machines in one model (chosen)
- Decision: fine-tune YOLOE-26n on `train_set_v1` with the fine-tuned YOLO26n's settings, starting from YOLOE-26n's weights instead of COCO YOLO26n and freezing the backbone (layers 0 to 10; `training/notebooks/finetune_yoloe.ipynb`). YOLOE's class head scores boxes against embeddings of class names, so our 12 names are embedded once with its text encoder, using the zero-shot baseline's prompts, and folded into its head (`training/yoloe_start.py`); training then moves those weights like any other. The training set, its labels and the augmentation are unchanged.
- Why: on the 130 tune frames YOLOE-26n zero-shot found 93% of the people against the fine-tuned YOLO26n's 83%, but only 18% of the machines by their right class against 71%. Running both on every frame would combine their strengths but more than double the node's detector cost: 108 ms per frame on the laptop instead of 46, 5.63 M parameters instead of 2.54, 17.2 MB of weights instead of 5.5, and two full-frame models where the architecture runs one (D2, D3). Fine-tuned, YOLOE-26n is the YOLO26n network (2.54 M parameters, 6.1 GFLOPs at 640), so the node's cost does not change. Its pretraining learned people from far more images than COCO; the frozen backbone keeps the features it learned people from while the neck and head learn our machines. The licence stays AGPL-3.0 (O1 still open).
- Steps: `yoloe26n_v1` at lr 0.001 (`training/configs/yoloe26n_v1.yaml`) kept YOLOE's people but found fewer machines than the fine-tuned YOLO26n (recall 0.879 against 0.913 on the CS_Detection test split); with the backbone frozen only the neck and head learn our machines. `yoloe26n_v2` (2026-11-14) raises the rate to 0.003 and changes nothing else (`training/configs/yoloe26n_v2.yaml`), so they can move further.
- Result ([detector](02-detector.md)): `yoloe26n_v2` has precision 0.836 and recall 0.895 on the CS_Detection test split (fine-tuned YOLO26n 0.825 and 0.913). On the 130 tune frames it finds 91 of the 103 people (fine-tuned YOLO26n 85) and 48 of the 52 fully visible ones (42), with 31 wrong person boxes (18), and 84 of the 126 machines by their right class (89).
- How it is judged: against the fine-tuned YOLO26n and YOLOE-26n zero-shot, on the CS_Detection test split (machines) and the 130 hand-labelled tune frames (people and machines). The held-out site is not used.
- Chosen (2026-11-18): `yoloe26n_v2` is the node detector. It is exported to NCNN and ONNX in S1-6 and quantized in S1-9 like any detector.
- Instead of: running YOLOE-26n zero-shot next to the fine-tuned YOLO26n (two full-frame models); YOLOE-26n as a second person labeller for a new training set; training every layer; starting the class weights at random.
- Date: 2026-11-13.
- Agreed by: A, B, C (2026-11-18).

### O8 PPE model: Construction-Hazard-Detection (CHD) yolo26n (proposed)
- Decision: the node's PPE model is the Construction-Hazard-Detection (CHD) yolo26n, run on the gated person crops. It replaces SH17 YOLOv9t, the front-runner in the laptop results of 2026-11-18. The node config (`configs/default.yaml`) is the proposed cascade S2: detector at 800 px, gate minimum 40 px, CHD confidence 0.25, vote 4 of 5, and a missing vest read as not wearing.
- Why: on 1,846 still images of a public PPE dataset S2 catches 80% of missing helmets and vests with false alarms on 4.8% of worn items, against 55% and 6.7% for the colour rule (B1), 59% and 20% for zero-shot YOLOE-26n on the crops (B3) and 53% and 18% for zero-shot YOLOE-26s on the whole frame (B4) ([system against baselines](04-system-vs-baselines.md)); every difference is significant (paired tests, Holm-corrected). About 155 ms per frame with 8 workers on the Pi estimate, within the 200 ms budget. S2 was fixed before the image benchmark ran.
- Instead of: SH17 YOLOv9t on crops or the whole frame; Vinayakmane47 (YOLOv8l, too slow); keremberke (helmets only).
- Licence: AGPL-3.0, the same as YOLO26n (O1). Weights: `weights/baselines/chd_yihong1120/yolo26n.pt`, source https://github.com/yihong1120/Construction-Hazard-Detection.
- Agreed by: pending (A, B, C).

### Hardware order (S0-5)
- Parts: pending.
- Ordered on: pending.
- Expected delivery: pending.

## Timeline

The project's decisions, oldest first: what we decided, why, and where the evidence is. Commit hashes point to the change in git.

Members are named by their plan letters (A, B, C), as in [the plan](PLAN.md).

### 25 to 26 October: the starting point

- **Architecture fixed.** The design is set in [the architecture document](architecture/Safety_Monitoring_Architecture_v2.3.docx) (decisions D1 to D24):
  - one YOLO26n detector finds people and machines;
  - an off-the-shelf PPE model checks helmets and vests on full-resolution crops of each person;
  - geometry rules check zones around active machines;
  - everything runs offline on Raspberry Pi 5 nodes;
  - the safety officer gets events on a phone over local Wi-Fi.
- **Plan and repository** (`cd31c0b`). The skeleton went in with the task plan, the team rules (`AGENTS.md`, `CONTRIBUTING.md`) and CI.
  - Why: three people work in parallel for a month, so the shared types, rules and review steps had to exist before any feature work.

### 27 October: shared types, baselines and test data

- **Shared event types first** (`446eb80`). Every stage reads and writes the types in `edge_camera/schema.py`, and the event message is fixed in [the event message](event-message.md).
  - Why: the node, the hub and the evaluation can then be built separately and still fit together.
- **Two-step test-video collection** (`caaaab7`). 1 or 2 clips came first so the laptop pipeline had input; the full set comes later. The first test event uses `no_helmet` as a stand-in, so the event message never has to change.
- **A zero-shot baseline: YOLOE-26n** (`2992f1f`, the log above).
  - What: YOLOE-26n with our class names as text prompts, scored next to stock YOLO26n.
  - Why: no public model had people plus separate machine types, a usable licence and a Pi-sized network. A second baseline shows whether fine-tuning is worth the work.
- **First data plan** (`9b77622`, D25 proposed). Train on CS_Detection only. Test on Peru Construction and Construction Site Safety, both hand-labelled.
  - Why: a one-month course project cannot draw boxes on hundreds of frames, and those two datasets were already labelled.
- **People added to CS_Detection by pseudo-labelling** (`5922054`, S1-1).
  - What: CS_Detection labels only machines, so a large COCO YOLO adds person boxes. Boxes mostly inside a machine are dropped, since those are the operators. Borderline boxes go to a list for review.
  - Why: unlabelled people in training photos would teach the detector that workers are background.

### 28 to 29 October: cleaning the data and building the pipeline

- **CS_Detection had to be cleaned before any training** (`f239d81`, `9ec67d4`).
  - What we found: the Roboflow export has 75,112 files but only 12,234 distinct photos. Most training photos have 9 copies: edited before upload, then tilted, turned and mirrored by the export. The same shot also appears across splits.
  - What we did: kept one good copy per photo, recovered the original orientation by comparing copies, and removed 1,907 photos with a recorded reason. This left 10,327 photos.
  - Why: rule 5 (train on originals only), and so the test split never repeats a training photo.
  - Evidence: [training data](01-training-data.md) lists every photo kept and removed, with example sheets.
- **Pipeline built** (`2da875b`). Notebooks train a YOLO26m machine teacher, pseudo-label, fine-tune YOLO26n and score every detector by the same rules (`training/evaluate_detector.py`).
  - Decision, proposed for S1-4: keep `truck` and `cement_truck` as classes. Dropping them would teach the model that trucks are background.
  - Decision: leave out Construction_workers images with empty label files until someone checks them for unlabelled workers.
- **People need their own datasets** (`cbf4bb6`, `f2a09c0`, `d777f1c`, `432aa67`).
  - Why: CS_Detection shows machines and very few people.
  - What changed: the detector now trains on three datasets.
    - CS_Detection: machines.
    - Construction_workers: workers at site distance.
    - Construction-PPE: workers up close, about a quarter without a helmet.
  - Construction-PPE was cleaned the same way as CS_Detection: 260 tilted copies and 105 near-duplicates were among the 390 removed. It was also checked against the test sets, and none matched.
  - The person pseudo-labeller learned to add only the workers a dataset forgot, without boxing labelled ones twice.
  - Construction Site Safety was dropped. The PPE model choice is scored on Construction-PPE's helmet and vest labels instead, which is fair because the PPE model is never trained (D9).
  - The licence rule in `AGENTS.md` (training data CC BY 4.0 only) was removed, because Construction-PPE is AGPL-3.0.
  - Peru stayed the main detector test, since it comes from fixed site cameras.

### 30 to 31 October: training, first results and what they changed

- **Kaggle instead of Colab** (`04d9cac`, `9bedef8`). Colab's free GPU quota ran out. The notebooks now run on Kaggle too, and one notebook pseudo-labels and fine-tunes in a single run that fits Kaggle's 12-hour limit.
- **Teacher trained and scored.** YOLO26m on CS_Detection: mAP@0.5 0.938 and recall 0.928 on the CS_Detection test split. On Peru it reached a machine recall of only 0.252, mostly from tower cranes.
- **Peru's `truck_crane` boxes ignored** (`27e76a2`). Drawn samples showed most of them are concrete pump booms or crane parts, not mobile cranes, so they are no longer scored as mobile cranes.
- **Polygon labels fixed** (`ac5f2e6`). Construction_workers is a segmentation export, and 485 training files mixed its polygons with box labels. The training library reads such a file as all polygons, which corrupts the boxes. Polygons are now written as boxes.
- **S1-2 spot check passed.** 200 random training images from the first labelling pass (people labelled at 640 px), checked by eye with every box drawn (`training/spot_check.py`):
  - 2.3% of the objects had no box, and 2.2% of the boxes were wrong;
  - both are under the 10% limit, so the pseudo-label thresholds stay;
  - details are in [detector](02-detector.md).
- **Fine-tuned YOLO26n trained for person recall** (`yolo26n_v1`, the log above).
  - What: people labelled at 1280 px instead of 640, photos with a person listed twice, and a learning rate ten times lower than Ultralytics' automatic choice.
  - Why: crouching, half-hidden and far workers are the hardest to find, and a labeller at 640 px can leave them unlabelled, which teaches the detector they are background.
  - Result: on the CS_Detection test split it comes within about 2 points of the teacher: mAP@0.5 0.916, recall 0.913. The zero-shot YOLOE-26n reached 0.084, and stock YOLO26n has no machine classes. Tables are in [detector](02-detector.md).
- **Peru reported, not used to decide** (the log above). Every detector, the teacher included, scored near zero on Peru.
  - Why: its cameras sit on top of tall buildings. At 640 px most workers are about 12 px tall, too small for any detector and below the 80 px our system needs before it judges a worker's PPE at all. Its trucks are seen almost from straight above. We checked the labels, and they are correct.
  - Decision: Peru's numbers stay in the report, so the reader can see this case and why it is out of scope, but no pass or fail rule uses them.
  - What replaced Peru as the person test: the S1-5 person check moved to frames from the test videos. They are reviewed by eye without knowing which model drew which boxes (`training/video_check.py --only person`).
  - INT8 (S1-9) is now judged by how many of FP32's person boxes it keeps on those frames. **This is proposed and needs team agreement.**
- **Test videos chosen** (`eval/footage_index.csv`).
  - The 24 files held only 15 different clips. Duplicates were found by comparing frames and listed once.
  - The Foundation clips are held out for the final score (S5) and nobody looks at them while tuning. The Korea and CE1 clips are used for tuning.
  - A 109-minute personal vlog was left out, because it shows a talking head rather than a site camera.
  - The licences are confirmed by the team. The URLs and licences still have to be entered in the index.
- **Evidence made public** ([training data](01-training-data.md)). Every kept and removed photo of both cleaned datasets is listed by name, with example sheets per removal reason, so anyone can check the cleaning against the published datasets.
- **Charts for the report** (`training/plot_results.py`). The charts compare all detectors on both test sets. They will be drawn once the run's result files are downloaded from Kaggle.

### November: the tune frames labelled by hand, and one model for people and machines

- **The 130 tune frames labelled by hand.** Every person and machine on the 130 frames from the `tune` clips was boxed in Label Studio: 103 people and 140 machines. Every detector is now scored against those boxes ([detector](02-detector.md)).
  - S1-5 passed: the fine-tuned YOLO26n finds 85 of the 103 people, stock COCO YOLO26n 80.
- **Fine-tuned YOLOE-26n** (13 to 14 November, [decision](#detector-run-yoloe26n-zero-shots-people-and-the-fine-tuned-machines-in-one-model-chosen)).
  - Why: YOLOE-26n zero-shot found 93% of the people but 18% of the machines by their right class; the fine-tuned YOLO26n found 83% and 71%. Running both on every frame would take 108 ms per frame on the laptop instead of 46, and 17.2 MB of weights instead of 5.5, with two full-frame models where the architecture runs one (D2, D3).
  - What: YOLOE-26n fine-tuned on our classes with its backbone frozen, which keeps the YOLO26n network and cost. A first run at learning rate 0.001 found too few machines (recall 0.879 on the CS_Detection test split); the second, at 0.003, reached 0.895 and finds 91 of the 103 people on the tune frames.
  - Compared with the public construction detectors on the same frames: it finds the most people; only SiteSense, a large YOLO26-L model with no person class, finds more machines by their type.
- **PPE candidates measured on the laptop** (18 November, S0-8 and S2-1, [helmet and vest check](03-ppe-check.md)).
  - What the downloads are: Vinayakmane47's published model is a YOLOv8l (43.6 M parameters); keremberke is a YOLOv8n that detects helmets only; SH17 publishes YOLOv8, v9 and v10 weights in several sizes, with `head` and `helmet` classes but no "no vest" class.
  - Speed: a batch of 8 crops at 256 px takes 1.4 s with the YOLOv8l and 84 to 116 ms with the nano models.
  - Accuracy on Construction-PPE worker crops, scored with the node's own rule (`edge_camera/ppe.py`): SH17 YOLOv9t reaches F1 0.78 on helmets and 0.76 on vests on the test split, like the YOLOv8l at about 1/17 of the time. keremberke flags only 28% of the workers without a helmet.
  - Rule change: SH17 boxes helmeted heads as heads and often finds the helmet weakly, so even a weak helmet or vest box now blocks an alarm that rests on something missing (`ppe.weak_box_confidence`, chosen on the train and valid photos).

### Still open

- S1-4: whether `truck` and `cement_truck` stay as classes. The training set keeps them, but `configs/default.yaml` lists only the 10 classes the node acts on.
- Construction-PPE: 46 kept photos may be turned sideways. They need a look on the review page.
- D25 and the Peru decision: proposed, and still need the whole team's agreement.
