# The helmet and vest check

## Summary

- **Tri-state answers.** For every worker and item the node answers
  wearing, not wearing or can't tell, and only "not wearing" can raise an alarm. A quality gate
  drops workers too small, too hidden or too unsure to judge, and the PPE model runs on
  full-resolution crops of each worker instead of the shrunken frame.
- **Screened six public PPE models** on 1,708 hand-labelled workers with the node's own crop and
  rule, and timed each on a CPU, before choosing one.
- **The chosen model, Construction-Hazard-Detection (CHD) YOLO26n:** on 200
  Construction-PPE validation images it flagged **109 of 168 missing helmets at 99% precision**
  and **104 of 126 missing vests at 85% precision**.
- **In the whole system:** on 1,846 public images the node's configuration
  catches 80% of missing helmets and vests, with false alarms on 4.8% of worn items, significantly
  better than the colour rule, two zero-shot detectors and TinyCLIP ([system against baselines](04-system-vs-baselines.md)).
- **Speed:** nano PPE models take 84 to 116 ms for a batch of 8 crops on the laptop,
  against 1,422 ms for the large YOLOv8l. The Pi 5 estimate is about 155 ms per frame with 8 workers,
  within the 200 ms that 5 frames per second allows.

## How the check works

| Step | What it does | Setting in `configs/default.yaml` |
| --- | --- | --- |
| Quality gate (`edge_camera/gate.py`) | Drops boxes that are too small, mostly hidden, unsure or without the head in view; at most 8 crops per frame | `quality_gate.*` |
| Crops (`edge_camera/pipeline.py`) | Cuts each worker from the full-resolution frame, padded by 15%, resized to 256 px | `ppe.crop_padding`, `ppe.crop_size` |
| PPE model (`edge_camera/ppe_model.py`) | CHD YOLO26n on all crops in one batch | `ppe.model` |
| Tri-state rule (`edge_camera/ppe.py`) | Reads the helmet in the head region and the vest in the torso region: wearing, not wearing or can't tell. Even a weak helmet or vest box (confidence 0.1) blocks an alarm that rests on something missing | `ppe.min_box_confidence`, `ppe.weak_box_confidence` |
| Persistence vote (`edge_camera/vote.py`) | A violation must be seen at the same place in 4 of the last 5 checks; hidden and can't-tell checks cast no vote; no worker IDs | `vote.window_checks`, `vote.required_flags` |

The node's configuration (S2) runs the detector at 800 px, the gate at 40 px, CHD at confidence
0.25, the vote at 4 of 5, and reads a person with no vest box as not wearing a vest.

![Worker crops of Construction-PPE with the helmet and vest truth used to score the PPE candidates](samples/08_ppe_candidate_crops.png)

## The chosen model: CHD

[Construction-Hazard-Detection](https://github.com/yihong1120/Construction-Hazard-Detection)
YOLO26n, AGPL-3.0, the same licence as the detector. It is used as published: the project trains
no PPE model (D9). Recorded as O8 in [decisions](decisions.md).

On 200 validation images of the [November 2026 Ultralytics Construction-PPE release](https://docs.ultralytics.com/datasets/detect/construction-ppe/),
with a fresh export and the node's rule, on hand-labelled worker crops:

| Item | Missing items flagged | Precision |
| --- | --- | --- |
| Helmet | 109 of 168 | 99% |
| Vest | 104 of 126 | 85% |

## Screening the candidates (S0-8, S2-1)

**Data.** Construction-PPE (Ultralytics, AGPL-3.0), only the 1,026 photos kept by the cleaning.
Each hand-labelled `Person` box is a worker; a `helmet` or `no_helmet` box inside it gives the
helmet truth, a `vest` or `none` box the vest truth. 26 workers below the gate's 80 px were
skipped; 1,708 remain. None of the candidates was trained on these photos. Scored by
`eval/ppe_candidates.py` (sources and class maps in `eval/ppe_candidates.yaml`), crops padded by
15%, 256 px, PPE boxes from confidence 0.5. "Not wearing" is the alarm class; can't tell counts as
a miss, never as a false alarm.

Test split (100 photos):

| Candidate | Item | Workers (not wearing) | Precision | Recall | F1 | Can't tell | Wearing confirmed |
|---|---|---|---|---|---|---|---|
| Vinayakmane47 (YOLOv8l) | helmet | 147 (36) | 100% | 67% | 0.80 | 12% | 94% |
| Vinayakmane47 (YOLOv8l) | vest | 148 (42) | 87% | 62% | 0.72 | 21% | 82% |
| keremberke (YOLOv8n) | helmet | 147 (36) | 100% | 28% | 0.43 | 22% | 91% |
| SH17 YOLOv9t | helmet | 147 (36) | 70% | 86% | 0.78 | 33% | 49% |
| SH17 YOLOv9t | vest, missing = not wearing | 148 (42) | 62% | 100% | 0.76 | 20% | 48% |
| SH17 YOLOv10n | helmet | 147 (36) | 59% | 92% | 0.72 | 20% | 55% |
| SH17 YOLOv10n | vest, missing = not wearing | 148 (42) | 58% | 95% | 0.72 | 16% | 52% |
| SH17 YOLOv8n | helmet | 147 (36) | 70% | 86% | 0.78 | 27% | 58% |
| SH17 YOLOv8n | vest, missing = not wearing | 148 (42) | 58% | 98% | 0.73 | 18% | 47% |
| SH17 YOLOv8s | helmet | 147 (36) | 79% | 83% | 0.81 | 29% | 59% |
| SH17 YOLOv8s | vest, missing = not wearing | 148 (42) | 48% | 98% | 0.64 | 15% | 38% |

All kept photos (train, valid and test):

| Candidate | Item | Workers (not wearing) | Precision | Recall | F1 | Can't tell | Wearing confirmed |
|---|---|---|---|---|---|---|---|
| Vinayakmane47 (YOLOv8l) | helmet | 1,463 (415) | 95% | 45% | 0.61 | 19% | 92% |
| Vinayakmane47 (YOLOv8l) | vest | 1,454 (503) | 83% | 66% | 0.74 | 17% | 82% |
| keremberke (YOLOv8n) | helmet | 1,463 (415) | 97% | 23% | 0.38 | 28% | 87% |
| SH17 YOLOv9t | helmet | 1,463 (415) | 72% | 84% | 0.78 | 27% | 56% |
| SH17 YOLOv9t | vest, missing = not wearing | 1,454 (503) | 68% | 96% | 0.80 | 21% | 45% |
| SH17 YOLOv10n | helmet | 1,463 (415) | 67% | 85% | 0.75 | 22% | 57% |
| SH17 YOLOv10n | vest, missing = not wearing | 1,454 (503) | 68% | 95% | 0.79 | 17% | 54% |
| SH17 YOLOv8n | helmet | 1,463 (415) | 71% | 84% | 0.77 | 27% | 54% |
| SH17 YOLOv8n | vest, missing = not wearing | 1,454 (503) | 68% | 96% | 0.80 | 20% | 48% |
| SH17 YOLOv8s | helmet | 1,463 (415) | 71% | 85% | 0.78 | 22% | 61% |
| SH17 YOLOv8s | vest, missing = not wearing | 1,454 (503) | 59% | 96% | 0.73 | 14% | 45% |

SH17 has no "no vest" class: read as can't tell, a missing vest never raises an alarm (F1 0), so the
rows above read it as not wearing. keremberke detects helmets only. The weak-box setting
(`ppe.weak_box_confidence` 0.1) and `min_box_confidence` were chosen on the train and valid photos
only; the test split was scored once, afterwards.

Speed, `eval/benchmark_ppe.py`: each candidate exported to ONNX and timed in ONNX Runtime with 4
threads, median of 30 batches of 8 crops at 256 px, on a 12th Gen Intel Core i7-1255U laptop.

| Model | Parameters | Classes | Licence | ms per batch of 8 |
|---|---|---|---|---|
| Vinayakmane47 PPE_detection_YOLO (YOLOv8l) | 43.6 M | 10 | MIT | 1,422 |
| keremberke yolov8n-hard-hat | 3.0 M | 2 | not stated | 90 |
| SH17 YOLOv9t | 2.0 M | 17 | CC BY-NC-SA 4.0 | 84 |
| SH17 YOLOv10n | 2.7 M | 17 | CC BY-NC-SA 4.0 | 96 |
| SH17 YOLOv8n | 3.0 M | 17 | CC BY-NC-SA 4.0 | 116 |
| SH17 YOLOv8s | 11.1 M | 17 | CC BY-NC-SA 4.0 | 292 |

keremberke and SH17 YOLOv8n are the same network size; their 90 and 116 ms show the run-to-run
variation on the laptop. The YOLOv8l is about 17 times slower than a nano model, so it does not fit
the node. SH17 YOLOv9t was the front-runner of these laptop results (18 November 2026) until CHD
replaced it (O8).

## Missed helmets and vests, by cause

**Four causes on the development stills.** On development video stills before voting, the 800 px
detector, gate, CHD and rule flagged 18 of 50 missing helmets and 46 of 79 missing vests. The 32
helmet misses split evenly over four causes: 8 workers were not detected, 8 failed the gate, 8 had
a bare-head box below the rule's confidence, and 8 had no bare-head box in the head region. That
sample has only three labelled helmet wearers and no vest wearers, so it measures misses, not
false alarms.

**What S2 changed.** S2 moved three settings against these causes: the detector from 640 to
800 px (workers not detected), the quality gate from 80 to 40 px (workers failing the gate), and a
person the PPE model sees with no vest box now counts as not wearing a vest (no missing-item box,
vests only). The rule's confidence stayed at 0.25.

**S and S2's misses on the image benchmark, by the same causes.** Every labelled missing item of
the [image benchmark](04-system-vs-baselines.md) that the system did not call "not wearing"
(`python -m eval.image_benchmark misses --raw data/image_benchmark/raw.pkl`):

| Cause | S helmet | S vest | S2 helmet | S2 vest |
|---|---|---|---|---|
| Worker not detected | 109 | 36 | 110 | 33 |
| Worker failed the quality gate | 203 | 96 | 207 | 93 |
| Missing-item box below the rule's confidence | 100 | 94 | 90 | 28 |
| No missing-item box | 40 | 54 | 48 | 4 |
| Weak vest box blocked the alarm | 0 | 0 | 0 | 35 |
| Item read as worn | 30 | 54 | 31 | 46 |
| Worn and missing boxes both: can't tell | 4 | 4 | 9 | 8 |
| **Missed on judged workers** (the benchmark's count) | **174** | **206** | **178** | **121** |

- S2 misses 299 items on the workers it judges, against 380 for S. The whole drop is in vests:
  206 to 121. Helmet misses are 174 for S and 178 for S2, with each cause within 10 of S.
- The vest rule removed 50 "no missing-item box" misses and 66 "below confidence" misses; 35
  missing vests are now held back by a weak vest box (confidence 0.1 to 0.25).
- The first two rows are outside the benchmark's 1,492 items: they are labelled missing items on
  workers the system never judged, counted per label box. S2 has 443 of them, S 444. On these
  640 × 640 images the 800 px detector and the 40 px gate did not add judged workers.
- Of S2's 299 misses, 222 end as can't tell (147 helmets, 75 vests) and 77 are read as worn
  (31 helmets, 46 vests).

**When the officer has to step in.**

- **Every alert.** The officer confirms or dismisses each one from its photos and clip; S2 called
  4.8% of worn items "not wearing" on the image benchmark.
- **Workers the system does not judge.** No alert is raised for a worker who is not detected or
  fails the gate (443 labelled missing items here): far, small, hidden or turned-away workers are
  covered by the officer's own rounds.
- **Can't tell.** A worker the rule cannot judge raises nothing until a clearer view (222 of S2's
  misses). The dashboard does not list can't-tell workers, so a worker who stays unclear is never
  reported.
- **Read as worn.** 77 of S2's misses are read as wearing the item. The system gives no sign of
  these.

## Limits measured

- A worker the rule cannot judge is left as can't tell and raises nothing until a clearer view.
- Helmets worn over head coverings were not tested.

## Reproducing

```bash
python -m eval.ppe_candidates --dataset construction-ppe.zip --manifest <cleaning manifest.csv> --out data/ppe_candidates
python -m eval.benchmark_ppe --out data/ppe_benchmark
```

The candidate weights are in the shared Drive folder under `weights/ppe/`.

The whole-system comparison is reproduced as in [system against baselines](04-system-vs-baselines.md).
