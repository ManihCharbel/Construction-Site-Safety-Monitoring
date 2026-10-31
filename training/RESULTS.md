# Detector results

## S1-2: spot check of the pseudo-labelled training set (2026-10-30)

200 random images from `train_set_v1`, spread evenly over the three source datasets, checked by eye with every box drawn (`spot_check.py`). Missed: people or machines with no box, out of the objects really there. Invented: boxes on nothing or with the wrong class.

| Source | Images | Boxes | Missed | Invented | Miss rate | Invent rate |
| --- | --- | --- | --- | --- | --- | --- |
| construction_ppe | 67 | 148 | 0 | 7 | 0.0% | 4.7% |
| construction_workers | 67 | 253 | 6 | 4 | 2.4% | 1.6% |
| cs_detection | 66 | 109 | 6 | 0 | 5.2% | 0.0% |
| all | 200 | 510 | 12 | 11 | 2.3% | 2.2% |

Every rate is within the 10% limit (`pseudo_label.spot_check_max_rate`), so the pseudo-label thresholds stay as they are. What was kept and removed when the datasets were cleaned is in `docs/data-cleaning/README.md`.

## S1-5 and S1-10: fine-tuned YOLO26n against two baselines (2026-10-30, v2 on 2026-10-31)

Two runs from `notebooks/pseudo_label_and_finetune.ipynb` on Kaggle (T4):

- `yolo26n_v1`, trained on `train_set_v1`.
- `yolo26n_v2`, trained on `train_set_v2` to improve person recall (`docs/decisions.md`, "Detector v2"). It changes three things:
  - people are labelled at 1280 px instead of 640, which adds 618 person boxes to the train split (6,836 instead of 6,218) and 125 to valid (2,405);
  - the 2,385 train images with a person are listed twice;
  - training starts at lr 0.001 instead of 0.01.

  The machine labels are the same as v1's.

Every detector is scored by `evaluate_detector.py` with the same rules: operating confidence 0.25 (`detector.confidence`), IoU 0.5, 640 px input unless noted. The YOLO26m machine teacher (`yolo26m_cs_v1`, from `notebooks/train_teacher.ipynb`) has no person class and is listed for reference. Size buckets are box area at the detector input: small under 32 x 32 px, medium up to 96 x 96 px, large above. The charts of everything below are in `docs/results/`.

### CS_Detection clean test split: machines

1,584 hand-labelled machine boxes. The split labels no people, so person boxes are not scored here.

| Detector | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 |
| --- | --- | --- | --- | --- | --- |
| YOLO26m teacher | 0.871 | 0.928 | 0.898 | 0.938 | 0.787 |
| Fine-tuned YOLO26n v1 | 0.859 | 0.919 | 0.888 | 0.929 | 0.767 |
| Fine-tuned YOLO26n v2 | 0.825 | 0.913 | 0.867 | 0.916 | 0.742 |
| Stock COCO YOLO26n (`truck` only) | 0.213 | 0.791 | 0.336 | 0.646 | 0.359 |
| YOLOE-26n zero-shot | 0.161 | 0.128 | 0.143 | 0.084 | 0.052 |

- Both fine-tuned nano models are within about 2 points of the medium teacher whose machine boxes they learned from.
- v2 keeps v1's machine recall (0.913 against 0.919). Its precision is lower: it draws 307 false boxes against 239, and more than half of the extra ones are on dump trucks and wheel loaders.
- Stock COCO has only `truck` among our machine classes, so its row scores that one class and is not comparable with the others.
- YOLOE-26n calls most machines `truck` (745 false `truck` boxes). It finds excavators (recall 0.412) and tower cranes (0.600); every other machine class is at 0.071 or below.
- The test split comes from the same dataset as the training images, so this is a score on familiar views, not on a new site.

Per class, at 640 px (boxes in brackets):

| Class | Recall v1 | Recall v2 | AP@0.5 v1 | AP@0.5 v2 | False boxes v1 | False boxes v2 |
| --- | --- | --- | --- | --- | --- | --- |
| backhoe_loader (147) | 0.952 | 0.939 | 0.954 | 0.961 | 9 | 9 |
| cement_truck (112) | 0.973 | 0.964 | 0.990 | 0.967 | 12 | 17 |
| compactor (107) | 0.878 | 0.869 | 0.874 | 0.867 | 15 | 20 |
| dozer (102) | 0.951 | 0.922 | 0.978 | 0.947 | 10 | 15 |
| dump_truck (318) | 0.855 | 0.855 | 0.857 | 0.846 | 78 | 99 |
| excavator (255) | 0.953 | 0.941 | 0.966 | 0.960 | 29 | 33 |
| grader (126) | 0.984 | 0.984 | 0.979 | 0.996 | 7 | 11 |
| mobile_crane (93) | 0.871 | 0.882 | 0.907 | 0.905 | 12 | 11 |
| tower_crane (50) | 0.840 | 0.820 | 0.874 | 0.829 | 12 | 14 |
| truck (86) | 0.942 | 0.942 | 0.898 | 0.873 | 28 | 34 |
| wheel_loader (188) | 0.920 | 0.920 | 0.942 | 0.925 | 27 | 44 |

### Peru Construction: reported only

1,046 images at 3840 x 2160 from rooftop site cameras; 24,501 hand-labelled boxes, 21,151 of them people. Its numbers are reported but decide nothing: most of its workers are about 12 px tall at 640 px, outside our use case (`docs/decisions.md`, "Peru Construction reported, not used to decide").

| Detector | Input | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 | Recall, small boxes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Fine-tuned YOLO26n v1 | 640 | 0.359 | 0.032 | 0.059 | 0.062 | 0.020 | 0.015 |
| Fine-tuned YOLO26n v1 | 1280 | 0.247 | 0.093 | 0.135 | 0.069 | 0.027 | 0.081 |
| Fine-tuned YOLO26n v2 | 640 | 0.319 | 0.048 | 0.084 | 0.075 | 0.030 | 0.022 |
| Fine-tuned YOLO26n v2 | 1280 | 0.284 | 0.089 | 0.136 | 0.062 | 0.023 | 0.081 |
| Stock COCO YOLO26n | 640 | 0.510 | 0.009 | 0.018 | 0.013 | 0.003 | 0.008 |
| YOLOE-26n zero-shot | 640 | 0.495 | 0.034 | 0.063 | 0.058 | 0.018 | 0.008 |
| YOLO26m teacher (machines only, 3,506 boxes) | 640 | 0.437 | 0.252 | 0.320 | 0.074 | 0.029 | 0.000 |
| YOLO26m teacher (machines only, 3,506 boxes) | 1280 | 0.462 | 0.285 | 0.353 | 0.090 | 0.039 | 0.000 |

Person recall on Peru:

| Detector | Input | All | Small | Medium |
| --- | --- | --- | --- | --- |
| Fine-tuned YOLO26n v1 | 640 | 0.017 | 0.016 | 0.163 |
| Fine-tuned YOLO26n v2 | 640 | 0.023 | 0.022 | 0.083 |
| Stock COCO YOLO26n | 640 | 0.009 | 0.008 | 0.102 |
| YOLOE-26n zero-shot | 640 | 0.010 | 0.008 | 0.201 |
| Fine-tuned YOLO26n v1 | 1280 | 0.093 | 0.081 | 0.240 |
| Fine-tuned YOLO26n v2 | 1280 | 0.089 | 0.081 | 0.188 |

What Peru shows:

- About 99% of its people are small boxes at 640 px. No detector finds them; doubling the input to 1280 px lifts the fine-tuned models to about 0.09.
- No detector, the teacher included, found any of its 264 dump trucks or 278 trucks. The labels are correct (checked by eye); the trucks are seen almost from straight above, unlike any training image.
- Tower cranes: teacher 0.328 at 640 px, fine-tuned v2 0.257, YOLOE-26n 0.224.
- At 1280 px v1 drew 673 false `mobile_crane` boxes, 292 of them on tower cranes; v2 drew 197. Mobile cranes get a danger zone, so a camera that sees a tower crane could raise false alerts.

### Test-video frames: S1-5 person check and S1-10

130 frames from the eight `tune` clips in `eval/footage_index.csv`, one frame every 2 s (`video_check.py`), with every detector run at 640 px and confidence 0.25. The people (113) and machines (174) really in each frame were counted once, and every detector was scored against that same count (`spot_check.py`; sheets in Drive `video_check_v2/review/`).

Review rules, the same for every detector:

- A box with the wrong class counts as one object missed and one box wrong.
- One box over two people counts as both found.
- People too hidden to judge (the signalman in 3 frames, a person seen through the studs, legs at the frame edge in 2 frames, a drywall carrier behind a board) count as neither missed nor found.
- Machines partly hidden behind other machines, an excavator hanging from a crane and a flatbed truck count as machines.

The sets were named after their detectors during the review, so it was not blind as S1-5 asks.

People, 113:

| Detector | Found | Missed | Boxes wrong |
| --- | --- | --- | --- |
| Fine-tuned YOLO26n v1 | 76 | 37 (32.7%) | 13 of 87 |
| Fine-tuned YOLO26n v2 | 94 | 19 (16.8%) | 19 of 111 |
| Stock COCO YOLO26n | 86 | 27 (23.9%) | 14 of 100 |
| YOLOE-26n zero-shot | 99 | 14 (12.4%) | 24 of 123 |

Machines, 174:

| Detector | Missed | Boxes wrong |
| --- | --- | --- |
| Fine-tuned YOLO26n v1 | 65 (37.4%) | 24 of 133 |
| Fine-tuned YOLO26n v2 | 70 (40.2%) | 33 of 137 |
| Stock COCO YOLO26n (`truck` only) | 141 (81.0%) | 45 of 78 |
| YOLOE-26n zero-shot | 148 (85.1%) | 84 of 110 |

- **S1-5: passed by v2.** It misses fewer people than stock COCO YOLO26n (19 against 27 of 113). The run with people labelled at 1280 px and repeated finds 18 more people than v1.
- **YOLOE-26n finds the most people (14 missed) but almost no machines.** It names most of them `truck` or `excavator` whatever they are, and calls the mobile crane an excavator. It could serve as an extra person labeller for a later training set; it cannot be the node detector (D2, D3).
- **Where the fine-tuned models miss machines:**
  - trucks partly hidden behind other machines;
  - the excavator hanging from a crane;
  - the flatbed truck;
  - excavators seen from the front or back. v2 calls them `cement_truck`, `backhoe_loader` or `wheel_loader` in about ten frames, and draws a second box in another class on the same machine.

  A machine with the wrong class still gets a danger zone, so these misses overstate the zones lost.

### Size and speed

Measured with `benchmark_detectors.py`: parameters and GFLOPs that run on each frame at 640 px, and the median PyTorch inference step on a 12th Gen Intel Core i7-1255U laptop with 4 threads over 120 frames. The laptop time ranks the detectors; the Pi's time comes in S1-6 and S1-9. YOLOE-26n is the published `yoloe-26n-seg.pt` with its mask head; its text prompts are fused into its head and its prompt encoders, which run once when the classes are set, are not counted.

| Detector | Parameters | GFLOPs | Weights file | Laptop CPU per frame |
| --- | --- | --- | --- | --- |
| Fine-tuned YOLO26n v1 | 2.54 M | 6.1 | 5.5 MB | 51 ms |
| Fine-tuned YOLO26n v2 | 2.54 M | 6.1 | 5.5 MB | 54 ms |
| Stock COCO YOLO26n | 2.57 M | 6.2 | 5.5 MB | 63 ms |
| YOLOE-26n zero-shot | 3.09 M | 10.4 | 11.7 MB | 81 ms |

The three YOLO26n models have the same network, so their time differences are run-to-run noise on the laptop.

### Still to add

- S1-2 spot check of `train_set_v2`: its person labels were remade at 1280 px, so the spot check above covers v1's labels only.
- Pi times: the detector in S1-6 and S1-9, YOLOE-26n in S1-10.
