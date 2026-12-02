# Detector results

<!-- reader-summary:start -->

## Summary

The detector results: the spot check of the pseudo-labels, the fine-tuned YOLO26n against two baselines (stock YOLO26n and zero-shot YOLOE-26n) on the CS_Detection test split and on Peru Construction, the person check on the 130 hand-labelled tune frames, the fine-tuned YOLOE-26n that finds both people and machines, and a comparison with public construction detectors. It also gives size and speed.

## Definitions

| Term | Meaning |
| --- | --- |
| Detector | A neural network that looks at an image and draws a box around every object it recognises (here people and construction machines), with a class name and a confidence. |
| Fine-tuning | Continuing the training of an already trained network on our own data, so it keeps what it knew and learns the new task. |
| Pseudo-labelling | Letting a strong model draw the boxes that a dataset is missing and using them as training labels, instead of drawing them by hand. |
| Spot check | Looking by eye at a random sample of images with their boxes drawn, to estimate how many boxes are missing or wrong. |
| YOLO | 'You only look once': a family of fast object-detection networks. The letter n (as in YOLO26n) means the smallest, 'nano', size. |
| YOLOE | A variant of YOLO that can find objects named in plain text (for example 'hard hat') without being trained on them. |
| Zero-shot | Using a model on a task without any training for it, only by describing what to find in words. |
| Baseline | A simpler or different system that ours is compared with, to show whether the extra work pays off. |
| CS_Detection | A public dataset of about 10,000 photos with 11 construction machine classes (Roboflow, CC BY 4.0). It labels almost no people. |
| Peru Construction | A public dataset of 4K photos from rooftop site cameras, hand-labelled. Its workers are tiny, so its scores are reported but decide nothing. |
| Tune clips | The videos used to tune and compare detectors. They are separate from the held-out videos. |
| Label Studio | A free tool for drawing and correcting boxes on images by hand. |
| Ground truth | The correct answers, written by a person who looked at the images or videos by hand (hand-labelled). Models are scored against them. |
| Bounding box | The rectangle around an object, given by its left, top, right and bottom pixel positions. Also just called a box. |
| Confidence | A number from 0 to 1 that a model gives each box. Boxes below a chosen threshold are ignored. |
| IoU | Intersection over union: how much two boxes overlap, from 0 (none) to 1 (identical). A detection usually counts as right at 0.5 or more. |
| Precision, recall, F1 | Precision is the share of a model's alarms that are right. Recall is the share of the real cases that it finds. F1 combines the two into one number. |
| mAP@0.5 | Mean average precision at IoU 0.5: one score that summarises precision and recall over all confidence thresholds and classes. |
| Latency | How long one step takes, in milliseconds, here per frame or per batch of crops. |

<!-- reader-summary:end -->

---



## S1-2: spot check of the pseudo-labels (2026-10-30)

200 random images, spread evenly over the three source datasets, checked by eye with every box drawn (`spot_check.py`). They were checked on the first labelling pass, when the person labeller read images at 640 px; the training set below has its people labelled at 1280 px. Missed: people or machines with no box, out of the objects really there. Invented: boxes on nothing or with the wrong class.

| Source | Images | Boxes | Missed | Invented | Miss rate | Invent rate |
| --- | --- | --- | --- | --- | --- | --- |
| construction_ppe | 67 | 148 | 0 | 7 | 0.0% | 4.7% |
| construction_workers | 67 | 253 | 6 | 4 | 2.4% | 1.6% |
| cs_detection | 66 | 109 | 6 | 0 | 5.2% | 0.0% |
| all | 200 | 510 | 12 | 11 | 2.3% | 2.2% |

Every rate is within the 10% limit (`pseudo_label.spot_check_max_rate`), so the pseudo-label thresholds stay as they are. What was kept and removed when the datasets were cleaned is in `docs/data-cleaning/README.md`.

<!-- sample:03_pseudo_labelling_good_samples:start -->
![Training images with correct pseudo-labels, four from each source](../docs/samples/03_pseudo_labelling_good_samples.png)
<!-- sample:03_pseudo_labelling_good_samples:end -->

## S1-5 and S1-10: fine-tuned YOLO26n against two baselines (2026-10-31)

`yolo26n_v1`, from `notebooks/pseudo_label_and_finetune.ipynb` on Kaggle (T4), trained on `train_set_v1` and tuned for person recall (`docs/decisions.md`, "Detector run yolo26n_v1"):

- people are labelled at 1280 px: 6,836 person boxes in the train split and 2,405 in valid;

- training starts at lr 0.001, ten times lower than Ultralytics' automatic choice (`training/configs/yolo26n_v1.yaml`).

Every detector is scored by `evaluate_detector.py` with the same rules: operating confidence 0.25 (`detector.confidence`), IoU 0.5, 640 px input unless noted. The YOLO26m machine teacher (`yolo26m_cs_v1`, from `notebooks/train_teacher.ipynb`) has no person class and is listed for reference. Size buckets are box area at the detector input: small under 32 x 32 px, medium up to 96 x 96 px, large above. Charts of the CS_Detection scores and of the tune frames are in `docs/results/`.

### CS_Detection clean test split: machines

1,584 hand-labelled machine boxes. The split labels no people, so person boxes are not scored here.

| Detector | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 |
| --- | --- | --- | --- | --- | --- |
| YOLO26m teacher | 0.871 | 0.928 | 0.898 | 0.938 | 0.787 |
| Fine-tuned YOLO26n | 0.825 | 0.913 | 0.867 | 0.916 | 0.742 |
| Stock COCO YOLO26n (`truck` only) | 0.213 | 0.791 | 0.336 | 0.646 | 0.359 |
| YOLOE-26n zero-shot | 0.161 | 0.128 | 0.143 | 0.084 | 0.052 |

- The fine-tuned nano model is within about 2 points of the medium teacher whose machine boxes it learned from.
- It draws 307 false boxes; the most common are dump trucks (99) and wheel loaders (44).
- Stock COCO has only `truck` among our machine classes, so its row scores that one class and is not comparable with the others.
- YOLOE-26n calls most machines `truck` (745 false `truck` boxes). It finds excavators (recall 0.412) and tower cranes (0.600); every other machine class is at 0.071 or below.
- The test split comes from the same dataset as the training images, so this is a score on familiar views, not on a new site.

Fine-tuned YOLO26n per class, at 640 px (boxes in brackets):

| Class | Recall | AP@0.5 | False boxes |
| --- | --- | --- | --- |
| backhoe_loader (147) | 0.939 | 0.961 | 9 |
| cement_truck (112) | 0.964 | 0.967 | 17 |
| compactor (107) | 0.869 | 0.867 | 20 |
| dozer (102) | 0.922 | 0.947 | 15 |
| dump_truck (318) | 0.855 | 0.846 | 99 |
| excavator (255) | 0.941 | 0.960 | 33 |
| grader (126) | 0.984 | 0.996 | 11 |
| mobile_crane (93) | 0.882 | 0.905 | 11 |
| tower_crane (50) | 0.820 | 0.829 | 14 |
| truck (86) | 0.942 | 0.873 | 34 |
| wheel_loader (188) | 0.920 | 0.925 | 44 |

<!-- sample:10_cs_detection_test_split:start -->
![CS_Detection test split, machines with their hand labels](../docs/samples/10_cs_detection_test_split.png)
<!-- sample:10_cs_detection_test_split:end -->

### Peru Construction: reported only

1,046 images at 3840 x 2160 from rooftop site cameras; 24,501 hand-labelled boxes, 21,151 of them people. Its numbers are reported but decide nothing: most of its workers are about 12 px tall at 640 px, outside our use case (`docs/decisions.md`, "Peru Construction reported, not used to decide").

| Detector | Input | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 | Recall, small boxes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Fine-tuned YOLO26n | 640 | 0.319 | 0.048 | 0.084 | 0.075 | 0.030 | 0.022 |
| Fine-tuned YOLO26n | 1280 | 0.284 | 0.089 | 0.136 | 0.062 | 0.023 | 0.081 |
| Stock COCO YOLO26n | 640 | 0.510 | 0.009 | 0.018 | 0.013 | 0.003 | 0.008 |
| YOLOE-26n zero-shot | 640 | 0.495 | 0.034 | 0.063 | 0.058 | 0.018 | 0.008 |
| YOLO26m teacher (machines only, 3,506 boxes) | 640 | 0.437 | 0.252 | 0.320 | 0.074 | 0.029 | 0.000 |
| YOLO26m teacher (machines only, 3,506 boxes) | 1280 | 0.462 | 0.285 | 0.353 | 0.090 | 0.039 | 0.000 |

Person recall on Peru:

| Detector | Input | All | Small | Medium |
| --- | --- | --- | --- | --- |
| Fine-tuned YOLO26n | 640 | 0.023 | 0.022 | 0.083 |
| Stock COCO YOLO26n | 640 | 0.009 | 0.008 | 0.102 |
| YOLOE-26n zero-shot | 640 | 0.010 | 0.008 | 0.201 |
| Fine-tuned YOLO26n | 1280 | 0.089 | 0.081 | 0.188 |

What Peru shows:

- About 99% of its people are small boxes at 640 px. No detector finds them; doubling the input to 1280 px lifts the fine-tuned model to about 0.09.
- No detector, the teacher included, found any of its 264 dump trucks or 278 trucks. The labels are correct (checked by eye in Label Studio); the trucks are seen almost from straight above, unlike any training image.
- Tower cranes: teacher 0.328 at 640 px, fine-tuned YOLO26n 0.257, YOLOE-26n 0.224.
- At 1280 px the fine-tuned model drew 197 false `mobile_crane` boxes, 120 of them on tower cranes. Mobile cranes get a danger zone, so a camera that sees a tower crane could raise false alerts.

<!-- sample:09_peru_construction_samples:start -->
![Peru Construction images with their hand-drawn boxes, workers are a few dots](../docs/samples/09_peru_construction_samples.png)
<!-- sample:09_peru_construction_samples:end -->

### The 130 tune frames: S1-5 person check and S1-10

130 frames from the eight `tune` clips in `eval/footage_index.csv`, compiled by OmarAghabr one frame every 2 s (`video_check.py`), never from a `heldout` clip. Every person and machine in them was boxed by hand in Label Studio, starting from boxes the detectors had drawn and correcting and completing them: 103 people and 140 machines, 14 of the machines of a type that cannot be told. A box is marked partly visible when the object is cut by the frame edge or hidden behind something, and unsure when the labeller could not decide; the boxes are in Drive `video_truth/export.json` and the scoring script in `video_truth/review/score_truth.py`.

Every detector runs at 640 px and confidence 0.25 (`video_check.py --model NAME=WEIGHTS --frames`), and is scored against those boxes:

- a detection is right when it overlaps a labelled object of the right kind at IoU 0.5 or more, one detection per object (greedy, largest overlap first); the others are wrong boxes;
- a detection on an object marked unsure counts neither way;
- machines are scored twice: by their right class (the 126 of known type), and with any machine class counting as found;
- "fully visible" scores only the objects not marked partly visible: 52 people and 72 machines (71 of known type).

All objects:

| Detector | People found | People precision | Machines, right class | Machines, any class |
| --- | --- | --- | --- | --- |
| Fine-tuned YOLO26n | 85 of 103 (83%) | 83% (18 wrong) | 89 of 126 (71%) | 112 of 140 (80%) |
| Stock COCO YOLO26n | 80 of 103 (78%) | 82% (17 wrong) | 2 of 126 (2%) | 68 of 140 (49%) |
| YOLOE-26n zero-shot | 96 of 103 (93%) | 81% (23 wrong) | 23 of 126 (18%) | 83 of 140 (59%) |

Fully visible objects:

| Detector | People found | Machines, right class | Machines, any class |
| --- | --- | --- | --- |
| Fine-tuned YOLO26n | 42 of 52 (81%) | 50 of 71 (70%) | 54 of 72 (75%) |
| Stock COCO YOLO26n | 44 of 52 (85%) | 0 of 71 | 38 of 72 (53%) |
| YOLOE-26n zero-shot | 48 of 52 (92%) | 8 of 71 (11%) | 46 of 72 (64%) |

- **S1-5: passed.** The fine-tuned model misses fewer people than stock COCO YOLO26n (18 against 23 of 103).
- **YOLOE-26n zero-shot finds the most people (7 missed) but almost no machines by their class.** It names most of them `truck` or `excavator` whatever they are, and calls the mobile crane an excavator.
- **Where the fine-tuned model misses machines:**
  - trucks partly hidden behind other machines;
  - the excavator hanging from a crane;
  - the flatbed truck;
  - excavators seen from the front or back, which it calls `cement_truck`, `backhoe_loader` or `wheel_loader` in about ten frames, sometimes with a second box in another class on the same machine.

  A machine with the wrong class still gets a danger zone, so the right-class misses overstate the zones lost.

<!-- sample:04_tune_frames_labelled_sample:start -->
![Sixteen of the 130 tune frames with their hand-drawn boxes](../docs/samples/04_tune_frames_labelled_sample.png)
<!-- sample:04_tune_frames_labelled_sample:end -->

### Size and speed

Measured with `benchmark_detectors.py`, every detector in one run (2026-11-18): parameters and GFLOPs that run on each frame at 640 px, and the median PyTorch inference step on a 12th Gen Intel Core i7-1255U laptop with 4 threads over 120 frames. The laptop time ranks the detectors; the Pi's time comes in S1-6 and S1-9. YOLOE-26n zero-shot is the published `yoloe-26n-seg.pt`; its text prompts are fused into its head and its prompt encoders, which run once when the classes are set, are not counted. Charts: `docs/results/size_and_speed.png` and `size_and_speed_public.png`.

| Detector | Parameters | GFLOPs | Weights file | Laptop CPU per frame |
| --- | --- | --- | --- | --- |
| Fine-tuned YOLO26n | 2.54 M | 6.1 | 5.5 MB | 46 ms |
| Fine-tuned YOLOE-26n v2 | 2.54 M | 6.1 | 5.5 MB | 52 ms |
| Stock COCO YOLO26n | 2.57 M | 6.2 | 5.5 MB | 45 ms |
| YOLOE-26n zero-shot | 3.09 M | 10.4 | 11.7 MB | 63 ms |

The fine-tuned YOLO26n, the fine-tuned YOLOE-26n and stock YOLO26n have the same network, so their time differences (45 to 52 ms) are run-to-run noise on the laptop.

## Fine-tuned YOLOE-26n: people and machines in one model (2026-11-13 to 2026-11-14)

**`yoloe26n_v2` is the node detector** (`docs/decisions.md`, "Detector run yoloe26n").

### Why

On the 130 tune frames each detector was strong where the other was weak:

| Detector | People found | Machines, right class |
| --- | --- | --- |
| Fine-tuned YOLO26n | 83% | 71% |
| YOLOE-26n zero-shot | 93% | 18% |

The first idea was to combine them: run both on every frame, take the people from YOLOE-26n and the machines from the fine-tuned YOLO26n. That doubles the full-frame work on the node:

| | Fine-tuned YOLO26n alone | Both models |
| --- | --- | --- |
| Laptop CPU per frame | 46 ms | 108 ms (46 + 63) |
| Parameters | 2.54 M | 5.63 M |
| GFLOPs per frame | 6.1 | 16.5 |
| Weights files | 5.5 MB | 17.2 MB |

The node has about 200 ms per frame for everything (detector, PPE on up to 8 crops, gate, vote, geometry), and the architecture runs one full-frame model (D2, D3). So instead of running both, we fine-tuned YOLOE-26n itself on our classes (`docs/decisions.md`, "Detector run yoloe26n_v1"), to keep its people and learn our machines in one model.

### How

- **One detector with our classes.** YOLOE scores boxes against embeddings of class names. Our 12 names were embedded once with its text encoder, using the zero-shot baseline's prompts, and folded into its head (`training/yoloe_start.py`); training then moves those weights like any other. The model is the YOLO26n network: 2.54 M parameters, 6.1 GFLOPs, a 5.5 MB weights file, the same cost as the fine-tuned YOLO26n.
- **Same data and settings as the fine-tuned YOLO26n**: `train_set_v1`, 120 epochs, MuSGD, the same augmentation (`notebooks/finetune_yoloe.ipynb`). Only the starting weights change.
- **Backbone frozen** (layers 0 to 10), so the features YOLOE learned people from stay as they are; the neck and head learn our machines.

The steps:

1. **`yoloe26n_v1`, learning rate 0.001** (`training/configs/yoloe26n_v1.yaml`). It kept YOLOE's people but found fewer machines than the fine-tuned YOLO26n: recall 0.879 against 0.913 on the CS_Detection test split. With the backbone frozen, only the neck and head learn the machines, and at this rate they moved too little.
2. **`yoloe26n_v2`, learning rate 0.003, nothing else changed** (`training/configs/yoloe26n_v2.yaml`), so the neck and head can move further while the frozen backbone still keeps the person features.

### Test sets

| Test set | Fine-tuned YOLO26n precision | Fine-tuned YOLO26n recall | YOLOE-26n v2 precision | YOLOE-26n v2 recall |
| --- | --- | --- | --- | --- |
| CS_Detection test split (1,584 machines) | 0.825 | 0.913 | 0.836 | 0.895 |
| Peru Construction, all boxes (24,501) | 0.319 | 0.048 | 0.313 | 0.053 |
| Peru Construction, people (21,151) | 0.208 | 0.023 | 0.242 | 0.036 |

### The 130 tune frames

Scored as above. Charts: `docs/results/tune_frames_recall.png` and `tune_frames_precision.png`.

All objects:

| Detector | People found | People precision | Machines, right class | Machines, right class, precision | Machines, any class | Machines, any class, precision |
| --- | --- | --- | --- | --- | --- | --- |
| Fine-tuned YOLO26n | 85 of 103 (83%) | 83% (18 wrong) | 89 of 126 (71%) | 71% | 112 of 140 (80%) | 79% (29 wrong) |
| Fine-tuned YOLOE-26n v2 | 91 of 103 (88%) | 75% (31 wrong) | 84 of 126 (67%) | 74% | 108 of 140 (77%) | 87% (16 wrong) |
| YOLOE-26n zero-shot | 96 of 103 (93%) | 81% (23 wrong) | 23 of 126 (18%) | 24% | 83 of 140 (59%) | 78% (24 wrong) |

Fully visible objects:

| Detector | People found | Machines, right class | Machines, any class |
| --- | --- | --- | --- |
| Fine-tuned YOLO26n | 42 of 52 (81%) | 50 of 71 (70%) | 54 of 72 (75%) |
| Fine-tuned YOLOE-26n v2 | 48 of 52 (92%) | 48 of 71 (68%) | 58 of 72 (81%) |
| YOLOE-26n zero-shot | 48 of 52 (92%) | 8 of 71 (11%) | 46 of 72 (64%) |

- **People:** the fine-tuned YOLOE-26n finds 6 more people than the fine-tuned YOLO26n (91 against 85 of 103), and as many fully visible people as YOLOE-26n zero-shot (48 of 52). It draws more wrong person boxes (31 against 18).
- **Machines:** it finds 5 fewer machines by their right class (84 against 89 of 126) and draws fewer wrong machine boxes (16 against 29, any class).
- About 100 objects of each kind means a gap of a few objects is within noise; the 92% against 81% on fully visible people is the clearest.

## Fine-tuned YOLOE-26n against public construction detectors

The same 130 frames and scoring, against the public construction detectors with downloadable weights. Each model's classes are mapped to ours where they match; a model with a single machine class is scored by any machine class only. Charts: `docs/results/tune_frames_public_recall.png` and `tune_frames_public_precision.png`.

| Detector | Parameters | GFLOPs | Weights file | Laptop CPU per frame | People found | People precision | Machines, right class | Machines, any class |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Fine-tuned YOLOE-26n v2** | 2.54 M | 6.1 | 5.5 MB | 52 ms | **91 of 103 (88%)** | 75% | 84 of 126 (67%) | 108 of 140 (77%) |
| [ConstructIQ](https://huggingface.co/sidaarth005/ConstructIQ-Monitor) YOLO11s | 9.43 M | 21.7 | 19.2 MB | 116 ms | 46 of 103 (45%) | 61% | one machinery class | 98 of 140 (70%) |
| [Elsayed](https://github.com/MohamedElsayed356/construction-site-object-detection-yolov8) YOLOv8n | 3.01 M | 8.2 | 6.2 MB | 46 ms | 50 of 103 (49%) | 53% | 3 of 126 (2%) | 46 of 140 (33%) |
| [SiteSense](https://huggingface.co/Zaafan/sitesense-weights) YOLO26-L, 640 px | 26.19 M | 93.5 | 53.0 MB | 436 ms | no person class | | 99 of 126 (79%) | 121 of 140 (86%) |
| SiteSense YOLO26-L, 800 px | 26.19 M | 146 | 53.0 MB | not timed | no person class | | 103 of 126 (82%) | 122 of 140 (87%) |

Size and speed are measured as in "Size and speed" above, in the same run; GFLOPs and time are at 640 px.

Fully visible objects:

| Detector | People found | Machines, right class | Machines, any class |
| --- | --- | --- | --- |
| **Fine-tuned YOLOE-26n v2** | **48 of 52 (92%)** | 48 of 71 (68%) | 58 of 72 (81%) |
| ConstructIQ YOLO11s | 31 of 52 (60%) | | 51 of 72 (71%) |
| Elsayed YOLOv8n | 33 of 52 (63%) | 0 of 71 | 38 of 72 (53%) |
| SiteSense YOLO26-L, 640 px | | 62 of 71 (87%) | 62 of 72 (86%) |
| SiteSense YOLO26-L, 800 px | | 61 of 71 (86%) | 61 of 72 (85%) |

- **People:** the fine-tuned YOLOE-26n finds the most people of the construction detectors; the others find 45% to 55%.
- **Machine types:** only SiteSense finds more machines by their right class (79% to 82%). **SiteSense is a large model:** YOLO26-L, ten times the parameters, about 15 times the computation per frame and 436 ms per frame on the laptop at 640 px against 52 ms, too slow for the node's CPU budget. It has no person class, so it would need a second full-frame model for people (D2, D3), and no `backhoe_loader`, `grader` or `truck` class.
- Construction-Hazard-Detection and ConstructIQ have one class for all machines (plus one for vehicles), so they cannot tell a danger zone's machine type. Elsayed's model has three machine classes (excavator, grader, truck) and finds 3 of the 126 machines by their right class.

## Still to add

- S1-2 spot check of the 1280 px person labels: the spot check above covers the first labelling pass only.
- Pi times: the detector in S1-6 and S1-9, YOLOE-26n in S1-10.
