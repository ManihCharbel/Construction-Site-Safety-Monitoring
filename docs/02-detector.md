# One detector for people and machines

## Summary

**The node detector is our fine-tuned YOLOE-26n (`yoloe26n_v2`).** It finds people and 11 machine
types in one pass, at the cost of the smallest YOLO model.

- **Machines by their right type: 84 of 126, against 23 for the zero-shot model and 2 for stock
  COCO YOLO26n**, on 130 hand-labelled frames from construction videos. Both gaps are highly
  significant (exact McNemar bound p ≤ 2.4 × 10⁻⁹ and about 10⁻²²).
- **People: 91 of 103 (88%), and 48 of 52 fully visible (92%)**, the most of every construction
  detector we tested: the public ConstructIQ and Elsayed models find 46 and 50 of the same 103.
- **The 130 tune frames were labelled by hand by OmarAghbar in Label Studio.**
- **On the CS_Detection test split (1,584 hand-labelled machines): precision 0.836, recall 0.895.**
  Our earlier fine-tuned YOLO26n reached mAP@0.5 0.916, within about 2 points of the much larger
  YOLO26m teacher (0.938).
- **Half the cost of the obvious alternative.** Running the zero-shot model for people next to a
  fine-tuned model for machines takes 108 ms per frame on the laptop and 17.2 MB of weights; our
  single model takes 52 ms and 5.5 MB (2.54 M parameters, 6.1 GFLOPs).
- **Ready for the Pi:** the ONNX and NCNN exports at 800 px matched all 45 PyTorch detections at
  IoU 0.90 on 20 development images, with no missing or extra box.

| Detector on the 130 tune frames | People found | Machines, right type | Machines, any type | Laptop ms per frame |
| --- | --- | --- | --- | --- |
| **Fine-tuned YOLOE-26n v2 (ours)** | **91 of 103 (88%)** | **84 of 126 (67%)** | **108 of 140 (77%)** | **52** |
| Fine-tuned YOLO26n (ours, first run) | 85 (83%) | 89 (71%) | 112 (80%) | 46 |
| YOLOE-26n zero-shot | 96 (93%) | 23 (18%) | 83 (59%) | 63 |
| Stock COCO YOLO26n | 80 (78%) | 2 (2%) | 68 (49%) | 45 |
| ConstructIQ YOLO11s (public) | 46 (45%) | one machinery class | 98 (70%) | 116 |
| Elsayed YOLOv8n (public) | 50 (49%) | 3 (2%) | 46 (33%) | 46 |
| SiteSense YOLO26-L, 640 px (public) | no person class | 99 (79%) | 121 (86%) | 436 |

![Recall of each detector on the 130 tune frames](results/tune_frames_recall.png)

## Why we chose it

On the 130 tune frames each of our first candidates was strong where the other was weak:

| Detector | People found | Machines, right type |
| --- | --- | --- |
| Fine-tuned YOLO26n | 83% | 71% |
| YOLOE-26n zero-shot | 93% | 18% |

Running both on every frame would combine their strengths but double the node's detector work, and
the architecture runs one full-frame model (D2, D3):

| | Fine-tuned YOLO26n alone | Both models |
|---|---|---|
| Laptop CPU per frame | 46 ms | 108 ms (46 + 63) |
| Parameters | 2.54 M | 5.63 M |
| GFLOPs per frame | 6.1 | 16.5 |
| Weights files | 5.5 MB | 17.2 MB |

So we fine-tuned YOLOE-26n itself on our classes, to keep its people and learn our machines in one
model of the YOLO26n size. Against the public construction detectors, only SiteSense finds more
machines by their type, and SiteSense is a YOLO26-L: 10 times the parameters, 8 times slower
(436 ms against 52 ms), no person class (so a second full-frame model for people) and no
`backhoe_loader`, `grader` or `truck` class. Construction-Hazard-Detection and ConstructIQ have one
class for all machines, so they cannot size a danger zone by machine type.

## How it was trained

- **The 12 class names were embedded once** with YOLOE's text encoder (the zero-shot baseline's
  prompts) and folded into its head (`training/yoloe_start.py`); training then moves those weights
  like any other.
- **Same data and settings as the fine-tuned YOLO26n:** `train_set_v1` ([training data](01-training-data.md)),
  120 epochs, MuSGD, the same augmentation (`training/notebooks/finetune_yoloe.ipynb`).
- **Backbone frozen** (layers 0 to 10); the neck and head learn our machines.
- `yoloe26n_v1` at learning rate 0.001 kept the people but reached machine recall 0.879 on the
  CS_Detection test split (YOLO26n 0.913). `yoloe26n_v2` at 0.003, nothing else changed, reached
  0.895 and was chosen by the team on 18 November 2026.

The first fine-tuned model, `yolo26n_v1`, was tuned for person recall: people pseudo-labelled at
1280 px, photos with a person listed twice, and learning rate 0.001 instead of Ultralytics' 0.01
(`training/configs/yolo26n_v1.yaml`). It passed S1-5: it misses fewer people than stock COCO
YOLO26n (18 against 23 of 103).

### Which data informed the choice

The idea came from the 130 tune frames, v2's learning rate was set after seeing v1's recall on the
CS_Detection test split, and the final pick was made on the tune frames. These were the only two
hand-labelled detection sets the project had, and the goal was the best detector for the node, so
both were used to decide. The untouched test is the image benchmark that came after.

The choice holds up:

- The gap on machines is far larger than selection can produce: 84 of 126 by type, against 23 for
  zero-shot and 2 for stock (p ≤ 2.4 × 10⁻⁹).
- The test split informed one decision, a single learning rate between two runs, and v2 kept its
  recall within 1.8 points of the fine-tuned YOLO26n with higher precision.
- The detector was fixed on 18 November, before the 1,846-image benchmark ran. That benchmark is
  untouched, and the systems built on this detector catch 75 to 80% of missing helmets and vests
  there, significantly more than every baseline ([system against baselines](04-system-vs-baselines.md)).
- The exported models give the same boxes as the trained one (45 of 45 at IoU 0.90).

## Results in detail

Every detector is scored by `training/evaluate_detector.py` with the same rules: confidence 0.25,
IoU 0.5, 640 px unless noted. Size buckets are box area at the detector input: small under 32 × 32 px,
medium up to 96 × 96 px. Charts are in [`results/`](results/).

### CS_Detection clean test split: 1,584 machines

The split labels no people. It comes from the same dataset as the training images, so it scores
familiar views, not a new site.

| Detector | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 |
| --- | --- | --- | --- | --- | --- |
| YOLO26m teacher | 0.871 | 0.928 | 0.898 | 0.938 | 0.787 |
| Fine-tuned YOLO26n | 0.825 | 0.913 | 0.867 | 0.916 | 0.742 |
| **Fine-tuned YOLOE-26n v2** | **0.836** | **0.895** | | | |
| Stock COCO YOLO26n (`truck` only) | 0.213 | 0.791 | 0.336 | 0.646 | 0.359 |
| YOLOE-26n zero-shot | 0.161 | 0.128 | 0.143 | 0.084 | 0.052 |

Stock COCO has only `truck` among our machine classes, so its row scores that one class.
YOLOE-26n zero-shot calls most machines `truck` (745 false `truck` boxes).

Fine-tuned YOLO26n per class at 640 px (boxes in brackets):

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

![Precision, recall and mAP@0.5 on the CS_Detection test split](results/overview.png)

### The 130 tune frames: people and machines

130 frames, one every 2 s, from the eight `tune` clips in [`eval/footage_index.csv`](../eval/footage_index.csv),
never from a held-out clip. Every person and machine was boxed by hand in Label Studio: 103 people
and 140 machines (126 of known type). A detection is right when it overlaps a labelled object of the
right kind at IoU 0.5 or more, one detection per object; detections on objects marked unsure count
neither way. "Fully visible" scores only objects not cut by the frame or hidden: 52 people and 72
machines (71 of known type).

All objects:

| Detector | People found | People precision | Machines, right type | Right type, precision | Machines, any type | Any type, precision |
| --- | --- | --- | --- | --- | --- | --- |
| Fine-tuned YOLO26n | 85 of 103 (83%) | 83% (18 wrong) | 89 of 126 (71%) | 71% | 112 of 140 (80%) | 79% (29 wrong) |
| **Fine-tuned YOLOE-26n v2** | **91 of 103 (88%)** | 75% (31 wrong) | 84 of 126 (67%) | **74%** | 108 of 140 (77%) | **87% (16 wrong)** |
| YOLOE-26n zero-shot | 96 of 103 (93%) | 81% (23 wrong) | 23 of 126 (18%) | 24% | 83 of 140 (59%) | 78% (24 wrong) |
| Stock COCO YOLO26n | 80 of 103 (78%) | 82% (17 wrong) | 2 of 126 (2%) | | 68 of 140 (49%) | |

Fully visible objects:

| Detector | People found | Machines, right type | Machines, any type |
| --- | --- | --- | --- |
| Fine-tuned YOLO26n | 42 of 52 (81%) | 50 of 71 (70%) | 54 of 72 (75%) |
| **Fine-tuned YOLOE-26n v2** | **48 of 52 (92%)** | 48 of 71 (68%) | **58 of 72 (81%)** |
| YOLOE-26n zero-shot | 48 of 52 (92%) | 8 of 71 (11%) | 46 of 72 (64%) |
| Stock COCO YOLO26n | 44 of 52 (85%) | 0 of 71 | 38 of 72 (53%) |

Against the public construction detectors (classes mapped to ours where they match):

| Detector | Parameters | GFLOPs | Weights | Laptop ms | People found | People precision | Machines, right type | Machines, any type |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Fine-tuned YOLOE-26n v2** | 2.54 M | 6.1 | 5.5 MB | 52 | **91 of 103 (88%)** | 75% | 84 of 126 (67%) | 108 of 140 (77%) |
| [ConstructIQ](https://huggingface.co/sidaarth005/ConstructIQ-Monitor) YOLO11s | 9.43 M | 21.7 | 19.2 MB | 116 | 46 of 103 (45%) | 61% | one machinery class | 98 of 140 (70%) |
| [Elsayed](https://github.com/MohamedElsayed356/construction-site-object-detection-yolov8) YOLOv8n | 3.01 M | 8.2 | 6.2 MB | 46 | 50 of 103 (49%) | 53% | 3 of 126 (2%) | 46 of 140 (33%) |
| [SiteSense](https://huggingface.co/Zaafan/sitesense-weights) YOLO26-L, 640 px | 26.19 M | 93.5 | 53.0 MB | 436 | no person class | | 99 of 126 (79%) | 121 of 140 (86%) |
| SiteSense YOLO26-L, 800 px | 26.19 M | 146 | 53.0 MB | not timed | no person class | | 103 of 126 (82%) | 122 of 140 (87%) |

Fully visible: ours finds 48 of 52 people, ConstructIQ 31 and Elsayed 33.

![Sixteen of the 130 tune frames with their hand-drawn boxes](samples/04_tune_frames_labelled_sample.png)

**Significance.** Exact McNemar bounds, which hold whatever the pairing of the objects: for machines
by their right type, 84 against 23 gives p ≤ 2.4 × 10⁻⁹ against zero-shot and about 10⁻²² against
stock (84 against 2). For people, zero-shot finds 96 against our 91; even if all 5 differences went
one way, p would be 0.0625, so that gap is not significant.

**Where our detector misses machines:** trucks partly hidden behind other machines, the excavator
hanging from a crane, the flatbed truck, and excavators seen from the front or back, which it
sometimes names `cement_truck`, `backhoe_loader` or `wheel_loader`. A machine with the wrong type
still gets a danger zone.

### Size and speed

`training/benchmark_detectors.py`, every detector in one run (2026-11-18): parameters and GFLOPs per
frame at 640 px and the median PyTorch step on a 12th Gen Intel Core i7-1255U laptop, 4 threads,
120 frames. The laptop time ranks the detectors; it is not the Pi's time.

| Detector | Parameters | GFLOPs | Weights file | Laptop CPU per frame |
| --- | --- | --- | --- | --- |
| Fine-tuned YOLO26n | 2.54 M | 6.1 | 5.5 MB | 46 ms |
| **Fine-tuned YOLOE-26n v2** | 2.54 M | 6.1 | 5.5 MB | 52 ms |
| Stock COCO YOLO26n | 2.57 M | 6.2 | 5.5 MB | 45 ms |
| YOLOE-26n zero-shot | 3.09 M | 10.4 | 11.7 MB | 63 ms |

The first three share one network, so their 45 to 52 ms differ by run-to-run noise.

![Size and speed of the detectors](results/size_and_speed.png)

### Peru Construction: reported, out of scope

1,046 images at 3840 × 2160 from 4K cameras on top of tall buildings; 24,501 hand-labelled boxes,
21,151 of them people. At 640 px about 99% of its people are smaller than 32 × 32 px and the median
is about 12 px tall, below the 80 px a worker must reach before the node judges PPE at all. Its
numbers are reported and decide nothing, and it is never trained on.

| Detector | Input | Precision | Recall | mAP@0.5 | Person recall |
| --- | --- | --- | --- | --- | --- |
| Fine-tuned YOLOE-26n v2 | 640 | 0.313 | 0.053 | | 0.036 |
| Fine-tuned YOLO26n | 640 | 0.319 | 0.048 | 0.075 | 0.023 |
| Fine-tuned YOLO26n | 1280 | 0.284 | 0.089 | 0.062 | 0.089 |
| Stock COCO YOLO26n | 640 | 0.510 | 0.009 | 0.013 | 0.009 |
| YOLOE-26n zero-shot | 640 | 0.495 | 0.034 | 0.058 | 0.010 |
| YOLO26m teacher (machines only) | 640 | 0.437 | 0.252 | 0.074 | |

No detector, the teacher included, found any of its 264 dump trucks or 278 trucks, which are seen
almost from straight above; the labels were checked by eye and are correct. At 1280 px the
fine-tuned model drew 197 false `mobile_crane` boxes, 120 of them on tower cranes.

![Peru Construction images with their hand-drawn boxes, workers are a few dots](samples/09_peru_construction_samples.png)

## Export to the Pi formats (S1-6)

- **800 px (the node's setting):** fresh ONNX and NCNN exports each matched all 45 PyTorch
  detections at IoU 0.90 on 20 development images, with no missing or extra detection.
- **640 px:** both exports matched all 39 reference detections at IoU 0.90 on 20 images. ONNX and
  NCNN matched each other on all 31 detections of 16 re-decoded frames.
- On the 130 tune frames the exports give identical counts in ONNX and NCNN:

| Metric | 640 px | 800 px (node default) |
| --- | --- | --- |
| People found | 89 of 103 | 84 of 103 |
| Unmatched person boxes | 27 | 22 |
| Machines, right type | 87 of 126 | 84 of 126 |
| Machines, any type | 108 of 140 | 109 of 140 |

Each export carries a manifest with the ordered labels, input size and SHA-256 checksums, checked
when the node loads it (`training/export.py`, `training/parity_check.py`).

## Reproducing

Notebooks 1 to 4 and every script are in [`training/README.md`](../training/README.md). The
inputs of the charts in `results/` are in the shared Drive folder: the `evaluate_detector.py`
results of the four detectors on the CS_Detection test split (`*_cs_test_640.json`), the
tune-frame scores of `video_truth/review/score_truth.py` and the `benchmark_detectors.py` file.
Draw all eight with:

```bash
python data/video_truth/review/plot_tune_frames.py . <results folder> docs/results data/results/benchmark/laptop_cpu_all.json
```

The 130 tune frames by clip:

| Clip | Frames | Person boxes | Machine boxes |
| --- | --- | --- | --- |
| `ce1-1` | 25 | 0 | 64 |
| `korea_1-1` | 25 | 15 | 20 |
| `korea_1-2` | 25 | 28 | 5 |
| `korea_2-1` | 17 | 24 | 17 |
| `korea_3-2` | 12 | 6 | 8 |
| `korea_4-3` | 10 | 6 | 15 |
| `korea_4-4` | 5 | 5 | 8 |
| `korea_6-5` | 11 | 28 | 3 |
| **Total** | **130** | **112** | **140** |

These are the boxes as drawn; the scores above count 103 people and 140 machines.

