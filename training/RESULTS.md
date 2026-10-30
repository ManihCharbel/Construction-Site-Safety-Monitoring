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

## S1-5 and S1-10: fine-tuned YOLO26n against two baselines (2026-10-30)

Run `yolo26n_v1` from `notebooks/pseudo_label_and_finetune.ipynb` on Kaggle (T4), trained on `train_set_v1`. Every detector is scored by `evaluate_detector.py` with the same rules: operating confidence 0.25 (`detector.confidence`), IoU 0.5, 640 px input unless noted. The YOLO26m machine teacher (`yolo26m_cs_v1`, from `notebooks/train_teacher.ipynb`) has no person class and is listed for reference. Size buckets are box area at the detector input: small under 32 x 32 px, medium up to 96 x 96 px, large above. Charts for the report and demo: `training/plot_results.py` (see `README.md`).

### CS_Detection clean test split: machines

1,584 hand-labelled machine boxes. The split labels no people, so person boxes are not scored here.

| Detector | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 |
| --- | --- | --- | --- | --- | --- |
| YOLO26m teacher | 0.871 | 0.928 | 0.898 | 0.938 | 0.787 |
| Fine-tuned YOLO26n | 0.859 | 0.919 | 0.888 | 0.929 | 0.767 |
| Stock COCO YOLO26n (`truck` only) | 0.213 | 0.791 | 0.336 | 0.646 | 0.359 |
| YOLOE-26n zero-shot | 0.161 | 0.128 | 0.143 | 0.084 | 0.052 |

- The fine-tuned nano model is within about 1 point of the medium teacher whose machine boxes it learned from.
- Stock COCO has only `truck` among our machine classes, so its row scores that one class and is not comparable with the others.
- YOLOE-26n calls most machines `truck` (745 false `truck` boxes). It finds excavators (recall 0.412) and tower cranes (0.600); every other machine class is at 0.071 or below.
- The test split comes from the same dataset as the training images, so this is a score on familiar views, not on a new site.

### Peru Construction: reported only

1,046 images at 3840 x 2160 from rooftop site cameras; 24,501 hand-labelled boxes, 21,151 of them people. Its numbers are reported but decide nothing: most of its workers are about 12 px tall at 640 px, outside our use case (`docs/decisions.md`, "Peru Construction reported, not used to decide").

| Detector | Input | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 | Recall, small boxes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Fine-tuned YOLO26n | 640 | 0.359 | 0.032 | 0.059 | 0.062 | 0.020 | 0.015 |
| Fine-tuned YOLO26n | 1280 | 0.247 | 0.093 | 0.135 | 0.069 | 0.027 | 0.081 |
| Stock COCO YOLO26n | 640 | 0.510 | 0.009 | 0.018 | 0.013 | 0.003 | 0.008 |
| YOLOE-26n zero-shot | 640 | 0.495 | 0.034 | 0.063 | 0.058 | 0.018 | 0.008 |
| YOLO26m teacher (machines only, 3,506 boxes) | 640 | 0.437 | 0.252 | 0.320 | 0.074 | 0.029 | 0.000 |
| YOLO26m teacher (machines only, 3,506 boxes) | 1280 | 0.462 | 0.285 | 0.353 | 0.090 | 0.039 | 0.000 |

Person recall on Peru:

| Detector | Input | All | Small | Medium |
| --- | --- | --- | --- | --- |
| Fine-tuned YOLO26n | 640 | 0.017 | 0.016 | 0.163 |
| Stock COCO YOLO26n | 640 | 0.009 | 0.008 | 0.102 |
| YOLOE-26n zero-shot | 640 | 0.010 | 0.008 | 0.201 |
| Fine-tuned YOLO26n | 1280 | 0.093 | 0.081 | 0.240 |

What Peru shows:

- About 99% of its people are small boxes at 640 px. No detector finds them; doubling the input to 1280 px lifts the fine-tuned model from 0.017 to 0.093.
- No detector, the teacher included, found any of its 264 dump trucks or 278 trucks. The labels are correct (checked by eye); the trucks are seen almost from straight above, unlike any training image.
- Tower cranes: teacher 0.328 at 640 px, YOLOE-26n 0.224, fine-tuned 0.111 at 1280 px.
- At 1280 px the fine-tuned model drew 673 false `mobile_crane` boxes, 292 of them on tower cranes. Mobile cranes get a danger zone, so a camera that sees a tower crane could raise false alerts; the video check looks for this.

### S1-5 person check

Pending: `video_check.py --only person` on the `tune` clips, reviewed with `spot_check.py` without knowing which detector drew which boxes. The fine-tuned model must miss no more people than stock COCO YOLO26n. The notebook's old rule, person recall on Peru at least as good as stock, printed "passed" (0.017 against 0.009), but at those levels the comparison is noise and is not used.

### Still to add

- Per-class tables for the fine-tuned and stock models at 640 px, from the `.md` files in the Kaggle run's `results/detector/` output.
- The video check's miss and invent rates for all three detectors (S1-10).
