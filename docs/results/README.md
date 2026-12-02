# Detector results: charts

<!-- reader-summary:start -->

## Summary

Describes the charts of the detector scores kept in this folder: precision, recall and mAP on the CS_Detection test split, how many people and machines each detector finds on the 130 hand-labelled tune frames, a comparison with public construction detectors, and size and speed. It also says how to draw the charts again.

## Definitions

| Term | Meaning |
| --- | --- |
| Detector | A neural network that looks at an image and draws a box around every object it recognises (here people and construction machines), with a class name and a confidence. |
| CS_Detection | A public dataset of about 10,000 photos with 11 construction machine classes (Roboflow, CC BY 4.0). It labels almost no people. |
| Tune clips | The videos used to tune and compare detectors. They are separate from the held-out videos. |
| Precision, recall, F1 | Precision is the share of a model's alarms that are right. Recall is the share of the real cases that it finds. F1 combines the two into one number. |
| mAP@0.5 | Mean average precision at IoU 0.5: one score that summarises precision and recall over all confidence thresholds and classes. |
| YOLO | 'You only look once': a family of fast object-detection networks. The letter n (as in YOLO26n) means the smallest, 'nano', size. |
| YOLOE | A variant of YOLO that can find objects named in plain text (for example 'hard hat') without being trained on them. |
| Zero-shot | Using a model on a task without any training for it, only by describing what to find in words. |
| Fine-tuning | Continuing the training of an already trained network on our own data, so it keeps what it knew and learns the new task. |
| Ground truth | The correct answers, written by a person who looked at the images or videos by hand (hand-labelled). Models are scored against them. |
| Latency | How long one step takes, in milliseconds, here per frame or per batch of crops. |

<!-- reader-summary:end -->

---














Charts of the detector scores. Each detector keeps the same colour in every chart: fine-tuned YOLO26n blue, fine-tuned YOLOE-26n pink, YOLOE-26n zero-shot green, stock COCO YOLO26n orange. A run at a larger input size is hatched. The numbers behind them are in `training/RESULTS.md`.

## CS_Detection test split (S1-3, S1-10)

1,584 hand-labelled machine boxes.

| Chart | What it shows |
| --- | --- |
| `overview.png` | Precision, recall and mAP@0.5 |
| `cs_recall_per_class.png` | Recall per machine class |

## The 130 tune frames (S1-5, S1-10)

130 frames from the `tune` clips with every person and machine boxed by hand: 103 people and 140 machines (126 of known type); 52 people and 72 machines are fully visible. Each chart has one panel for all objects and one for the fully visible ones, with people, machines by their right class and machines of any class.

| Chart | What it shows |
| --- | --- |
| `tune_frames_recall.png` | Share of the objects each detector finds: fine-tuned YOLO26n, fine-tuned YOLOE-26n, YOLOE-26n zero-shot, stock YOLO26n |
| `tune_frames_precision.png` | Share of each detector's boxes that are right |
| `tune_frames_public_recall.png` | The fine-tuned YOLOE-26n against public construction detectors: Construction-Hazard-Detection YOLO26n, ConstructIQ YOLO11s, Elsayed YOLOv8n and SiteSense YOLO26-L (a large model, with no person class) |
| `tune_frames_public_precision.png` | The same detectors, precision |

## Size and speed

Parameters and GFLOPs per frame, weights file size and laptop CPU time per frame at 640 px, every detector measured in one run with `benchmark_detectors.py`. The laptop time ranks the detectors; it is not the Pi's time.

| Chart | What it shows |
| --- | --- |
| `size_and_speed.png` | Fine-tuned YOLO26n, fine-tuned YOLOE-26n, YOLOE-26n zero-shot, stock YOLO26n |
| `size_and_speed_public.png` | The fine-tuned YOLOE-26n against the public construction detectors |

## Drawing them again

The inputs are not in git (`data/`, `weights/`); they are in the shared Drive folder. `video_truth/review/plot_tune_frames.py` draws all eight in `training/plot_results.py`'s style, from a folder holding the `evaluate_detector.py` results on the CS_Detection test split of the four detectors (`yolo26n_v1`, `yoloe26n_v2`, `yoloe26n_zeroshot`, `yolo26n_stock`, `*_cs_test_640.json`), the tune-frame scores of `video_truth/review/score_truth.py`, and the `benchmark_detectors.py` file of the eight detectors (`results/benchmark/laptop_cpu_all.json`):

```bash
python data/video_truth/review/plot_tune_frames.py . <results folder> docs/results data/results/benchmark/laptop_cpu_all.json
```
