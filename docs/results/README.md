# Detector results: charts

Every chart of the detector results is in this folder. Each detector keeps the same colour in every chart: fine-tuned YOLO26n v1 blue, v2 pink, stock COCO YOLO26n orange, YOLOE-26n zero-shot green. A run at 1280 px is hatched. The numbers behind them are in `training/RESULTS.md`.

## Test-video frames (S1-5, S1-10)

130 frames from the `tune` clips in `eval/footage_index.csv`, one every 2 s, checked by eye with every detector's boxes drawn. All four detectors are scored against the same count of the people (113) and machines (174) really in each frame.

| Chart | What it shows |
| --- | --- |
| `people.png` | People missed and person boxes wrong |
| `machines.png` | The same for machines. Stock YOLO26n knows only `truck`, so it misses every other machine |
| `size_and_speed.png` | Parameters per frame, GFLOPs and CPU time of each detector, next to the share of people it missed |

Review rules, the same for every detector:

- A box with the wrong class counts as one machine missed and one box wrong.
- One box over two people counts as both found. The scoring script counts such a box once, so the chart notes give 111 people for the fine-tuned models and 113 for the baselines; the people really there are 113 for all four.
- A few people were judged too hidden to count (the signalman in frames 55, 107 and 109, a person seen through the studs in 57, legs at the frame edge in 64 and 104, the drywall carrier in 67). They count as neither missed nor found, for every detector.

CPU time is the median PyTorch inference step on a 12th Gen Intel Core i7-1255U laptop with 4 threads. It ranks the detectors against each other; it is not the Pi's time, which S1-6 measures with NCNN. YOLOE-26n is drawn as published, with its mask head, and its text prompts fused into its head.

## Test sets (S1-3, S1-10)

| Chart | What it shows |
| --- | --- |
| `overview.png` | Precision, recall and mAP@0.5 on the CS_Detection test split (machines) and Peru Construction (reported only) |
| `cs_recall_per_class.png` | Recall per machine class on the CS_Detection test split |
| `recall_by_size.png` | Recall by box size: machines on CS_Detection, people on Peru |
| `mistakes.png` | Fine-tuned YOLO26n v2's most common mistakes on the CS_Detection test split |

## Drawing them again

The inputs are not in git (`data/`, `weights/`); they are in the shared Drive folder.

```bash
python training/benchmark_detectors.py --frames data/video_check_all/frames \
    --model yolo26n_v1=weights/detector/yolo26n_v1/weights/best.pt \
    --model yolo26n_v2=weights/detector/yolo26n_v2/weights/best.pt \
    --model yolo26n_stock=weights/baselines/yolo26n.pt \
    --model yoloe26n_zeroshot=weights/baselines/yoloe-26n-seg.pt \
    --out data/results/benchmark/laptop_cpu.json
python training/plot_video_check.py --check data/video_check_v2 \
    --benchmark data/results/benchmark/laptop_cpu.json --out docs/results
python training/plot_results.py --results data/results/detector --out docs/results
```
