# Benchmarks

All timings are CPU only unless stated. Record the machine, input size, batch size and runtime (NCNN or ONNX Runtime) for every row.

## PPE candidates on a laptop (S0-8)

Measured with `eval/benchmark_ppe.py`: each candidate exported to a static ONNX file and timed in ONNX Runtime with 4 threads (the Pi 5 has 4 cores), median over 30 batches of 8 crops after a warm-up. Machine: 12th Gen Intel Core i7-1255U laptop.

| Model | Params | Classes | Licence | Input | Batch | ms per batch | Machine |
|---|---|---|---|---|---|---|---|
| Vinayakmane47 PPE_detection_YOLO (`ppe.pt`, YOLOv8l) | 43.6 M | 10 | MIT | 256 | 8 | 1,422 | i7-1255U, ONNX Runtime |
| keremberke yolov8n-hard-hat | 3.0 M | 2 | not stated | 256 | 8 | 90 | i7-1255U, ONNX Runtime |
| SH17 YOLOv9t | 2.0 M | 17 | CC BY-NC-SA 4.0 | 256 | 8 | 84 | i7-1255U, ONNX Runtime |
| SH17 YOLOv10n | 2.7 M | 17 | CC BY-NC-SA 4.0 | 256 | 8 | 96 | i7-1255U, ONNX Runtime |
| SH17 YOLOv8n | 3.0 M | 17 | CC BY-NC-SA 4.0 | 256 | 8 | 116 | i7-1255U, ONNX Runtime |
| SH17 YOLOv8s | 11.1 M | 17 | CC BY-NC-SA 4.0 | 256 | 8 | 292 | i7-1255U, ONNX Runtime |

keremberke and SH17 YOLOv8n are the same network size (3.0 M parameters, 1.3 GFLOPs per crop); their 90 and 116 ms show how much laptop times vary between runs. SH17 publishes YOLOv8, v9 and v10 weights in several sizes; the nano ones and YOLOv8s were timed. Vinayakmane47's other file, `best.pt`, is an old YOLOv5 model that its own code does not load.

For scale: the fine-tuned YOLOE-26n detector at 640 px takes 83 ms per frame in ONNX Runtime on the same laptop, and YOLO26n takes about 67 ms on the Pi 5 CPU with NCNN (doc 3.2). If the PPE models scale the same way, a nano candidate's batch of 8 crops costs about one detector pass on the Pi, and the detector plus PPE stay near the 200 ms a frame that 5 frames per second allows. This is an estimate until S1-8 measures it on the Pi.

## Machine activity workstation benchmark

Both implementations processed the same decoded frames and cached detector
boxes with one OpenCV thread. The comparison alternated which implementation
ran first on each frame. Timing covers the activity stage, including grayscale
conversion. Video decoding and detector inference were outside the timer.

| Input | Frames timed | Previous median | Optimized median |
| --- | ---: | ---: | ---: |
| Seven permitted development clips | 1,060 | 2.513 ms | 2.219 ms |
| Synthetic 1080p parked equipment with clear machine boxes | 230 | 18.953 ms | 8.478 ms |
| Synthetic 1080p parked equipment with overlapping workers | 230 | 22.827 ms | 22.505 ms |

All activity flags matched, including 1,185 active flags from 1,192 machine
box observations on the development clips. The two synthetic cases each
contained three parked machines and were timed after a 30-frame warmup.
These measurements apply to the workstation and exercise equivalent output
with the current activity thresholds.

## Pi 5 bring-up (S1-7)

| Model | Runtime | Input | ms per frame | RSS MB | Temp after 10 min |
|---|---|---|---|---|---|
| YOLO26n COCO | NCNN | 640 | | | |

## PPE candidates on the Pi (S1-8)

| Model | Runtime | Input | Batch | ms per batch | Estimated pipeline FPS |
|---|---|---|---|---|---|

## FP32 vs INT8 on the Pi (S1-9)

| Model | Precision | ms per frame or batch | Person recall | Machine recall | mAP@0.5 | Used |
|---|---|---|---|---|---|---|
| YOLO26n fine-tuned | FP32 | | | | | |
| YOLO26n fine-tuned | INT8 | | | | | |
| PPE model (O8) | FP32 | | | | | |
| PPE model (O8) | INT8 | | | | | |

## One-hour run (S4-7)

| Node | Mean FPS | Min FPS | Peak RSS MB | Max temp | Throttled | Events | Clip encode ms (median) |
|---|---|---|---|---|---|---|---|
