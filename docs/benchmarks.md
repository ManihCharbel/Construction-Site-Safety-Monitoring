# Benchmarks

All timings are CPU only unless stated. Record the machine, input size, batch size and runtime (NCNN or ONNX Runtime) for every row.

## PPE candidates on a laptop (S0-8)

| Model | Params | Classes | Licence | Input | Batch | ms per batch | Machine |
|---|---|---|---|---|---|---|---|
| Vinayakmane47 PPE_detection_YOLO | | | MIT | 256 | 8 | | |
| keremberke yolov8n-hard-hat | | | not stated | 256 | 8 | | |
| SH17 | | | CC BY-NC-SA 4.0 | 256 | 8 | | |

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
