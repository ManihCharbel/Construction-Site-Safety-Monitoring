# Benchmarks

<!-- reader-summary:start -->

## Summary

Timing measurements, all on the processor only: the candidate PPE models timed on a laptop at the Pi's input size, tables for the Raspberry Pi bring-up, PPE models on the Pi, full-precision against 8-bit models and the one-hour run (several of these are still empty because they need the Pi), and a container check on a development machine.

## Definitions

| Term | Meaning |
| --- | --- |
| Latency | How long one step takes, in milliseconds, here per frame or per batch of crops. |
| PPE model | A second detector that runs on each worker's crop and looks for helmets and vests (or their absence). It is an existing public model; the project does not train it (decision D9). |
| Raspberry Pi 5 | A credit-card-sized computer used as the camera node and as the hub. The target has 4 GB of memory and no graphics card, so everything runs on its processor (CPU), at about 5 frames per second per camera. |
| Pi bring-up | Setting up a new Raspberry Pi and measuring that the software runs on it: camera, speed, memory and temperature. |
| Quantization (INT8) | Storing a model's numbers as 8-bit integers instead of 32-bit decimals, which makes it smaller and faster at some risk to accuracy. |
| NCNN and ONNX | File formats a trained model is exported to so it can run without PyTorch. NCNN is the fastest on the Raspberry Pi; ONNX Runtime is the portable alternative. |
| Docker | Packages a program with everything it needs into a container that runs the same on any computer. Docker Compose starts several containers together. |
| SH17 | A public PPE dataset and the detectors published with it (YOLOv8, v9, v10). It has head and helmet classes but no 'no vest' class. |
| Licence | The terms of use of a dataset or model. CC BY 4.0 and Apache-2.0 allow reuse with credit; AGPL-3.0 requires sharing changes; CC BY-NC-SA 4.0 forbids commercial use. |

<!-- reader-summary:end -->

---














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

## Pi 5 bring-up (S1-7)

The project targets a Pi 5 with 4 GB RAM. On a development PC,
`tracemalloc` measured 64.001 MiB of peak Python allocation when building the
previous multipart body for a 32 MiB clip, and 0.135 MiB when consuming the
streaming body. These numbers cover request-body construction and exclude OS
and HTTP socket buffers. PPE preprocessing changes returned identical scores
on the 52 labelled video frames and 200 external images in [the verification report](REPORT.md).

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

### Development container check

The full node processed 259 frames from a 1080p development recording with the
800 px NCNN detector and CHD PPE on an x86 Linux host. The container had a 3 GiB
memory limit, four CPU equivalents and networking disabled. It produced eight
events with three photos and a playable clip apiece. Peak Python process RSS
was 701 MiB, and the encoder queue applied backpressure once without losing
evidence. Recorded processing plus shutdown averaged 1.68 FPS on this host.
The test exercised offline evidence and transient load. Use the actual 4 GB Pi
with its camera for the one-hour throughput, thermal and delivery measurements.
