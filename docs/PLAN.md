# Project plan

<!-- reader-summary:start -->

## Summary

The project plan: the architecture turned into numbered tasks across six stages (foundations, detection, PPE, geometry, alerts and delivery, evaluation). Each task has an owner (members A, B or C), a deliverable, a 'done when' check, the tasks it needs and an hour estimate. It also lists the riskiest items first, how the system will be evaluated (all test video comes from the internet with a reuse licence or the owner's permission, nothing is filmed by the team), the critical path, weekly milestones and the gaps found in the architecture document.

## Definitions

| Term | Meaning |
| --- | --- |
| Task IDs | Labels such as S2-3 in the plan: S is a stage (0 to 5) and the number after the dash is the task in that stage. |
| Critical path | The chain of tasks where a delay delays the whole project. |
| Camera node | A small computer attached to one camera. It runs the whole analysis by itself, with no cloud and no server. |
| Hub | A second small computer on the site's local Wi-Fi. It receives events from the camera nodes, stores them and serves a web page to the safety officer. |
| Detector | A neural network that looks at an image and draws a box around every object it recognises (here people and construction machines), with a class name and a confidence. |
| Pseudo-labelling | Letting a strong model draw the boxes that a dataset is missing and using them as training labels, instead of drawing them by hand. |
| PPE model | A second detector that runs on each worker's crop and looks for helmets and vests (or their absence). It is an existing public model; the project does not train it (decision D9). |
| Persistence vote | A violation must appear in several of the last few checks (for example 4 of 5) at the same place before it counts, so one bad frame cannot raise an alert. |
| Homography | A mapping from image pixels to positions on the ground plane, fitted from at least four points whose ground positions are known. It lets the system measure distances in metres. |
| Restricted zone | An area of the ground, drawn as a polygon on the camera's view, where workers must not be. |
| Danger zone | A circle of set radius around a machine that is moving. A worker inside it is flagged. A parked machine raises nothing. |
| Machine activity | Whether a machine is moving, judged by how much the pixels inside its box change over a few seconds (frame differencing). |
| Quantization (INT8) | Storing a model's numbers as 8-bit integers instead of 32-bit decimals, which makes it smaller and faster at some risk to accuracy. |
| NCNN and ONNX | File formats a trained model is exported to so it can run without PyTorch. NCNN is the fastest on the Raspberry Pi; ONNX Runtime is the portable alternative. |
| Parity check | Running the original model and its exported copy on the same images to confirm they give the same boxes. |
| Docker | Packages a program with everything it needs into a container that runs the same on any computer. Docker Compose starts several containers together. |
| Store and forward | If the Wi-Fi drops, the node keeps its events in a local queue and sends them when the link returns, so none is lost or duplicated. |
| Ground truth | The correct answers, written by a person who looked at the images or videos by hand (hand-labelled). Models are scored against them. |
| Wilson interval | A 95% confidence range for a proportion such as recall, so a small test set is not over-trusted. |
| False alarm | An alert about a violation that is not there. |
| Held-out | Videos kept aside and never looked at while tuning. They are used only for the final score. |
| Tune clips | The videos used to tune and compare detectors. They are separate from the held-out videos. |
| Baseline | A simpler or different system that ours is compared with, to show whether the extra work pays off. |
| Zero-shot | Using a model on a task without any training for it, only by describing what to find in words. |
| Architecture document | The design document `docs/architecture/Safety_Monitoring_Architecture_v2.3.docx`. It fixes the design decisions D1 to D24. |
| D and O numbers | D1 to D24 are design decisions fixed in the architecture document; O1 to O8 are its open questions. New ones are logged in docs/decisions.md. |
| Pi bring-up | Setting up a new Raspberry Pi and measuring that the software runs on it: camera, speed, memory and temperature. |

<!-- reader-summary:end -->

---














The deliverable paths in the tables below are the ones planned at the start. The results now live
in: [training data](01-training-data.md), [detector](02-detector.md),
[helmet and vest check](03-ppe-check.md), [system against baselines](04-system-vs-baselines.md),
[zones and machines](05-zones-and-machines.md), [offline edge deployment](06-offline-edge-deployment.md)
and [responsible ML](07-responsible-ml.md).

Source of truth: `docs/architecture/Safety_Monitoring_Architecture_v2.3.docx` (Section 5 for stages, Section 6 for decisions). This file turns the six stages into tasks. It does not redesign anything.

Weeks are numbered, not dated. The dated schedule is kept by the team lead outside the repo.

## How to read this

- **ID** is used in branch names and PR titles (see `CONTRIBUTING.md`).
- **Owner** is the person who drives the task and opens the PR. Anyone can help. A, B and C are the three team members; swap in names when the team agrees.
- **Done when** is the acceptance check. If it cannot be shown in a PR, a demo or a results file, the task is not done.
- **Needs** lists task IDs that must be merged first.
- **h** is a rough estimate in hours, including testing and review fixes.
- **CP** marks the critical path: a delay here delays the final demo.

Hours per member: A 77, B 77, C 75 (about 229 in total). Each member has one deep track plus work in another area, so nobody owns only the hard or only the easy parts:

- **A:** detector data and training, PPE model accuracy, ground truth and metrics; also the officer web app and dashboard.
- **B:** node pipeline (gate, crops, tri-state rule, geometry, machine activity), Pi bring-up and benchmarks; also label review.
- **C:** hub, offline delivery, rules engine, Docker (hub image from Week 1, node image from Week 2, Pi in Week 4), evaluation harness; also the detector test set and the ML baseline.

## Risky items first

1. **Stage 0 offline path (Week 1).** Recorded video to highlighted photos and a clip on a phone, with no internet, on laptops. Proves the interfaces and the ntfy route before any Pi exists.
2. **PPE model speed (Week 1 on laptop, Week 2 on Pi).** All three candidates are timed at 256 px, batch 8, on a laptop CPU in Week 1 (S0-8). The Pi numbers follow as soon as it arrives (S1-8). If the Pi is late, S1-8 falls back to a borrowed Pi from the university, or to laptop timings scaled by the published Pi 5 ratio (67 ms for YOLO26n at 640 px), clearly marked as an estimate.
3. **Pi ordered in Week 1 (S0-5).** Everything in Stage 4 that needs the live camera depends on delivery.

## Evaluation approach

All test video comes from the internet, from clips whose licence allows reuse or whose owner gave permission. Nothing is filmed by the team. Every metric in the doc's Evaluation section is still reported:

- **Detector:** trained on three datasets: CS_Detection for machines (it shows few people; the ones there are pseudo-labelled so they are not learned as background), Construction-PPE for close-up people, about a quarter of them without a helmet, and Construction_workers for workers at site distance. Machines are scored on the CS_Detection test split with its original hand labels, with recall by object size (S1-3). People are checked by eye on frames from the `tune` videos, fine-tuned against stock COCO YOLO26n (`training/video_check.py`, S1-5). Peru Construction (Del Savio et al., Universidad de Lima, 2021), hand-labeled from rooftop site cameras, is scored and reported but decides nothing: most of its workers are a few pixels tall at 640 px, which no detector finds and which our cameras will not be asked to judge (see `docs/decisions.md`). Neither test set is trained on. The fine-tuned model is compared with two baselines that need no training: stock YOLO26n and YOLOE-26n with our class names as text prompts (S1-10).
- **PPE model choice:** scored automatically on the Construction-PPE helmet and vest labels, plus a visual check on crops from the test videos (S2-1).
- **Events:** the test videos are watched once and every violation is written down with its start and end time (S5-2).
- **False alarms:** every alert that does not match a written-down violation, divided by the hours of video.
- **Held-out site:** 2 or 3 clips from a different site or channel, never used for tuning.
- **Zones:** restricted zones are drawn on each clip's frame; ground distances are estimated from objects of known size (S3-1).

## Stage 0: Foundations (Week 1)

Exit: one violation's photos and clip reach an Android phone offline, from a recorded video, on a laptop.

| ID | Task | Owner | Deliverable | Done when | Needs | h | CP |
|---|---|---|---|---|---|---|---|
| S0-1 | Repo online: push skeleton, enable CI, protect `main` (PR required, one approval, CI must pass) | C | Repo on GitHub with CI green | `pytest` and `ruff` pass in CI on `main`; a direct push to `main` is rejected | – | 3 | CP |
| S0-2 | Shared data types: `Detection`, `Crop`, `PPEResult`, `ZoneFact`, `Event`, `Evidence`; JSON event message; config loader with validation | B | `edge_camera/schema.py`, `edge_camera/config.py`, `docs/event-message.md`, tests | An example event JSON round-trips through the schema; `configs/default.yaml` loads and rejects a bad key | S0-1 | 6 | CP |
| S0-3 | Collect test videos from the internet, in two steps: 1 or 2 clips in Week 1 so S0-4a has input, and the full set by the end of Week 2, collected while the detector fine-tunes (S1-5) and screened with the S0-4a pipeline (drop clips where stock YOLO26n misses most workers). Full set: 15 to 25 fixed-camera construction clips whose licence allows reuse (Creative Commons, Pexels, Pixabay) or whose owner gave written permission; covering helmet off, vest off, workers near active machines, crowds and partial occlusion, near and far workers, and helmets over head coverings if any can be found; 2 or 3 clips from a different site or channel kept as the held-out site | A | Clips in Drive `footage/internet/`; `eval/footage_index.csv` with URL, licence or permission, site, duration and use (`tune` or `heldout`) | Every clip has its licence or permission recorded; at least 2 hours of video in total; the held-out clips are marked | – | 5 | |
| S0-4a | Laptop pipeline: recorded video, stock COCO YOLO26n (ONNX), red box and label drawn with OpenCV, 3 photos and a clip written to disk. With no PPE check yet, the test event uses type `no_helmet` as a stand-in so the event message stays unchanged (`docs/event-message.md`) | B | `edge_camera/evidence.py`, `python -m edge_camera.run --video ...` | Running on a test video writes 3 JPEGs and 1 MP4 with the person boxed | S0-2 | 8 | CP |
| S0-4b | Hub minimum: receive an event with files, store it, publish to a self-hosted ntfy, serve one event page | C | `site_server/app.py` with `POST /events`, `GET /events/{id}`, ntfy in `docker-compose.yml` | On a laptop hotspot with internet off, the Android phone gets a push with the first photo; tapping it opens the event page with 3 photos and the clip | S0-2 | 8 | CP |
| S0-5 | Order the Pi kit: Pi 5 4 GB, 27 W PSU, active cooler, Camera Module 3 Wide, case, SSD or fast microSD, buzzer | C | Order placed; parts and delivery estimate in `docs/decisions.md` | Order confirmation exists | – | 1 | CP |
| S0-6 | Datasets: download CS_Detection (original images, not Roboflow's pre-rotated copies), Peru Construction, Construction_workers and Construction-PPE; check licences; set up Drive layout | A | Drive `datasets/raw/<name>/` with LICENSE files; `training/README.md` with sources and attributions | Each dataset has its licence file and image count recorded; no augmented copies | – | 3 | |
| S0-7 | Consent, privacy and retention rules for footage and evidence | C | Section in `CONTRIBUTING.md`, `docs/privacy.md`, consent sheet template in Drive | All three members have read and agreed in the PR | – | 2 | |
| S0-8 | PPE candidates on a laptop: download Vinayakmane47, keremberke hard-hat, SH17 weights; export to ONNX; time at 256 px, batch 8 | A | `docs/benchmarks.md` table: model, params, classes, licence, ms per batch on laptop CPU | Table complete for all three candidates | – | 4 | |
| S0-9 | Hub in Docker on a laptop: `site_server/Dockerfile`; `docker-compose.yml` with hub and ntfy; CI builds the hub image on every PR | C | `site_server/Dockerfile`, `docker-compose.yml`, CI step | `docker compose up` on a laptop serves `/health` and ntfy; a PR that breaks the image fails CI | S0-4b | 3 | |

## Stage 1: Detection (Weeks 1 to 3)

Exit: machine recall measured on hand-labeled images and person misses checked by eye on test-video frames; Pi frame rate near target.

| ID | Task | Owner | Deliverable | Done when | Needs | h | CP |
|---|---|---|---|---|---|---|---|
| S1-1 | Pseudo-label people in Colab: large COCO YOLO over every CS_Detection and Construction-PPE image, keep person boxes above 0.5, drop boxes mostly inside a machine box (operators) and, on Construction-PPE, boxes on a person it already labels, list images with boxes between 0.25 and 0.5 | A | `training/pseudo_label.py`, label files in Drive, stats in `training/RESULTS.md` | Stats show person boxes added, operators dropped and borderline images listed | S0-6 | 8 | CP |
| S1-2 | Review borderline boxes in CVAT or Label Studio; spot-check 200 random images with all boxes | B | Corrected labels in Drive; `training/RESULTS.md` spot-check section | Miss and invent rates reported; if either is above 10%, threshold adjusted and recorded | S1-1 | 8 | CP |
| S1-3 | Detector test sets: the CS_Detection test split with its original hand labels for machines, and all of Peru Construction (hand-labeled by its authors, class names mapped to ours), reported only; size buckets (small, medium, large) for recall by object size; neither ever enters training | C | Test sets in Drive `datasets/test/`, `SPLIT.md` stating that both are test-only | Test sets load with our class list; recall can be reported per dataset and per size bucket | S0-6 | 2 | |
| S1-4 | Prepare the training dataset from CS_Detection, Construction_workers and Construction-PPE (cleaned by `training/prepare_construction_ppe.py`): class map (person plus machine classes); inspect CS_Detection classes "0" and "1" and drop them if they are not machines | A | `training/configs/training_set.yaml`, class count table in `training/RESULTS.md` | Dataset loads in Ultralytics; counts per class listed | S1-1, S1-2 | 4 | CP |
| S1-5 | Fine-tune YOLO26n from COCO weights in Colab or Kaggle, tuned for recall. This run is also the check on the pseudo-labels: if training on them taught the model to ignore some workers, it misses more workers than stock COCO YOLO26n | A | Weights in Drive `weights/detector/`, training log, `training/RESULTS.md` with mAP@0.5 and per-class recall on the S1-3 test sets (CS_Detection and Peru reported separately), and person miss and invent rates for the fine-tuned and the stock COCO YOLO26n on the same `tune` video frames, checked by eye without knowing which model drew which boxes (`training/video_check.py --only person`) | mAP@0.5 and per-class recall on the S1-3 test set reported; person miss rate on the video frames no higher than stock COCO's; if higher, S1-5b runs | S1-4, S1-3, S0-3 | 10 | CP |
| S1-5b | Only if S1-5 misses more workers than stock COCO: find the cause in the pseudo-labels. Compare the S1-1 pseudo-labels with the CS_Detection images B corrected by hand in S1-2 (no test images are used), count the workers it misses and the boxes it invents, split by person size; adjust the `pseudo_label` thresholds in `configs/default.yaml` and retrain | A | Miss and invent rates in `training/RESULTS.md`; any threshold change recorded in `docs/decisions.md` | The cause is named (missed workers, invented boxes or something else) and either fixed by a retrain that meets S1-5 or recorded as a limitation | S1-5 | 4 | |
| S1-6 | Export to NCNN (and ONNX); parity check against PyTorch on 20 images | A | `.param` and `.bin` in Drive; `training/export.py`; `training/parity_check.py` | Boxes match within IoU 0.9 on 20 images | S1-5 | 3 | CP |
| S1-7 | Pi bring-up: Raspberry Pi OS, Docker, camera test, `ncnn` Python; stock YOLO26n at 640 px for 10 minutes | B | `docs/pi-setup.md`, `docs/benchmarks.md` Pi section | ms per frame, memory and temperature over 10 minutes recorded | S0-5 delivered | 6 | CP |
| S1-8 | PPE candidates on the Pi at 256 px, batch 8; estimate full pipeline frame rate; close O8 with S2-1 | B | `docs/benchmarks.md` rows; O8 entry in `docs/decisions.md` | Chosen PPE model named with its measured speed and accuracy | S1-7, S0-8, S2-1 | 4 | CP |
| S1-9 | INT8 quantization (doc 3.2 lever): quantize the detector with NCNN using about 200 training images for calibration; same for the chosen PPE model; FP32 kept as the reference | A | INT8 `.param`/`.bin` in Drive `weights/`; `training/quantize.py`; FP32 vs INT8 table in `docs/benchmarks.md` | Speed on the Pi, machine recall and mAP@0.5 on the S1-3 test set, and the share of FP32's person boxes on the `tune` video frames that INT8 also finds (IoU 0.5) reported; INT8 is used only if it keeps at least 98% of FP32's person boxes, otherwise FP32 stays and the result is recorded in `docs/decisions.md` | S1-6, S1-8, S1-3 | 6 | CP |
| S1-10 | Zero-shot detector baseline: YOLOE-26n with our class names as text prompts, no training, exported to ONNX and NCNN (see `docs/decisions.md`) | A | `training/yoloe_baseline.py`; three-detector table in `training/RESULTS.md` | Per-machine recall and mAP@0.5 on the S1-3 test sets, and miss and invent rates on the `tune` video frames (`training/video_check.py`), reported for stock YOLO26n, YOLOE-26n and the fine-tuned YOLO26n; YOLOE-26n ms per frame on the Pi | S1-3, S1-5 | 2 | |

## Stage 2: PPE module (Weeks 2 to 3)

Exit: proposed pipeline beats the ML baseline on test videos.

| ID | Task | Owner | Deliverable | Done when | Needs | h | CP |
|---|---|---|---|---|---|---|---|
| S2-1 | PPE candidate accuracy, scored automatically: crop people from the Construction-PPE images using its helmet and vest labels as published (`none` marks a person without a vest); the PPE model is never trained on them (D9), so the detector training on the same photos does not matter. Candidates trained on Construction-PPE themselves are noted, run each candidate, compute per-crop F1 on not-wearing; plus a visual check on about 30 crops from the test videos, including helmets over head coverings if the videos have any | A | `eval/ppe_candidates.py`, `eval/RESULTS.md` table | All three candidates scored on the same crops; visual check noted, or the missing head-covering examples listed as a limitation | S0-8, S0-3 | 3 | CP |
| S2-2 | Quality gate: occlusion fraction by the bottom-edge rule, box height per camera, confidence, head in view, batch cap of 8 with rotation | B | `edge_camera/gate.py`, tests | Unit tests with synthetic boxes pass; on a crowded test video at most 8 crops per frame and every worker judged within 2 s | S0-2 | 6 | |
| S2-3 | Full-resolution padded crops, one batched PPE pass, tri-state rule (head region and torso region) | B | `edge_camera/ppe.py`, tests | Unit tests pass; a run on test videos logs the wearing, not wearing and can't tell counts | S2-2, S1-8 | 6 | CP |
| S2-4 | Persistence vote: same place in 3 of the last 5 checks, grouped by overlap, no vote while hidden or can't tell | C | `edge_camera/vote.py`, tests | Tests show a passing worker neither confirms nor breaks a vote; on a test video confirmed violations match a hand count | S0-2 | 5 | |
| S2-5 | ML baseline: the chosen PPE detector on the full frame as published, as a config switch (`ppe.mode: full_frame`) that produces the same events; the colour-rule baseline only if time remains | C | Config switch in `edge_camera/ppe.py`; `eval/baselines/colour_rule.py` optional | Full-frame mode produces events in the shared event format on a test video | S0-2, S1-8 | 3 | |
| S2-6 | Compare the proposed pipeline against the ML baseline (and the colour rule if built) on test videos | C | `eval/RESULTS.md` Stage 2 section | Event recall and false alarms per hour for each; if the proposed pipeline does not beat the ML baseline, this is written down and raised as a decision | S2-3, S2-4, S2-5, S5-1 | 3 | |
| S2-7 | Node in Docker: `edge_camera/Dockerfile` on a slim ARM64 Python base with NCNN, ONNX Runtime and OpenCV, no PyTorch; built for ARM64 with `docker buildx`; test videos mounted as a volume | C | `edge_camera/Dockerfile`, build command in `docs/pi-setup.md` | The ARM64 image runs `edge_camera.run` on a test video on a laptop (QEMU emulation, slow is fine) and writes events; image under 1 GB | S0-4a, S0-9 | 4 | |

## Stage 3: Geometric layer (Weeks 3 to 4)

Exit: zone and danger-zone alerts correct on test videos.

| ID | Task | Owner | Deliverable | Done when | Needs | h | CP |
|---|---|---|---|---|---|---|---|
| S3-1 | Homography tool: click 4 or more ground points on a frame, enter metres estimated from objects of known size (machine length, lane or parking-bay width), save per-camera calibration, show reprojection error | B | `edge_camera/geometry.py`, `scripts/calibrate.py`, `configs/cameras/<clip>.yaml` | On 3 test videos, distances between known objects come out within 1 m; if not, the image-space fallback is used for that clip and recorded | S0-2 | 6 | |
| S3-2 | Zone tool and restricted zones: draw polygons per camera, point-in-polygon on the foot point; image-space polygons kept as a fallback option (under study) | C | `scripts/draw_zones.py`, zone tests | A worker walking into a zone drawn on a test video raises a zone fact; walking out clears it | S3-1 | 5 | |
| S3-3 | Machine activity by frame differencing inside the machine box over the last few seconds | B | `edge_camera/activity.py`, tests | Unit tests pass; checked by eye on 5 test videos with machines: parked machines stay parked and moving ones are flagged active, with mistakes noted in `eval/RESULTS.md` | S0-2 | 4 | |
| S3-4 | Danger zones around active machines, sized per machine type from config; operator rule (person mostly inside a machine box is ignored) | B | `edge_camera/geometry.py` additions, radii in `configs/default.yaml` | Test video: worker near an active machine is flagged, operator in the cab is not, parked machine raises nothing | S3-1, S3-3 | 5 | |
| S3-5 | Camera health: drift against a reference image, dark or blocked lens, temperature, restart event. Optional, last | C | `edge_camera/health.py` | Covering the lens produces a fault event within 30 s | S4-1 | 4 | |

## Stage 4: Alerts and offline delivery (Weeks 3 to 5)

Exit: full pipeline running for one hour on one node; in tests on the test videos the officer can point out the violating worker from the photos.

| ID | Task | Owner | Deliverable | Done when | Needs | h | CP |
|---|---|---|---|---|---|---|---|
| S4-1 | Rules engine and evidence: severity tiers, 30 s cooldown by place and type, duplicate merge, escalation; 3 photos (first confirmed, clearest, last seen) from a frame ring buffer; clip encoded only after confirmation | C | `edge_camera/rules.py`, `edge_camera/evidence.py` updates, tests | One violation in a test video yields exactly one event, 3 JPEGs and 1 MP4; encode time per clip logged | S2-4, S0-4a | 8 | CP |
| S4-2 | Hub store and store-and-forward: SQLite event store, file storage, ntfy publish, node-side upload queue with retry | C | `site_server/` modules, `edge_camera/uploader.py` | Wi-Fi cut for 2 minutes during a run; every event arrives after reconnect, none duplicated | S0-4b | 8 | |
| S4-3 | Officer web app: event page with photos, clip, camera, zone, time and severity; Confirm and False alarm buttons; history filters by camera, type, day and status | A | `site_server/static/`, `site_server/templates/` | Usable on a phone screen; feedback stored; in a test on a test video the officer points out the violating worker from the photos | S4-2 | 8 | |
| S4-4 | Dashboard: counts by camera, type and day; trend tier; node status | A | `site_server/` dashboard page | Shows events from a one-hour run grouped by camera and type | S4-2 | 5 | |
| S4-5 | Node on the Pi: camera capture, pipelined stages on separate cores (capture, detect, PPE, encode), auto-restart, buzzer | B | `edge_camera/run.py` live mode, `edge_camera/buzzer.py`, service or container restart | Live camera to event on the phone; frames per second, memory and temperature reported; survives a power cycle | S1-9, S1-7, S2-3, S4-1 | 10 | CP |
| S4-6 | Docker on the Pi: run the node and hub images from S0-9 and S2-7 on the Pi; camera passed into the node container (picamera2/libcamera); `restart: unless-stopped`; images saved with `docker save` so they install with no internet | C | `docker-compose.pi.yml`, Pi section in `docs/pi-setup.md` | Pull the power cord: after reboot both containers come back on their own and the next violation reaches the phone, with no internet | S2-7, S1-7 | 4 | CP |
| S4-7 | One-hour run on one node with hard-example logging on | B | `docs/benchmarks.md` one-hour section | No crash; frames per second, memory and temperature logged over the hour | S4-5, S4-6 | 4 | CP |
| S4-8 | Feedback logging: save crops, model outputs and uncertain crops per event for later use (no training in this edition, D9) | C | `edge_camera/feedback.py` | Each event folder holds its crops and raw model outputs | S4-1 | 3 | |

## Stage 5: Evaluation and pilot (Weeks 4 to 5)

Exit: metrics reported against targets.

| ID | Task | Owner | Deliverable | Done when | Needs | h | CP |
|---|---|---|---|---|---|---|---|
| S5-1 | Evaluation harness: match predicted events to ground truth by type and time window (one camera per clip, so no place matching); event recall with a 95% Wilson interval; false alarms per camera-hour (alerts with no matching ground-truth event, divided by hours watched); time to alert (median and 95th percentile); coverage; ground-truth file format | C | `eval/harness.py`, `eval/README.md` | Runs on a toy ground truth and prediction set and prints all four metrics | S0-2 | 5 | |
| S5-2 | Ground truth: watch the test videos and write down every violation (type, start, end) | A | Ground-truth files in Drive, `eval/footage_index.csv` updated | At least 50 violation events in total; held-out clips never used for tuning | S0-3, S5-1 | 7 | |
| S5-3 | Run all metrics, including the held-out site and model-level diagnostics | A | `eval/RESULTS.md` final section | All metrics in the Evaluation section of the doc reported against targets | S4-7, S5-1, S5-2 | 5 | CP |
| S5-4 | Error analysis, report and demo video | A, B, C | `docs/REPORT.md`, demo video in Drive | Failure categories with counts; Responsible ML section; demo shows live camera to phone offline | S5-3 | 4 each | CP |

## Critical path

S0-1 → S0-2 → S0-4a and S0-4b → S1-1 → S1-2 → S1-4 → S1-5 → S1-6 → S1-9 → S4-5 and S4-6 → S4-7 → S5-3 → S5-4

In parallel and also critical: S0-5 (order) → S1-7 → S1-8 (with S2-1) → S2-3 → S4-1 → S4-5.

The two chains meet at S4-5. If the Pi arrives after Week 2, S1-7 and S1-8 move, and S4-5 to S4-7 compress into Week 5. Everything else keeps going on laptops.

## Weekly milestones

| Week | Milestone | Shown by |
|---|---|---|
| 1 | Stage 0 exit. Repo and CI up; shared types; offline photo and clip path works on laptops; hub and ntfy run with `docker compose`; Pi ordered; datasets and PPE candidates downloaded and timed on a laptop; pseudo-labeling started | Phone receives a push and opens the event with internet off |
| 2 | Pseudo-labels reviewed and merged; fine-tune running; full set of test videos collected and indexed; quality gate, vote, baselines and harness merged; hub store and store-and-forward merged; node image builds for ARM64; Pi arrives: bring-up and PPE speed; O8 decided | `docs/benchmarks.md` has Pi numbers; `docs/decisions.md` has O8 |
| 3 | Detector exported to NCNN with parity check; INT8 versions measured against FP32 on the Pi; Stage 2 exit on test videos; homography and zone tools; rules engine and evidence; officer app first version | `eval/RESULTS.md` Stage 2 section; `training/RESULTS.md` |
| 4 | Stage 3 exit on test videos; node running on the Pi with the live camera, in Docker, restarting on its own after a power cut; one-hour run; ground truth written down for the test videos | One-hour log in `docs/benchmarks.md`; danger-zone demo on a test video |
| 5 | All metrics against targets; held-out site; error analysis; report and demo video. Camera health only if time remains | `eval/RESULTS.md` final; `docs/REPORT.md` |

## Under study (from the review; not decided)

These are planned around but not treated as decisions. Each needs a D-number before it is built in.

| Item | Where it touches the plan |
|---|---|
| Offline push reaches Android only (ntfy app) | S0-4b tests on Android. An iPhone officer would need a different route; out of scope for now |
| Image-space danger zones if the homography is too inaccurate | S3-2 keeps image-space polygons as an option behind a config flag |
| Pi 5 has no hardware video encoder | S4-1 encodes the clip from a ring buffer only after confirmation; encode time is measured |
| Outdoor heat | S1-7 and S4-7 log temperature; active cooler in S0-5 |
| Node power, about 8 to 10 W | S4-7 measures power at the wall if a meter is available |
| Travel router instead of a phone hotspot | S0-4b works on either; a router is bought only if hotspot range fails in Stage 4 |

## Gaps in the architecture doc

Found while planning. They need the doc owner, not a code change.

- O2, O3 and O4 are empty rows; the risks table cites O4 (privacy policy).
- D22 is cited in the risks table but missing from the decisions table.
- Section 4.4 has an empty row, probably staged video, which Stages 2 and 5 depend on.
- D9 says no PPE training, but Section 2.9 fine-tunes the PPE detector from officer feedback. This plan follows D9 and only logs hard examples (S4-8).
- D1 still says "TEST THIS".
- Camera health is marked low importance but listed in Stage 3; here it is the last optional task (S3-5).
- O6 lists YouTube videos as a footage source. This plan uses internet videos only, with a reuse licence or the owner's permission; see the footage rules in `CONTRIBUTING.md`.
- Section 4.1 trains the detector on CS_Detection, Peru Construction and Construction Site Safety, and lists a few hundred hand-labeled frames from our own cameras as test data. This plan trains on CS_Detection, Construction_workers and Construction-PPE, and tests machines on the CS_Detection test split and people by eye on internet-video frames; Peru Construction is scored and reported but decides nothing (proposed D25 in `docs/decisions.md`). Construction Site Safety is not used. Internet videos are also used for event-level metrics.
- Section 4.3 scores the PPE candidates on Construction Site Safety. This plan scores them on the Construction-PPE helmet and vest labels (S2-1).
