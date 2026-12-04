# Offline alerts on edge hardware

## Summary

- **The whole pipeline is built for one small CPU-only computer per camera, with no internet, no
  cloud and no PyTorch:** detector, quality gate, PPE model, rule, geometry, persistence vote, event
  rules, evidence and upload, in one command (`python -m edge_camera.node`).
- **A confirmed violation is sent to the safety officer's phone over the site's own Wi-Fi:** three
  highlighted photos (first confirmed, clearest, last seen) and a short H.264 clip, pushed by a
  self-hosted ntfy server and opened on a page served by the hub. The software path is tested end to
  end with a local notification receiver; the check on a physical Android phone is still to do.
- **Network outage.** With the hub and ntfy stopped for two minutes,
  the node queued three events; after the hub came back it received **all three within 7.06 s,
  and all 12 evidence files matched the originals byte for byte**. ntfy then sent exactly one
  message per event.
- **Memory.** In a container limited to 3 GiB, with four CPUs and no
  network, the full node processed 259 frames of a 1080p recording with the 800 px NCNN detector
  and CHD, produced 8 events with three photos and a playable clip each, and peaked at **701 MiB**.
  The encoder queue applied back-pressure once without losing evidence.
- **Uploads stream instead of loading the clip into memory:** building the upload for a 32 MiB clip
  went from 64 MiB of peak Python memory to **0.135 MiB**.
- **CPU budget:** the Pi 5 estimate is about 155 ms per frame with 8 workers,
  within the 200 ms that 5 frames per second allows; no Pi 5 was available to measure it. The detector exports match PyTorch exactly
  ([detector](02-detector.md#export-to-the-pi-formats-s1-6)).
- **Offline install:** CI builds the node and hub images for AMD64 and ARM64, checks
  the node image is under 1 GB, runs the pipeline with synthetic models and the network disabled,
  and packs an offline bundle (images, source and checksums) for the Pi
  ([Pi handoff](guides/pi-handoff.md)).
- **Restarts:** the hub and ntfy restart on their own with persistent volumes; the node's
  upload queue is on disk and a separate retry worker drains it.
- **Raspberry Pi 3 (we could not get a Raspberry Pi 5).** On a Pi 3 Model B with 1 GB, the 800 px
  detector alone took **1446 ms per frame** (median, about 0.7 frames per second). The full node with
  the Pi 3 settings ran at **0.33 to 0.59 frames per second** at 67.7 to 70.4 °C and reported to the
  hub on a laptop over Wi-Fi ([measured on a Raspberry Pi 3](#measured-on-a-raspberry-pi-3)).
- **Check rate.** Replayed on the development clips, S2 catches 68.0% of violations at 5 checks
  per second, 26.2% at 2 and none at 1 or 0.5: the vote needs at least 1.5 checks per second.
  The Pi 3 does not reach 2 on a live camera ([check rate and alerts](#check-rate-and-alerts)).

## How delivery works

```mermaid
flowchart LR
    node[Camera node] -- photos first, then clip --> hub[Hub: FastAPI + SQLite]
    hub -- notification --> ntfy[Local ntfy]
    ntfy -- push --> phone[Officer's phone]
    phone -- opens event page --> hub
```

- **Event message.** Every stage reads and writes the shared types in `edge_camera/schema.py`; the
  JSON event is specified in [the event message](event-message.md).
- **Node to hub.** HTTP `POST /events` with the three photos, then the clip once encoded. Clips are
  encoded in software only after a violation is confirmed, from a ring buffer of frames.
- **Store and forward.** Each event waits in a queue on disk until the hub accepts it. One uploader
  runs at a time; a malformed entry is kept and reported while later ones still go.
- **Hub.** Stores each event once: repeating identical metadata and files succeeds without a second
  event, conflicting content is refused (409). A notification outbox retries ntfy until it accepts.
- **Officer.** Opens the event page, sees the photos and clip, and confirms or dismisses. Nothing is
  sanctioned automatically.

## Tests and measurements

| Check | Where | Result |
| --- | --- | --- |
| Outage recovery (S4-2) | Workstation, hub and ntfy in Docker, stopped for 2 minutes | 3 of 3 events delivered within 7.06 s of the hub's first healthy response; 12 of 12 files identical; one ntfy message per event |
| Memory under a 3 GiB limit | x86 Linux container, 4 CPUs, no network | 259 frames, 8 events with photos and clips, peak RSS 701 MiB, 1.68 frames per second including shutdown on that host |
| Upload memory | Development PC, `tracemalloc` | 64.001 MiB to 0.135 MiB peak for a 32 MiB clip |
| Export parity | ONNX and NCNN against PyTorch, 20 images | 45 of 45 detections at IoU 0.90 (800 px) |
| Container builds | CI, every change | AMD64 and ARM64 images, node image under 1 GB, synthetic pipeline and H.264 evidence with no network |
| Integration tests | `pytest` | Decision pipeline, real H.264 evidence, real hub HTTP API, local notification receiver, offline retry and restart |

## Reliability on ordinary and difficult inputs

The demo API (the node's own pipeline and settings) on ordinary and difficult inputs, in one run
of `python -m scripts.reliability_check` on the development laptop (4 December 2026). The photo is
the public author photo whose labels are in [`demo/samples/`](../demo/samples); the video is
korea 2-1, a 33.8 s internet clip used in no evaluation and not labelled, so its alerts are
checked for repeatability, not correctness.

| Input | Expected | Observed |
| --- | --- | --- |
| Public photo with two workers | Each of its 3 labelled items answered as labelled | All 3 match: right-hand worker helmet wearing, vest not wearing; left-hand worker vest wearing |
| The same photo again | Identical answer | Identical |
| Plain grey photo, no people | No worker, no machine | 0 workers, 0 machines |
| The photo at 15% brightness | No worn item called missing | Both workers checked and left can't tell; no alarm, so the missing vest is not reported |
| The photo shrunk to a quarter, as from a far camera | No worn item called missing | 2 workers found, 1 checked (the other dropped as hidden); 1 item called not wearing, none of them a worn one |
| Corrupt photo | Refused with a message | 400 "not a photo this machine can read" |
| Text file named `.mp4` | Refused with a message | 400 "not a video this machine can read" |
| Ordinary video, twice | Finishes; the same alerts both times | 3 alerts (1 no vest, 2 no helmet) at the same times in both runs; 41 s and 57 s for 33.8 s of video |
| Video stopped after 10 checks | Stops cleanly; confirmed alerts kept | Stopped after 11 checks, no error, 0 alerts confirmed by then |
| Hub down for 2 minutes during a run | Events wait on disk and arrive when it is back | 3 of 3 events within 7.06 s, 12 of 12 files identical ([outage test](#tests-and-measurements)) |

All 11 cases of the script behaved as expected. In the dark photo the system refused to judge
rather than guess, which leaves that violation to the officer.

## Measured on a Raspberry Pi 3

We could not get a Raspberry Pi 5, the board the design targets, so these measurements are on a
**Raspberry Pi 3 Model B**: 1 GB of memory, four 1.2 GHz cores, 64-bit Raspberry Pi OS (Trixie),
Python 3.13.5. The node ran without Docker (`scripts/pi_demo_native.sh`), with ncnn 1.0.20261020,
onnxruntime 1.32.0 and opencv-python-headless 5.1.0.95 installed from prebuilt wheels and no
PyTorch. Swap was 903 MiB plus a 1 GB swap file.

**Detector alone** (`scripts/benchmark_node`, 10 minutes on a recorded clip):

| Detector | Input | Frames in 600 s | Median per frame | p95 per frame | Frames per second | `vcgencmd get_throttled` |
| --- | --- | --- | --- | --- | --- | --- |
| Fine-tuned YOLOE-26n v2, FP32 NCNN, 4 threads | 800 px | 420 | 1446 ms | 1517 ms | 0.7 | `0x60000`: frequency capped and throttled during the run, no under-voltage |

**Full node** with `configs/pi3.yaml` (640 px detector, CHD on up to 4 crops per frame, 2 checks per
second of video), sending to the hub on a laptop over a phone hotspot. Frames per second and
temperature are the node's own reports to the hub, sent every 30 s:

| Clip | Frames per second | CPU temperature | Alerts at the hub |
| --- | --- | --- | --- |
| korea 1-1 | 0.59 | 67.7 °C | 0 (the Pi restarted after 25.5 s of video) |
| korea 1-1, second run | 0.50 | 70.4 °C | 0 (run stopped before the clip ended) |
| Foundation 2-2 | 0.9 | 68.8 °C | 0 (run stopped before the clip ended) |

The hub accepted the node's health check and every 30 s report (HTTP 200) over the hotspot.

## Check rate and alerts

How many checks per second the node needs before its alerts stop working. S2 was replayed on the
three development clips (korea 1-1, the korea 1-2 subset and korea 4-3: 103 labelled violations,
0.19 h, the clips S2's settings were chosen on) from its saved detector and PPE outputs at 5
checks per second, keeping every check, then only one check every 0.5, 1 and 2 seconds of video.
No model was rerun. Each alert is matched to the labelled violations as in the system evaluation;
time to alert is video time from the start of the violation to the confirmed alert, before
delivery. Intervals are 95% (Wilson for violations caught, exact Poisson for false alarms).

The node's vote, 4 flagged checks out of the last 5 within 2 s (`configs/default.yaml`):

| Checks per second | Violations caught | False alarms per hour | Time to alert, median and p95 |
| --- | --- | --- | --- |
| 5 | 70 of 103 = 68.0% (58.4 to 76.2) | 9 = 47.1 (21.6 to 89.5) | 0.5 s, 4.8 s |
| 2 | 27 of 103 = 26.2% (18.7 to 35.5) | 3 = 15.7 (3.2 to 45.9) | 2.8 s, 8.6 s |
| 1 | 0 of 103 = 0% (0 to 3.6) | 0 (0 to 19.3) | no alert |
| 0.5 | 0 of 103 = 0% (0 to 3.6) | 0 (0 to 19.3) | no alert |

The same vote with its time limit stretched to cover 5 checks (2.5 s at 2 checks per second,
5 s at 1, 10 s at 0.5), a setting the node does not use:

| Checks per second | Violations caught | False alarms per hour | Time to alert, median and p95 |
| --- | --- | --- | --- |
| 2 | 35 of 103 = 34.0% (25.6 to 43.6) | 3 = 15.7 (3.2 to 45.9) | 2.8 s, 7.4 s |
| 1 | 24 of 103 = 23.3% (16.2 to 32.3) | 2 = 10.5 (1.3 to 37.8) | 5.0 s, 13.0 s |
| 0.5 | 18 of 103 = 17.5% (11.3 to 25.9) | 0 (0 to 19.3) | 7.0 s, 19.0 s |

- **Slowest rate that still works: 2 checks per second.** With 4 flagged checks needed within 2 s,
  the vote cannot confirm anything below 1.5 checks per second; at 1 and 0.5 the replay raised no
  alert. At 2 checks per second S2 catches 26.2% of the violations, against 68.0% at 5.
- **No rate meets the [definition of success](../README.md#definition-of-success) on these clips.**
  5 checks per second comes closest on recall (68.0% against 70%), with 47 false alarms per hour
  against 6.
- **The Pi 3 does not reach 2 checks per second.** The full node ran at 0.33 to 0.9 frames per
  second on the Pi 3. On a live camera that is below the 1.5 the vote needs, so the node's
  settings would raise no alert. On a recorded video the node checks by video time (every 0.5 s of
  video with `configs/pi3.yaml`), so it keeps the vote but runs 2.2 to 6.1 times slower than the
  video plays.
- **korea 1-1 on the Pi 3.** In this replay S2's first alert on korea 1-1 comes at 26.2 s of video
  at 5 checks per second, and there is none on the whole clip at 2 checks per second. The Pi 3 run
  of that clip stopped at 25.5 s of video. The replay uses the 800 px detector and up to 8 crops;
  the Pi 3 ran the 640 px detector and up to 4 crops.

## Still to measure on the Pi

| Measurement | Plan task |
| --- | --- |
| Detector milliseconds per frame, memory and temperature over 10 minutes | S1-7 |
| PPE model batch time on the Pi | S1-8 |
| INT8 against FP32: speed and the share of FP32's person boxes kept | S1-9 |
| One-hour run: frames per second, peak memory, temperature, throttling, clip encode time | S4-7 |
| Android notification with the internet off, Wi-Fi cut and power cut | S0-4b, S4-2, S4-6 |

The procedures are in [the Pi setup guide](guides/pi-setup.md).

## Guides

- [Run the node and the hub](guides/run-node.md): install, test, export, recorded video, cameras,
  Docker and the phone check.
- [Prepare a Raspberry Pi](guides/pi-setup.md).
- [Install the offline bundle on a Pi](guides/pi-handoff.md).
