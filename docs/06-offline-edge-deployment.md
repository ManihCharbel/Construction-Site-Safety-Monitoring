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
- **CPU budget:** the Pi estimate is about 155 ms per frame with 8 workers,
  within the 200 ms that 5 frames per second allows. The detector exports match PyTorch exactly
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
