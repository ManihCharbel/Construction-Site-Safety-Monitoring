# Foundation implementation and PPE handoff

<!-- reader-summary:start -->

## Summary

What was built first so the rest could follow: the path from a recorded video to three photos and a clip, the hub that receives and stores events, the Docker set-up, the export of a trained detector to a form the Pi can run, and the written privacy rules. It also explains how to install and test, how to export and run the detector, how to start the hub and the boundary where the PPE module plugs in, and lists the acceptance work that is still open.

## Definitions

| Term | Meaning |
| --- | --- |
| Camera node | A small computer attached to one camera. It runs the whole analysis by itself, with no cloud and no server. |
| Hub | A second small computer on the site's local Wi-Fi. It receives events from the camera nodes, stores them and serves a web page to the safety officer. |
| Event | One confirmed violation, sent as a short message with three highlighted photos and a short video clip. |
| Detector | A neural network that looks at an image and draws a box around every object it recognises (here people and construction machines), with a class name and a confidence. |
| NCNN and ONNX | File formats a trained model is exported to so it can run without PyTorch. NCNN is the fastest on the Raspberry Pi; ONNX Runtime is the portable alternative. |
| Parity check | Running the original model and its exported copy on the same images to confirm they give the same boxes. |
| Docker | Packages a program with everything it needs into a container that runs the same on any computer. Docker Compose starts several containers together. |
| FastAPI and SQLite | FastAPI is a Python web framework used by the hub. SQLite is a database stored in one file. |
| ntfy | A small notification server that runs on the hub and pushes alerts to a phone over local Wi-Fi. |
| H.264 and FFmpeg | H.264 is the video format phones play. FFmpeg is the program that encodes it. The Pi 5 has no hardware encoder, so a clip is encoded in software only after a violation is confirmed. |
| Store and forward | If the Wi-Fi drops, the node keeps its events in a local queue and sends them when the link returns, so none is lost or duplicated. |
| PPE model | A second detector that runs on each worker's crop and looks for helmets and vests (or their absence). It is an existing public model; the project does not train it (decision D9). |
| Raspberry Pi 5 | A credit-card-sized computer used as the camera node and as the hub. The target has 4 GB of memory and no graphics card, so everything runs on its processor (CPU), at about 5 frames per second per camera. |
| Pi bring-up | Setting up a new Raspberry Pi and measuring that the software runs on it: camera, speed, memory and temperature. |
| CI | Continuous integration: automatic tests and style checks that run on every proposed change before it is accepted. |

<!-- reader-summary:end -->

---














This work prepares the recorded-video and local delivery path before the PPE
module is integrated. The shared schema and event-message specification are
unchanged. The detector training scripts, notebooks, labels, recorded scores,
PPE settings, and decision entries are preserved.

## What is available

- S0-4a: CPU-only NCNN/ONNX detection, recorded-video entry point, detection log,
  three highlighted JPEGs and an MP4 for an explicitly requested stand-in event.
- S0-4b: photos-first event reception, SQLite metadata, immutable evidence,
  delayed clip upload, an offline evidence page and a persistent ntfy outbox.
  The small node upload queue makes this path recoverable after disconnection;
  it is the delivery foundation for S4-2, not completion of Stage 4.
- S0-9: hub Dockerfile, Compose with local ntfy and persistent volumes, CI image
  build and health check.
- S1-6: off-device export and a 20-image parity checker, with a class-order
  manifest and model checksums. Scripts are implemented; real-model parity is
  still a required measurement.
- S1-7 preparation: detector-only CPU benchmark and Pi setup instructions.
  Hardware bring-up and timings remain unverified.
- S0-7: written privacy and retention rules. Team agreement and permission
  records remain human acceptance steps.

No task is declared merged or accepted by these files. Use the existing plan's
acceptance checks and PR review process. Dependent branches are prepared for
review; merge their prerequisites before merging dependent work.

## Install and test

Use Python 3.11 as specified by the project. On a laptop:

Install FFmpeg with libx264 before the media tests or evidence demonstration.
On Debian/Pi OS use the distribution's `ffmpeg` package. On Windows install an
FFmpeg build and add it to PATH, or set `FFMPEG_BINARY` to the executable's
absolute path. Check `ffmpeg -encoders` for `libx264`. Encoding is software-only
after confirmation. Detection-only mode needs no encoder.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,export-check]"
python -m pytest
python -m ruff check .
python -m ruff format --check .
```

On Linux activate with `source .venv/bin/activate`. The node runtime imports
neither PyTorch nor Ultralytics. The `onnx` extra installs CPU ONNX Runtime;
the existing `pi` extra installs the NCNN bindings on ARM64.

## Export the existing detector off-device

Do this in the training environment, where Ultralytics and conversion tools are
available. Supply a local checkpoint, use a new filename for every version,
and keep all artifacts outside Git. This does not train the model.

```bash
python -m training.export --weights /path/to/detector_v2.pt --format onnx
python -m training.export --weights /path/to/detector_v2.pt --format ncnn
```

The exporter writes a JSON manifest next to each model. Copy both the model and
its manifest to the node; for NCNN copy the `.param`, `.bin` and JSON together.
The manifest contains the original ordered labels, input size, output layout,
blob names and SHA-256 checksums. Never substitute `detector.classes` for that
ordered map: person is class 11 in the current trained detector, not class 0.
The configured classes remain an allow-list. This work does not decide whether
the node should act on `truck` or `cement_truck`.

Copy the new detector runtime and clip-encoding keys from the shipped config
into older local configs. Missing keys fail early with an update message.
Existing PPE thresholds and model choices are not changed.

Both raw one-to-many outputs and NMS-free Nx6 outputs are supported. Raw outputs
use class-aware NMS; Nx6 outputs receive confidence filtering without another
suppression pass. Export and parity select the same inference head. NCNN can
fall back to the one-to-many head, so its results must be measured rather than
assumed identical to another head. See the official
[Ultralytics export documentation](https://docs.ultralytics.com/modes/export/)
and [output-layout guide](https://docs.ultralytics.com/guides/end2end-detection/).

The export head may differ from the head used for the recorded training results.
Passing parity does not transfer those accuracy scores: run the existing machine
and tuning-video diagnostics for the selected exported artifact too.

Create a text file listing exactly 20 distinct development image paths, not
held-out footage, and run:

```bash
python -m training.parity_check --weights /path/to/detector_v2.pt \
  --exported /path/to/detector_v2.onnx --images /path/to/development-images.txt \
  --output /path/to/parity-onnx.json
```

Run again for the NCNN `.param` on a machine with NCNN available. Missing or extra
boxes fail the check; matched same-class boxes need IoU at least 0.9. All-empty
comparisons do not count as successful validation. No real parity result is
claimed until these commands have run with the team's checkpoint.

## Run recorded-video detection

Use permitted tuning footage only. Missing models fail locally without any
automatic download. Configure writable evidence and queue directories in a local
copy of `configs/default.yaml` (the shipped `/data` paths suit containers/Pi).

```bash
python -m edge_camera.run --config configs/default.yaml \
  --model /path/to/detector_v2.onnx --video /path/to/permitted-tune.mp4 \
  --output /path/to/new-run
```

Normal mode writes `detections.jsonl` and `run.json`. It produces no violation
events because PPE and zone decisions have not run. Video processing samples at
`node.target_fps`; timestamps are based on video time, not processing latency.
The run directory cannot be reused accidentally.

For the S0-4a transport demonstration only, add `--demo-event --demo-at 3`.
The runner uses a detected person at or after that source-video time to make
one `no_helmet` stand-in, as the plan specifies. It prefixes the camera with
`demo-`, visibly marks all media `DEMO ONLY`, marks the notification as a demo,
and records `ppe_evaluated: false`. This is never PPE evidence or evaluation
ground truth. The box in the short demo clip is the fixed confirmation box;
future real events must supply the appropriate per-frame highlighting.

## Start the hub

For a local API check:

```bash
python -m uvicorn site_server.app:app --host 127.0.0.1 --port 8000
```

Environment settings (`HUB_DATA_DIR` and `HUB_PUBLIC_URL` from the existing hub
branch are also accepted when the corresponding `SITE_SAFETY_*` override is absent):

| Setting | Purpose |
|---|---|
| `SITE_SAFETY_DATA` | Persistent hub directory; default `data/hub` |
| `SITE_SAFETY_MAX_FILE_BYTES` | Per-file upload limit; default 32 MiB |
| `SITE_SAFETY_PUBLIC_URL` | Hub URL reachable by the phone and ntfy server |
| `NTFY_URL` | Local ntfy server base URL; empty disables notification delivery |
| `NTFY_TOPIC` | Local topic; default `site-alerts` |

`POST /events` accepts the existing named `first_photo`, `clearest_photo` and
`last_photo` multipart parts, or three repeated `photos` parts. `event` contains
the unchanged Event JSON. Photo filenames must match the declaration; mixing
the two photo conventions is rejected. An optional initial `clip` is accepted.
`POST /events/{event_id}/clip` accepts the existing multipart `clip` part;
`PUT` with a `file` part remains supported too. The uploader uses the named
photo/POST-clip protocol so it can also send to the existing hub proposal.
`GET /events/{event_id}/metadata` always returns JSON: the unchanged Event under
`event` plus hub-owned `clip_pending`. The shorter `/events/{event_id}` URL
serves HTML to browser requests and JSON to programmatic requests. The wire Event itself has no new fields.
The explicit phone page alias is `/events/{event_id}/view`; declared files are under
`/events/{event_id}/files/{filename}`.

Repeating identical metadata and files succeeds without creating another event.
Conflicting metadata or file content returns 409 instead of replacing evidence.
The persistent notification outbox retries failed ntfy publications. Delivery is
at least once: a crash after ntfy accepts a message but before SQLite records the
acknowledgement can cause a repeated notification, but not a duplicated event.

Add `--upload` to the demo runner to send the photos before encoding and sending
the clip. Network failure leaves the queue on disk. After reconnection:

```bash
python -m scripts.retry_uploads --config /path/to/local-config.yaml
```

Add `--watch` for repeated attempts at `delivery.retry_seconds`. Keep evidence
files until their retention
period ends; successful uploads remove queue entries, not the evidence.

The command prints pending-event and error counts and exits nonzero while
anything remains queued, including an unfinished clip. An OS lock prevents two
uploaders draining the same queue. A malformed entry is retained and reported
while later valid entries can still be sent. If power is lost before an
in-memory clip finishes encoding, photos may already be durable but the clip
requires recovery/re-creation. Full node power-cycle handling remains Stage 4
acceptance rather than a completed foundation guarantee.

## Docker and the Android acceptance check

`docker compose up --build -d` starts the hub and ntfy on loopback by default.
For a phone on an isolated local Wi-Fi network, set `SITE_SAFETY_BIND_IP` to the
hub's LAN address, `SITE_SAFETY_PUBLIC_URL` to `http://<hub-LAN-IP>:8000` and
`NTFY_PUBLIC_URL` to `http://<hub-LAN-IP>:8080`. In PowerShell, set these using
`$env:NAME='value'` before starting Compose. The phone and ntfy container must
both be able to reach the hub URL. Do not use `localhost` as the phone's hub URL.

Subscribe in the Android ntfy app to the local server and `site-alerts` topic;
enable its persistent connection for self-hosted/offline delivery. Disconnect
internet access while preserving local Wi-Fi, send the marked demo, verify the
photo notification, and open its three photos and playable clip. Cut Wi-Fi for
two minutes, produce an event, reconnect and retry the queue. Record the result.
No Android or Wi-Fi test is claimed by the automated software tests.

### Workstation recovery trial (S4-2)

On the workstation, Docker Compose ran the hub and self-hosted ntfy on local
ports. The node queued three synthetic events with H.264 evidence while both
services were stopped for two minutes. The retry command ran with `--watch`
and kept retrying every 10 seconds. After the hub came back, it
received all three events within 7.06 seconds of the first healthy response
observed by the test. All twelve evidence files matched the originals
byte-for-byte. After ntfy was started separately, it published one message per
event. Each message pointed to the expected event URL and linked to its first
photo. The hub stored one row per event and acknowledged all three messages.
The physical Wi-Fi outage and Android notification checks still require the
site setup.

Images and packages must be fetched during preparation. Use `docker save` and
`docker load` to transfer prepared images when installing without internet.
The hub and ntfy services use persistent named volumes and restart automatically.
The node ARM64 image belongs to S2-7 and is not supplied as a completed node
deployment here. See [ntfy installation](https://docs.ntfy.sh/install/).

This foundation follows the design's isolated trusted-LAN/no-account model.
Anyone with access to these LAN services can access evidence or publish events;
do not expose them through router port forwarding or public hosting. Officer
review actions, history filtering and the full dashboard remain S4 work.

## PPE integration boundary

`Detector.detect(full_resolution_bgr_frame, frame_index)` returns
`list[edge_camera.schema.Detection]` in full-resolution pixel coordinates. It
returns person and allowed machine detections from one full-frame inference.
No tracker, identity, extra person model, PPE model, or PPE rule is added.

The PPE owner can consume these detections and the original frame, review/reuse
the existing `gate.py` branch, implement `ppe.py`, and return the existing `Crop`
and `PPEResult` types.
The existing quality-gate/PPE config sections and tri-state enum remain intact.
`write_photos` consumes an existing confirmed `Event`; it does not decide which
worker violates a rule. Real-event voting/rules belong to S2/S4, and must replace
the explicit demonstration path rather than silently treating detection as PPE.

## Remaining acceptance work

- Run real checkpoint exports and 20-image parity on both supported runtimes.
- Run the Pi benchmark, camera bring-up and restart checks with actual hardware.
- Perform the Android/offline notification check and Docker build where available.
- Complete footage source URLs and permission evidence; do not invent these.
- Review v2 pseudo-labels and resolve the pending class/decision entries as a team.
- Obtain the required independent PR approval and green CI before merging.

The PPE candidate benchmarks, PPE model selection, quantization that depends on
that selection, quality gate, PPE inference and tri-state decisions remain with
the PPE owner. Geometry, production event rules, live deployment, event-level
evaluation and the final report follow integration; they are not prerequisite
completion claims in this foundation.

## Existing unmerged work

Remote branches already propose `s0-4a-laptop-pipeline`, `s0-4b-hub-minimum`,
`s2-2-quality-gate` and `s2-4-persistence-vote`. They are not on the current main
branch. Their source and branch tips are preserved. The gate and vote modules
can consume the shared Detection objects; reuse that work rather than rewriting
it. The hub keeps the named-photo and POST-clip wire protocol as described above.

The earlier laptop runner/evidence helpers and hub Python APIs are separate
implementations from this proposal. This work does not claim that both runners
or both stores can be merged wholesale or share an existing live data directory.
Reviewers should select one implementation per task and port required fixes
explicitly. The PPE owner still controls gate/PPE integration and model choice.

H.264/yuv420p is used for browser video; see the
[MDN codec guide](https://developer.mozilla.org/en-US/docs/Web/Media/Guides/Formats/Video_codecs).
The MP4 faststart option is described in the
[FFmpeg format documentation](https://ffmpeg.org/ffmpeg-formats.html).
