# Pi handoff

<!-- reader-summary:start -->

## Summary

What the team has to do to run the system on a real Raspberry Pi with no internet: download the offline bundle that the automatic build produces (program images and source), copy in the model files, a test clip and the camera calibration, load the images, start the node and the hub and check the results. It also lists the acceptance checks that remain.

## Definitions

| Term | Meaning |
| --- | --- |
| Raspberry Pi 5 | A credit-card-sized computer used as the camera node and as the hub. The target has 4 GB of memory and no graphics card, so everything runs on its processor (CPU), at about 5 frames per second per camera. |
| Camera node | A small computer attached to one camera. It runs the whole analysis by itself, with no cloud and no server. |
| Hub | A second small computer on the site's local Wi-Fi. It receives events from the camera nodes, stores them and serves a web page to the safety officer. |
| Docker | Packages a program with everything it needs into a container that runs the same on any computer. Docker Compose starts several containers together. |
| CI | Continuous integration: automatic tests and style checks that run on every proposed change before it is accepted. |
| NCNN and ONNX | File formats a trained model is exported to so it can run without PyTorch. NCNN is the fastest on the Raspberry Pi; ONNX Runtime is the portable alternative. |
| CHD | Construction-Hazard-Detection: a published PPE detector (YOLO26n) by a third party. It is the PPE model the system uses. |
| Detector | A neural network that looks at an image and draws a box around every object it recognises (here people and construction machines), with a class name and a confidence. |
| PPE model | A second detector that runs on each worker's crop and looks for helmets and vests (or their absence). It is an existing public model; the project does not train it (decision D9). |
| Homography | A mapping from image pixels to positions on the ground plane, fitted from at least four points whose ground positions are known. It lets the system measure distances in metres. |
| Offline | Nothing needs the internet while the system runs. Alerts travel over the site's own Wi-Fi. |

<!-- reader-summary:end -->

---














The `node-container` workflow checks AMD64 and emulated ARM64. Its ARM64 job
builds the node and hub, runs the synthetic model/evidence checks without a
network, checks hub HTTP health, and saves all three ARM64 runtime images.
The `pi-offline-bundle` artifact appears only after those steps pass. It expires
after seven days, so download and keep the approved bundle privately.

The bundle contains `source.tar`, `SOURCE_COMMIT`, three image archives under
`images/`, and `SHA256SUMS`. These images contain program code and dependencies.
Models, calibration, footage and evidence are external to them. The bundle alone
is not a completed deployment or a measurement of Pi speed or model accuracy.

## Files the team must supply

Copy these into the extracted `site-safety/` source directory:

| File | Purpose |
| --- | --- |
| `weights/detector/export/yoloe26n_v2_800_ncnn_model/model.ncnn.param` | Selected trained detector graph |
| `weights/detector/export/yoloe26n_v2_800_ncnn_model/model.ncnn.bin` | Matching trained detector weights |
| `weights/detector/export/yoloe26n_v2_800_ncnn_model/model.ncnn.json` | Export metadata and checksums |
| `weights/ppe/chd.onnx` | Selected CHD PPE model |
| `weights/ppe/chd.json` | PPE class map and checksum |
| `footage/input.mp4` | A permitted development clip for the first run |
| Camera YAML under `configs/cameras/` | Actual measured calibration, if using geometry |

The two model adapters validate the manifests and model checksums at startup.
Use the approved exported files together; renaming an unrelated model does not
make it compatible. The earlier local Vinayakmane files are not this bundle.

## Run on the Pi

Prepare 64-bit Raspberry Pi OS Lite and Docker on the 4 GB Pi 5 before the offline test. Then, from
the downloaded bundle directory:

```bash
sha256sum -c SHA256SUMS
tar -xf source.tar
for image in images/*.tar; do docker load -i "$image"; done
cd site-safety
cp .env.pi.example .env.pi
```

Add the approved external files above. Edit `.env.pi`: set the actual Wi-Fi IP,
clip filename and actual capture timestamp including timezone. Verify loaded
images report `linux/arm64` using `docker image inspect`. Start with recorded
video while camera selection is undecided:

```bash
docker compose --env-file .env.pi -f docker-compose.yml -f compose.pi.yaml --profile video config --quiet
docker compose --env-file .env.pi -f docker-compose.yml -f compose.pi.yaml --profile video up --no-build --pull never
```

For a USB camera, use `--profile usb` instead, set its device in `.env.pi`, and
run detached with `up -d --no-build --pull never`. CSI/ribbon cameras require the
native Picamera2 setup described in [the full-node guide](full-node.md); the
generic image is for USB/video. Add the real camera geometry argument through
a local Compose override when testing zones.

## Acceptance still required

- Run the actual selected models on permitted video and inspect detections,
  confirmed alerts, all three highlighted photos and the clip.
- Open the hub on an Android phone on the same Wi-Fi and subscribe to local ntfy
  as described in [the full-node guide](full-node.md). Verify the alert link and
  media with internet disconnected.
- Disconnect and restore Wi-Fi; restart the node and hub; verify pending events
  arrive and existing evidence survives. Test an actual power cut on the Pi.
- Measure full-pipeline FPS, memory, temperature, clip encoding time and delivery
  delay on the Pi. Use `--profile` on the full node and review interval FPS and
  encoder waits in `metrics.jsonl`. Follow the [4 GB acceptance run](pi-setup.md#4-gb-acceptance-run)
  and record the results in `docs/benchmarks.md`.
- Complete measured ground calibration, parked/moving-machine controls, locked
  evaluation and independent review described in [the verification report](REPORT.md).

Buzzer/GPIO and camera-health acceptance are separate project deliverables.
Do not mark the whole project finished on the basis of Docker checks.
