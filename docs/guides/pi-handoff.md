# Pi handoff

The `node-container` workflow checks AMD64 and emulated ARM64. Its ARM64 job
builds the node and hub, runs the synthetic model/evidence checks without a
network, checks hub HTTP health, and saves all three ARM64 runtime images.
The `pi-offline-bundle` artifact appears only after those steps pass. It expires
after seven days, so download and keep the approved bundle privately.

The bundle contains `source.tar`, `SOURCE_COMMIT`, three image archives under
`images/`, and `SHA256SUMS`. These images contain program code and dependencies.
Models, calibration, footage and evidence are external to them. The bundle alone
is not a completed deployment or a measurement of Pi speed or model accuracy.

## Files to add

The models come from the [v1.0 release](https://github.com/ManihCharbel/Construction-Site-Safety-Monitoring/releases/tag/v1.0): run
`python -m scripts.fetch_release --only node` in the extracted `site-safety/` directory, or copy
the files there by hand. The clip and the calibration come from the team:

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
native Picamera2 setup described in [the run guide](run-node.md#the-full-node); the
generic image is for USB/video. Add the real camera geometry argument through
a local Compose override when testing zones.

## Acceptance still required

- Run the actual selected models on permitted video and inspect detections,
  confirmed alerts, all three highlighted photos and the clip.
- Open the hub on an Android phone on the same Wi-Fi and subscribe to local ntfy
  as described in [the run guide](run-node.md#the-full-node). Verify the alert link and
  media with internet disconnected.
- Disconnect and restore Wi-Fi; restart the node and hub; verify pending events
  arrive and existing evidence survives. Test an actual power cut on the Pi.
- Measure full-pipeline FPS, memory, temperature, clip encoding time and delivery
  delay on the Pi. Use `--profile` on the full node and review interval FPS and
  encoder waits in `metrics.jsonl`. Follow the [4 GB acceptance run](pi-setup.md#4-gb-acceptance-run)
  and record the results in [offline edge deployment](../06-offline-edge-deployment.md#still-to-measure-on-the-pi).
- Complete measured ground calibration, parked and moving machine controls and
  independent review ([zones and machines](../05-zones-and-machines.md#evidence)).

Buzzer/GPIO and camera-health acceptance are separate project deliverables.
Do not mark the whole project finished on the basis of Docker checks.
