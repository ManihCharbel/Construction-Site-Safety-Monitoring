# Demo: the Pi runs the model, a laptop shows the dashboard

The Pi runs the detector and PPE model on a video from the internet and sends each confirmed
alert over Wi-Fi to the hub on a laptop. The laptop shows the officer dashboard at `/site`.

```
video on the Pi ──> model on the Pi ──(Wi-Fi)──> hub + dashboard on the laptop
```

Both devices must be on the **same Wi-Fi**. University and office Wi-Fi often block devices from
talking to each other; a **phone hotspot** works.

## 1. Laptop: get the code

```bash
git clone https://github.com/ManihCharbel/Construction-Site-Safety-Monitoring.git
cd Construction-Site-Safety-Monitoring
git switch site-dashboard
```

If the folder already exists: `git fetch` then `git switch site-dashboard` and `git pull`.

## 2. Laptop: start the dashboard

Windows (needs Python 3.11):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start_dashboard.ps1
```

macOS or Linux:

```bash
python3 -m venv .venv && .venv/bin/pip install -q -e .
SITE_SAFETY_DATA=data/hub .venv/bin/python -m uvicorn site_server.app:app --host 0.0.0.0 --port 8000
```

It prints the dashboard address, for example `http://192.168.43.20:8000/site`. Open it in a browser.
The laptop's address is the number in that link (on Windows also `ipconfig`, on macOS
`ipconfig getifaddr en0`).

**Windows firewall, once:** open PowerShell **as administrator** and run

```powershell
New-NetFirewallRule -DisplayName "SiteSafe dashboard" -Direction Inbound -Protocol TCP -LocalPort 8000 -Action Allow -Profile Any
```

On macOS, click **Allow** when it asks about incoming connections.

## Test a video or photo from the dashboard (no Pi needed)

The **Test a video or photo** tab (`/site#test`) lets anyone upload a video or photo in the browser. A photo is one check: each worker's helmet and vest, without an alert. The model runs on
the laptop, the video plays with every detection drawn on it, and each confirmed problem becomes a
normal alert in the Alerts tab, with three photos and a clip. It needs the models on the laptop:

```bash
.venv/Scripts/python -m scripts.fetch_release --only node      # macOS/Linux: .venv/bin/python
```

After the upload the first picture appears, with two optional modes:

- **Restricted zone:** click the corners of a no-go area on the ground (several zones allowed).
  A worker whose feet stay inside it raises "In restricted zone".
- **Measure ground → danger zones:** click the 4 corners of a rectangle on the ground whose size
  you know, in order (a shipping container, a parking space), and type its two side lengths.
  The ground is then mapped in metres: every **moving** machine gets a circle of its danger
  radius (`geometry.danger_radius_m`, e.g. 8 m for an excavator) drawn on the video, and a
  worker inside it raises "Near a moving machine". On an internet video these metres are an
  estimate; four corners always fit exactly, so nothing checks the measurement as
  `scripts/calibrate.py` does for a real camera.

Without a measurement the zones are drawn on the picture (`use_image_space_zones`) and danger
zones stay off.

`start_dashboard.ps1` turns the tab on when the models are there; the Pi can send alerts at the
same time. On macOS or Linux start it with
`.venv/bin/pip install -q -e ".[demo]" && .venv/bin/python -m demo --host 0.0.0.0 --hub-data data/hub`.
Uploaded videos stay on the laptop and are deleted when it stops.

## 3. Pi: get the code and the models

On the Pi (**64-bit** Raspberry Pi OS Lite, see [Pi setup](pi-setup.md)):

```bash
git clone https://github.com/ManihCharbel/Construction-Site-Safety-Monitoring.git
cd Construction-Site-Safety-Monitoring
git switch site-dashboard
python3 -m scripts.fetch_release --only node      # the models from the v1.0 release
mkdir -p footage
```

If the repository is private, `fetch_release` cannot download: download
`yoloe26n_v2_800_ncnn_model.zip`, `chd.onnx`, `chd.json` and `SHA256SUMS.txt` from the v1.0 release
page in a logged-in browser, copy them to `data/release/` on the Pi and run
`python3 -m scripts.fetch_release --from-dir data/release --only node`.

## 4. Pi: run a video

Copy a construction video (one whose licence allows reuse) into `footage/`. Use the **laptop's**
address: the Pi sends the alerts to it. There are two ways to run; both stop early with a clear
message if the laptop does not answer.

**Small Pi (Pi 3, 1 GB): without Docker**

```bash
.venv/bin/python -m scripts.fetch_release --only node detector   # after the first run creates .venv
./scripts/pi_demo_native.sh <laptop-address> video.mp4
```

The first run installs FFmpeg and a Python environment and turns on 2 GB of swap (it asks for the
sudo password). Before the first run `.venv` does not exist yet; use `python3 -m scripts.fetch_release`
for the models instead. It uses `configs/pi3.yaml`: the 640 px detector, 2 checks per second and
smaller buffers. A Pi 3 is several times slower than the video, so a one-minute clip can take
five minutes or more; alerts still arrive. Use a short video at 720p or smaller. These settings are
for the demo only; results in the docs use `default.yaml` on a Pi 5.

**Pi 5, or to inspect the exact container: with Docker** (install Docker first, see [Pi setup](pi-setup.md))

```bash
./scripts/pi_demo.sh <laptop-address> video.mp4
```

The first run builds the node image (10 to 20 minutes on a Pi 5); later runs start at once.

## What you see

- Within 30 seconds the dashboard shows the camera `cam1` as working, with frames per second and
  the Pi's temperature.
- Confirmed alerts appear within 10 seconds, with three photos and the clip. Confirm or Dismiss.
- About 90 seconds after the video ends, `cam1` shows offline: it stopped reporting.

Phone alerts (ntfy) are off in this setup; the hub runs without an ntfy server.
