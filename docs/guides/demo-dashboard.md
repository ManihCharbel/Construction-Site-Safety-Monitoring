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

## 3. Pi: get the code and the models

On the Pi (64-bit Raspberry Pi OS with Docker installed, see [Pi setup](pi-setup.md)):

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

Copy a construction video (one whose licence allows reuse) into `footage/`, then:

```bash
./scripts/pi_demo.sh <laptop-address> video.mp4
```

The first run builds the node image (10 to 20 minutes on a Pi 5); later runs start at once.
The script stops early with a clear message if the laptop does not answer.

## What you see

- Within 30 seconds the dashboard shows the camera `cam1` as working, with frames per second and
  the Pi's temperature.
- Confirmed alerts appear within 10 seconds, with three photos and the clip. Confirm or Dismiss.
- About 90 seconds after the video ends, `cam1` shows offline: it stopped reporting.

Phone alerts (ntfy) are off in this setup; the hub runs without an ntfy server.
