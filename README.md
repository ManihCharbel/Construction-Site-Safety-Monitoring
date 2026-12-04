# Construction Site Safety Monitoring

[![ci](https://github.com/ManihCharbel/Construction-Site-Safety-Monitoring/actions/workflows/ci.yml/badge.svg)](https://github.com/ManihCharbel/Construction-Site-Safety-Monitoring/actions/workflows/ci.yml)
[![node-container](https://github.com/ManihCharbel/Construction-Site-Safety-Monitoring/actions/workflows/node-container.yml/badge.svg)](https://github.com/ManihCharbel/Construction-Site-Safety-Monitoring/actions/workflows/node-container.yml)

Offline safety monitoring for construction sites on small CPU-only camera computers (Raspberry Pi 5).
Course project for EECE 490/690 (Path A).

Each camera node runs the whole analysis on its own CPU: it finds people and machines, checks
helmets and vests, checks restricted zones and danger zones around moving machines, and turns a
confirmed violation into an alert with three highlighted photos and a short clip, pushed over the
site's own Wi-Fi to the safety officer's phone.


## User and problem

**The user** is the site safety officer. Today the officer walks the site in rounds and looks for
workers without a hard hat or a high-visibility vest, or standing where they should not. When the
officer sees one, the decision is to walk over and stop the work until it is fixed; a violation
the officer does not see is not fixed.

**How often it matters.** Construction had the most fatal work injuries of any US sector in 2023:
1,075 deaths, 39% of them from falls, slips and trips
([BLS](https://www.bls.gov/opub/ted/2025/fatal-falls-in-the-construction-industry-in-2023.htm)).
Construction also has the most fatal and nonfatal work-related traumatic brain injuries of any
sector, and workers who fell while wearing a helmet were less likely to injure their head
([NIOSH](https://www.cdc.gov/niosh/blogs/2022/construction-helmets.html)). PPE is often
missing: on road-construction sites in Ghana, inspectors found a hard hat on 27% of 389 workers
and a reflective vest on 44.5%
([Yankson et al., BMC Public Health, 2021](https://bmcpublichealth.biomedcentral.com/articles/10.1186/s12889-021-12376-2)).

**One case through the current workflow.** In the public-domain DVIDS clip 1009832 of the test
set, a worker on a ramp is seen without a helmet for 7 seconds of the shot. An officer on rounds
sees it only by walking past in those 7 seconds; an officer watching the camera instead would have
to look at it 360 times an hour to see two in three such violations
([officer stand-in](docs/04-system-vs-baselines.md#on-the-test-videos)). The cascade S alerted
0.4 s after the violation started, with three photos and a clip; the officer's decision, to walk
over or dismiss, stays the same.

## Definition of success

The team agreed on one condition. The system is useful if, on video it was never tuned on, all
three hold together:

- it catches **at least 70%** of violations (event recall),
- it raises **at most 6 false alarms per camera-hour**,
- the median alert reaches the officer **within 10 seconds** of the violation starting.

**Why these three, from the officer's work.** The officer receives each alert on a phone, looks
at three photos and a clip, and either walks over to the worker or dismisses it.

- **A missed violation** leaves a worker without a helmet or vest, or inside a danger zone, until
  someone happens to see them. Catching at least 7 in 10 means the system finds most of what the
  officer would otherwise have to find alone.
- **A false alarm** costs the officer a check and a walk for nothing, and, if believed, blames a
  worker who did nothing wrong. Too many and the officer stops trusting the alerts. The 6 per hour
  (one every 10 minutes per camera) comes from the architecture document, which takes it from
  alarm-management guidance (about 6 alarms per operator-hour, EEMUA 191 / ISA-18.2).
- **A late alert** is useless if the worker has moved on: within 10 seconds the officer still
  sees the worker in the same place, in the clip and on site.

The tool is worth using when it catches most violations and costs the officer less attention
than watching the cameras: fewer alerts to check than the looks it would take to see as many
violations. Each number is reported with its
95% interval, as the architecture document defines the metrics.

**Result.** On the held-out test videos no system meets the condition: S catches 83.3% with a
0.2 s median alert, but raises 110 false alarms per camera-hour (62 to 182) against 6; S2, the
node's settings, catches 85.5% with 191 (125 to 280)
([on the test videos](docs/04-system-vs-baselines.md#on-the-test-videos)).

## Results

- **Helmets and vests.** On 1,846 public hand-labelled images, the node's configuration (S2)
  catches **80%** of missing helmets and vests with false alarms on **4.8%** of worn items. It catches 25 points more than a colour rule and 21 to 27 points more than
  two zero-shot detectors, at about a quarter of their false alarm rate, and beats TinyCLIP on both
  (paired tests, Holm-corrected, p ≤ 0.013). ([details](docs/04-system-vs-baselines.md))
- **On the test videos.** As a whole alerting system, the cascade S catches **83.3%** of 276
  violations (helmet, vest, restricted zone) with **110 false alarms per camera-hour**, against
  76.4% and 389 for the colour rule and 88.8% and 389 for SH17 on the whole frame. No system meets
  the definition of success. With correct helmet and vest answers S would raise 7 false alarms per
  camera-hour, so the PPE check is where the false alarms come from
  ([details](docs/04-system-vs-baselines.md#on-the-test-videos)).
- **Detector.** One fine-tuned YOLOE-26n for people and 11 machine types, the size of the smallest
  YOLO. It finds **84 of 126 machines by their right type**, against 23 for the zero-shot model and
  2 for stock YOLO26n (p ≤ 2.4 × 10⁻⁹), and **91 of 103 people**, more than every public
  construction detector we tested, in 52 ms per frame on a laptop. ([details](docs/02-detector.md))
- **Training data.** The main machine dataset held 75,112 files for only 12,234 distinct photos, with the same shots in training and test. We cleaned it, added 3,352 people and
  1,791 machines automatically, and checked the labels by hand (2.3% missed, 2.2% wrong). Every
  kept and removed photo is listed. ([details](docs/01-training-data.md))
- **PPE model.** The chosen CHD model flags 109 of 168 missing helmets at
  **99% precision** and 104 of 126 missing vests at 85% precision on worker crops; workers it cannot
  judge are left as "can't tell" instead of guessed. ([details](docs/03-ppe-check.md))
- **Zones.** The ground mapping from one camera keeps distance errors under **0.15 m on
  10 m** in 300 simulated trials; a real restricted-zone crossing was caught on entry and cleared on
  exit, and replay matched the live node on all 259 frames. ([details](docs/05-zones-and-machines.md))
- **Offline delivery.** After a two-minute outage, all queued events arrived
  within 7.06 s with every file byte-identical; the full node peaks at **701 MiB** under a 3 GiB
  limit. ([details](docs/06-offline-edge-deployment.md))
- **Responsible ML.** No identity, a human confirms every alert, accuracy reported by data
  source and worker size, failure cases counted. ([details](docs/07-responsible-ml.md))

| System, on 1,846 public images | Missing items caught | False alarms on worn items |
| --- | --- | --- |
| **S2**, the node's configuration | **1,193 (80%)** | **121 (4.8%)** |
| **S**, the same cascade with its first settings | **1,113 (75%)** | **100 (3.9%)** |
| TinyCLIP zero-shot on head and torso crops | 1,111 (74%) | 322 (13%) |
| B3 zero-shot YOLOE-26n on the worker crops | 883 (59%) | 514 (20%) |
| B1 colour rule, no learned PPE model | 814 (55%) | 171 (6.7%) |
| B4 zero-shot YOLOE-26s on the whole frame | 1,011 (53%) | 607 (18%) |

S and S2 were both fixed before this benchmark; nothing was tuned on these images. The set is
public so anyone can reproduce the comparison.

## How it works

```mermaid
flowchart LR
    cam[Camera frame] --> det[YOLOE-26n detector<br/>people and machines]
    det --> gate[Quality gate]
    gate --> ppe[PPE model on<br/>person crops]
    ppe --> rule[Helmet and vest<br/>wearing / not / can't tell]
    det --> geo[Geometry<br/>restricted and danger zones]
    rule --> vote[Persistence vote<br/>by place, no IDs]
    geo --> vote
    vote --> ev[Event: 3 photos + clip]
    ev --> hub[Hub on local Wi-Fi] --> phone[Officer's phone]
```

| Stage | What it does |
| --- | --- |
| Detector | One fine-tuned YOLOE-26n finds people and construction machines in every frame. |
| Quality gate | Drops boxes too small, too hidden or too unsure to judge. |
| PPE | The Construction-Hazard-Detection model runs on full-resolution person crops. A rule decides helmet and vest: wearing, not wearing or can't tell. |
| Geometry | A per-camera homography maps people to the ground and checks restricted zones and danger zones around active machines. |
| Vote and rules | A violation must persist at the same place before it becomes an event. |
| Delivery | Evidence goes to the hub (FastAPI and SQLite) and to the phone through ntfy. |

The architecture is fixed in [`docs/architecture/Safety_Monitoring_Architecture_v2.3.docx`](docs/architecture/Safety_Monitoring_Architecture_v2.3.docx).
Every threshold lives in [`configs/default.yaml`](configs/default.yaml).

## When not to use it

| Situation | What the evidence shows |
| --- | --- |
| As the only safety control | S2 catches 80% of missing helmets and vests on the public benchmark, so about 1 in 5 is missed, and S raised 110 false alarms per camera-hour on the test videos. The officer confirms every alert; nothing is sanctioned automatically ([details](docs/07-responsible-ml.md)) |
| To identify, track or rate individual workers | The system has no worker ID, no face recognition and no per-worker history, by design ([details](docs/07-responsible-ml.md)) |
| Cameras far above the site, such as rooftop or crane cameras | Workers about 12 px tall at 640 px: 3.6% of people found on Peru Construction. Workers under 40 px are left unjudged ([details](docs/02-detector.md#peru-construction-reported-out-of-scope)) |
| Moving cameras: hand-held, panning, drones | Machine activity needs a still camera; a parked truck was flagged active on 34 of 34 samples while the view shifted ([details](docs/05-zones-and-machines.md)) |
| Danger zones in metres without a ground calibration | Without measured ground references only image-space restricted zones work; danger zones around machines need the calibration ([details](docs/05-zones-and-machines.md#how-to-calibrate-a-camera-and-draw-zones)) |
| Other equipment: gloves, goggles, harnesses, boots | Only helmets and vests are checked (D1) |
| Conditions not evaluated | Night and low light were not scored separately; helmets worn over head coverings were not tested; the offline push was built for the ntfy Android app, not iPhones |
| On a network open to the internet | The hub and ntfy have no user accounts; they must stay on the isolated site Wi-Fi ([details](docs/07-responsible-ml.md)) |
| On a Raspberry Pi 3 with a live camera | The node's vote needs at least 1.5 checks per second; the Pi 3 measured 0.33 to 0.9. Replayed at 1 check per second or fewer, S2 raised no alert on the development clips. No Pi 5 was available, so its speed is still an estimate ([details](docs/06-offline-edge-deployment.md#check-rate-and-alerts)) |

## Recommendation

**Who should use it.** A site safety officer who already does manual helmet and vest rounds, as an
extra pair of eyes on fixed cameras. Not management or HR, and not as a record for discipline.

**Under which conditions.**

- Fixed cameras where workers appear at least 40 px tall: close or mid-range views, not rooftop
  or crane cameras, in daylight.
- A node that reaches 5 checks per second. A Raspberry Pi 3 does not reach the 2 the vote needs on
  a live camera ([check rate](docs/06-offline-edge-deployment.md#check-rate-and-alerts)).
- The officer reviews every alert's photos and clip before anything happens to a worker.
- The hub and ntfy on an isolated site Wi-Fi; danger zones in metres only after a ground
  calibration.
- First in shadow mode, logging alerts next to the manual rounds, before anyone relies on it (D17).

**When to keep doing manual inspections.**

- Always, as the main control. The [definition of success](#definition-of-success) is not met:
  on the held-out test videos S caught 83.3% of violations but raised 110 false alarms per
  camera-hour against 6.
- For workers the system does not judge: not detected, too small or too hidden for the gate (443
  labelled missing items on the image benchmark), or left as can't tell (222 of S2's 299 misses).
  No alert is raised for them ([misses by cause](docs/03-ppe-check.md#missed-helmets-and-vests-by-cause)).
- Wherever the table above says not to use it: moving cameras, far cameras, night, equipment other
  than helmets and vests.

**How the evidence shaped this recommendation.**

1. *Initial finding.* On development stills, missed helmets had four causes in equal parts: worker
   not detected, worker failed the gate, bare-head box too unsure, no bare-head box.
2. *Change.* S2 moved three settings against them: an 800 px detector, a 40 px gate and a
   missing vest read as not wearing.
3. *Follow-up test.* On the image benchmark all of S2's gain came from the vest rule (+5.3 points);
   the detector and gate changes added nothing measurable, and helmet misses stayed at 174 to 178
   ([each change](docs/04-system-vs-baselines.md#what-each-of-s2s-changes-adds),
   [misses by cause](docs/03-ppe-check.md#missed-helmets-and-vests-by-cause)). On the test videos
   S2 caught 6 more violations than S but raised 26 false alarms on fixed shots against 15.
4. *Second follow-up.* With the PPE answers replaced by the labels, S's false alarms on fixed
   shots fell from 15 to 1: the PPE check, not the detector, limits the system.
5. *Effect.* The node keeps S2 for its vest catches, but the system stays an extra pair of eyes in
   shadow mode. The next change to test is the PPE check, on new footage, before the false alarm
   limit can be met; changing detector size or gate is not the way there.

## The system, part by part

| # | Part | Main result |
| --- | --- | --- |
| 1 | [Training data](docs/01-training-data.md) | 12,234 distinct photos found in 75,112 files; leak between training and test removed; 3,352 people and 1,791 machines labelled automatically |
| 2 | [Detector](docs/02-detector.md) | 84 of 126 machines by type and 91 of 103 people, one model, 2.54 M parameters |
| 3 | [Helmet and vest check](docs/03-ppe-check.md) | CHD on crops: 99% precision on missing helmets; six public PPE models screened |
| 4 | [System against baselines](docs/04-system-vs-baselines.md) | Images: 80% caught, 4.8% false alarms, significantly better than every baseline. Test videos: 83% caught, 110 false alarms per camera-hour against 389 for the colour rule; success condition not met |
| 5 | [Zones and machines](docs/05-zones-and-machines.md) | Under 0.15 m error on 10 m; real zone crossing caught; operators in cabs skipped |
| 6 | [Offline edge deployment](docs/06-offline-edge-deployment.md) | No internet; nothing lost in an outage; 701 MiB under a 3 GiB limit |
| 7 | [Responsible ML](docs/07-responsible-ml.md) | No identity, human decides, accuracy by group, failure cases, licences |

![One labelled sample of each data source](docs/samples/01_datasets_used.png)

## Try it

Upload a construction video or photo on the safety officer's dashboard (**Test a video or photo**
tab). A video runs through the camera node's own pipeline, with workers and machines boxed live
and each confirmed violation shown as an alert with its three photos and clip. A photo is one
check: each worker's helmet and vest, without an alert.

```bash
pip install -e ".[demo]"
python -m scripts.fetch_release --only node   # the models, once
python -m demo                                # dashboard http://127.0.0.1:8000/site
```

### The API, in Docker

One image serves the dashboard, the hub and the API on port 8000. `/docs` lists every endpoint
and can call each one from the browser.

```bash
python -m scripts.fetch_release --only node   # the image copies these two models
docker build -f demo/Dockerfile -t site-safety .
docker run --rm -p 8000:8000 site-safety
curl -F file=@site.jpg http://127.0.0.1:8000/demo/detect
```

**Check it against a known answer.** Photo `4_jpg.rf.89531bad47d2500e5e8229a6b4a8f50e.jpg` of the
public PPE dataset (in `Author-Collected (Taiwan)/valid/images/` of the
[download](https://doi.org/10.17632/zkzghjvpn2.7), CC BY 4.0) shows two workers. Its hand-drawn
labels, in [`demo/samples/`](demo/samples), say the right-hand worker wears a helmet but no vest
and the left-hand worker wears a vest. Send it and compare:

```bash
curl -F "file=@4_jpg.rf.89531bad47d2500e5e8229a6b4a8f50e.jpg" http://127.0.0.1:8000/demo/detect
```

The answer must show, on the worker whose box contains each labelled item, `helmet: wearing` and
`vest: not_wearing` for the right-hand worker and `vest: wearing` for the left-hand one.
`python -m scripts.reliability_check` makes this comparison automatically, among other checks.

| Endpoint | Sends | Returns |
| --- | --- | --- |
| `POST /demo/detect` | a photo (JPEG or PNG) | each person's box, helmet and vest (`wearing`, `not_wearing`, `cant_tell`), each machine; `?annotated=true` adds the drawn photo |
| `POST /demo/videos` | a video | an id; `/demo/videos/{id}/status` lists the confirmed alerts, `/demo/videos/{id}/stream` shows the video with the detections |
| `POST /events` | an event from a camera node | the stored event, shown on the dashboard |

## Quick start

Requires Python 3.11 or newer. Media tests and evidence clips also need system FFmpeg with
the `libx264` encoder ([setup](docs/guides/run-node.md#install-and-test)). Detection-only mode does not.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev,onnx]"

pytest                             # unit tests
ruff check . && ruff format --check .
uvicorn site_server.app:app --reload   # hub on http://127.0.0.1:8000/health
```

Run the full node on a recorded video, a USB camera or the Pi camera with
[the run guide](docs/guides/run-node.md). Deploy on a 4 GB Raspberry Pi 5 with
[the Pi setup guide](docs/guides/pi-setup.md).

The trained models are attached to the [v1.0 release](https://github.com/ManihCharbel/Construction-Site-Safety-Monitoring/releases/tag/v1.0), not committed. Download them and
put each one where the code expects it, with every checksum verified:

```bash
python -m scripts.fetch_release                 # everything, about 143 MB
python -m scripts.fetch_release --only node     # only what the node runs, about 18 MB
```

Datasets are public and linked from each doc; test footage stays private
([rules](CONTRIBUTING.md#data-weights-and-footage)).

## Reproducing the results

Download the models and the saved benchmark outputs with `python -m scripts.fetch_release`;
the public datasets are linked from each doc.

| Result | Doc | How |
| --- | --- | --- |
| Training set and its cleaning | ([details](docs/01-training-data.md)) | Notebooks 1 and 2 and the cleaning scripts in [`training/README.md`](training/README.md) |
| Detector scores and charts | ([details](docs/02-detector.md)) | Notebooks 3 and 4, `training/evaluate_detector.py`, `training/video_check.py` |
| PPE candidates | ([details](docs/03-ppe-check.md)) | `eval/ppe_candidates.py`, `eval/benchmark_ppe.py` |
| System against baselines | ([details](docs/04-system-vs-baselines.md#reproducing)) | `python -m eval.image_benchmark run`, then `score` and `compare` |
| Test-video results | ([details](docs/04-system-vs-baselines.md#on-the-test-videos)) | `python -m eval.video_tables` from the saved reports (team only) |
| Reliability | ([details](docs/06-offline-edge-deployment.md#reliability-on-ordinary-and-difficult-inputs)) | `python -m scripts.reliability_check --photo <author photo> --video <video>` |
| Geometry | ([details](docs/05-zones-and-machines.md)) | `scripts/calibrate.py`, `scripts/draw_zones.py`, `scripts/replay_geometry.py` |
| Export parity and delivery | ([details](docs/06-offline-edge-deployment.md)) | `training/parity_check.py`, [the run guide](docs/guides/run-node.md) |

### Quick check: the 200 public author photos

Reruns the models on the 200 author photos of the public PPE dataset and prints the released
numbers for them. It took 3 min 20 s on the development laptop.

```bash
pip install -e ".[dev,onnx]"
python -m scripts.fetch_release --only node detector benchmark
# download the dataset from https://doi.org/10.17632/zkzghjvpn2.7 to data/mendeley_ppe2286/raw/PPE2286y.zip
python -c "import zipfile; zipfile.ZipFile('data/mendeley_ppe2286/raw/PPE2286y.zip').extractall('data/mendeley_ppe2286/x')"
python -m eval.image_benchmark run --dataset data/mendeley_ppe2286/x/20261120-PPE2286y --out data/image_benchmark/author.pkl --no-clip
python -m eval.image_benchmark score --raw data/image_benchmark/author.pkl
```

Without `--gdut`, `run` uses only the author photos. The result must match
`python -m eval.image_benchmark score --raw data/image_benchmark/raw.pkl --source Author`, the
released outputs: S2 catches 209 of 235 missing items with 1 false alarm on 95 worn items, S 212
of 232 with 0 of 90. TinyCLIP needs PyTorch and is left out by `--no-clip`, so its row reads 0.

### Who produced each result

From the git history (commit authors) and the credits in each doc. AI coding assistants were used
under the rules in [`AGENTS.md`](AGENTS.md); every result was run and checked by the team.

| Result | Inputs and settings | Code | Contributors |
| --- | --- | --- | --- |
| Training data, cleaning, automatic labels | [doc 1](docs/01-training-data.md), `training/configs/` | `training/` | OmarAghbar, mastercoder67; label spot check by OmarAghbar |
| Detector scores | [doc 2](docs/02-detector.md), `configs/default.yaml` `detector` | `training/evaluate_detector.py` | OmarAghbar (test labels in Label Studio) |
| Helmet and vest check, misses by cause | [doc 3](docs/03-ppe-check.md), `configs/default.yaml` `ppe`, `quality_gate` | `edge_camera/ppe.py`, `edge_camera/gate.py`, `eval/image_benchmark.py` | OmarAghbar, mastercoder67, marwamansour256-lab |
| Image benchmark and S2 ablation | [doc 4](docs/04-system-vs-baselines.md), released `raw.pkl` | `eval/image_benchmark.py`, `eval/stats.py` | OmarAghbar |
| Test-video results | [doc 4](docs/04-system-vs-baselines.md#on-the-test-videos), saved reports (team only) | `eval/video_tables.py`; scoring on the `eval-system` branch | OmarAghbar |
| Zones and machines | [doc 5](docs/05-zones-and-machines.md), `configs/cameras/` | `edge_camera/geometry.py`, `scripts/calibrate.py` | mastercoder67, OmarAghbar |
| Delivery, hub, officer dashboard | [doc 6](docs/06-offline-edge-deployment.md) | `site_server/`, `edge_camera/delivery.py` | mastercoder67, marwamansour256-lab, OmarAghbar |
| Raspberry Pi 3 runs | [doc 6](docs/06-offline-edge-deployment.md#measured-on-a-raspberry-pi-3), `configs/pi3.yaml` | `scripts/pi_demo_native.sh`, `scripts/benchmark_node.py` | marwamansour256-lab, OmarAghbar |
| Reliability check | [doc 6](docs/06-offline-edge-deployment.md#reliability-on-ordinary-and-difficult-inputs) | `scripts/reliability_check.py` | OmarAghbar |

### What is shared and what is not

| Material | Shared | Where, or why not |
| --- | --- | --- |
| Code, configs, tests, docs | Yes | This repository, AGPL-3.0 |
| Our detector, CHD, the zero-shot exports, the image benchmark outputs | Yes | The [v1.0 release](https://github.com/ManihCharbel/Construction-Site-Safety-Monitoring/releases/tag/v1.0) |
| Training and benchmark datasets | Yes, from their sources | Public; linked from each doc. Every kept and removed training photo is listed in [`docs/data-cleaning/`](docs/data-cleaning) |
| Automatic labels, hand-reviewed labels, spot-check sheets | No | Their licences allow it; they are not in the v1.0 release |
| Other PPE candidate models | No | SH17 is CC BY-NC-SA, keremberke has no licence, the YOLOv8l is not used |
| Test and development video footage | No | Internet clips used under licences or owners' permission that cover testing, not re-sharing ([rules](CONTRIBUTING.md#data-weights-and-footage)) |
| Video labels, alerts, evidence photos and clips | No | They describe or show the workers in that footage; evidence is for the officer only (`AGENTS.md` rule 7) |

Results on video and video stills, such as the
[check-rate replay](docs/06-offline-edge-deployment.md#check-rate-and-alerts), can therefore only be
rerun by the team; the image benchmark can be rerun by anyone.

## Repository layout

```
edge_camera/  per-camera pipeline, runs on each Pi
site_server/  API, event store, officer web app, dashboard, ntfy; runs on the hub Pi
training/     pseudo-labelling, fine-tuning, export (Colab or Kaggle)
demo/         the API and Test a video or photo: the node's pipeline on uploads; its Dockerfile
eval/         image benchmark, statistics, PPE candidate checks, detector metrics, footage index
configs/      thresholds and per-camera calibration
scripts/      calibration and zone tools
tests/        pytest
docs/         the system part by part, plan, decisions, guides
```

## Documentation

```
README.md                            start here
docs/
  01-training-data.md                datasets, cleaning, automatic labels, spot check
  02-detector.md                     detector choice, scores, speed, export
  03-ppe-check.md                    gate, crops, PPE model, tri-state rule
  04-system-vs-baselines.md          the system against its baselines, paired tests
  05-zones-and-machines.md           calibration, zones, machine activity, danger zones
  06-offline-edge-deployment.md      offline delivery, Docker, memory, Pi measurements
  07-responsible-ml.md               privacy, human oversight, accuracy by group, failures
  decisions.md                       every decision with its reason, and the project timeline
  PLAN.md                            tasks, owners (A, B, C), checks and milestones
  event-message.md                   the alert message shared by node, hub and evaluation
  guides/run-node.md                 install, test, export, run the node and hub, Docker, phone check
  guides/pi-setup.md                 preparing a Raspberry Pi 5
  guides/pi-handoff.md               installing the offline bundle on a Pi
  data-cleaning/                     photo-by-photo cleaning lists and the CS_Detection label check
  results/, samples/                 charts and sample pictures used by the docs
  architecture/                      the architecture document (D1 to D24)
training/README.md                   every dataset, licence, script and notebook
AGENTS.md, CONTRIBUTING.md           rules for the team and for AI coding assistants
```

## Data attribution

Detector data:

- **CS_Detection** (Roboflow Universe, CC BY 4.0): construction machines, for training. Its test split tests machine detection.
- **Construction_workers** (Roboflow Universe, CC BY 4.0): workers on construction sites, for training.
- **Construction-PPE** (Ultralytics, AGPL-3.0): workers with and without PPE, for training. Its helmet and vest labels test the PPE model choice.
- **Peru Construction** (Universidad de Lima, CC BY 4.0): 1,046 images from rooftop site cameras, scores reported only. Most of its workers are too small at our input size to judge, which is outside our use case.

The PPE model is the published Construction-Hazard-Detection YOLO26n (AGPL-3.0), recorded as
O8 in [`docs/decisions.md`](docs/decisions.md). Other licences are listed in
[`training/README.md`](training/README.md).

## Licence

AGPL-3.0 ([`LICENSE`](LICENSE)), the licence of the Ultralytics models the detector is built on.
The released models carry the same licence; their credits are in the release notes.

## Glossary

| Term | Meaning |
| --- | --- |
| PPE | Personal protective equipment. Here only two items: the hard hat (helmet) and the high-visibility vest. |
| Violation | A worker breaking a safety rule: no helmet, no vest, standing in a restricted zone, or too close to an active machine. These four are the only things the system reports. |
| Camera node | A small computer attached to one camera. It runs the whole analysis by itself, with no cloud and no server. |
| Hub | A second small computer on the site's local Wi-Fi. It receives events from the camera nodes, stores them and serves a web page to the safety officer. |
| Safety officer | The person who receives alerts on a phone, looks at the photos and confirms a real violation or dismisses a false alarm. Nothing is punished automatically. |
| Event | One confirmed violation, sent as a short message with three highlighted photos and a short video clip. |
| Detector | A neural network that looks at an image and draws a box around every object it recognises (here people and construction machines), with a class name and a confidence. |
| Bounding box | The rectangle around an object, given by its left, top, right and bottom pixel positions. Also just called a box. |
| Confidence | A number from 0 to 1 that a model gives each box. Boxes below a chosen threshold are ignored. |
| YOLO | 'You only look once': a family of fast object-detection networks. The letter n (as in YOLO26n) means the smallest, 'nano', size. |
| YOLOE | A variant of YOLO that can find objects named in plain text (for example 'hard hat') without being trained on them. |
| Fine-tuning | Continuing the training of an already trained network on our own data, so it keeps what it knew and learns the new task. |
| Quality gate | A filter that drops detections that are too small, too hidden or too unsure to judge fairly. |
| Crop | A cut-out of one worker from the full-resolution frame, with a little padding, handed to the PPE model. |
| PPE model | A second detector that runs on each worker's crop and looks for helmets and vests (or their absence). It is an existing public model; the project does not train it (decision D9). |
| CHD | Construction-Hazard-Detection: a published PPE detector (YOLO26n) by a third party. It is the PPE model the system uses. |
| Tri-state rule | For every worker and item the system answers wearing, not wearing or can't tell. Only 'not wearing' can raise an alarm. |
| Persistence vote | A violation must appear in several of the last few checks (for example 4 of 5) at the same place before it counts, so one bad frame cannot raise an alert. |
| Place | Two boxes are 'the same place' when they overlap enough. The system keeps no worker ID and does not follow people; it only asks whether a flagged box sits where one was flagged a moment ago. |
| Tracker and worker ID | A tracker follows each person through the video and gives them an ID. The project deliberately has none, to protect privacy. |
| Homography | A mapping from image pixels to positions on the ground plane, fitted from at least four points whose ground positions are known. It lets the system measure distances in metres. |
| Restricted zone | An area of the ground, drawn as a polygon on the camera's view, where workers must not be. |
| Danger zone | A circle of set radius around a machine that is moving. A worker inside it is flagged. A parked machine raises nothing. |
| Ground truth | The correct answers, written by a person who looked at the images or videos by hand (hand-labelled). Models are scored against them. |
| NCNN and ONNX | File formats a trained model is exported to so it can run without PyTorch. NCNN is the fastest on the Raspberry Pi; ONNX Runtime is the portable alternative. |
| Architecture document | The design document `docs/architecture/Safety_Monitoring_Architecture_v2.3.docx`. It fixes the design decisions D1 to D24. |
| D and O numbers | D1 to D24 are design decisions fixed in the architecture document; O1 to O8 are its open questions. New ones are logged in [docs/decisions.md](docs/decisions.md). |
