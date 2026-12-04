# The system against the baselines

## Summary

**On 1,846 public, hand-labelled images, our system catches significantly more missing helmets
and vests and raises significantly fewer false alarms than every baseline**, in paired tests with
a Holm correction.

| System | Missing items caught | False alarms on worn items |
| --- | --- | --- |
| **S2, the node's configuration** | **1,193 of 1,492 = 80.0% (77.9 to 81.9)** | **121 of 2,520 = 4.8% (4.0 to 5.7)** |
| **S, the same cascade with its first settings** | **1,113 of 1,493 = 74.5% (72.3 to 76.7)** | **100 of 2,543 = 3.9% (3.2 to 4.8)** |
| TinyCLIP zero-shot on head and torso crops | 74.4% | 12.7% |
| B3: zero-shot YOLOE-26n on the worker crops | 59.1% | 20.2% |
| B1: colour rule, no learned PPE model | 54.5% | 6.7% |
| B4: zero-shot YOLOE-26s on the whole frame | 52.8% | 18.2% |

- Against the colour rule, S2 catches **25 points more** violations with fewer false alarms.
- Against the zero-shot detectors, S2 catches **21 to 27 points more** and cuts false alarms by
  **13 to 15 points**, a quarter of their rate.
- Against TinyCLIP, S2 catches **5.5 points more** and raises **less than half** the false alarms.
- Every one of these eight differences is significant (Holm-corrected p ≤ 0.013).
- S and S2 were both fixed before this benchmark; nothing was tuned on these images.
- **What S2 adds over S** is all from reading a missing vest as not wearing (+5.3 points caught,
  +1.0 point false alarms); the 800 px detector and the 40 px gate change neither by more than
  0.2 points on these images ([each change](#what-each-of-s2s-changes-adds)).
- **On the test videos** S catches 83.3% of violations with 110 false alarms per camera-hour,
  against 76.4% and 389 for the colour rule. No system meets the 6 false alarms per camera-hour of
  the definition of success; with correct helmet and vest answers S would raise 7
  ([on the test videos](#on-the-test-videos)).

![Missing items caught against false alarms for each system, with 95% intervals](results/image_benchmark.png)

The baselines are compared on a public, hand-labelled image set so anyone can reproduce the
comparison, and on the [test videos](#on-the-test-videos), which show the alerts an officer would
get: on video, S raises 110 false alarms per camera-hour against 389 for the colour rule, and
no system meets the [definition of success](../README.md#definition-of-success).

## The data

The [Dataset of Personal Protective Equipment](https://doi.org/10.17632/zkzghjvpn2.7) (Mendeley
Data, CC BY 4.0): 1,846 images at 640 × 640 with hand-drawn `Helmet`, `NoHelmet`, `Vest` and
`NoVest` boxes, 200 author photos from Taiwan and 1,646 GDUT-HWD images (Apache-2.0). Doesn't overlap with the data trained on any model in this project.

![Images of the PPE dataset used in the image benchmark, with the helmet and vest labels](samples/05_image_benchmark_samples.png)

## The systems

Every system runs the node's own detector, quality gate, crops and tri-state rule where it uses
them, so only the part being compared changes.

| Step | System | What it is | Size (MB) | Laptop ms per image |
|---|---|---|---|---|
| 1 | B1 | Our detector and a colour rule: hard-hat and hi-vis pixel shares in the head and torso of each worker. No learned PPE model | 9.4 | 69 |
| 2 | B3 | Our detector and a zero-shot YOLOE-26n with text prompts on the worker crops | 19.8 | 133 |
| 3 | **S** | Our detector (640 px), quality gate (80 px), CHD PPE model on the crops, tri-state rule | 18.6 | 121 |
| 4 | **S2** | S with the detector at 800 px, the gate at 40 px and a missing vest read as not wearing: the node's configuration | 18.7 | 174 |
| none | B4 | Zero-shot YOLOE-26s on the whole frame, no detector and no crops | 39.7 | 298 |
| none | TinyCLIP | Our detector and a zero-shot image-text match on the head and torso crops | 40.5 | 358 |

Size is the model files a node carries. Time is the median whole path per image over 100 images
on the development laptop (12th Gen Intel Core i7-1255U, 4 threads, ONNX Runtime); only the order
of the systems is reliable, and it is not a Raspberry Pi number.

**Scoring.** Each image is judged on its own, with no vote. A system finds workers; the labels
whose centre lies inside a worker's box give that worker's truth. A violation is caught when the
system says "not wearing" on an item labelled missing; a false alarm is "not wearing" on an item
labelled worn; can't tell counts as wearing. Helmet and vest are counted together. S, B1, B3 and
TinyCLIP judge the same worker boxes; S2 and B4 find their own workers, so their item counts
differ.

## Full results

95% Wilson intervals:

| Step | System | Caught | False alarms |
|---|---|---|---|
| 1 | B1 | 814 of 1,493, 54.5% (52.0 to 57.0) | 171 of 2,543, 6.7% (5.8 to 7.8) |
| 2 | B3 | 883 of 1,493, 59.1% (56.6 to 61.6) | 514 of 2,543, 20.2% (18.7 to 21.8) |
| 3 | **S** | **1,113 of 1,493, 74.5% (72.3 to 76.7)** | **100 of 2,543, 3.9% (3.2 to 4.8)** |
| 4 | **S2** | **1,193 of 1,492, 80.0% (77.9 to 81.9)** | **121 of 2,520, 4.8% (4.0 to 5.7)** |
| none | B4 | 1,011 of 1,916, 52.8% (50.5 to 55.0) | 607 of 3,335, 18.2% (16.9 to 19.5) |
| none | TinyCLIP | 1,111 of 1,493, 74.4% (72.1 to 76.6) | 322 of 2,543, 12.7% (11.4 to 14.0) |

From step 1 to step 3 the caught violations rise from 814 to 1,113 and the false alarms fall from
171 to 100, for 9.2 MB and 52 ms more per image.

**Paired tests.** Difference in percentage points, system minus baseline, with a 95% bootstrap
interval over images (10,000 resamples, seed 0). The p-value is McNemar's exact test when both
systems judge the same workers, else the bootstrap's; Holm-corrected across the four baselines for
each system and metric.

| System | Baseline | Caught, points (95%) | Holm p | False alarms, points (95%) | Holm p | Test |
|---|---|---|---|---|---|---|
| S2 | B1 colour rule | +25.4 (+22.1 to +28.9) | < 0.001 | -1.9 (-3.4 to -0.4) | 0.013 | bootstrap |
| S2 | B3 YOLOE-26n on crops | +20.8 (+17.5 to +24.2) | < 0.001 | -15.4 (-17.4 to -13.5) | < 0.001 | bootstrap |
| S2 | B4 YOLOE-26s whole frame | +27.2 (+23.7 to +30.7) | < 0.001 | -13.4 (-15.5 to -11.4) | < 0.001 | bootstrap |
| S2 | TinyCLIP | +5.5 (+2.5 to +8.6) | < 0.001 | -7.9 (-9.7 to -6.0) | < 0.001 | bootstrap |
| S | B1 colour rule | +20.0 (+16.2 to +23.9) | < 0.001 | -2.8 (-4.3 to -1.3) | < 0.001 | McNemar |
| S | B3 YOLOE-26n on crops | +15.4 (+11.6 to +19.2) | < 0.001 | -16.3 (-18.3 to -14.3) | < 0.001 | McNemar |
| S | B4 YOLOE-26s whole frame | +21.8 (+18.0 to +25.6) | < 0.001 | -14.3 (-16.4 to -12.2) | < 0.001 | bootstrap |
| S | TinyCLIP | +0.1 (-3.0 to +3.3) | 0.964 | -8.7 (-10.5 to -6.9) | < 0.001 | McNemar |

S2 is significantly better than every baseline on both. S is too, except that its catch rate
equals TinyCLIP's; S still raises 8.7 points fewer false alarms than TinyCLIP. Run on 2 December 2026.

By image source:

| System | Source | Caught | False alarms |
|---|---|---|---|
| S2 | 200 author photos | 209 of 235, 88.9% | 1 of 95, 1.1% |
| S2 | 1,646 GDUT-HWD images | 984 of 1,257, 78.3% | 120 of 2,425, 4.9% |
| S | 200 author photos | 212 of 232, 91.4% | 0 of 90, 0.0% |
| S | 1,646 GDUT-HWD images | 901 of 1,261, 71.5% | 100 of 2,453, 4.1% |

### What each of S2's changes adds

S2 is S with three changes. Added one at a time, each step on top of the one before; the change
is in points with a 95% bootstrap interval over images
(`python -m eval.image_benchmark ablation --raw data/image_benchmark/raw.pkl`):

| Step | Caught | False alarms | Caught, change in points (95%) | False alarms, change in points (95%) |
|---|---|---|---|---|
| S: 640 px detector, 80 px gate | 1,113 of 1,493 = 74.5% (72.3 to 76.7) | 100 of 2,543 = 3.9% (3.2 to 4.8) | | |
| + missing vest read as not wearing | 1,192 of 1,493 = 79.8% (77.7 to 81.8) | 125 of 2,543 = 4.9% (4.1 to 5.8) | +5.3 (+4.1 to +6.5) | +1.0 (+0.6 to +1.4) |
| + 800 px detector | 1,186 of 1,481 = 80.1% (78.0 to 82.0) | 119 of 2,472 = 4.8% (4.0 to 5.7) | +0.2 (-1.2 to +1.7) | -0.1 (-0.8 to +0.6) |
| + 40 px gate = S2 | 1,193 of 1,492 = 80.0% (77.9 to 81.9) | 121 of 2,520 = 4.8% (4.0 to 5.7) | -0.1 (-0.3 to +0.1) | -0.0 (-0.1 to +0.1) |

On these 640 × 640 images the vest rule is the only change whose interval excludes zero. The
"+ 800 px detector" step keeps S2's workers that an 80 px gate passes. On the test videos, S2 caught 236 violations against S's 230 and raised 26 false alarms on fixed
shots against 15 ([on the test videos](#on-the-test-videos)).

## On the test videos

The user's task is an alert on a phone, so the systems were also run as whole alerting systems
(detector, gate, PPE, vote, rules) on held-out video and scored per violation, not per image.

**The test.** 31 clip parts, 23.4 min scored, from Mixkit, DVIDS (US government, public domain)
and three held-out Foundation clips: fixed shots and hand-held pieces chosen on content before any
system ran on them. Labelled at one frame per second: draft boxes from a large detector that is
not part of any system, each corrected by eye before any system ran on the clip. 276 violations
had to be caught (61 missing helmets, 206 missing vests, 9 restricted-zone entries). A violation is
caught when an alert of its type matches it in time and place. False alarms per camera-hour are
counted on the 0.136 h of fixed shots, the view the node is built for; helmet and vest false
alarms are also counted over all 0.390 h. Time to alert is video time from the start of the
violation, before delivery. Intervals are 95%: Wilson for caught, exact Poisson for false alarms.
Scored on 22 November 2026; the footage, labels and scoring code stay with the team (see the
[README](../README.md#what-is-shared-and-what-is-not)), and
`python -m eval.video_tables` rebuilds every table below from the saved reports.

**Validity.**

- *Same inputs as in use.* Each system ran on the full-resolution video frames at the node's 5
  checks per second, with the node's gate, crops, vote and rules, so it saw what a camera node
  sees. The image benchmark does not: its 640 × 640 stills are judged one at a time, with no vote.
- *Separate selection and test.* Settings were chosen on the development clips (korea 1-1, 1-2,
  4-3), a different site from every test clip; the three Foundation clips were held out from all
  tuning. The detector's training data share no photo with its test data
  ([training data](01-training-data.md)), and none of it comes from these videos.
- *Seen test.* S2, B3 and B4 were added after the first scoring, so the test is not blind for
  them. The test labels were also revised by a blind check of alerts raised where the labels had no
  person: reviewers saw the frames shuffled and without system names, and added the people they
  found.

**Fixed before the test was scored** (the clean comparison) and **added after it**:

| System | Fixed before the test | Helmet and vest violations caught | Helmet and vest false alarms, all views (per hour) | Every violation type caught | False alarms per camera-hour, fixed shots | Time to alert, median and p95 |
|---|---|---|---|---|---|---|
| **S** | yes | **223 of 267 = 83.5% (78.6 to 87.5)** | **110 = 282 (232 to 340)** | 230 of 276 = 83.3% (78.5 to 87.3) | **15 = 110 (62 to 182)** | 0.2 s, 5.8 s |
| B1 colour rule | yes | 204 of 267 = 76.4% (71.0 to 81.1) | 164 = 420 (359 to 490) | helmets and vests only | 53 = 389 (292 to 509) | 0.2 s, 3.8 s |
| B2 SH17 whole frame | yes | 237 of 267 = 88.8% (84.4 to 92.0) | 254 = 651 (573 to 736) | helmets and vests only | 53 = 389 (292 to 509) | 0.2 s, 6.0 s |
| S2, the node's configuration | no | 229 of 267 = 85.8% (81.1 to 89.5) | 95 = 244 (197 to 298) | 236 of 276 = 85.5% (80.9 to 89.2) | 26 = 191 (125 to 280) | 0.6 s, 6.2 s |
| B3 YOLOE-26n on crops | no | 217 of 267 = 81.3% (76.2 to 85.5) | 137 = 351 (295 to 415) | helmets and vests only | 41 = 301 (216 to 408) | 0.2 s, 4.8 s |
| B4 YOLOE-26s whole frame | no | 207 of 267 = 77.5% (72.2 to 82.1) | 418 = 1071 (971 to 1179) | helmets and vests only | 111 = 815 (670 to 981) | 0.0 s, 2.4 s |

S2, B3 and B4 were designed or added after the test had been scored, so this test does not
confirm them. B2 is SH17 YOLOv9t on the whole frame (CC BY-NC-SA, not redistributed).

**S against each baseline**, on the helmet and vest violations all of them cover. Paired over the
same violations; Holm-corrected across the four baselines:

| Baseline | Caught, S minus baseline | Holm p | Helmet and vest false alarms per hour, baseline minus S | Holm p |
|---|---|---|---|---|
| B1 colour rule | +7.1 points | 0.080 | +138 | 0.003 |
| B2 SH17 whole frame | -5.2 points | 0.080 | +369 | < 0.001 |
| B3 YOLOE-26n on crops | +2.2 points | 0.461 | +69 | 0.098 |
| B4 YOLOE-26s whole frame | +6.0 points | 0.161 | +790 | < 0.001 |

- On video, S catches as many violations as each baseline (no difference is significant) and
  raises significantly fewer false alarms than the colour rule, SH17 and YOLOE-26s.
- The colour rule catches 11 of 61 missing helmets; S catches 49.

**Against the [definition of success](../README.md#definition-of-success):**

| System | At least 70% caught | At most 6 false alarms per camera-hour | Median alert within 10 s | Condition met |
|---|---|---|---|---|
| S | yes (83.3%) | no (110) | yes (0.2 s) | **no** |
| B1 colour rule | yes (76.4%) | no (389) | yes (0.2 s) | **no** |
| B2 SH17 whole frame | yes (88.8%) | no (389) | yes (0.2 s) | **no** |
| S2 | yes (85.5%) | no (191) | yes (0.6 s) | **no** |

No system meets the condition: every one passes on catches and alert time and fails on false
alarms, by 18 to 65 times.

**Where the false alarms come from.** S rerun with one part replaced by the labels:

| Part replaced by the labels | Every violation type caught | False alarms per camera-hour, fixed shots | Helmet and vest false alarms, all views |
|---|---|---|---|
| None: S as built | 230 of 276 = 83.3% (78.5 to 87.3) | 15 = 110 (62 to 182) | 110 |
| Helmet and vest answers | 254 of 276 = 92.0% (88.2 to 94.7) | 1 = 7 (0 to 41) | 0 |
| Worker boxes | 217 of 276 = 78.6% (73.4 to 83.0) | 19 = 140 (84 to 218) | 107 |
| Machine moving or parked | 230 of 276 = 83.3% (78.5 to 87.3) | 15 = 110 (62 to 182) | 110 |

With correct helmet and vest answers, false alarms on fixed shots fall from 15 to 1 and helmet
and vest false alarms from 110 to 0; correct worker boxes or machine states change neither. 99 of
S's 111 false alarms were on workers wearing the item.

**The current practice: an officer looking at the same footage.** Manual inspection was not
filmed, so an ideal officer stands in for it: one who looks at the camera once every N seconds at
a random moment and judges every look correctly. A violation lasting d seconds is then seen with
probability min(1, d/N), on the same 276 violations:

| Officer looks once every | Looks per camera-hour | Violations seen (expected) |
|---|---|---|
| 5 s | 720 | 239 of 276 = 86.7% |
| 10 s | 360 | 184 of 276 = 66.8% |
| 30 s | 120 | 72 of 276 = 26.3% |
| 60 s | 60 | 36 of 276 = 13.1% |
| 300 s | 12 | 7 of 276 = 2.6% |

S catches about as many violations as an officer looking every 5 seconds. Instead of 720 looks
per camera-hour, the officer checks each alert: the real ones and 110 false alarms. The labelled violations are cut at
the end of each shot (median 7 s, longest 25 s), so on a real site a violation lasts longer and
an officer's rounds see more of them than this table shows.

## Reproducing

The models and the saved outputs (`raw.pkl`) are in the [v1.0 release](https://github.com/ManihCharbel/Construction-Site-Safety-Monitoring/releases/tag/v1.0):
`python -m scripts.fetch_release --only detector benchmark` puts them in place. With
`raw.pkl` alone, `score` and `compare` reproduce every table above without running a model. To
run the systems again, also download the dataset and keep the paths:

| Path | Contents |
| --- | --- |
| `data/mendeley_ppe2286/raw/PPE2286y.zip` | The dataset download: `provenance_manifest.csv`, the 200 author photos and the labels of all 1,846 images |
| `data/mendeley_ppe2286/upstream/gdut/GDUT-HWD.zip` | The GDUT-HWD images, from the Google Drive link in the [GDUT-HWD repository](https://github.com/wujixiu/helmet-detection) |

```bash
pip install transformers torch pillow   # TinyCLIP only
python -c "import zipfile; zipfile.ZipFile('data/mendeley_ppe2286/raw/PPE2286y.zip').extractall('data/mendeley_ppe2286/x')"
python -m eval.image_benchmark prepare --dataset data/mendeley_ppe2286/x/20261120-PPE2286y --gdut-zip data/mendeley_ppe2286/upstream/gdut/GDUT-HWD.zip --out data/mendeley_ppe2286/full
python -m eval.image_benchmark run --dataset data/mendeley_ppe2286/x/20261120-PPE2286y --gdut data/mendeley_ppe2286/full --out data/image_benchmark/raw.pkl
python -m eval.image_benchmark score --raw data/image_benchmark/raw.pkl
python -m eval.image_benchmark score --raw data/image_benchmark/raw.pkl --source GDUT
python -m eval.image_benchmark compare --raw data/image_benchmark/raw.pkl
python -m eval.image_benchmark misses --raw data/image_benchmark/raw.pkl
python -m eval.image_benchmark time --dataset data/mendeley_ppe2286/x/20261120-PPE2286y --gdut data/mendeley_ppe2286/full
```

`prepare` resizes the 1,646 GDUT-HWD images to 640 × 640 and names them after their labels. `run`
saves every system's answer for every worker (about 35 minutes on the laptop); `score`,
`compare` and `misses` (S and S2's misses by cause) read that file. `--limit 20` runs a few images as a check; `--no-clip` leaves TinyCLIP out.
The code is [`eval/image_benchmark.py`](../eval/image_benchmark.py), with the statistics in
[`eval/stats.py`](../eval/stats.py). The chart is drawn by
`python -m eval.plot_image_benchmark --raw data/image_benchmark/raw.pkl`.
