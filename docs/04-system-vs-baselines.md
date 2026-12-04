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

![Missing items caught against false alarms for each system, with 95% intervals](results/image_benchmark.png)

The baselines are compared on a public, hand-labelled image set so anyone can reproduce the
comparison.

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
