# Evaluation results

<!-- reader-summary:start -->

## Summary

The evaluation results: first the system against its baselines on a public PPE image set, step by step with size and time, then the candidate PPE models scored on worker crops from Construction-PPE (precision, recall and F1 for 'not wearing' for helmet and vest, with the reading of the results), then the review of geometry on tuning footage (machine activity and the field checks of zones and danger zones). It records what was tuned and on which photos, so the test split was scored only once.

## Definitions

| Term | Meaning |
| --- | --- |
| PPE model | A second detector that runs on each worker's crop and looks for helmets and vests (or their absence). It is an existing public model; the project does not train it (decision D9). |
| Tri-state rule | For every worker and item the system answers wearing, not wearing or can't tell. Only 'not wearing' can raise an alarm. |
| Precision, recall, F1 | Precision is the share of a model's alarms that are right. Recall is the share of the real cases that it finds. F1 combines the two into one number. |
| Construction-PPE | A public dataset of workers photographed up close, about a quarter without a helmet (Ultralytics, AGPL-3.0). |
| SH17 | A public PPE dataset and the detectors published with it (YOLOv8, v9, v10). It has head and helmet classes but no 'no vest' class. |
| Ground truth | The correct answers, written by a person who looked at the images or videos by hand (hand-labelled). Models are scored against them. |
| Quality gate | A filter that drops detections that are too small, too hidden or too unsure to judge fairly. |
| Crop | A cut-out of one worker from the full-resolution frame, with a little padding, handed to the PPE model. |
| Persistence vote | A violation must appear in several of the last few checks (for example 4 of 5) at the same place before it counts, so one bad frame cannot raise an alert. |
| Machine activity | Whether a machine is moving, judged by how much the pixels inside its box change over a few seconds (frame differencing). |
| Restricted zone | An area of the ground, drawn as a polygon on the camera's view, where workers must not be. |
| Danger zone | A circle of set radius around a machine that is moving. A worker inside it is flagged. A parked machine raises nothing. |
| Tune clips | The videos used to tune and compare detectors. They are separate from the held-out videos. |
| Held-out | Videos kept aside and never looked at while tuning. They are used only for the final score. |
| Train, valid, test | A dataset is split into three: the model learns from train, is tuned on valid, and is scored once on test, which it must never have seen. |
| Licence | The terms of use of a dataset or model. CC BY 4.0 and Apache-2.0 allow reuse with credit; AGPL-3.0 requires sharing changes; CC BY-NC-SA 4.0 forbids commercial use. |

<!-- reader-summary:end -->

---



## System against the baselines on still images

The baselines are compared on a public, hand-labelled image set so anyone can reproduce the comparison. 1,846 images of the [Dataset of Personal Protective Equipment](https://doi.org/10.17632/zkzghjvpn2.7) (Mendeley Data, CC BY 4.0; 200 author photos and 1,646 GDUT-HWD images) with hand-drawn helmet and vest boxes. Each image judged alone, no vote. S and S2 were both fixed before this benchmark (S2 on 23 November 2026); nothing was tuned on these images. Helmet and vest counted together. Caught: "not wearing" on a missing item. False alarm: "not wearing" on a worn item. Size: model files on the node. Time: median per image on the laptop (i7-1255U, 4 threads, ONNX Runtime), not the Pi. Script: [`image_benchmark.py`](image_benchmark.py).

| Step | System | Caught (Wilson 95%) | False alarms (Wilson 95%) | Size (MB) | ms per image |
|---|---|---|---|---|---|
| 1. Detector and colour rule, no PPE model | B1 | 814 of 1,493, 54.5% (52.0 to 57.0) | 171 of 2,543, 6.7% (5.8 to 7.8) | 9.4 | 69 |
| 2. Zero-shot YOLOE-26n on the crops | B3 | 883 of 1,493, 59.1% (56.6 to 61.6) | 514 of 2,543, 20.2% (18.7 to 21.8) | 19.8 | 133 |
| 3. Trained PPE detector (CHD) on the crops | **S** | **1,113 of 1,493, 74.5% (72.3 to 76.7)** | **100 of 2,543, 3.9% (3.2 to 4.8)** | 18.6 | 121 |
| 4. S with small-worker settings | **S2** | **1,193 of 1,492, 80.0% (77.9 to 81.9)** | **121 of 2,520, 4.8% (4.0 to 5.7)** | 18.7 | 174 |
| No cascade: zero-shot YOLOE-26s on the whole frame | B4 | 1,011 of 1,916, 52.8% (50.5 to 55.0) | 607 of 3,335, 18.2% (16.9 to 19.5) | 39.7 | 298 |
| Zero-shot TinyCLIP on head and torso crops | TinyCLIP | 1,111 of 1,493, 74.4% (72.1 to 76.6) | 322 of 2,543, 12.7% (11.4 to 14.0) | 40.5 | 358 |

- S, B1, B3 and TinyCLIP judge the same worker boxes; S2 and B4 find their own workers.
- Latency: median of 100 images; only the order of the systems is reliable.

**Paired tests.** Difference in percentage points, system minus baseline, with a 95% bootstrap interval over images (10,000 resamples, seed 0). p is McNemar's exact test when both judge the same workers, else the bootstrap's; Holm-corrected across the four baselines for each system and metric.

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

S2 catches significantly more and raises significantly fewer false alarms than every baseline. S does too, except that its catch rate equals TinyCLIP's. Run on 2 December 2026.

## Baselines for the detector

The detector's baselines are stock COCO YOLO26n and zero-shot YOLOE-26n, scored on the 130 hand-labelled tune frames ([detector results](../training/RESULTS.md)). Exact McNemar bounds, which hold whatever the pairing of the objects:

- **Machines by their right class:** the selected fine-tuned YOLOE-26n v2 finds 84 of 126 against 23 for zero-shot YOLOE-26n and 2 for stock COCO YOLO26n. p is at most 2.4 × 10⁻⁹ against zero-shot and about 10⁻²² against stock.
- **People:** zero-shot YOLOE-26n finds 96 of 103 against 91 for v2. Even if every one of the 5 differences went the same way, p would be 0.0625, so this gap is not significant. v2 against stock COCO (91 against 80) can be anywhere from p 0.001 to 0.44 depending on the pairing, which these counts do not give.

## PPE candidates on Construction-PPE (S2-1)

Every candidate judged the same workers with the node's own crop and rule (`edge_camera/ppe.py`), at the settings in `configs/default.yaml`: crops padded by 15%, 256 px, PPE boxes counted from confidence 0.5. Scored by `eval/ppe_candidates.py`; the weights and sources are listed in `eval/ppe_candidates.yaml`.

**Data.** Construction-PPE (Ultralytics, AGPL-3.0), only the 1,026 photos kept by the cleaning, so no rotated copies or near-duplicates. Each hand-labelled `Person` box is a worker. Its truth comes from the same labels: a `helmet` or `no_helmet` box inside the worker gives the helmet state, a `vest` or `none` box the vest state. Workers with neither, or with both, are not scored on that item. 26 workers shorter than the gate's 80 px were skipped; 1,708 remain. No PPE model is trained on these photos (D9), and none of the candidates was trained on them.

<!-- sample:08_ppe_candidate_crops:start -->
![Worker crops of Construction-PPE with the helmet and vest truth used to score the PPE candidates](../docs/samples/08_ppe_candidate_crops.png)
<!-- sample:08_ppe_candidate_crops:end -->

**Scores.** "Not wearing" is the class that raises an alarm. Precision is the share of "not wearing" answers that are right. Recall is the share of workers really not wearing the item that are flagged. Can't tell counts as a miss, never as a false alarm. "Wearing confirmed" is the share of workers wearing the item that the rule confirms as wearing.

### Test split (100 photos)

| Candidate | Item | Workers (not wearing) | Precision | Recall | F1 | Can't tell | Wearing confirmed |
|---|---|---|---|---|---|---|---|
| Vinayakmane47 (YOLOv8l) | helmet | 147 (36) | 100% | 67% | 0.80 | 12% | 94% |
| Vinayakmane47 (YOLOv8l) | vest | 148 (42) | 87% | 62% | 0.72 | 21% | 82% |
| keremberke (YOLOv8n) | helmet | 147 (36) | 100% | 28% | 0.43 | 22% | 91% |
| SH17 YOLOv9t | helmet | 147 (36) | 70% | 86% | 0.78 | 33% | 49% |
| SH17 YOLOv9t | vest, missing = not wearing | 148 (42) | 62% | 100% | 0.76 | 20% | 48% |
| SH17 YOLOv10n | helmet | 147 (36) | 59% | 92% | 0.72 | 20% | 55% |
| SH17 YOLOv10n | vest, missing = not wearing | 148 (42) | 58% | 95% | 0.72 | 16% | 52% |
| SH17 YOLOv8n | helmet | 147 (36) | 70% | 86% | 0.78 | 27% | 58% |
| SH17 YOLOv8n | vest, missing = not wearing | 148 (42) | 58% | 98% | 0.73 | 18% | 47% |
| SH17 YOLOv8s | helmet | 147 (36) | 79% | 83% | 0.81 | 29% | 59% |
| SH17 YOLOv8s | vest, missing = not wearing | 148 (42) | 48% | 98% | 0.64 | 15% | 38% |

### All kept photos (train, valid and test)

| Candidate | Item | Workers (not wearing) | Precision | Recall | F1 | Can't tell | Wearing confirmed |
|---|---|---|---|---|---|---|---|
| Vinayakmane47 (YOLOv8l) | helmet | 1,463 (415) | 95% | 45% | 0.61 | 19% | 92% |
| Vinayakmane47 (YOLOv8l) | vest | 1,454 (503) | 83% | 66% | 0.74 | 17% | 82% |
| keremberke (YOLOv8n) | helmet | 1,463 (415) | 97% | 23% | 0.38 | 28% | 87% |
| SH17 YOLOv9t | helmet | 1,463 (415) | 72% | 84% | 0.78 | 27% | 56% |
| SH17 YOLOv9t | vest, missing = not wearing | 1,454 (503) | 68% | 96% | 0.80 | 21% | 45% |
| SH17 YOLOv10n | helmet | 1,463 (415) | 67% | 85% | 0.75 | 22% | 57% |
| SH17 YOLOv10n | vest, missing = not wearing | 1,454 (503) | 68% | 95% | 0.79 | 17% | 54% |
| SH17 YOLOv8n | helmet | 1,463 (415) | 71% | 84% | 0.77 | 27% | 54% |
| SH17 YOLOv8n | vest, missing = not wearing | 1,454 (503) | 68% | 96% | 0.80 | 20% | 48% |
| SH17 YOLOv8s | helmet | 1,463 (415) | 71% | 85% | 0.78 | 22% | 61% |
| SH17 YOLOv8s | vest, missing = not wearing | 1,454 (503) | 59% | 96% | 0.73 | 14% | 45% |

SH17 has no "no vest" class. With a missing vest read as can't tell (`ppe.missing_vest_means_not_wearing: false`), it never flags a vest: F1 0 for every SH17 model, with 63 to 73% of the test workers left as can't tell. The rows above use the other setting: a person the PPE model sees with no vest box counts as not wearing. keremberke detects helmets only.

### What was tuned, and on what

At first SH17's helmet precision was about 50%. It boxes a head wearing a helmet as `head` too, and often finds the helmet itself only weakly, so the rule read many helmeted heads as bare. The rule now lets even a weak helmet or vest box (confidence 0.1, `ppe.weak_box_confidence`) block an alarm that rests on something missing: a bare head, or a missing vest. That worker becomes can't tell instead. The value, together with a check of `min_box_confidence` between 0.25 and 0.5, was chosen on the train and valid photos only. The test split was scored once, afterwards. Vinayakmane47 and keremberke have explicit "not wearing" classes, so this setting does not change their scores.

### Reading the results

- **Speed rules out the largest model.** Vinayakmane47's published model is a YOLOv8l: 43.6 M parameters, 1.4 s for a batch of 8 crops on the laptop, about 17 times slower than a nano model (`docs/benchmarks.md`, S0-8). It has the best precision, but it does not fit the Pi's budget.
- **SH17 nano models are the ones that fit.** YOLOv9t is the smallest (2.0 M, 84 ms per batch on the laptop) and scores like YOLOv8n and like Vinayakmane47 on helmets. YOLOv8s is slightly better on helmets and worse on vests, at about 3.5 times the time.
- **SH17's alarms are right about 70% of the time per crop.** The persistence vote (3 of 5 checks at the same place, D10) is there to remove single-crop errors. It only helps if those errors are not stuck on the same worker, which the video checks have to show.
- **SH17 confirms "wearing" for about half of the workers who wear the item.** The rest are can't tell, which raises nothing and waits for a better view. On video this lowers coverage, not safety.

### Still to do

- The visual check on worker crops from the `tune` videos (S2-1), including any helmets worn over head coverings. If the videos have none, that goes in as a limitation.
- Speed on the Pi (S1-8). The laptop times rank the candidates but are not the Pi's.
- O8 closes in S1-8 with both, and goes in `docs/decisions.md`.

## Geometry tuning footage review

The permission-marked tuning clips in the shared project Drive were accessible

<!-- sample:04_tune_frames_labelled_sample:start -->
![Sixteen of the 130 tune frames with their hand-drawn boxes](../docs/samples/04_tune_frames_labelled_sample.png)
<!-- sample:04_tune_frames_labelled_sample:end -->
for this review. The held-out Foundation clips were excluded. The team’s
YOLOE-26n v2 ONNX export loaded with its SHA-256 manifest. The export folder
also contains a separate, existing ONNX parity report that passed on 20 images
at an IoU threshold of 0.90. This review did not rerun that parity experiment.

### S3-3 machine activity

I ran the detector and frame differencing at 5 processed frames per second
using the repository defaults. I visually checked machine boxes and activity
flags on frames sampled every two seconds. The counts below are box observations
across frames. A single machine can appear in many observations.

| Clip | Processed frames | Machine boxes | Active flags | Visual observations |
| --- | ---: | ---: | ---: | --- |
| `korea_4-4` | 49 | 59 | 58 | The excavator changes position. Some frames also flag the yellow lifting gear, with detector class errors. |
| `korea_3-2` | 118 | 73 | 72 | The excavator moves around the trench. The model misses it at about 2 s and labels it as a grader at about 4 s. The later scene cut breaks the fixed-view assumption. |
| `korea_4-3` | 102 | 133 | 132 | Lifting motion is visible. The model also flags the suspended excavator, whose box bottom is off the ground plane. The framing changes between shots. |
| `korea_6-5` | 107 | 13 | 13 | No machine box is present in most sampled views of the load and truck bed. A crane box is flagged near 20 s. This clip lacks a reliable parked-machine control. |
| `korea_2-1` | 170 | 167 | 167 | There is visible excavator motion near the slab. Some views misclassify it as a wheel loader, and the framing changes during the clip. |
| **Total** | **546** | **445** | **442** | |

The high flag rate does not establish accuracy. Frame differencing reports
recent pixel changes inside the current detection box. Camera motion, edits,
workers crossing a box, and machine misclassification can affect the result.
Synthetic tests verify that a stationary box stays quiet when the view stays
fixed. A real fixed-view parked-machine control remains outstanding.

### S3-1, S3-2 and S3-4 field acceptance

The accessible footage did not include independent scene measurements.
Several reviewed shots pan, cut, or include suspended equipment. I did not
assign metre distances to those shots or count them toward the three-clip
calibration requirement. The synthetic recorded-video test covers entry and
exit, activity and operator exclusion. The image-space field check below
covers restricted-zone entry and exit on a real clip. S3-1 and the
metre-based S3-4 field check still require measured ground references.

### Geometry follow-up on the merged pipeline

The version merged in PR #17 masks detected people during frame differencing.
I reran the five clips above with that implementation and the same shared
640 px ONNX export at 5 processed frames per second. Their counts were
unchanged. I also ran two permission-marked clips from the development pool.
No locked-test footage was used.

| Clip | Processed frames | Machine boxes | Active flags | Visual observations |
| --- | ---: | ---: | ---: | --- |
| `ce1-1` | 255 | 584 | 582 | The dump truck crosses in front of the dozer. The view pans and the detector sometimes labels the truck as a wheel loader. |
| `korea_1-1` | 259 | 163 | 161 | The excavator swings and digs. The early frames show little visible excavator motion, yet it is flagged active while the viewpoint shifts. |

Across the seven clips the model produced 1,192 machine observations in
1,060 processed frames. Frame differencing flagged 1,185 as active. These
are observation counts, without independent activity labels. Both new clips
include moving views or cuts and still do not supply a reliable fixed-camera
parked control for S3-3.

#### S3-2 restricted-zone crossing with image-space fallback

I drew a trial polygon on the ground patch crossed by a worker in
`korea_1-1`. The polygon was drawn specifically to exercise this crossing
in an otherwise steady section of the footage. The 1920 × 1080 reference was
frame 1050, with pixel vertices `(603, 134)`, `(869, 134)`, `(869, 348)`,
and `(603, 348)`. Using `scripts.draw_zones --image-space` and
`geometry.use_image_space_zones: true`, the recorded node emitted the
`trial-patch` fact from 34.8 s through 37.0 s. At 34.0 s the worker was
outside, at 35.0 s inside, and at 37.5 s outside in the reviewed frames.
The fact cleared at 37.2 s while the worker was still detected.
`scripts.replay_geometry` matched the recorded node's geometry output on all
259 processed frames. The visual comparison applies to the crossing shot.
The clip contains other camera views and the trial polygon describes this shot.
