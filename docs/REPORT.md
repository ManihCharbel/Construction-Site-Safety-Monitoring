# Non-deployment verification report

<!-- reader-summary:start -->

## Summary

A verification report that collects the evidence available so far: how the detector was selected and where it falls short, whether the exported models give the same boxes as the original (export parity), the checks of the geometry (distance, zones, machine activity), a follow-up on the PPE module, how the systems are now compared (the image benchmark), and a Responsible ML section (officers decide, no worker identity, restricted storage). It states plainly which evidence is still missing.

## Definitions

| Term | Meaning |
| --- | --- |
| Detector | A neural network that looks at an image and draws a box around every object it recognises (here people and construction machines), with a class name and a confidence. |
| Parity check | Running the original model and its exported copy on the same images to confirm they give the same boxes. |
| NCNN and ONNX | File formats a trained model is exported to so it can run without PyTorch. NCNN is the fastest on the Raspberry Pi; ONNX Runtime is the portable alternative. |
| Geometry layer | The part of the system that maps people to the ground and checks restricted zones and danger zones. |
| Homography | A mapping from image pixels to positions on the ground plane, fitted from at least four points whose ground positions are known. It lets the system measure distances in metres. |
| Restricted zone | An area of the ground, drawn as a polygon on the camera's view, where workers must not be. |
| Machine activity | Whether a machine is moving, judged by how much the pixels inside its box change over a few seconds (frame differencing). |
| PPE model | A second detector that runs on each worker's crop and looks for helmets and vests (or their absence). It is an existing public model; the project does not train it (decision D9). |
| CHD | Construction-Hazard-Detection: a published PPE detector (YOLO26n) by a third party. It is the PPE model the system uses. |
| Ground truth | The correct answers, written by a person who looked at the images or videos by hand (hand-labelled). Models are scored against them. |
| Wilson interval | A 95% confidence range for a proportion such as recall, so a small test set is not over-trusted. |
| False alarm | An alert about a violation that is not there. |
| Systems S, S2, B1 to B4 | The systems compared in the evaluation. S: the cascade with its first settings, frozen before the test. S2: the same cascade with settings chosen after the problems of S were seen. B1: a colour rule with no PPE model. B2: SH17 on the whole frame (only in the video tests, not in the image benchmark). B3: a zero-shot YOLOE-26n on the crops. B4: a zero-shot YOLOE-26s on the whole frame. |
| Held-out | Videos kept aside and never looked at while tuning. They are used only for the final score. |
| Tune clips | The videos used to tune and compare detectors. They are separate from the held-out videos. |
| Peru Construction | A public dataset of 4K photos from rooftop site cameras, hand-labelled. Its workers are tiny, so its scores are reported but decide nothing. |
| CS_Detection | A public dataset of about 10,000 photos with 11 construction machine classes (Roboflow, CC BY 4.0). It labels almost no people. |
| Construction-PPE | A public dataset of workers photographed up close, about a quarter without a helmet (Ultralytics, AGPL-3.0). |
| Safety officer | The person who receives alerts on a phone, looks at the photos and confirms a real violation or dismisses a false alarm. Nothing is punished automatically. |
| Tracker and worker ID | A tracker follows each person through the video and gives them an ID. The project deliberately has none, to protect privacy. |

<!-- reader-summary:end -->

---



The project implements recorded-video detection, geometric rules, confirmed
event evidence, an offline event store, and evaluation tooling. This report
records the evidence available for the course report. The locked system scores
and independent episode review still need the team's evaluation artifacts.

## Detector selection and limitations

The selected detector is fine-tuned YOLOE-26n v2. On the CS_Detection test

<!-- sample:04_tune_frames_labelled_sample:start -->
![Sixteen of the 130 tune frames with their hand-drawn boxes](samples/04_tune_frames_labelled_sample.png)
<!-- sample:04_tune_frames_labelled_sample:end -->

<!-- sample:09_peru_construction_samples:start -->
![Peru Construction images with their hand-drawn boxes, workers are a few dots](samples/09_peru_construction_samples.png)
<!-- sample:09_peru_construction_samples:end -->
split it achieved 83.6% precision and 89.5% recall across 1,584 hand-labelled
machines. On 130 development frames at 640 px it found 91 of 103 people,
84 of 126 machines with a known type at the correct type, and 108 of 140
machines when any machine class counted. The Peru Construction diagnostic
found 3.6% of people at 640 px, illustrating the limit on distant,
small workers. See [the detector results](../training/RESULTS.md) for all
comparisons and the dataset split.

### Runtime detector comparison and training decision (S1-2)

Both runtime exports were scored on the same 130 hand-corrected development
frames at confidence 0.25 and box IoU 0.5. The comparison kept partially
visible labels and excluded labels marked unsure. ONNX and NCNN gave the same
counts at each size.

| Metric | 640 px | 800 px (default) |
| --- | --- | --- |
| People found | 89/103 | 84/103 |
| Unmatched person predictions | 27 | 22 |
| Machines found with the right type | 87/126 | 84/126 |
| Machines found regardless of type | 108/140 | 109/140 |

The accessible Drive archive summary lists 6,218 train and 2,280 validation
person boxes. The documented 1280 px pass lists 6,836 and 2,405. Access to a
verified image-and-label archive for the 1280 px pass is still required for
the 200-image S1-2 check. Use the [spot-check tool](../training/spot_check.py)
with seed 0 and the project's 10% miss or invent threshold. Decide on detector
retraining after auditing the exact labels and checking recurring errors on
fresh development footage.

## Detector export verification (S1-6)

The archived PyTorch comparisons in the shared Drive
`weights/detector/export/` contain 20 distinct development images apiece.
Both 640 px exports matched all 39 reference detections at IoU 0.90, with no
missing or extra detections. The archived NCNN run with class-aware NMS
found the same 39 matches and had two extra detections. The node config
selects agnostic NMS.

For a separate workstation check, the 640 px ONNX and NCNN exports were
loaded through the project's detector adapter, which verified both model
manifests. The two runtimes matched all 31 detections at IoU 0.90 on 16
frame positions re-decoded from the archived list. Four positions came from
`korea_1-2`, which was unavailable for this rerun. This comparison measures
agreement between exports on the available development frames. The
archived PyTorch run supplies the 20-image reference comparison.

Fresh 800 px ONNX and NCNN exports from the shared v2 checkpoint each matched
all 45 PyTorch detections at IoU 0.90, with zero missing or extra detections
across 20 development images. The set uses the 16 available archived frame
positions and four additional positions selected before running the 800 px
models. Retaining the NumPy buffer until NCNN copied it fixed a crash in the
export smoke check. The patched exporter and parity check passed on Windows.
The NCNN model also passed in the Linux runtime. The local bundle contains
the two models, their checksum
manifests, and both parity reports. These fresh exports have their own
provenance alongside the original frozen-test run artifacts.

## Geometry (S3-1 to S3-4)

| Check | Available evidence | Evidence still needed |
| --- | --- | --- |
| Ground distance | The calibration tool and synthetic tests check well-conditioned point placement and independent distance error. | Three fixed-camera clips with known ground distances that were held out of each fit. |
| Restricted zones | A worker entered and left a trial image-space polygon on development footage. The fact appeared at 34.8 s and cleared at 37.2 s. Recorded inference and replay matched on all 259 frames. | The recorded-video entry and exit check is verified. |
| Machine activity | Seven permitted development clips yielded 1,192 machine observations, of which 1,185 were marked active. Camera changes, suspended equipment and class errors affect these counts. | A fixed-view parked-machine control and labelled moving intervals for specificity and recall. |
| Machine danger and operators | Synthetic recorded controls exercise an active machine, an operator exclusion and a parked machine. | Measured ground references with visible operator, nearby worker and parked-machine cases for real-footage acceptance. |

The full observations are in the [geometry validation PR](https://github.com/mastercoder67/Construction-Site-Safety-Monitoring/pull/19).
The single real zone crossing generated two alerts in the recorded evidence
path. The existing box-overlap rule assigned the worker to two places as they
moved. The project deliberately avoids following workers by identity.
[Recorded evidence PR](https://github.com/mastercoder67/Construction-Site-Safety-Monitoring/pull/22)

The follow-up activity check flagged a moving dump truck on all 38 development
samples between 20.0 and 27.4 s. A hand-selected parked truck cab in a separate
clip was also flagged on all 34 samples from 5.0 to 11.6 s. The camera view
shifted during that clip, and the detector supplied no machine box overlapping
the cab. This is a camera-motion failure case for the activity rule. Measuring
parked-machine specificity requires a genuinely fixed view.

Three simulated 1920×1080 views each used six well-spaced ground references and
two independent 10 m distances. In 100 trials per view with up to 5 px of
reference-point jitter, the largest distance error was 0.146 m. The known
fixed-view field references for S3-1 remain outstanding.

## PPE follow-up (S2)

The worker box now uses the actual pixel origin of the PPE crop. A regression
test covers a helmet box near a fractional crop boundary. The PPE measurements
below were identical before and after the fix.

Using a fresh export of the published CHD YOLO26n checkpoint and 200 validation

<!-- sample:08_ppe_candidate_crops:start -->
![Worker crops of Construction-PPE with the helmet and vest truth used to score the PPE candidates](samples/08_ppe_candidate_crops.png)
<!-- sample:08_ppe_candidate_crops:end -->
images from the [November 2026 Ultralytics Construction-PPE release](https://docs.ultralytics.com/datasets/detect/construction-ppe/),
the model and rule scored 109/168 missing helmets at 99% precision and 104/126
missing vests at 85% precision on hand-labelled worker crops. These results
measure single-crop judgements.

On development video stills, the 800 px detector, gate, CHD export and PPE rule
found 18/50 missing helmets and 46/79 missing vests before voting. Of the 32
helmet misses, eight workers were undetected, eight failed the gate, eight had
a bare-head prediction below the rule's confidence, and eight lacked a bare-head
box in the head region at the model's score floor. This development sample has
three labelled helmet wearers and zero labelled vest wearers, so collect both
wearers and non-wearers before changing PPE thresholds. D9 calls for an
off-the-shelf PPE model.

## System evaluation

The systems are now compared on still images with the image benchmark (`eval/image_benchmark.py`,
see the README). The earlier video evaluation tools and their frozen settings were removed from the
repository, so the per-hour false alarm numbers measured on the test videos can no longer be
reproduced from it, although git history keeps the removed files. The S2 variant was added after the first test-set scoring, so it is a later
variant and not a pre-registered system.
[Project plan](PLAN.md)
[Evaluation commands](../eval/README.md)

The footage index records the known source licences and permission notes.
Complete the missing source URLs and written-permission references privately
before using those clips outside the agreed evaluation.
[Footage index](../eval/footage_index.csv)

## Responsible ML

- Reviewers decide whether an alert is valid. The system uses no worker identity
  or automatic sanctions.
- Keep models, source footage, labels and evidence in the team's restricted
  storage. Only approved aggregates belong in the repository or course report.
- Camera movement, small workers, occlusion and model misclassification can
  produce missed observations and false alerts. Geometry requires a stable
  view and the ground-plane checks described above.
- Reserve the locked data for evaluation. Use development data for tuning and
  document any variants added after the first locked evaluation.

[Privacy and retention rules](privacy.md)
