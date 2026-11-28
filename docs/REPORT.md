# Non-deployment verification report

The project implements recorded-video detection, geometric rules, confirmed
event evidence, an offline event store, and evaluation tooling. This report
records the evidence available for the course report. The locked system scores
and independent episode review still need the team's evaluation artifacts.

## Detector selection and limitations

The selected detector is fine-tuned YOLOE-26n v2. On the CS_Detection test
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

## Locked system evaluation (S5-2 and S5-3)

The repo provides the locked clip selection, the additional shake-tolerant
pieces, frozen system settings, and the scorer. The primary results need
event recall with a Wilson interval, false alarms per camera-hour, median and
p95 time to alert, and coverage. Keep the original locked and extended
comparisons separate. The S2 variant was added after the initial test-set
scoring. Identify it as a later variant when reporting results and preserve
the provenance of the `s2` replay cache built at 800 px.
[Evaluation protocol](../eval/configs/protocol.yaml)
[Frozen systems](../eval/configs/systems.yaml)

The final evaluation artifact set needs clip truth, the saved test replays
for the systems being compared, and the independent review result. The
locked-input check on the accessible checkout found none of the 18 primary
truth files or six comparison-run metadata files. The available Drive labels
under `datasets/labels/video_truth/` belong to detector development.
The project plan calls for at least 50 violation
events and a second team member checking 20% with at least 90% agreement on
the checked events. The blind frame-label script reports box matching and
attribute agreement. Record the episode-level type and interval agreement
as well for the plan's acceptance check.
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
