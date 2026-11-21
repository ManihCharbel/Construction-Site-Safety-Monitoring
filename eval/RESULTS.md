# Geometry tuning footage review

The permission-marked tuning clips in the shared project Drive were accessible
for this review. The held-out Foundation clips were excluded. The team’s
YOLOE-26n v2 ONNX export loaded with its SHA-256 manifest. The export folder
also contains a separate, existing ONNX parity report that passed on 20 images
at an IoU threshold of 0.90. This review did not rerun that parity experiment.

## S3-3 machine activity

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

## S3-1, S3-2 and S3-4 field acceptance

The accessible footage did not include independent scene measurements.
Several reviewed shots pan, cut, or include suspended equipment. I did not
assign metre distances to those shots or count them toward the three-clip
calibration requirement. Real-footage restricted-zone and machine-danger
acceptance remain pending. The synthetic recorded-video test covers entry and
exit, activity and operator exclusion.
