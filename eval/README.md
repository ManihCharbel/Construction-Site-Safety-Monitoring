# eval

<!-- reader-summary:start -->

## Summary

What the `eval` folder is for: the image benchmark that compares the systems on still images of a public PPE dataset with hand-drawn helmet and vest boxes, the PPE candidate checks, the detector metrics and the index of test footage (only links and licences, no video). It says how a false alarm and a caught violation are counted per worker and where the commands to run the benchmark are.

## Definitions

| Term | Meaning |
| --- | --- |
| Ground truth | The correct answers, written by a person who looked at the images or videos by hand (hand-labelled). Models are scored against them. |
| False alarm | An alert about a violation that is not there. |
| Baseline | A simpler or different system that ours is compared with, to show whether the extra work pays off. |
| Systems S, S2, B1 to B4 | The systems compared in the evaluation. S: the cascade with its first settings, frozen before the test. S2: the same cascade with settings chosen after the problems of S were seen. B1: a colour rule with no PPE model. B2: SH17 on the whole frame (only in the video tests, not in the image benchmark). B3: a zero-shot YOLOE-26n on the crops. B4: a zero-shot YOLOE-26s on the whole frame. |
| PPE model | A second detector that runs on each worker's crop and looks for helmets and vests (or their absence). It is an existing public model; the project does not train it (decision D9). |
| Tune clips | The videos used to tune and compare detectors. They are separate from the held-out videos. |
| Held-out | Videos kept aside and never looked at while tuning. They are used only for the final score. |
| Latency | How long one step takes, in milliseconds, here per frame or per batch of crops. |
| Licence | The terms of use of a dataset or model. CC BY 4.0 and Apache-2.0 allow reuse with credit; AGPL-3.0 requires sharing changes; CC BY-NC-SA 4.0 forbids commercial use. |
| Precision, recall, F1 | Precision is the share of a model's alarms that are right. Recall is the share of the real cases that it finds. F1 combines the two into one number. |
| mAP@0.5 | Mean average precision at IoU 0.5: one score that summarises precision and recall over all confidence thresholds and classes. |
| Zero-shot | Using a model on a task without any training for it, only by describing what to find in words. |
| Detector | A neural network that looks at an image and draws a box around every object it recognises (here people and construction machines), with a class name and a confidence. |

<!-- reader-summary:end -->

---



The image benchmark of the systems, the PPE candidate checks (S0-8, S2-1), the detector metrics and the footage index.

PPE candidates (O8): `ppe_candidates.yaml` lists each candidate's source, licence, weights path and how its classes map to the rule's items. `ppe_candidates.py` scores them on worker crops from Construction-PPE with the node's own crop and rule (`edge_camera/ppe.py`); `benchmark_ppe.py` times a batch of 8 crops at 256 px. The weights are in the shared Drive folder under `weights/ppe/`.

<!-- sample:08_ppe_candidate_crops:start -->
![Worker crops of Construction-PPE with the helmet and vest truth used to score the PPE candidates](../docs/samples/08_ppe_candidate_crops.png)
<!-- sample:08_ppe_candidate_crops:end -->

`footage_index.csv` lists every test video: its URL, Drive path, licence or permission, and site. No video is stored in git. Columns: `use` is `tune` or `heldout`; `licence` is the clip's licence (for example `CC BY 4.0`, `Pexels`) or `permission` with a note on where the permission is kept.

Detector metrics (precision, recall, F1, mAP@0.5) are in `detection_metrics.py` and are used by `training/evaluate_detector.py`.

Results go in `RESULTS.md` in this folder.

## Image benchmark

`image_benchmark.py` compares S2, S, the colour rule (B1), zero-shot YOLOE on the crops (B3), zero-shot YOLOE on the whole frame (B4) and a zero-shot TinyCLIP on still images of a public PPE dataset whose helmet and vest boxes were drawn by hand. Every system runs the node's own detector, quality gate, crops and rule, and is scored per worker: a false alarm is a worker called "not wearing" on an item the labels say is worn; a violation is caught when the system says "not wearing" on an item the labels say is missing. Commands and inputs are in the [README](../README.md#reproducing-the-results).

Keep footage, per-frame labels, logs and review packets in private project storage.

<!-- sample:05_image_benchmark_samples:start -->
![Images of the PPE dataset used in the image benchmark, with the helmet and vest labels](../docs/samples/05_image_benchmark_samples.png)
<!-- sample:05_image_benchmark_samples:end -->

