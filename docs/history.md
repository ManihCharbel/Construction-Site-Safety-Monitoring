# How the project got here: decisions in order

<!-- reader-summary:start -->

## Summary

The decisions of the project told in time order, from the fixed architecture in late October to the choice of one detector for people and machines in November. Each entry says what was decided, why and where the evidence is. It is the easiest way to follow how the data was cleaned, why the training set uses three datasets, why Peru Construction stopped counting, how the test videos were chosen and how the PPE candidates were measured.

## Definitions

| Term | Meaning |
| --- | --- |
| Architecture document | The design document `docs/architecture/Safety_Monitoring_Architecture_v2.3.docx`. It fixes the design decisions D1 to D24. |
| D and O numbers | D1 to D24 are design decisions fixed in the architecture document; O1 to O8 are its open questions. New ones are logged in docs/decisions.md. |
| Pseudo-labelling | Letting a strong model draw the boxes that a dataset is missing and using them as training labels, instead of drawing them by hand. |
| Detector | A neural network that looks at an image and draws a box around every object it recognises (here people and construction machines), with a class name and a confidence. |
| Fine-tuning | Continuing the training of an already trained network on our own data, so it keeps what it knew and learns the new task. |
| YOLOE | A variant of YOLO that can find objects named in plain text (for example 'hard hat') without being trained on them. |
| Zero-shot | Using a model on a task without any training for it, only by describing what to find in words. |
| Baseline | A simpler or different system that ours is compared with, to show whether the extra work pays off. |
| CS_Detection | A public dataset of about 10,000 photos with 11 construction machine classes (Roboflow, CC BY 4.0). It labels almost no people. |
| Construction-PPE | A public dataset of workers photographed up close, about a quarter without a helmet (Ultralytics, AGPL-3.0). |
| Construction_workers | A public dataset of workers at site distance, labelled by hand (Roboflow, CC BY 4.0). |
| Peru Construction | A public dataset of 4K photos from rooftop site cameras, hand-labelled. Its workers are tiny, so its scores are reported but decide nothing. |
| Roboflow, Kaggle, Colab, Drive | Roboflow hosts public datasets. Kaggle and Google Colab provide free GPUs for training. The team's shared Google Drive holds the data, weights and footage, which are never committed to git. |
| Near-duplicate | A photo that is almost identical to another. If one copy is in training and the other in test, the test score is too optimistic. |
| Spot check | Looking by eye at a random sample of images with their boxes drawn, to estimate how many boxes are missing or wrong. |
| Label Studio | A free tool for drawing and correcting boxes on images by hand. |
| Tune clips | The videos used to tune and compare detectors. They are separate from the held-out videos. |
| Held-out | Videos kept aside and never looked at while tuning. They are used only for the final score. |
| PPE model | A second detector that runs on each worker's crop and looks for helmets and vests (or their absence). It is an existing public model; the project does not train it (decision D9). |
| SH17 | A public PPE dataset and the detectors published with it (YOLOv8, v9, v10). It has head and helmet classes but no 'no vest' class. |
| mAP@0.5 | Mean average precision at IoU 0.5: one score that summarises precision and recall over all confidence thresholds and classes. |

<!-- reader-summary:end -->

---



This is the story of the project's decisions, oldest first: what we decided, why, and where the evidence is. `docs/decisions.md` holds the formal decision entries, `docs/PLAN.md` the tasks, and `docs/training-data.md` the full reasoning behind the training set. This page connects them in time. Commit hashes point to the change in git.

Members are named by their plan letters (A, B, C), as in `docs/PLAN.md`.

## 25 to 26 October: the starting point

- **Architecture fixed.** The design is set in `docs/architecture/Safety_Monitoring_Architecture_v2.3.docx` (decisions D1 to D24):
  - one YOLO26n detector finds people and machines;
  - an off-the-shelf PPE model checks helmets and vests on full-resolution crops of each person;
  - geometry rules check zones around active machines;
  - everything runs offline on Raspberry Pi 5 nodes;
  - the safety officer gets events on a phone over local Wi-Fi.
- **Plan and repository** (`cd31c0b`). The skeleton went in with the task plan, the team rules (`AGENTS.md`, `CONTRIBUTING.md`) and CI.
  - Why: three people work in parallel for a month, so the shared types, rules and review steps had to exist before any feature work.

## 27 October: shared types, baselines and test data

- **Shared event types first** (`446eb80`). Every stage reads and writes the types in `edge_camera/schema.py`, and the event message is fixed in `docs/event-message.md`.
  - Why: the node, the hub and the evaluation can then be built separately and still fit together.
- **Two-step test-video collection** (`caaaab7`). 1 or 2 clips came first so the laptop pipeline had input; the full set comes later. The first test event uses `no_helmet` as a stand-in, so the event message never has to change.
- **A zero-shot baseline: YOLOE-26n** (`2992f1f`, `docs/decisions.md`).
  - What: YOLOE-26n with our class names as text prompts, scored next to stock YOLO26n.
  - Why: no public model had people plus separate machine types, a usable licence and a Pi-sized network. A second baseline shows whether fine-tuning is worth the work.
- **First data plan** (`9b77622`, D25 proposed). Train on CS_Detection only. Test on Peru Construction and Construction Site Safety, both hand-labelled.
  - Why: a one-month course project cannot draw boxes on hundreds of frames, and those two datasets were already labelled.
- **People added to CS_Detection by pseudo-labelling** (`5922054`, S1-1).
  - What: CS_Detection labels only machines, so a large COCO YOLO adds person boxes. Boxes mostly inside a machine are dropped, since those are the operators. Borderline boxes go to a list for review.
  - Why: unlabelled people in training photos would teach the detector that workers are background.

<!-- sample:03_pseudo_labelling_good_samples:start -->
![Training images with correct pseudo-labels, four from each source](samples/03_pseudo_labelling_good_samples.png)
<!-- sample:03_pseudo_labelling_good_samples:end -->

## 28 to 29 October: cleaning the data and building the pipeline

- **CS_Detection had to be cleaned before any training** (`f239d81`, `9ec67d4`).
  - What we found: the Roboflow export has 75,112 files but only 12,234 distinct photos. Most training photos have 9 copies: edited before upload, then tilted, turned and mirrored by the export. The same shot also appears across splits.
  - What we did: kept one good copy per photo, recovered the original orientation by comparing copies, and removed 1,907 photos with a recorded reason. This left 10,327 photos.
  - Why: rule 5 (train on originals only), and so the test split never repeats a training photo.
  - Evidence: `docs/data-cleaning/README.md` lists every photo kept and removed, with example sheets.
- **Pipeline built** (`2da875b`). Notebooks train a YOLO26m machine teacher, pseudo-label, fine-tune YOLO26n and score every detector by the same rules (`training/evaluate_detector.py`).
  - Decision, proposed for S1-4: keep `truck` and `cement_truck` as classes. Dropping them would teach the model that trucks are background.
  - Decision: leave out Construction_workers images with empty label files until someone checks them for unlabelled workers.
- **People need their own datasets** (`cbf4bb6`, `f2a09c0`, `d777f1c`, `432aa67`).
  - Why: CS_Detection shows machines and very few people.
  - What changed: the detector now trains on three datasets.
    - CS_Detection: machines.
    - Construction_workers: workers at site distance.
    - Construction-PPE: workers up close, about a quarter without a helmet.
  - Construction-PPE was cleaned the same way as CS_Detection: 260 tilted copies and 105 near-duplicates were among the 390 removed. It was also checked against the test sets, and none matched.
  - The person pseudo-labeller learned to add only the workers a dataset forgot, without boxing labelled ones twice.
  - Construction Site Safety was dropped. The PPE model choice is scored on Construction-PPE's helmet and vest labels instead, which is fair because the PPE model is never trained (D9).
  - The licence rule in `AGENTS.md` (training data CC BY 4.0 only) was removed, because Construction-PPE is AGPL-3.0.
  - Peru stayed the main detector test, since it comes from fixed site cameras.

<!-- sample:11_cs_detection_nine_copies:start -->
![The nine copies of one photo in the raw CS_Detection export](samples/11_cs_detection_nine_copies.png)
<!-- sample:11_cs_detection_nine_copies:end -->

<!-- sample:02_cleaning_cs_detection_removed:start -->
![CS_Detection photos removed by the cleaning, six random per reason, kept photos in the last row](samples/02_cleaning_cs_detection_removed.png)
<!-- sample:02_cleaning_cs_detection_removed:end -->

<!-- sample:02_cleaning_construction_ppe_removed:start -->
![Construction-PPE photos removed by the cleaning, by reason, kept photos in the last row](samples/02_cleaning_construction_ppe_removed.png)
<!-- sample:02_cleaning_construction_ppe_removed:end -->

## 30 to 31 October: training, first results and what they changed

- **Kaggle instead of Colab** (`04d9cac`, `9bedef8`). Colab's free GPU quota ran out. The notebooks now run on Kaggle too, and one notebook pseudo-labels and fine-tunes in a single run that fits Kaggle's 12-hour limit.
- **Teacher trained and scored.** YOLO26m on CS_Detection: mAP@0.5 0.938 and recall 0.928 on the CS_Detection test split. On Peru it reached a machine recall of only 0.252, mostly from tower cranes.
- **Peru's `truck_crane` boxes ignored** (`27e76a2`). Drawn samples showed most of them are concrete pump booms or crane parts, not mobile cranes, so they are no longer scored as mobile cranes.
- **Polygon labels fixed** (`ac5f2e6`). Construction_workers is a segmentation export, and 485 training files mixed its polygons with box labels. The training library reads such a file as all polygons, which corrupts the boxes. Polygons are now written as boxes.
- **S1-2 spot check passed.** 200 random training images from the first labelling pass (people labelled at 640 px), checked by eye with every box drawn (`training/spot_check.py`):
  - 2.3% of the objects had no box, and 2.2% of the boxes were wrong;
  - both are under the 10% limit, so the pseudo-label thresholds stay;
  - details are in `training/RESULTS.md`.
- **Fine-tuned YOLO26n trained for person recall** (`yolo26n_v1`, `docs/decisions.md`).
  - What: people labelled at 1280 px instead of 640, photos with a person listed twice, and a learning rate ten times lower than Ultralytics' automatic choice.
  - Why: crouching, half-hidden and far workers are the hardest to find, and a labeller at 640 px can leave them unlabelled, which teaches the detector they are background.
  - Result: on the CS_Detection test split it comes within about 2 points of the teacher: mAP@0.5 0.916, recall 0.913. The zero-shot YOLOE-26n reached 0.084, and stock YOLO26n has no machine classes. Tables are in `training/RESULTS.md`.
- **Peru reported, not used to decide** (`docs/decisions.md`). Every detector, the teacher included, scored near zero on Peru.
  - Why: its cameras sit on top of tall buildings. At 640 px most workers are about 12 px tall, too small for any detector and below the 80 px our system needs before it judges a worker's PPE at all. Its trucks are seen almost from straight above. We checked the labels, and they are correct.
  - Decision: Peru's numbers stay in the report, so the reader can see this case and why it is out of scope, but no pass or fail rule uses them.
  - What replaced Peru as the person test: the S1-5 person check moved to frames from the test videos. They are reviewed by eye without knowing which model drew which boxes (`training/video_check.py --only person`).
  - INT8 (S1-9) is now judged by how many of FP32's person boxes it keeps on those frames. **This is proposed and needs team agreement.**
- **Test videos chosen** (`eval/footage_index.csv`).
  - The 24 files held only 15 different clips. Duplicates were found by comparing frames and listed once.
  - The Foundation clips are held out for the final score (S5) and nobody looks at them while tuning. The Korea and CE1 clips are used for tuning.
  - A 109-minute personal vlog was left out, because it shows a talking head rather than a site camera.
  - The licences are confirmed by the team. The URLs and licences still have to be entered in the index.
- **Evidence made public** (`docs/data-cleaning/README.md`). Every kept and removed photo of both cleaned datasets is listed by name, with example sheets per removal reason, so anyone can check the cleaning against the published datasets.
- **Charts for the report** (`training/plot_results.py`). The charts compare all detectors on both test sets. They will be drawn once the run's result files are downloaded from Kaggle.

<!-- sample:09_peru_construction_samples:start -->
![Peru Construction images with their hand-drawn boxes, workers are a few dots](samples/09_peru_construction_samples.png)
<!-- sample:09_peru_construction_samples:end -->

<!-- sample:03_pseudo_labelling_good_samples:start -->
![Training images with correct pseudo-labels, four from each source](samples/03_pseudo_labelling_good_samples.png)
<!-- sample:03_pseudo_labelling_good_samples:end -->

## November: the tune frames labelled by hand, and one model for people and machines

- **The 130 tune frames labelled by hand.** Every person and machine on the 130 frames from the `tune` clips was boxed in Label Studio: 103 people and 140 machines. Every detector is now scored against those boxes (`training/RESULTS.md`).
  - S1-5 passed: the fine-tuned YOLO26n finds 85 of the 103 people, stock COCO YOLO26n 80.
- **Fine-tuned YOLOE-26n** (13 to 14 November, `docs/decisions.md`, "Detector run yoloe26n").
  - Why: YOLOE-26n zero-shot found 93% of the people but 18% of the machines by their right class; the fine-tuned YOLO26n found 83% and 71%. Running both on every frame would take 108 ms per frame on the laptop instead of 46, and 17.2 MB of weights instead of 5.5, with two full-frame models where the architecture runs one (D2, D3).
  - What: YOLOE-26n fine-tuned on our classes with its backbone frozen, which keeps the YOLO26n network and cost. A first run at learning rate 0.001 found too few machines (recall 0.879 on the CS_Detection test split); the second, at 0.003, reached 0.895 and finds 91 of the 103 people on the tune frames.
  - Compared with the public construction detectors on the same frames: it finds the most people; only SiteSense, a large YOLO26-L model with no person class, finds more machines by their type.
- **PPE candidates measured on the laptop** (18 November, S0-8 and S2-1, `eval/RESULTS.md`, `docs/benchmarks.md`).
  - What the downloads are: Vinayakmane47's published model is a YOLOv8l (43.6 M parameters); keremberke is a YOLOv8n that detects helmets only; SH17 publishes YOLOv8, v9 and v10 weights in several sizes, with `head` and `helmet` classes but no "no vest" class.
  - Speed: a batch of 8 crops at 256 px takes 1.4 s with the YOLOv8l and 84 to 116 ms with the nano models.
  - Accuracy on Construction-PPE worker crops, scored with the node's own rule (`edge_camera/ppe.py`): SH17 YOLOv9t reaches F1 0.78 on helmets and 0.76 on vests on the test split, like the YOLOv8l at about 1/17 of the time. keremberke flags only 28% of the workers without a helmet.
  - Rule change: SH17 boxes helmeted heads as heads and often finds the helmet weakly, so even a weak helmet or vest box now blocks an alarm that rests on something missing (`ppe.weak_box_confidence`, chosen on the train and valid photos).

<!-- sample:04_tune_frames_labelled_sample:start -->
![Sixteen of the 130 tune frames with their hand-drawn boxes](samples/04_tune_frames_labelled_sample.png)
<!-- sample:04_tune_frames_labelled_sample:end -->

<!-- sample:08_ppe_candidate_crops:start -->
![Worker crops of Construction-PPE with the helmet and vest truth used to score the PPE candidates](samples/08_ppe_candidate_crops.png)
<!-- sample:08_ppe_candidate_crops:end -->

## Still open

- S1-4: whether `truck` and `cement_truck` stay as classes. The training set keeps them, but `configs/default.yaml` lists only the 10 classes the node acts on.
- Construction-PPE: 46 kept photos may be turned sideways. They need a look on the review page.
- D25 and the Peru decision: proposed, and still need the whole team's agreement.
