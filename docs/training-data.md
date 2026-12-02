# How we built the detector's training set, and why

<!-- reader-summary:start -->

## Summary

How the detector's training set was built and why: which public datasets were used, why two of them had to be cleaned (most photos were edited copies of the same picture, and the same shot sat in both training and test), how missing person and machine labels were added with models, how everything was merged into one set, and how the result was checked. Each step gives the reason and the evidence.

## Definitions

| Term | Meaning |
| --- | --- |
| Detector | A neural network that looks at an image and draws a box around every object it recognises (here people and construction machines), with a class name and a confidence. |
| CS_Detection | A public dataset of about 10,000 photos with 11 construction machine classes (Roboflow, CC BY 4.0). It labels almost no people. |
| Construction-PPE | A public dataset of workers photographed up close, about a quarter without a helmet (Ultralytics, AGPL-3.0). |
| Construction_workers | A public dataset of workers at site distance, labelled by hand (Roboflow, CC BY 4.0). |
| Peru Construction | A public dataset of 4K photos from rooftop site cameras, hand-labelled. Its workers are tiny, so its scores are reported but decide nothing. |
| Roboflow, Kaggle, Colab, Drive | Roboflow hosts public datasets. Kaggle and Google Colab provide free GPUs for training. The team's shared Google Drive holds the data, weights and footage, which are never committed to git. |
| Train, valid, test | A dataset is split into three: the model learns from train, is tuned on valid, and is scored once on test, which it must never have seen. |
| Near-duplicate | A photo that is almost identical to another. If one copy is in training and the other in test, the test score is too optimistic. |
| Pseudo-labelling | Letting a strong model draw the boxes that a dataset is missing and using them as training labels, instead of drawing them by hand. |
| Fine-tuning | Continuing the training of an already trained network on our own data, so it keeps what it knew and learns the new task. |
| Spot check | Looking by eye at a random sample of images with their boxes drawn, to estimate how many boxes are missing or wrong. |
| Licence | The terms of use of a dataset or model. CC BY 4.0 and Apache-2.0 allow reuse with credit; AGPL-3.0 requires sharing changes; CC BY-NC-SA 4.0 forbids commercial use. |
| Ground truth | The correct answers, written by a person who looked at the images or videos by hand (hand-labelled). Models are scored against them. |
| False alarm | An alert about a violation that is not there. |

<!-- reader-summary:end -->

---



This page explains how the detector's training set (`train_set_v1`) was made. It covers which datasets we used, why we cleaned them, how missing labels were added and how the pieces were merged. Each step gives the reason and the evidence. The photo-by-photo record of the cleaning is in `docs/data-cleaning/README.md`, and the order in which these decisions were made is in `docs/history.md`.

## 1. What the detector has to learn

The node runs one detector on every frame (D2, D3). It must find:

- **people**, on foot, from close up to site distance, with or without a helmet or vest. Missing one means missing a violation, so the detector is tuned for recall (D4);
- **11 machine types**: backhoe loader, cement truck, compactor, dozer, dump truck, excavator, grader, mobile crane, tower crane, truck and wheel loader. The danger zones are drawn around these.

It sees the site from a fixed camera, upright, at 640 px. No public dataset has all of this, and a one-month course project cannot draw boxes on thousands of images by hand. So we combined public datasets and filled in their missing labels with models (D24).

## 2. Which datasets, and why

| Dataset | What it brings | What it lacks | Use |
|---|---|---|---|
| CS_Detection v2 (Roboflow, CC BY 4.0) | 11 machine classes, about 10,000 photos | Labels no people; full of edited copies (section 3) | Training, after cleaning. Its test split tests machines |
| Construction_workers (Roboflow, CC BY 4.0) | Workers at site distance, labelled by hand | No machine labels | Training |
| Construction-PPE (Ultralytics, AGPL-3.0) | Workers up close, about a quarter without a helmet | Some workers unlabelled; tilted copies | Training, after cleaning |
| Peru Construction (Universidad de Lima, CC BY 4.0) | Hand-labelled people and machines from fixed site cameras | Cameras on tall buildings: most workers about 12 px tall at 640 px | Scores reported only, never trained on (`docs/decisions.md`) |
| Construction Site Safety (Roboflow) | Helmets, vests, people | Its one planned role, the PPE model test, moved to Construction-PPE's helmet and vest labels | Dropped |

Why three training datasets instead of one:

- CS_Detection alone would teach machines but almost no people.
- Construction-PPE adds close-up workers, including the helmet-less ones the system has to catch.
- Construction_workers adds people at the distance a site camera sees them.

<!-- sample:01_datasets_used:start -->
![One labelled sample of each data source](samples/01_datasets_used.png)
<!-- sample:01_datasets_used:end -->

## 3. Why we cleaned CS_Detection and Construction-PPE

Cleaning was not cosmetic. As downloaded, both datasets would have broken two project rules and made our own test scores untrustworthy.

### 3.1 Most of CS_Detection is copies of the same photo

The Roboflow export holds 75,112 image files, but only 12,234 distinct photos. Most training photos appear 9 times:

- the uploader put 3 versions of each photo on Roboflow: normal, darker or brighter, and noisy or high-contrast;
- the export then made 3 copies of each, with a random flip, a random 90-degree turn and a random tilt of up to 45 degrees.

Downloading the export again without augmentation does not help, because the uploaded images are themselves edited copies. Training on all of this would have three effects:

- **Rule 5 broken.** `AGENTS.md` says: train on original images only. A camera on a pole never produces a photo tilted by 30 degrees or turned upside down.
- **The same scene counts 9 times.** That over-weights some photos and wastes training time.
- **It contradicts our own training settings.** `training/configs/yolo26n_v1.yaml` turns rotation and vertical flips off because our cameras are fixed and upright. Training on tilted and turned copies would put them straight back in.

Construction-PPE has the same problem on a smaller scale. About a quarter of its photos (260) are tilted copies with black corners, and none has an untilted copy left.

<!-- sample:11_cs_detection_nine_copies:start -->
![The nine copies of one photo in the raw CS_Detection export](samples/11_cs_detection_nine_copies.png)
<!-- sample:11_cs_detection_nine_copies:end -->

### 3.2 The same shot sat in both the training and the test splits

The same shot often appears under two names, sometimes in different splits. Before cleaning, about 1,590 CS_Detection photos had a near-identical twin. That included 4,800 test-train pairs and 20,266 valid-train pairs (a few large video clusters inflate the pair counts).

A model scored on photos it has already seen gets a score that is too good. We use the CS_Detection test split to judge our detector, so this leak had to go. After cleaning, no shot appears in two splits. Construction-PPE was also checked against both test sets and against CS_Detection's training photos, and none matched.

<!-- sample:02_cleaning_cs_detection_near_duplicates:start -->
![CS_Detection near-duplicates next to the photo that was kept](samples/02_cleaning_cs_detection_near_duplicates.png)
<!-- sample:02_cleaning_cs_detection_near_duplicates:end -->

### 3.3 Some photos would teach the wrong thing

- **Incomplete labels.** 858 night frames from one toll-gate CCTV camera box only 1 of the 5 to 10 vehicles in each frame. A detector trained on them learns that an unboxed truck is background, which lowers recall, the one thing D4 asks us to protect.
- **Damaged images.** Even the best copy of some photos is too dark, washed out, flat grey or covered in noise.
- **Stock photos.** 13 photos named after stock-photo sites were removed as a licence risk.

<!-- sample:02_cleaning_cs_detection_removed:start -->
![CS_Detection photos removed by the cleaning, six random per reason, kept photos in the last row](samples/02_cleaning_cs_detection_removed.png)
<!-- sample:02_cleaning_cs_detection_removed:end -->

### 3.4 How the thresholds were chosen

Every threshold is in `configs/default.yaml` under `dataset_cleaning`. Each was checked on grids of flagged and unflagged photos before it was used.

The quality cut-offs were set just outside the range of the genuine originals. The valid and test splits were never augmented, so they show what real photos look like:

| Check | Cut-off | Real originals | So |
|---|---|---|---|
| Too dark (mean grey) | below 40 | lowest is 66 | No real photo is removed for darkness alone |
| Washed out (mean grey) | above 215 | highest is 186 | Same |
| Salt-and-pepper noise | above 0.5% of pixels | highest is 0.43% | Only added noise is caught |
| Same shot | hash within 4 bits and thumbnail correlation 0.90 or more | | Checked on a grid of 16 removed pairs: all the same shot |
| Tilted | black padding at 2 or more corners, or content that is not an upright rectangle | | Checked on grids; the 17 borderline kept photos were all checked by eye and none was tilted |

### 3.5 What cleaning left

| Dataset | Before | Kept | Removed |
|---|---|---|---|
| CS_Detection | 12,234 photos (75,112 files) | 10,327 | 1,907 |
| Construction-PPE | 1,416 photos | 1,026 | 390 |

Every removal, with its reason and example images, is in `docs/data-cleaning/README.md`. Kept photos were not edited, except 222 Construction-PPE photos whose black bars were cut off, with their boxes moved to match.

<!-- sample:02_cleaning_construction_ppe_removed:start -->
![Construction-PPE photos removed by the cleaning, by reason, kept photos in the last row](samples/02_cleaning_construction_ppe_removed.png)
<!-- sample:02_cleaning_construction_ppe_removed:end -->

## 4. Adding the labels the datasets were missing

An object without a box counts as background in training. Each dataset is missing a whole kind of object, so models added them.

### 4.1 People (S1-1)

A large COCO model (`yolo26x.pt`) looked at every photo of CS_Detection and Construction-PPE (`training/pseudo_label.py`), reading each at 1280 px, twice the detector's input, so crouching, half-hidden and far workers get labels too:

- a person box is added at confidence 0.5 or more; boxes between 0.25 and 0.5 are only listed for review, never added;
- a box mostly inside a machine (70% or more) is dropped, because it is the operator in the cab. Labelled as a person, they would put a "worker" inside every machine's danger zone;
- on Construction-PPE, a box on a worker the authors already labelled (overlap 0.5 or more) is not added again.

| Dataset | People added | Operators dropped | Already labelled |
|---|---|---|---|
| CS_Detection (10,327 photos) | 2,146 in 1,139 photos | 2,725 | none (no person class) |
| Construction-PPE (1,026 photos) | 1,206 in 622 photos | 0 | 1,057 |

<!-- sample:03_pseudo_labelling_good_samples:start -->
![Training images with correct pseudo-labels, four from each source](samples/03_pseudo_labelling_good_samples.png)
<!-- sample:03_pseudo_labelling_good_samples:end -->

### 4.2 Machines

A larger detector, YOLO26m (the "teacher"), was trained on the clean CS_Detection first. On the CS_Detection test split it reached recall 0.928 and mAP@0.5 0.938, so its boxes are close to hand-labelled quality on this kind of photo. It then added the machines that were present but unboxed (`training/pseudo_label_machines.py`). Same rules as above: added at confidence 0.5 or more, borderline boxes only listed, nothing added on top of an existing box.

| Dataset | Machines added | Photos |
|---|---|---|
| CS_Detection | 526 (mostly trucks in the background) | 471 |
| Construction_workers | 1,165 | 808 |
| Construction-PPE | 100 | 98 |

The original hand labels are never changed. The new boxes are written to a separate label tree.

<!-- sample:13_cs_detection_audit_missing_boxes:start -->
![CS_Detection hand audit: machines with no box](samples/13_cs_detection_audit_missing_boxes.png)
<!-- sample:13_cs_detection_audit_missing_boxes:end -->

## 5. Merging into one set (S1-4)

`training/build_training_set.py`, using `training/configs/training_set.yaml`, merges the three datasets:

- **One class list of 12.** CS_Detection's 11 machine classes keep their numbers (0 to 10), and `person` is 11. Construction_workers' `Worker` and Construction-PPE's `person` are renumbered to 11.
- **`truck` and `cement_truck` stay as classes**, although the node only acts on 10 classes. Dropping them would teach the model that trucks are background, and they look like dump trucks. This is proposed, not yet decided (S1-4).
- **Train and validation only, no test split.** These photos now carry model-made labels, and a test set must be labelled by hand (rule 6). So:
  - Construction_workers' and Construction-PPE's own test splits join validation;
  - the hand-labelled CS_Detection test split stays out of the training set and is used for testing.
- **Photos with no box at all:**
  - Construction_workers' 61 such photos are left out, in case they hide unlabelled workers;
  - Construction-PPE's are kept as photos with nothing to find; the spot check could pick them like any other photo.
- **Photos with a person are listed twice in train.** Only 2,385 of the 9,004 train photos (26%) show a person, so each of them is listed once more (`oversample`); with the copies, about 42% of what training sees shows a person. Validation is never repeated.

### 5.1 The result: `train_set_v1`

| Source | Train photos | Validation photos |
|---|---|---|
| CS_Detection | 7,204 | 2,073 |
| Construction_workers | 970 | 440 |
| Construction-PPE | 830 | 196 |
| **Total** | **9,004** | **2,709** |

With the 2,385 photos listed twice, training sees 11,389 train images.

| Boxes | Train | Validation |
|---|---|---|
| person | 6,836 | 2,405 |
| dump_truck | 2,700 | 859 |
| excavator | 2,396 | 795 |
| wheel_loader | 1,290 | 352 |
| backhoe_loader | 977 | 255 |
| grader | 914 | 264 |
| compactor | 881 | 246 |
| dozer | 821 | 232 |
| mobile_crane | 814 | 245 |
| truck | 592 | 194 |
| cement_truck | 583 | 218 |
| tower_crane | 363 | 133 |
| **All machines** | **12,331** | **3,793** |

Box counts are of distinct photos, before the train copies.

<!-- sample:07_training_set_v1_samples:start -->
![The merged training set train_set_v1, four images from each source with their boxes](samples/07_training_set_v1_samples.png)
<!-- sample:07_training_set_v1_samples:end -->

## 6. Checking the result (S1-2)

200 random training images, spread evenly over the three sources, were checked by eye with every box drawn (`training/spot_check.py`). They were checked on the first labelling pass, when the person labeller read photos at 640 px; the 1280 px person labels have not been spot-checked yet. The limit was 10% for each rate:

| Source | Objects with no box | Wrong boxes |
|---|---|---|
| Construction-PPE | 0.0% | 4.7% |
| Construction_workers | 2.4% | 1.6% |
| CS_Detection | 5.2% | 0.0% |
| All | 2.3% | 2.2% |

Both rates are well within the limit, so the labelling thresholds were kept.

## 7. Known gaps

- **Construction_workers without workers.** 360 of its photos came with no worker labelled. The machine teacher found machines in 299 of them, so those were kept; only the 61 still empty were left out. If those 299 hide unlabelled workers, they teach the model to ignore people. The person pseudo-labeller was not run on this dataset. The spot check found 2.4% of objects without a box in Construction_workers, so the effect looks small, but nobody has looked at those 299 photos specifically.
- **Construction-PPE photos possibly turned sideways:** 46 kept photos have heads pointing sideways or down (`docs/data-cleaning/README.md`).
- **Label mistakes and watermarked stock photos** remain in CS_Detection. A hand audit of 192 random photos found 6.2% with a machine missing a box, nearly all background trucks, which the teacher then added where it found them, and 1.0% with a wrong class, which was not fixed (`docs/data-cleaning/cs_detection_eda.md`). The watermarked photos were not counted.
- **Machines in CS_Detection are large and close.** Our cameras may see them smaller and farther away.

<!-- sample:12_construction_workers_unlabelled:start -->
![Construction_workers photos that came with no worker labelled](samples/12_construction_workers_unlabelled.png)
<!-- sample:12_construction_workers_unlabelled:end -->

