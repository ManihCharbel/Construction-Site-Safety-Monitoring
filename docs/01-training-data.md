# The detector's training data

## Summary

- **Cleaning.** The CS_Detection
  export held 75,112 files but only 12,234 distinct photos: most training photos appeared 9 times, as
  tilted, turned, darkened or noised copies. The same shot also sat in both training and test
  (4,800 test-train pairs). We kept one clean original per photo and put every shot in one split,
  so the test split never repeats a training photo.
- **One training set for people and 11 machine types** from three public datasets, none of which
  had both. Two models pseuso-labelled the missing labels: **3,352 people and 1,791 machines added
  automatically**, never on top of a hand-drawn box.
- **Spot check of the automatic labels:** on 200 random training images, 2.3% of objects had no
  box and 2.2% of boxes were wrong, both far under the 10% limit.
- **Every decision is listed.** Each kept and removed photo is listed by name with its reason
  ([lists](data-cleaning/)), so anyone can check the cleaning against the public datasets.

| | |
| --- | --- |
| Photos after cleaning | CS_Detection 10,327 of 12,234; Construction-PPE 1,026 of 1,416 |
| Training set `train_set_v1` | 9,004 train and 2,709 validation photos |
| Boxes (train) | 6,836 people, 12,331 machines |
| Label errors found by the spot check | 2.3% missed, 2.2% wrong (limit 10%) |

![One labelled sample of each data source](samples/01_datasets_used.png)

## 1. What the detector has to learn

The node runs one detector on every frame (D2, D3). It must find:

- **people**, on foot, from close up to site distance, with or without a helmet or vest. Missing
  one means missing a violation, so the detector is tuned for recall (D4);
- **11 machine types**: backhoe loader, cement truck, compactor, dozer, dump truck, excavator,
  grader, mobile crane, tower crane, truck and wheel loader. The danger zones are drawn around these.

It sees the site from a fixed camera, upright, at 640 px. No public dataset has all of this, and a
one-month course project cannot draw boxes on thousands of images by hand, so we combined public
datasets and filled in their missing labels with models (D24).

## 2. Which datasets

| Dataset | What it brings | What it lacks | Use |
|---|---|---|---|
| CS_Detection v2 ([Roboflow](https://universe.roboflow.com/consturctionsite-28p25/cs_detection-inadd), CC BY 4.0) | 11 machine classes, about 10,000 photos | Labels no people; full of edited copies | Training, after cleaning. Its test split tests machines |
| Construction_workers ([Roboflow](https://universe.roboflow.com/construction/construction-bowib), CC BY 4.0) | Workers at site distance, labelled by hand | No machine labels | Training |
| Construction-PPE ([Ultralytics](https://docs.ultralytics.com/datasets/detect/construction-ppe), AGPL-3.0) | Workers up close, about a quarter without a helmet | Some workers unlabelled; tilted copies | Training, after cleaning |
| Peru Construction (Universidad de Lima, CC BY 4.0) | Hand-labelled people and machines from rooftop cameras | Most workers about 12 px tall at 640 px | Scores reported only, never trained on ([detector](02-detector.md)) |
| Construction Site Safety (Roboflow) | Helmets, vests, people | Its one planned role moved to Construction-PPE | Dropped |

CS_Detection alone would teach machines but almost no people. Construction-PPE adds close-up
workers, including the ones without a helmet. Construction_workers adds people at the distance a
site camera sees them.

## 3. Cleaning CS_Detection and Construction-PPE

### 3.1 Most of CS_Detection is copies of the same photo

The uploader put 3 versions of each photo on Roboflow (normal, darker or brighter, noisy or
high-contrast), and the export made 3 copies of each (random flip, 90-degree turn and tilt of up
to 45 degrees). Training on all of them would break rule 5 (train on originals only), count the
same scene 9 times, and put back the rotations our training settings turn off.

The cleaner (`training/clean_cs_detection.py`) keeps one good copy per photo and recovers its
original orientation by comparing the copies. Construction-PPE has the same problem on a smaller
scale: 260 photos are tilted copies with black corners and no untilted copy left, so they are
removed.

![The nine copies of one photo in the raw CS_Detection export](samples/11_cs_detection_nine_copies.png)

### 3.2 The same shot sat in both training and test

Before cleaning, about 1,590 CS_Detection photos had a near-identical twin, including 4,800
test-train pairs and 20,266 valid-train pairs. After cleaning, each near-duplicate group and each
video sits in one split (33 photos moved). Construction-PPE was also compared with both test sets
and with CS_Detection's training photos: none matched.

![CS_Detection near-duplicates next to the photo that was kept](samples/02_cleaning_cs_detection_near_duplicates.png)

### 3.3 Why photos were removed

CS_Detection, 1,907 photos removed:

| Reason | What it means | Train | Valid | Test | Total |
|---|---|---|---|---|---|
| `incomplete_labels_cctv` | Night frames from one toll-gate camera where only 1 of the 5 to 10 vehicles has a box | 482 | 173 | 203 | 858 |
| `near_duplicate` | The same shot as a kept photo | 537 | 153 | 55 | 745 |
| `orientation_uncertain` | Its copies disagree on which way is up | 219 | 0 | 0 | 219 |
| `no_untilted_copy` | Every copy is tilted | 32 | 0 | 0 | 32 |
| `too_dark` | Mean grey below 40 even in the best copy | 12 | 4 | 2 | 18 |
| `washed_out` | Mean grey above 215 | 9 | 3 | 2 | 14 |
| `licence_risk_stock_photo` | File name names a stock-photo site (listed, never shown) | 3 | 3 | 7 | 13 |
| `no_contrast` | Nearly flat grey | 5 | 1 | 0 | 6 |
| `salt_and_pepper_noise` | Covered in noise specks | 2 | 0 | 0 | 2 |
| **Total** | | **1,301** | **337** | **269** | **1,907** |

Kept: train 7,204, valid 2,073, test 1,050.

![Why 1,907 CS_Detection photos were removed](data-cleaning/img/cs_detection_eda/11_removed_reasons.png)

![CS_Detection photos removed by the cleaning, six random per reason, kept photos in the last row](samples/02_cleaning_cs_detection_removed.png)

Construction-PPE, 390 photos removed (black bars were cut off 222 kept photos, with their boxes
moved to match):

| Reason | Train | Valid | Test | Total |
|---|---|---|---|---|
| `tilted` | 213 | 28 | 19 | 260 |
| `near_duplicate` | 90 | 5 | 10 | 105 |
| `salt_and_pepper_noise` | 9 | 1 | 1 | 11 |
| `washed_out` | 4 | 3 | 1 | 8 |
| `too_dark` | 2 | 2 | 1 | 5 |
| `no_contrast` | 0 | 1 | 0 | 1 |
| **Total** | **318** | **40** | **32** | **390** |

Kept: train 830, valid 96, test 100.

![Construction-PPE photos removed by the cleaning, by reason, kept photos in the last row](samples/02_cleaning_construction_ppe_removed.png)

### 3.4 How the thresholds were chosen and checked

Every threshold is under `dataset_cleaning` in `configs/default.yaml`. The quality cut-offs sit just
outside the range of the genuine originals in the never-augmented valid and test splits:

| Check | Cut-off | Real originals |
|---|---|---|
| Too dark (mean grey) | below 40 | lowest is 66 |
| Washed out (mean grey) | above 215 | highest is 186 |
| Salt-and-pepper noise | above 0.5% of pixels | highest is 0.43% |
| Same shot | hash within 4 bits and thumbnail correlation 0.90 or more | a grid of 16 removed pairs were all the same shot |
| Tilted | black padding at 2 or more corners, or content that is not an upright rectangle | the 17 borderline kept photos were checked by eye; none was tilted |

A separate pass re-read every kept CS_Detection file: no undecodable images, no bad label lines, no
duplicates within or across splits, no dark or washed-out photos. Grids of 64 random kept photos
per orientation rule were checked by eye. For Construction-PPE, `training/review_cleaning.py`
builds a page of every kept and removed photo with the line that reverses a decision, and
`training/eda_cleaning.py` compares them in charts. Label quality of CS_Detection is analysed in
[the CS_Detection label check](data-cleaning/cs_detection_eda.md).

**Photo-by-photo lists:** [CS_Detection kept](data-cleaning/cs_detection_kept.csv),
[removed](data-cleaning/cs_detection_removed.csv); [Construction-PPE kept](data-cleaning/construction_ppe_kept.csv),
[removed](data-cleaning/construction_ppe_removed.csv). Each row names the photo in the published
dataset, its split, and the split it ended in or the reason it was removed (`same_shot_as` for a
near-duplicate). `training/cleaning_record.py` makes the lists from the cleaners' manifests.

## 4. Adding the missing labels

An object without a box counts as background in training, which introduces bias in the dataset, so models added the objects each
dataset lacks. Original hand labels are never changed; new boxes go to a separate label tree.

**People (S1-1).** A large COCO model (`yolo26x.pt`) read every CS_Detection and Construction-PPE
photo at 1280 px, twice the detector's input (`training/pseudo_label.py`). A person box is added at
confidence 0.5 or more (0.25 to 0.5 is only listed for review); a box 70% or more inside a machine
is dropped as the operator in the cab; on Construction-PPE a worker already labelled is not added
again.

| Dataset | People added | Operators dropped | Already labelled |
|---|---|---|---|
| CS_Detection (10,327 photos) | 2,146 in 1,139 photos | 2,725 | none (no person class) |
| Construction-PPE (1,026 photos) | 1,206 in 622 photos | 0 | 1,057 |

**Machines.** A YOLO26m teacher trained on the clean CS_Detection reached recall 0.928 and
mAP@0.5 0.938 on its test split, then added the machines present but unboxed
(`training/pseudo_label_machines.py`), with the same rules:

| Dataset | Machines added | Photos |
|---|---|---|
| CS_Detection | 526 (mostly trucks in the background) | 471 |
| Construction_workers | 1,165 | 808 |
| Construction-PPE | 100 | 98 |

![Training images with correct pseudo-labels, four from each source](samples/03_pseudo_labelling_good_samples.png)

## 5. The merged training set (S1-4)

`training/build_training_set.py` with `training/configs/training_set.yaml`:

- **One list of 12 classes:** CS_Detection's 11 machines keep numbers 0 to 10, `person` is 11.
  `truck` and `cement_truck` stay as classes, although the node acts on 10 (proposed, S1-4).
- **Train and validation only.** These photos now carry model-made labels and a test set must be
  hand-labelled (rule 6), so the other datasets' test splits join validation and the hand-labelled
  CS_Detection test split stays out for testing.
- **Photos with a person are listed twice in train** (`oversample`): 2,385 of 9,004 train photos
  show a person; with the copies about 42% of what training sees has one.
- Construction_workers' 61 photos still without any box are left out.

| Source | Train photos | Validation photos |
|---|---|---|
| CS_Detection | 7,204 | 2,073 |
| Construction_workers | 970 | 440 |
| Construction-PPE | 830 | 196 |
| **Total** | **9,004** | **2,709** |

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

![The merged training set train_set_v1, four images from each source with their boxes](samples/07_training_set_v1_samples.png)

## 6. Spot check of the labels (S1-2)

200 random training images, spread evenly over the three sources, checked by OmarAghbar with every box
drawn (`training/spot_check.py`), on the first labelling pass (people labelled at 640 px):

| Source | Images | Boxes | Objects with no box | Wrong boxes |
|---|---|---|---|---|
| Construction-PPE | 67 | 148 | 0.0% | 4.7% |
| Construction_workers | 67 | 253 | 2.4% | 1.6% |
| CS_Detection | 66 | 109 | 5.2% | 0.0% |
| **All** | **200** | **510** | **2.3%** | **2.2%** |

Both rates are within the 10% limit (`pseudo_label.spot_check_max_rate`), so the thresholds stayed.

## 7. Known gaps

- The 1280 px person labels have not been spot-checked; the check above covers the 640 px pass.
  The Drive archive that could be accessed lists 6,218 train and 2,280 validation person boxes,
  against the 6,836 and 2,405 recorded for the 1280 px pass, so the check needs the verified
  archive of that pass.
- Construction_workers: 360 photos came with no worker labelled. The teacher found machines in 299,
  which were kept; nobody has looked at those 299 for unlabelled workers.
- Construction-PPE: 46 kept photos may be turned sideways; 53 have no person box from the authors;
  some off-topic photos (a singer, a gym) may remain.
- CS_Detection: a hand audit of 192 kept photos found 90.6% fully correct, 6.2% with a machine
  missing a box (later added by the teacher where it found them) and 1.0% with a wrong class (not
  fixed). Watermarked stock photos with plain names are still in. 586 kept photos rest on a single
  untilted copy; 64 were checked and all were upright.
- Machines in CS_Detection are large and close; site cameras may see them smaller and farther away.

![Construction_workers photos that came with no worker labelled](samples/12_construction_workers_unlabelled.png)

![CS_Detection hand audit: machines with no box](samples/13_cs_detection_audit_missing_boxes.png)

How to run each step: [`training/README.md`](../training/README.md).
