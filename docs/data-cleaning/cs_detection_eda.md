# CS_Detection: label check and EDA, clean versus unclean

<!-- reader-summary:start -->

## Summary

A label check and a set of charts for the CS_Detection dataset, made before training, comparing the raw download ('unclean') with the cleaned version. Part 1 checks that the boxes are correct with automatic tests and a hand audit of 192 random images. Part 2 describes the dataset with charts: copies per photo, brightness, class balance, box sizes, which classes appear together and leakage between splits.

## Definitions

| Term | Meaning |
| --- | --- |
| CS_Detection | A public dataset of about 10,000 photos with 11 construction machine classes (Roboflow, CC BY 4.0). It labels almost no people. |
| EDA | Exploratory data analysis: charts and counts that describe a dataset before using it. |
| Bounding box | The rectangle around an object, given by its left, top, right and bottom pixel positions. Also just called a box. |
| IoU | Intersection over union: how much two boxes overlap, from 0 (none) to 1 (identical). A detection usually counts as right at 0.5 or more. |
| Near-duplicate | A photo that is almost identical to another. If one copy is in training and the other in test, the test score is too optimistic. |
| Train, valid, test | A dataset is split into three: the model learns from train, is tuned on valid, and is scored once on test, which it must never have seen. |
| Spot check | Looking by eye at a random sample of images with their boxes drawn, to estimate how many boxes are missing or wrong. |
| Roboflow, Kaggle, Colab, Drive | Roboflow hosts public datasets. Kaggle and Google Colab provide free GPUs for training. The team's shared Google Drive holds the data, weights and footage, which are never committed to git. |

<!-- reader-summary:end -->

---



Made during the CS_Detection cleaning, before training. The charts are in `img/cs_detection_eda/`. The numbers behind them (`tables.json`), the label-check files (`label_check/`) and the photo grids named below are in the shared Drive folder under `datasets/clean/cs_detection_compare/`, because photos are not kept in git. What was kept and removed is in `README.md` in this folder.

"Unclean" is the Roboflow export as downloaded (`unclean/`, 75,112 files). Where a chart compares photos, unclean counts one copy per photo so both sides use the same unit; the chart says which.

## Part 1: label check

### 1.1 What can and cannot be checked

No detection model was used (as agreed), so no script can prove that every machine in every image has a box. The check has three parts:

1. **Automated checks on every label file** (10,327 files, 16,020 boxes): format, class ids, boxes outside the image, tiny boxes, boxes with a shape unusual for their class, two boxes of one class on one object, two classes on one object, images with 10 or more boxes.
2. **A hand audit**: 192 random clean images, boxes and class names drawn, each looked at for a machine without a box, a wrong class, or a box on nothing (photo grids `label_check/audit_0.jpg` to `audit_7.jpg` and findings per image in `label_check/audit.csv`, in Drive).
3. **Fixes** only where the error is certain and the fix cannot be wrong.

### 1.2 Automated checks

| Check | Images or boxes | Result |
|---|---|---|
| Label lines that are not `class cx cy w h`, bad class ids, boxes outside the image, empty labels | 0 | |
| Tiny boxes (under 8 px) | 6 boxes | slivers on empty background, see 1.4 |
| Box shape unusual for its class (outside the 0.5 to 99.5 percentile of width/height) | 170 boxes | mostly real: machines cut off at the image edge, tower-crane jibs, side views; a few slivers (`label_check/flag_unusual_box_shape_for_class.jpg`) |
| Two boxes of one class on one object (IoU over 0.6) | 1 | |
| Two classes on one object | 1 | |
| 10 or more boxes in one image | 12 images | mine scenes, which are correct, and 2 advert collages of truck photos |

All flags are listed in `label_check/flags.csv`, and there is a sample grid for each flag in `label_check/flag_*.jpg`.

### 1.3 Hand audit (192 random clean images)

![label audit](img/cs_detection_eda/13_label_audit.png)

| Finding | Images | Share | 95% interval |
|---|---|---|---|
| Correct and complete | 174 | 90.6% | |
| A machine has no box | 12 | 6.2% | 3.6% to 10.6% |
| Wrong class | 2 | 1.0% | |
| Class doubtful | 3 | 1.6% | |
| Box on nothing | 1 | 0.5% | (fixed, see 1.4) |

The missing boxes are nearly all **background trucks**: the tractor unit pulling a crane or mixer on a trailer, trucks parked behind the main machine, a dump truck at the image edge. 10 of the 12 are trucks; 2 are wheel loaders in the background. The wrong classes are farm tractors, labelled `dump_truck` and `dozer`.

This matches the co-occurrence chart (2.10): the `truck` class never appears in the same photo as any other class. Trucks were labelled only in truck-only photos; trucks seen on construction sites were left out.

**What this means for training:** about 1 image in 16 teaches the model that a visible truck (sometimes a loader) is background. For the danger-zone machines (excavator, loaders, dozer, grader, compactor, cranes), missing boxes were rare in the sample (2 of 192 images).

<!-- sample:13_cs_detection_audit_missing_boxes:start -->
![CS_Detection hand audit: machines with no box](../samples/13_cs_detection_audit_missing_boxes.png)
<!-- sample:13_cs_detection_audit_missing_boxes:end -->

### 1.4 Fixes applied

5 spurious sliver boxes were deleted: each 2 to 9 px thick, lying on empty ground or snow, with the real machine boxed correctly elsewhere in the same image. They are listed with the deleted line in `label_check/removed_boxes.csv`. The 2 other thin boxes found were real distant vehicles and were kept.

No boxes were added and no classes were changed: that needs a person drawing boxes in a labelling tool, or a model.

### 1.5 To make the labels complete

1. Open the 12 `missing_box` and 2 `wrong_class` images in `label_check/audit.csv` in CVAT or Label Studio and fix them.
2. For the whole set, pseudo-label with a model (the S1-1 approach, for machines as well as people) and review the boxes it adds. This is what was done: the machine teacher added 526 boxes to 471 CS_Detection photos, mostly background trucks (`docs/training-data.md`, section 4.2). A hand pass over all 10,327 images at the audit's rate would find about 650 images with a missing box.

## Part 2: EDA, clean versus unclean

### 2.1 Images per split

![split sizes](img/cs_detection_eda/01_split_sizes.png)

| Split | Unclean files | Unclean distinct photos | Clean |
|---|---|---|---|
| train | 71,339 | 8,476 | 7,204 |
| valid | 2,432 | 2,428 | 2,073 |
| test | 1,341 | 1,330 | 1,050 |

Train in the unclean export is 8.4 files per photo. Valid and test were never augmented, so their file and photo counts match.

### 2.2 Copies per photo (unclean)

![copies per photo](img/cs_detection_eda/02_copies_per_photo.png)

7,588 photos have 9 copies (3 uploaded versions times 3 export copies). In clean, every photo has exactly 1.

<!-- sample:11_cs_detection_nine_copies:start -->
![The nine copies of one photo in the raw CS_Detection export](../samples/11_cs_detection_nine_copies.png)
<!-- sample:11_cs_detection_nine_copies:end -->

### 2.3 Damaged images

![damage](img/cs_detection_eda/03_damage.png)

| Problem | Unclean (all files) | Clean |
|---|---|---|
| Tilted (rotation padding) | 66.8% | 0.3% |
| Too dark (grey mean under 40) | 9.3% | 0% |
| Washed out (grey mean over 215) | 2.7% | 0% |
| Low contrast (grey std under 20) | 3.6% | 0% |
| Salt-and-pepper noise over 0.5% | 0.4% | 0% |
| Exact duplicate file | 0.2% | 0% |

The 0.3% "tilted" in clean (30 images) are valid and test originals that the tilt detectors flag but that are not tilted: letterboxed, black-background and night photos. All the strictest ones were checked by eye (`report_assets/13_check_hull_flags_kept.jpg`). Turned and mirrored copies are not in this chart because they cannot be seen in a single image. They were removed by comparing copies (see `README.md` in this folder).

### 2.4 Brightness and contrast

![brightness and contrast](img/cs_detection_eda/04_brightness_contrast.png)

Unclean brightness is spread flat from black to white by the brightness augmentation; clean brightness is one peak around a grey mean of 125 (median 125, against 112 unclean). Unclean contrast has a second bump around 80 from the contrast-boosted copies. Clean contrast looks like ordinary photos.

### 2.5 Photos and boxes per class

![classes](img/cs_detection_eda/05_classes.png)

| Class | Unclean photos | Clean photos | Kept | Clean boxes |
|---|---|---|---|---|
| truck | 2,315 | 589 | 25% | 759 |
| excavator | 2,191 | 2,152 | 98% | 2,681 |
| dump_truck | 2,158 | 2,120 | 98% | 3,566 |
| wheel_loader | 1,635 | 1,624 | 99% | 1,747 |
| backhoe_loader | 1,332 | 1,309 | 98% | 1,364 |
| grader | 1,259 | 1,249 | 99% | 1,289 |
| compactor | 1,092 | 1,067 | 98% | 1,167 |
| dozer | 1,017 | 1,005 | 99% | 1,099 |
| mobile_crane | 995 | 949 | 95% | 1,053 |
| cement_truck | 756 | 746 | 99% | 840 |
| tower_crane | 328 | 316 | 96% | 450 |

Every machine class kept 95% or more of its photos. Only `truck` shrank, because three quarters of its photos were CCTV or video frames with incomplete labels or near-identical frames.

### 2.6 Class balance a model would train on

![class share](img/cs_detection_eda/06_class_share.png)

Training on the unclean export would weight classes by how many copies each photo got; clean weights each photo once. The main change is `truck`, from 11% of boxes to 4.7%. dump_truck (22%) and excavator (17%) are the largest classes; tower_crane (2.8%) is the smallest.

### 2.7 Box sizes

![box sizes](img/cs_detection_eda/07_box_sizes.png)

Box sizes barely changed: the cleaning did not remove small or large machines selectively. Only 1.5% of clean boxes are under 32 px tall at the detector's 640 px input, and the median machine is 280 to 450 px tall, so nearly every machine fills a large part of the image. Dump trucks are the exception (median 140 px), because they often appear in the background. `truck` got larger (232 to 396 px median) because the removed CCTV frames had small, distant trucks.

This is the biggest gap to the real job: fixed site cameras see machines much smaller (in Peru Construction the median dump truck is 48 px).

### 2.8 Where boxes sit

![box centres](img/cs_detection_eda/08_box_centres.png)

Darker means more box centres. In both sets machines sit near the centre of the image (photographers frame them). Clean spreads slightly wider, because the unclean centre is inflated by the many copies of the same photos.

### 2.9 Boxes per image

![boxes per image](img/cs_detection_eda/09_boxes_per_image.png)

About 70% of images hold one box in both sets.

### 2.10 Which classes appear together (clean)

![co-occurrence](img/cs_detection_eda/12_cooccurrence.png)

Excavator with dump_truck (1,332 photos) and dump_truck with wheel_loader (606) are the common pairs: loading scenes. `truck` never appears with another class (see 1.3).

### 2.11 Where the photos come from

![sources](img/cs_detection_eda/10_sources.png)

| Source | Unclean photos | Clean |
|---|---|---|
| Numbered photos | 10,168 | 9,969 |
| Toll-gate CCTV frames | 960 | 0 |
| Loading-bay video frames | 709 | 33 |
| Other named images (screenshots, stock, video stills) | 397 | 325 |

### 2.12 Why photos were removed

![removed](img/cs_detection_eda/11_removed_reasons.png)

| Reason | Photos |
|---|---|
| incomplete labels (toll-gate CCTV) | 858 |
| near-duplicate | 745 |
| orientation uncertain | 219 |
| no untilted copy | 32 |
| too dark | 18 |
| washed out | 14 |
| licence risk (stock photo by name) | 13 |
| no contrast | 6 |
| salt-and-pepper noise | 2 |

<!-- sample:02_cleaning_cs_detection_removed:start -->
![CS_Detection photos removed by the cleaning, six random per reason, kept photos in the last row](../samples/02_cleaning_cs_detection_removed.png)
<!-- sample:02_cleaning_cs_detection_removed:end -->

### 2.13 Leakage between splits

| | Unclean | Clean |
|---|---|---|
| Photos with a near-identical twin in another split | about 1,590 | 0 |

<!-- sample:02_cleaning_cs_detection_near_duplicates:start -->
![CS_Detection near-duplicates next to the photo that was kept](../samples/02_cleaning_cs_detection_near_duplicates.png)
<!-- sample:02_cleaning_cs_detection_near_duplicates:end -->

## Summary

- **The clean set has no damaged copies, no duplicates and no leakage between splits.** Every machine class kept 95% or more of its photos, and box sizes and positions are unchanged.
- **Labels are about 91% correct and complete** in a 192-image random sample. The main gap is unlabelled background trucks, in about 6% of images (3.6% to 10.6%). The danger-zone machines are rarely missing.
- **Still to fix before training** (as written at the time): the missing truck boxes and the 2 wrong classes (in a labelling tool, or with model pseudo-labels plus review), the person class (S1-1), and the size gap to fixed site cameras (add site-camera data such as `Construction_workers` with machine labels). The first, third and fourth were then done by pseudo-labelling and by adding Construction_workers and Construction-PPE (`docs/training-data.md`); the 2 wrong classes were not fixed.
