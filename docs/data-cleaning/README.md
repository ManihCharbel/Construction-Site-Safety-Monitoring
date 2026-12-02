# What we kept and removed from the training datasets

<!-- reader-summary:start -->

## Summary

The photo-by-photo record of what was kept and removed when two public datasets were cleaned before training: how many photos each had, the reasons for removal (near-duplicates, unclear orientation, too dark, unlabelled night camera frames, licence risk) and where the lists of kept and removed photos are. Anyone can download the published datasets and check the cleaning.

## Definitions

| Term | Meaning |
| --- | --- |
| CS_Detection | A public dataset of about 10,000 photos with 11 construction machine classes (Roboflow, CC BY 4.0). It labels almost no people. |
| Construction-PPE | A public dataset of workers photographed up close, about a quarter without a helmet (Ultralytics, AGPL-3.0). |
| Roboflow, Kaggle, Colab, Drive | Roboflow hosts public datasets. Kaggle and Google Colab provide free GPUs for training. The team's shared Google Drive holds the data, weights and footage, which are never committed to git. |
| Near-duplicate | A photo that is almost identical to another. If one copy is in training and the other in test, the test score is too optimistic. |
| Train, valid, test | A dataset is split into three: the model learns from train, is tuned on valid, and is scored once on test, which it must never have seen. |
| Licence | The terms of use of a dataset or model. CC BY 4.0 and Apache-2.0 allow reuse with credit; AGPL-3.0 requires sharing changes; CC BY-NC-SA 4.0 forbids commercial use. |
| Detector | A neural network that looks at an image and draws a box around every object it recognises (here people and construction machines), with a class name and a confidence. |

<!-- reader-summary:end -->

---



The detector is trained on two public datasets that we cleaned first: CS_Detection (machines) and Construction-PPE (workers up close). Both are open, so anyone can download them and check our work photo by photo. This page explains every removal. The lists below name each photo, and the example sheets (in Drive) show what each kind of removal looks like.

The cleaning only chose which photos to keep. No image was edited, except Construction-PPE photos with black bars, which had the bars cut off (their boxes were moved to match).

| Dataset | Source and licence | Before | Kept | Removed | Lists |
|---|---|---|---|---|---|
| CS_Detection v2 | [Roboflow Universe](https://universe.roboflow.com/consturctionsite-28p25/cs_detection-inadd), CC BY 4.0 | 75,112 files, 12,234 distinct photos | 10,327 | 1,907 | [kept](cs_detection_kept.csv), [removed](cs_detection_removed.csv) |
| Construction-PPE | [Ultralytics](https://docs.ultralytics.com/datasets/detect/construction-ppe), Dalvi et al., 2025, AGPL-3.0 | 1,416 photos | 1,026 | 390 | [kept](construction_ppe_kept.csv), [removed](construction_ppe_removed.csv) |

Each list has one row per photo: its name in the published dataset, the split it came in, and either the split it ended in (kept) or the reason it was removed. For a removed near-duplicate, `same_shot_as` names the kept photo it repeats.

The scripts that made the decisions are `training/clean_cs_detection.py` and `training/prepare_construction_ppe.py`. Their thresholds are under `dataset_cleaning` in `configs/default.yaml`. `training/cleaning_record.py` makes the lists and sheets on this page from the cleaners' full manifests, which are kept in Drive.

## Why we cleaned at all

The full reasoning, with the evidence for each threshold and how the cleaned photos became the training set, is in `docs/training-data.md`. In short, two project rules forced it:

- **Train on original images only (rule 5 in `AGENTS.md`).** Both datasets contain edited copies: tilted, turned, mirrored, darkened, brightened or noised versions of the same photo. Training on them teaches the model scenes that cameras never produce, and the same scene counts several times.
- **Never test on a photo the model was trained on.** The same shot often appears under two names in different splits. Left in, the validation and test scores would be too optimistic.

## CS_Detection

Roboflow's export holds 75,112 files, but only 12,234 distinct photos. Most training photos have 9 copies: the uploader put 3 versions of each photo on Roboflow (normal, darker or brighter, noisy or high-contrast), and the export added 3 more of each (random flip, 90-degree turn and tilt of up to 45 degrees). The cleaner keeps one good copy per photo. It finds the original orientation by comparing a photo's copies, since the copies as uploaded all share one orientation. Then it removes whole photos for the reasons below.

![Why 1,907 CS_Detection photos were removed](img/cs_detection_eda/11_removed_reasons.png)

| Reason | What it means | Train | Valid | Test | Total |
|---|---|---|---|---|---|
| `incomplete_labels_cctv` | Night frames from one toll-gate CCTV camera, where only 1 of the 5 to 10 vehicles in each frame has a box. Training on them would teach the model that unboxed trucks are background. | 482 | 173 | 203 | 858 |
| `near_duplicate` | The same shot as a kept photo, often under another name or in another split. The best-quality copy is kept. | 537 | 153 | 55 | 745 |
| `orientation_uncertain` | Its copies disagree on which way is up, with no majority, so the original orientation cannot be told. Mostly CCTV and loading-bay frames. | 219 | 0 | 0 | 219 |
| `no_untilted_copy` | Every copy is tilted. | 32 | 0 | 0 | 32 |
| `too_dark` | Even the best copy has a mean grey level below 40. | 12 | 4 | 2 | 18 |
| `washed_out` | Even the best copy has a mean grey level above 215. | 9 | 3 | 2 | 14 |
| `licence_risk_stock_photo` | The file name names a stock-photo site (iStock and similar), so the uploader may not have had the right to share it. Listed, but not shown on this page. | 3 | 3 | 7 | 13 |
| `no_contrast` | Even the best copy is nearly flat grey. | 5 | 1 | 0 | 6 |
| `salt_and_pepper_noise` | Even the best copy is covered in noise specks. | 2 | 0 | 0 | 2 |
| **Total** | | **1,301** | **337** | **269** | **1,907** |

Each near-duplicate group and each video was then put in a single split, the one most of its photos were in, so no shot sits in two splits. This moved 33 photos between splits. Kept: train 7,204, valid 2,073, test 1,050.

<!-- sample:02_cleaning_cs_detection_removed:start -->
![CS_Detection photos removed by the cleaning, six random per reason, kept photos in the last row](../samples/02_cleaning_cs_detection_removed.png)
<!-- sample:02_cleaning_cs_detection_removed:end -->

<!-- sample:02_cleaning_cs_detection_near_duplicates:start -->
![CS_Detection near-duplicates next to the photo that was kept](../samples/02_cleaning_cs_detection_near_duplicates.png)
<!-- sample:02_cleaning_cs_detection_near_duplicates:end -->

## Construction-PPE

About a quarter of Construction-PPE's photos are augmented copies, turned by some angle with black corners. Unlike CS_Detection, none of them has an untilted copy left in the dataset, so they are removed rather than repaired. Photos with black bars around them are kept, with the bars cut off and the boxes moved to match (222 photos).

![What happened to the 1,416 Construction-PPE photos](img/construction_ppe_01_decisions.png)

| Reason | What it means | Train | Valid | Test | Total |
|---|---|---|---|---|---|
| `tilted` | An augmented copy turned by some angle, with black corners, and no untilted copy left. | 213 | 28 | 19 | 260 |
| `near_duplicate` | The same shot as a kept photo. | 90 | 5 | 10 | 105 |
| `salt_and_pepper_noise` | Covered in noise specks. | 9 | 1 | 1 | 11 |
| `washed_out` | Mean grey level above 215. | 4 | 3 | 1 | 8 |
| `too_dark` | Mean grey level below 40. | 2 | 2 | 1 | 5 |
| `no_contrast` | Nearly flat grey. | 0 | 1 | 0 | 1 |
| **Total** | | **318** | **40** | **32** | **390** |

Every photo was also compared with the detector's test sets (the CS_Detection test split and Peru Construction) and with CS_Detection's training photos. None matched. After grouping same shots into one split, 18 photos moved split. Kept: train 830, valid 96, test 100. Its test split is used as validation when training the detector, because a test set must be hand-labelled and we add pseudo-labelled people to these photos.

<!-- sample:02_cleaning_construction_ppe_removed:start -->
![Construction-PPE photos removed by the cleaning, by reason, kept photos in the last row](../samples/02_cleaning_construction_ppe_removed.png)
<!-- sample:02_cleaning_construction_ppe_removed:end -->

<!-- sample:02_cleaning_construction_ppe_near_duplicates:start -->
![Construction-PPE near-duplicates next to the photo that was kept](../samples/02_cleaning_construction_ppe_near_duplicates.png)
<!-- sample:02_cleaning_construction_ppe_near_duplicates:end -->

## Problems we know remain

- **CS_Detection labels:** a hand audit of 192 random kept photos found 90.6% fully correct, 6.2% with a machine missing a box (nearly all background trucks) and 1.0% with a wrong class (farm tractors labelled `dump_truck` and `dozer`). The machine teacher later added the missing machines it found; the wrong classes were not fixed. Details and charts: [cs_detection_eda.md](cs_detection_eda.md).
- **CS_Detection stock photos:** many photos with plain numbered names carry stock-photo watermarks (alamy, shutterstock). They can't be found by name, so they are still in.
- **CS_Detection orientation:** 586 kept photos rest on a single untilted copy. 64 of them were checked by eye and all were upright, but a few wrong ones may remain.
- **Construction-PPE sideways photos:** 46 kept photos have heads pointing left, right, down or in mixed directions, which can mean the photo is turned sideways. One is visible in the near-duplicate sheet (row 4, kept side). They are flagged on the review page made by `training/review_cleaning.py`, and no override has been recorded for them yet in `training/cleaning/construction_ppe_overrides.csv`.
- **Construction-PPE off-topic photos:** some photos are not from construction at all (a singer, a gym), as the `too_dark` row shows. Those were removed for image quality; nobody has checked how many off-topic photos remain among the kept ones.
- **Construction-PPE empty photos:** 53 kept photos have no person box from the authors. Pseudo-labelling adds the workers it finds; the rest stay as photos with nothing to find.

## How the cleaning was checked

- **CS_Detection:** a separate pass re-read every kept file from disk. It found no undecodable images, no bad label lines, no images without a box, no exact or near-duplicate photos within or across splits, and no dark or washed-out photos. Grids of 64 random kept photos per orientation rule, and 16 removed near-duplicates next to their kept twin, were checked by eye.
- **Construction-PPE:** `training/review_cleaning.py` builds a page with every kept and removed photo, its boxes drawn, and the line that reverses a decision. `training/eda_cleaning.py` compares kept and removed photos in charts.
- **S1-2 spot check:** after pseudo-labelling, 200 random training images, spread over the three source datasets, were checked by eye with every box drawn. 2.3% of the objects there had no box and 2.2% of the boxes were wrong, both within the 10% limit. Details are in `training/RESULTS.md`.
