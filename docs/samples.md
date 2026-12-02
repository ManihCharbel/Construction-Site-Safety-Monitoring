# Samples of the data work

<!-- reader-summary:start -->

## Summary

Pictures of what was done to the data: one labelled sample of every data source used, examples of what the cleaning removed, good examples of pseudo-labelling, the 130 hand-labelled tune frames, the images of the image benchmark and labelled frames of the test videos. The document gives each dataset's licence and where the step is explained.

## Definitions

| Term | Meaning |
| --- | --- |
| Ground truth | The correct answers, written by a person who looked at the images or videos by hand (hand-labelled). Models are scored against them. |
| Pseudo-labelling | Letting a strong model draw the boxes that a dataset is missing and using them as training labels, instead of drawing them by hand. |
| Spot check | Looking by eye at a random sample of images with their boxes drawn, to estimate how many boxes are missing or wrong. |
| Tune clips | The videos used to tune and compare detectors. They are separate from the held-out videos. |
| Held-out | Videos kept aside and never looked at while tuning. They are used only for the final score. |
| Near-duplicate | A photo that is almost identical to another. If one copy is in training and the other in test, the test score is too optimistic. |
| CS_Detection | A public dataset of about 10,000 photos with 11 construction machine classes (Roboflow, CC BY 4.0). It labels almost no people. |
| Construction-PPE | A public dataset of workers photographed up close, about a quarter without a helmet (Ultralytics, AGPL-3.0). |
| Construction_workers | A public dataset of workers at site distance, labelled by hand (Roboflow, CC BY 4.0). |
| Peru Construction | A public dataset of 4K photos from rooftop site cameras, hand-labelled. Its workers are tiny, so its scores are reported but decide nothing. |
| Label Studio | A free tool for drawing and correcting boxes on images by hand. |
| Licence | The terms of use of a dataset or model. CC BY 4.0 and Apache-2.0 allow reuse with credit; AGPL-3.0 requires sharing changes; CC BY-NC-SA 4.0 forbids commercial use. |
| Bounding box | The rectangle around an object, given by its left, top, right and bottom pixel positions. Also just called a box. |
| Roboflow, Kaggle, Colab, Drive | Roboflow hosts public datasets. Kaggle and Google Colab provide free GPUs for training. The team's shared Google Drive holds the data, weights and footage, which are never committed to git. |

<!-- reader-summary:end -->

---




## Each time we used a dataset

| Data | What we used it for | Licence | Where it is explained |
| --- | --- | --- | --- |
| CS_Detection (Roboflow) | Training for machines, after cleaning; its test split is the machine test | CC BY 4.0 | [`training-data.md`](training-data.md), [`data-cleaning/README.md`](data-cleaning/README.md) |
| Construction_workers (Roboflow) | Training for workers at site distance | CC BY 4.0 | [`training-data.md`](training-data.md) |
| Construction-PPE (Ultralytics) | Training for close-up workers, after cleaning; its helmet and vest labels score the PPE candidates (S2-1) | AGPL-3.0 | [`training-data.md`](training-data.md), [`../eval/RESULTS.md`](../eval/RESULTS.md) |
| Peru Construction (Universidad de Lima) | Scored and reported only; it decides nothing and is never trained on | CC BY 4.0 | [`decisions.md`](decisions.md) |
| Construction Site Safety (Roboflow) | Planned for the PPE model test, then dropped; not used | Not recorded | [`training-data.md`](training-data.md) |
| The 130 tune frames | Hand-labelled stills from the tune videos; every detector is scored on them | Frames of internet videos used with permission | [`../training/RESULTS.md`](../training/RESULTS.md) |
| Test, dev and held-out videos | The system evaluation of the earlier video tests | Reuse licence or the owner's permission, per clip in `eval/footage_index.csv` | [`../eval/footage_index.csv`](../eval/footage_index.csv) |
| Dataset of Personal Protective Equipment (Mendeley Data) | The image benchmark: 200 author photos and 1,646 GDUT-HWD images with helmet and vest boxes | CC BY 4.0 (author photos and labels); Apache-2.0 (GDUT-HWD) | [`../README.md`](../README.md), [`../eval/README.md`](../eval/README.md) |

One labelled picture of each source: CS_Detection, Construction_workers, Construction-PPE, Peru Construction, the PPE dataset (a Taiwan photo and a GDUT-HWD image) and a tune frame.

![One labelled sample of each data source](samples/01_datasets_used.png)

## What we cleaned

CS_Detection and Construction-PPE were cleaned before training. The decisions are listed photo by photo in `data-cleaning/cs_detection_removed.csv`, `cs_detection_kept.csv`, `construction_ppe_removed.csv` and `construction_ppe_kept.csv`.

- **CS_Detection:** 1,907 of 12,234 distinct photos were removed. The main reasons are night frames from one toll-gate camera with most vehicles unlabelled, near-duplicates of a kept photo, photos whose original orientation could not be recovered, and photos that are too dark or washed out.
- **Construction-PPE:** 390 of 1,416 photos were removed, mostly tilted copies with black corners and near-duplicates. Black bars were cut off some kept photos and their boxes moved to match.

Six random CS_Detection photos per removal reason, with kept photos in the last row:

![CS_Detection photos removed, by reason](samples/02_cleaning_cs_detection_removed.png)

CS_Detection photos that were the same shot as a kept photo:

![CS_Detection near-duplicates](samples/02_cleaning_cs_detection_near_duplicates.png)

Construction-PPE photos removed, by reason, with kept photos in the last row:

![Construction-PPE photos removed, by reason](samples/02_cleaning_construction_ppe_removed.png)

Construction-PPE near-duplicates:

![Construction-PPE near-duplicates](samples/02_cleaning_construction_ppe_near_duplicates.png)

## Good pseudo-labelling

CS_Detection labels machines but almost no people, so a large COCO YOLO model added the person boxes, and a machine teacher added missing machine boxes (S1-1, S1-2). Twelve training images where this worked, four from each of Construction-PPE, Construction_workers and CS_Detection, with every object boxed and no box wrong. They come from the 200 random images of the spot check, whose miss and invent rates are in [`../training/RESULTS.md`](../training/RESULTS.md).

![Training images with correct pseudo-labels](samples/03_pseudo_labelling_good_samples.png)

## The 130 tune frames

One frame every 2 seconds from eight tune clips, with every person and machine boxed by hand in Label Studio. Sixteen of the frames, two per clip, with their boxes:

![Sixteen tune frames with their hand-drawn boxes](samples/04_tune_frames_labelled_sample.png)

All 130 frames:

![All 130 tune frames](samples/04_tune_frames_all_130.png)

| Clip | Frames | Person boxes | Machine boxes |
| --- | --- | --- | --- |
| `ce1-1` | 25 | 0 | 64 |
| `korea_1-1` | 25 | 15 | 20 |
| `korea_1-2` | 25 | 28 | 5 |
| `korea_2-1` | 17 | 24 | 17 |
| `korea_3-2` | 12 | 6 | 8 |
| `korea_4-3` | 10 | 6 | 15 |
| `korea_4-4` | 5 | 5 | 8 |
| `korea_6-5` | 11 | 28 | 3 |
| **Total** | **130** | **112** | **140** |

## The image benchmark dataset

Twelve images of the PPE dataset used in the image benchmark, with the helmet and vest labels:

![Images of the PPE dataset with their labels](samples/05_image_benchmark_samples.png)

## The test videos

A frame from seven test videos with the hand-labelled workers. Red marks a worker labelled with a violation:

![Test video frames with the hand-labelled workers](samples/06_test_videos_labelled_sample.png)

## More samples

### The raw CS_Detection export

The Roboflow export held 75,112 files for 12,234 distinct photos. Most training photos appear nine times, as these nine copies of one photo.

![The nine copies of one photo in the raw CS_Detection export](samples/11_cs_detection_nine_copies.png)

### CS_Detection labels with a machine missing

The hand audit of 192 random cleaned images found machines with no box, mostly background trucks.

![CS_Detection hand audit: machines with no box](samples/13_cs_detection_audit_missing_boxes.png)

### Construction_workers photos with no worker labelled

360 photos came with no worker labelled.

![Construction_workers photos that came with no worker labelled](samples/12_construction_workers_unlabelled.png)

### The merged training set

The three datasets after cleaning and pseudo-labelling, merged into `train_set_v1`.

![The merged training set train_set_v1, four images from each source with their boxes](samples/07_training_set_v1_samples.png)

### Worker crops for the PPE candidate test

Workers cut out of Construction-PPE photos, with the helmet and vest truth from its labels.

![Worker crops of Construction-PPE with the helmet and vest truth used to score the PPE candidates](samples/08_ppe_candidate_crops.png)

### Peru Construction

Rooftop site cameras; most workers are about 12 px tall at 640 px.

![Peru Construction images with their hand-drawn boxes, workers are a few dots](samples/09_peru_construction_samples.png)

### The CS_Detection test split

The machine test, with its original hand labels.

![CS_Detection test split, machines with their hand labels](samples/10_cs_detection_test_split.png)
