# Samples of the data work

<!-- reader-summary:start -->

## Summary for the reader

Pictures of what was done to the data, as contact sheets kept outside git: one labelled sample of every data source used, examples of what the cleaning removed, good examples of pseudo-labelling, the 130 hand-labelled tune frames, the images of the image benchmark and labelled frames of the test videos. The document says where each sheet is, which dataset each came from with its licence, and where the step is explained.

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


## Where the pictures are

The pictures are contact sheets of real photos and video frames, so they are **not in git**: the project keeps photos out of the repository (`AGENTS.md` rule 1, `docs/privacy.md`), as it does for the example sheets of the cleaning (`docs/data-cleaning/README.md`). The sheets are in the local folder `data/samples/` of the machine that made them. Copy that folder to the shared Drive next to the datasets before sharing it.

Video frames show people's faces. Blur faces before a sheet is used in a report, slides or a video (`docs/privacy.md`).

| Sheet in `data/samples/` | What it shows | Described in |
| --- | --- | --- |
| `01_datasets_used.jpg` | One labelled picture of each data source we used | The table in the next section |
| `02_cleaning_cs_detection_removed_examples.webp` | Six random photos per removal reason from CS_Detection, with kept photos in the last column | [`data-cleaning/README.md`](data-cleaning/README.md) |
| `02_cleaning_cs_detection_near_duplicates.webp` | CS_Detection photos that were the same shot as a kept photo | [`data-cleaning/README.md`](data-cleaning/README.md) |
| `02_cleaning_construction_ppe_removed_examples.webp` | Construction-PPE photos removed by the cleaning, by reason | [`data-cleaning/README.md`](data-cleaning/README.md) |
| `02_cleaning_construction_ppe_near_duplicates.webp` | Construction-PPE near-duplicates | [`data-cleaning/README.md`](data-cleaning/README.md) |
| `03_pseudo_labelling_good_samples.jpg` | Twelve training images with their boxes, four from each source, where the spot check found no box missing and none wrong | [`training-data.md`](training-data.md), section 4 |
| `04_tune_frames_labelled_sample.jpg` | Sixteen of the 130 tune frames, two per clip, with the hand-drawn boxes | The tune frames section below |
| `04_tune_frames_all_130.jpg` | All 130 tune frames as thumbnails, without boxes | The tune frames section below |
| `05_image_benchmark_samples.jpg` | Twelve images of the PPE dataset used in the image benchmark, with the helmet and vest labels | [`eval/README.md`](../eval/README.md) |
| `06_test_videos_labelled_sample.jpg` | A frame from seven test videos with the hand-labelled workers; red marks a worker labelled with a violation | [`eval/README.md`](../eval/README.md) |

## Each time we used a dataset

| Data | What we used it for | Licence | Sample | Where it is explained |
| --- | --- | --- | --- | --- |
| CS_Detection (Roboflow) | Training for machines, after cleaning; its test split is the machine test | CC BY 4.0 | Sheet 01, sheets 02 | [`training-data.md`](training-data.md), [`data-cleaning/README.md`](data-cleaning/README.md) |
| Construction_workers (Roboflow) | Training for workers at site distance | CC BY 4.0 | Sheet 01 | [`training-data.md`](training-data.md) |
| Construction-PPE (Ultralytics) | Training for close-up workers, after cleaning; its helmet and vest labels score the PPE candidates (S2-1) | AGPL-3.0 | Sheet 01, sheets 02 | [`training-data.md`](training-data.md), [`../eval/RESULTS.md`](../eval/RESULTS.md) |
| Peru Construction (Universidad de Lima) | Scored and reported only; it decides nothing and is never trained on | CC BY 4.0 | Sheet 01 | [`decisions.md`](decisions.md) |
| Construction Site Safety (Roboflow) | Planned for the PPE model test, then dropped; not used | Not recorded | None | [`training-data.md`](training-data.md) |
| The 130 tune frames | Hand-labelled stills from the tune videos; every detector is scored on them | Frames of internet videos used with permission | Sheet 04 | [`../training/RESULTS.md`](../training/RESULTS.md) |
| Test, dev and held-out videos | The system evaluation of the earlier video tests | Reuse licence or the owner's permission, per clip in `eval/footage_index.csv` | Sheet 06 | [`../eval/footage_index.csv`](../eval/footage_index.csv) |
| Dataset of Personal Protective Equipment (Mendeley Data) | The image benchmark: 200 author photos and 1,646 GDUT-HWD images with helmet and vest boxes | CC BY 4.0 (author photos and labels); Apache-2.0 (GDUT-HWD) | Sheets 01 and 05 | [`../README.md`](../README.md), [`../eval/README.md`](../eval/README.md) |

## What we cleaned

CS_Detection and Construction-PPE were cleaned before training. Sheets 02 show what each removal reason looks like. The decisions are listed photo by photo in `data-cleaning/cs_detection_removed.csv`, `cs_detection_kept.csv`, `construction_ppe_removed.csv` and `construction_ppe_kept.csv`.

- **CS_Detection:** 1,907 of 12,234 distinct photos were removed. The main reasons are night frames from one toll-gate camera with most vehicles unlabelled, near-duplicates of a kept photo, photos whose original orientation could not be recovered, and photos that are too dark or washed out.
- **Construction-PPE:** 390 of 1,416 photos were removed, mostly tilted copies with black corners and near-duplicates. Black bars were cut off some kept photos and their boxes moved to match.

## Good pseudo-labelling

CS_Detection labels machines but almost no people, so a large COCO YOLO model added the person boxes, and a machine teacher added missing machine boxes (S1-1, S1-2). Sheet 03 shows twelve training images where this worked: four from each of Construction-PPE, Construction_workers and CS_Detection, with every object boxed and no box wrong. They were chosen from the 200 random images of the spot check, so the sheet shows what good results look like and is not an estimate of quality. The miss and invent rates over all 200 images are in [`../training/RESULTS.md`](../training/RESULTS.md).

## The 130 tune frames

One frame every 2 seconds from eight tune clips, with every person and machine boxed by hand in Label Studio. The labels hold 112 person boxes and 140 machine boxes.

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

`training/RESULTS.md` counts 103 people on these frames. The labelling export has 112 person boxes; the nine extra are not explained in the results document.
