# training

<!-- reader-summary:start -->

## Summary

How the detector is trained and checked: the training runs on Colab or Kaggle and never on the Pi. It lists the datasets with their licences and the scripts in the order of use: exploring and cleaning the data, pseudo-labelling people and machines, building the training set, training and scoring detectors, spot checks, the video check on the tune frames, exporting, and the charts.

## Definitions

| Term | Meaning |
| --- | --- |
| Detector | A neural network that looks at an image and draws a box around every object it recognises (here people and construction machines), with a class name and a confidence. |
| Fine-tuning | Continuing the training of an already trained network on our own data, so it keeps what it knew and learns the new task. |
| Pseudo-labelling | Letting a strong model draw the boxes that a dataset is missing and using them as training labels, instead of drawing them by hand. |
| YOLO | 'You only look once': a family of fast object-detection networks. The letter n (as in YOLO26n) means the smallest, 'nano', size. |
| YOLOE | A variant of YOLO that can find objects named in plain text (for example 'hard hat') without being trained on them. |
| Zero-shot | Using a model on a task without any training for it, only by describing what to find in words. |
| CS_Detection | A public dataset of about 10,000 photos with 11 construction machine classes (Roboflow, CC BY 4.0). It labels almost no people. |
| Construction-PPE | A public dataset of workers photographed up close, about a quarter without a helmet (Ultralytics, AGPL-3.0). |
| Construction_workers | A public dataset of workers at site distance, labelled by hand (Roboflow, CC BY 4.0). |
| Peru Construction | A public dataset of 4K photos from rooftop site cameras, hand-labelled. Its workers are tiny, so its scores are reported but decide nothing. |
| Train, valid, test | A dataset is split into three: the model learns from train, is tuned on valid, and is scored once on test, which it must never have seen. |
| Near-duplicate | A photo that is almost identical to another. If one copy is in training and the other in test, the test score is too optimistic. |
| Spot check | Looking by eye at a random sample of images with their boxes drawn, to estimate how many boxes are missing or wrong. |
| Tune clips | The videos used to tune and compare detectors. They are separate from the held-out videos. |
| Held-out | Videos kept aside and never looked at while tuning. They are used only for the final score. |
| Precision, recall, F1 | Precision is the share of a model's alarms that are right. Recall is the share of the real cases that it finds. F1 combines the two into one number. |
| mAP@0.5 | Mean average precision at IoU 0.5: one score that summarises precision and recall over all confidence thresholds and classes. |
| IoU | Intersection over union: how much two boxes overlap, from 0 (none) to 1 (identical). A detection usually counts as right at 0.5 or more. |
| NCNN and ONNX | File formats a trained model is exported to so it can run without PyTorch. NCNN is the fastest on the Raspberry Pi; ONNX Runtime is the portable alternative. |
| Roboflow, Kaggle, Colab, Drive | Roboflow hosts public datasets. Kaggle and Google Colab provide free GPUs for training. The team's shared Google Drive holds the data, weights and footage, which are never committed to git. |
| Licence | The terms of use of a dataset or model. CC BY 4.0 and Apache-2.0 allow reuse with credit; AGPL-3.0 requires sharing changes; CC BY-NC-SA 4.0 forbids commercial use. |
| Ground truth | The correct answers, written by a person who looked at the images or videos by hand (hand-labelled). Models are scored against them. |

<!-- reader-summary:end -->

---



Runs in Google Colab or Kaggle, never on the Pi. Data is read from the shared Drive folder. Outputs (weights, logs) go back to Drive `weights/detector/`; results go in [detector](../docs/02-detector.md).

## Data sources and licences

| Dataset | Images | Licence | Use |
|---|---|---|---|
| CS_Detection ([Roboflow Universe](https://universe.roboflow.com/consturctionsite-28p25/cs_detection-inadd)), v2 export | 10,327 after cleaning (75,112 files, 12,234 distinct photos) | CC BY 4.0 | **Training** (train and valid splits). Machines, few people; person labels added by pseudo-labelling (S1-1). Cleaned with `clean_cs_detection.py`. Its test split, with its original hand labels, is a machine test (S1-3) |
| Peru Construction: "Dataset on object identification training in a construction site", Del Savio et al., Universidad de Lima, 2021 ([repository](https://repositorio.ulima.edu.pe/handle/20.500.12724/13359), DOI 10.26439/ulima.datasets.13359) | 1,046 | CC BY 4.0 | **Test only, reported.** Rooftop site cameras; most workers are about 12 px tall at 640 px, too small for any detector and outside our use case, so its scores decide nothing; see `docs/decisions.md` |
| Construction_workers ([Roboflow Universe](https://universe.roboflow.com/construction/construction-bowib), version 1) | 1,471 (360 with no worker labelled; the 61 still empty after the teacher adds machines are left out) | CC BY 4.0 | **Training only.** Workers at site distance (hand-labelled `Worker`, becomes `person`); machines added by the teacher |
| Construction-PPE ([Ultralytics](https://docs.ultralytics.com/datasets/detect/construction-ppe), Dalvi et al., 2025) | 1,026 after cleaning (1,416 published) | AGPL-3.0 | **Training.** Close-ups, about a quarter without a helmet; missing people added by pseudo-labelling. Cleaned with `prepare_construction_ppe.py`. Its PPE labels are the PPE candidate test (S2-1) |

Rules: train on original images only, never Roboflow's augmented or pre-rotated export; test images are hand-labeled, never pseudo-labeled.

<!-- sample:01_datasets_used:start -->
![One labelled sample of each data source](../docs/samples/01_datasets_used.png)
<!-- sample:01_datasets_used:end -->

<!-- sample:07_training_set_v1_samples:start -->
![The merged training set train_set_v1, four images from each source with their boxes](../docs/samples/07_training_set_v1_samples.png)
<!-- sample:07_training_set_v1_samples:end -->

## Scripts (added by their tasks)

- `explore_data.py`: counts, image and box sizes, and a sample grid for any YOLO export
- `clean_cs_detection.py`: one clean copy per photo from the CS_Detection v2 export (rule 5). The images Roboflow holds for this project were already edited before upload, and the export adds turns, mirrors and tilts, so most training photos have 9 copies. Downloading an export without augmentation is therefore not enough. The script finds the untilted copies, recovers the original orientation from them, keeps the one with normal brightness and no noise, removes near-duplicate shots, and keeps each near-duplicate cluster in one split. It also removes the toll-gate CCTV frames (most vehicles unlabelled) and named stock photos, and applies the hand-checked label fixes in `cleaning/label_fixes.csv`. Thresholds are under `dataset_cleaning` in `configs/default.yaml`. It runs on a laptop CPU (about 40 minutes the first time, cached afterwards):

  ```
  python training/clean_cs_detection.py --zip <CS_Detection.v2i.yolov8.zip> --out <dir>
  ```

  Output: `<dir>/clean` (YOLO layout with `data.yaml`), `<dir>/removed/<reason>`, `<dir>/manifest.csv` (one row per photo: kept or removed, why, which copy was used) and `<dir>/summary.json` (counts and the checks re-run on the output).
- `pseudo_label.py` (S1-1): adds COCO YOLO person boxes, read at `pseudo_label.input_size` (1280 px). With `--person-class` it fills in the people a dataset forgot to box without repeating the ones it has (Construction-PPE).
- `prepare_construction_ppe.py`: cleans Construction-PPE for detector training (rule 5): removes tilted copies (none has an untilted copy left), near-duplicates and photos matching a test set, and crops letterbox bars off and moves the boxes to match. Thresholds are shared with `clean_cs_detection.py` under `dataset_cleaning`; hand decisions go in `cleaning/construction_ppe_overrides.csv`.

  ```
  python training/prepare_construction_ppe.py --zip <construction-ppe.zip> --out <dir> \
      --test-set cs_detection_test=<clean>/test/images \
      --training-set cs_detection_train=<clean>/train/images
  ```

  Output: `<dir>/clean` (YOLO layout), `<dir>/removed/<reason>`, `<dir>/manifest.csv` (one row per image: decision, reason and every measurement) and `<dir>/summary.json`.
- `review_cleaning.py`: an offline HTML page of every kept and removed image with its boxes, grouped by decision, with the line to paste into the overrides file to reverse one (`--zip <zip> --out <dir>`).
- `eda_cleaning.py`: charts comparing the kept images with the removed ones (decisions, splits, image size, brightness, tilt, person size, people per image, person position), sample photos per decision, and `tables.json` with the numbers (`--out <dir>`; needs matplotlib).
- `train_detector.py`: trains a YOLO detector from a settings file in `configs/` (`teacher.yaml`: the YOLO26m machine teacher for pseudo-labelling). It saves to Drive (on Kaggle, the notebook's output), resumes a dropped session from the last checkpoint and does not retrain a finished run.
- `evaluate_detector.py`: scores any detector on a labelled test set with `eval/detection_metrics.py`. It reports precision, recall (with a 95% interval), F1, mAP@0.5, mAP@0.5:0.95, recall by object size and a confusion matrix, as JSON plus a Markdown table. With `--zero-shot` it scores YOLOE-26n with our class names as text prompts (S1-10), using the same rules. Class mappings for each test set are in `configs/eval/`. Accuracy is not reported: detection has no true negatives, so it is not defined.
- `pseudo_label_machines.py`: adds the teacher's machine boxes to a dataset, for every machine not already boxed. It fills in machines missing from CS_Detection and labels the machines in Construction_workers and Construction-PPE. Borderline boxes go to a review list (S1-2). Thresholds are under `pseudo_label_machines` in `configs/default.yaml`.
- `build_training_set.py`: merges the pseudo-labelled datasets into one training set, laid out as described in `configs/training_set.yaml`. It has train and valid splits only, because test images must be hand-labelled (rule 6). With `oversample` in the config, train images showing a person are added again as hard-linked copies (`<stem>__copy1`), so people are seen more often; valid is never repeated.
- `notebook_data.py`: lets the notebooks run on Colab or Kaggle. It finds each dataset by its zip name, as a zip on Drive or as a Kaggle dataset (zipped or unzipped), copies it to the local disk, finds earlier notebooks' weights, and brings back an earlier Kaggle run's checkpoints so training resumes.
- `spot_check.py` (S1-2): draws every box on 200 random training-set images, spread evenly over the source datasets, as an offline HTML page with a sheet to fill in: per image, people and machines missed and boxes invented, each counted apart (`people_missed`, `people_invented`, `machines_missed`, `machines_invented`). `score` turns the filled sheet into miss and invent rates per source for people, machines and both, checked against `pseudo_label.spot_check_max_rate`; a sheet from before the split (one `missed` and one `invented` column) still scores. Runs on a laptop:

  ```
  python training/spot_check.py sample --set train_set_v1.zip --out data/spot_check
  python training/spot_check.py score --sheet data/spot_check/spot_check.csv
  ```
- `video_check.py` (S1-5, S1-10): takes one frame every 2 s (at most 40 per clip) from each `tune` clip in `eval/footage_index.csv`, never a `heldout` one, and runs the fine-tuned YOLO26n, stock COCO YOLO26n and zero-shot YOLOE-26n on the same frames at the node's input size and confidence. Each detector's boxes become a set that `spot_check.py` reads, named A, B or C in a shuffled order so the reviewer does not know which is which; `key.json` names them and is opened only after every sheet is filled in. With `--only person` it draws only person boxes: this is the S1-5 person check (the fine-tuned model must miss no more people than stock), since the CS_Detection test split labels no people. Without it, all classes are drawn, for the machine side of S1-10. With `--model NAME=WEIGHTS` (repeatable) it draws exactly those detectors, and `--frames` reuses frames already taken, so a new detector is scored on the same 130 frames as the others. Runs on a laptop (needs `ultralytics`):

  ```
  python training/video_check.py --tuned best.pt --only person --out data/video_check
  python training/video_check.py --model yoloe26n_v2=best.pt --frames <frames> --out data/video_check_yoloe
  python training/spot_check.py sample --set data/video_check/sets/A --out data/video_check/review/A
  python training/spot_check.py score --sheet data/video_check/review/A/spot_check.csv
  ```
- `cleaning_record.py`: turns each cleaner's full manifest (in Drive) into the kept and removed photo lists and example sheets in `docs/data-cleaning/`, so the cleaning can be checked against the published datasets. Photos removed as a licence risk are listed but never drawn:

  ```
  python training/cleaning_record.py --dataset cs_detection --root <cs_detection_compare> --out docs/data-cleaning
  python training/cleaning_record.py --dataset construction_ppe --root <clean/construction_ppe> --out docs/data-cleaning
  ```
- `plot_results.py` (S1-5, S1-10): draws the scores from `evaluate_detector.py` as four charts for the report and the demo: precision, recall and mAP@0.5 of every detector on both test sets, recall per machine class, recall by box size (machines on CS_Detection, people on Peru) and the newest fine-tuned model's most common mistakes. Each detector keeps its colour in every chart; a 1280 px run is hatched. The charts go in `docs/results/` and are shown in [detector](../docs/02-detector.md). Download the run's `results/detector` and `results/teacher` folders first:

  ```
  python training/plot_results.py --results <results/detector> <results/teacher> --out docs/results
  ```
- `benchmark_detectors.py` (S1-5, S1-10): parameters per frame, GFLOPs, weights file size and CPU time per frame of each detector, written to one `.json`. A zero-shot YOLOE model has its text prompts fused into its head first. The time is the laptop's, for ranking the detectors; the Pi's is measured in S1-6:

  ```
  python training/benchmark_detectors.py --frames data/video_check_all/frames --model yolo26n_v1=<best.pt> --model yolo26n_stock=yolo26n.pt --model yoloe26n_zeroshot=yoloe-26n-seg.pt --out data/results/benchmark/laptop_cpu.json
  ```
- `plot_video_check.py` (S1-5, S1-10): once a `video_check.py` run's sheets are filled in, draws `people.png` and `machines.png`, each comparing the fine-tuned model with the two baselines: miss and invent rate over every reviewed frame. With `--benchmark`, also `size_and_speed.png`: each detector's cost per frame next to the share of people it missed. Same colours as `plot_results.py`:

  ```
  python training/plot_video_check.py --check data/video_check_v2 --benchmark data/results/benchmark/laptop_cpu.json --out docs/results
  ```
- `yoloe_start.py`: the starting weights for fine-tuning YOLOE-26n on our classes: our 12 class names, embedded with YOLOE's text encoder (the zero-shot baseline's prompts), folded into its head. Runs once on a laptop; the result goes in the shared folder as `weights/detector/yoloe26n_det_start.pt`:

  ```
  python training/yoloe_start.py --config training/configs/yoloe26n_v1.yaml --out yoloe26n_det_start.pt
  ```
- `export.py`, `parity_check.py` (S1-6)

## Notebooks (Colab or Kaggle), in order

On Colab the notebooks read the zips from the shared Drive folder (set `SHARED` in the first cell) and write back to it. On Kaggle, upload the same zips once as a private dataset and add it to each notebook as an input, with the previous notebook's output; turn on a T4 GPU and Internet, add the `GITHUB_TOKEN` secret, and run with Save Version > Save & Run All. Outputs are saved in `/kaggle/working`. To resume a run that stopped, add that version's output as an input and run again.

1. `notebooks/train_teacher.ipynb`: trains the YOLO26m machine teacher on the clean CS_Detection, then scores it and the YOLOE zero-shot baseline on the clean CS_Detection test split and on Peru Construction (reported only).
2. `notebooks/pseudo_label.ipynb`: adds person boxes to CS_Detection and the missing ones to Construction-PPE (COCO YOLO), machine boxes from the teacher to all three datasets, then builds the training set.
3. `notebooks/finetune_detector.ipynb`: fine-tunes YOLO26n on that set (S1-5). It then scores the fine-tuned model, stock COCO YOLO26n and YOLOE-26n zero-shot by the same rules on the CS_Detection test split and on Peru (reported only). The S1-5 person check runs afterwards on a laptop with `video_check.py --only person`.

4. `notebooks/finetune_yoloe.ipynb`: fine-tunes YOLOE-26n on the same set with the same settings, from `yoloe26n_det_start.pt`, with its backbone frozen (`training/configs/yoloe26n_v1.yaml` and `yoloe26n_v2.yaml`), and scores it by the same rules. Why, and the results, are in [detector](../docs/02-detector.md).

`notebooks/pseudo_label_and_finetune.ipynb` runs 2 and 3 in one go (about 4 to 5 hours on a T4), once the teacher's scores have been checked. It skips the training set if its zip already exists and resumes the fine-tune, so a stopped run can be started again.
