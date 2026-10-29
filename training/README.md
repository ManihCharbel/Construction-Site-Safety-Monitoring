# training

Runs in Google Colab or Kaggle, never on the Pi. Data is read from the shared Drive folder. Outputs (weights, logs) go back to Drive `weights/detector/`; results go in `RESULTS.md` here.

## Data sources and licences

| Dataset | Images | Licence | Use |
|---|---|---|---|
| CS_Detection ([Roboflow Universe](https://universe.roboflow.com/consturctionsite-28p25/cs_detection-inadd)), v2 export | 10,327 after cleaning (75,112 files, 12,234 distinct photos) | CC BY 4.0 | **Training only.** Machines; person labels added by pseudo-labelling (S1-1). Cleaned with `clean_cs_detection.py` |
| Peru Construction: "Dataset on object identification training in a construction site", Del Savio et al., Universidad de Lima, 2021 ([repository](https://repositorio.ulima.edu.pe/handle/20.500.12724/13359), DOI 10.26439/ulima.datasets.13359) | 1,046 | CC BY 4.0 | **Test only.** Main detector test (fixed site cameras) |
| Construction Site Safety ([Roboflow Universe](https://universe.roboflow.com/trafik-nesneleri/construction-site-safety-eipvn)) | 717 | CC BY 4.0 | **Test only.** Second detector test; PPE candidate test (S2-1) |

Rules: train on original images only, never Roboflow's augmented or pre-rotated export; MOCS and ACID are research-only and are not used; test images are hand-labeled, never pseudo-labeled.

## Scripts (added by their tasks)

- `explore_data.py`: counts, image and box sizes, and a sample grid for any YOLO export
- `clean_cs_detection.py`: one clean copy per photo from the CS_Detection v2 export (rule 5). The images Roboflow holds for this project were already edited before upload, and the export adds turns, mirrors and tilts, so most training photos have 9 copies. Downloading an export without augmentation is therefore not enough. The script finds the untilted copies, recovers the original orientation from them, keeps the one with normal brightness and no noise, removes near-duplicate shots, and keeps each near-duplicate cluster in one split. It also removes the toll-gate CCTV frames (most vehicles unlabelled) and named stock photos, and applies the hand-checked label fixes in `cleaning/label_fixes.csv`. Thresholds are under `dataset_cleaning` in `configs/default.yaml`. It runs on a laptop CPU (about 40 minutes the first time, cached afterwards):

  ```
  python training/clean_cs_detection.py --zip <CS_Detection.v2i.yolov8.zip> --out <dir>
  ```

  Output: `<dir>/clean` (YOLO layout with `data.yaml`), `<dir>/removed/<reason>`, `<dir>/manifest.csv` (one row per photo: kept or removed, why, which copy was used) and `<dir>/summary.json` (counts and the checks re-run on the output).
- `pseudo_label.py` (S1-1)
- `train_detector.py`: trains a YOLO detector from a settings file in `configs/` (`teacher.yaml`: the YOLO26m machine teacher for pseudo-labelling). It saves to Drive and resumes a dropped Colab session from the last checkpoint.
- `evaluate_detector.py`: scores any detector on a labelled test set with `eval/detection_metrics.py`. It reports precision, recall (with a 95% interval), F1, mAP@0.5, mAP@0.5:0.95, recall by object size and a confusion matrix, as JSON plus a Markdown table. With `--zero-shot` it scores YOLOE-26n with our class names as text prompts (S1-10), using the same rules. Class mappings for each test set are in `configs/eval/`. Accuracy is not reported: detection has no true negatives, so it is not defined.
- `pseudo_label_machines.py`: adds the teacher's machine boxes to a dataset, for every machine not already boxed. It fills in machines missing from CS_Detection and labels the machines in Construction_workers. Borderline boxes go to a review list (S1-2). Thresholds are under `pseudo_label_machines` in `configs/default.yaml`.
- `build_training_set.py`: merges the pseudo-labelled datasets into one training set, laid out as described in `configs/training_set.yaml`. It has train and valid splits only, because test images must be hand-labelled (rule 6).
- `export.py`, `parity_check.py` (S1-6)

## Notebooks (Colab), in order

1. `notebooks/train_teacher.ipynb`: trains the YOLO26m machine teacher on the clean CS_Detection, then scores it and the YOLOE zero-shot baseline on the clean CS_Detection test split and on Peru Construction.
2. `notebooks/pseudo_label.ipynb`: adds person boxes to CS_Detection (COCO YOLO) and machine boxes from the teacher to CS_Detection and Construction_workers, then builds the training set.
3. `notebooks/finetune_detector.ipynb`: fine-tunes YOLO26n on that set (S1-5). It then scores the fine-tuned model, stock COCO YOLO26n and YOLOE-26n zero-shot by the same rules on Peru and the CS_Detection test split, and runs the S1-5 person-recall check.
