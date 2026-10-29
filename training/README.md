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
- `configs/data.yaml` (S1-4)
- `export.py`, `parity_check.py` (S1-6)
