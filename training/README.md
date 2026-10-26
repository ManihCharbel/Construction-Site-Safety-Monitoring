# training

Runs in Google Colab or Kaggle, never on the Pi. Data is read from the shared Drive folder. Outputs (weights, logs) go back to Drive `weights/detector/`; results go in `RESULTS.md` here.

## Data sources and licences

| Dataset | Images | Licence | Use |
|---|---|---|---|
| CS_Detection (Roboflow Universe) | 27,562 | CC BY 4.0 | Machines; person labels added by pseudo-labelling (S1-1) |
| Peru Construction (OpenConstruction) | 1,046 | CC BY 4.0 | People and machines |
| Construction Site Safety (Roboflow Universe) | 717 | CC BY 4.0 | People, machines; first PPE test set |

Rules: train on original images only, never Roboflow's augmented or pre-rotated export; MOCS and ACID are research-only and are not used; test images are hand-labeled, never pseudo-labeled.

## Scripts (added by their tasks)

- `pseudo_label.py` (S1-1)
- `configs/data.yaml` (S1-4)
- `export.py`, `parity_check.py` (S1-6)
