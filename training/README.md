# training

Runs in Google Colab or Kaggle, never on the Pi. Data is read from the shared Drive folder. Outputs (weights, logs) go back to Drive `weights/detector/`; results go in `RESULTS.md` here.

## Data sources and licences

| Dataset | Images | Licence | Use |
|---|---|---|---|
| CS_Detection ([Roboflow Universe](https://universe.roboflow.com/consturctionsite-28p25/cs_detection-inadd)) | 27,562 | CC BY 4.0 | **Training only.** Machines; person labels added by pseudo-labelling (S1-1) |
| Peru Construction: "Dataset on object identification training in a construction site", Del Savio et al., Universidad de Lima, 2021 ([repository](https://repositorio.ulima.edu.pe/handle/20.500.12724/13359), DOI 10.26439/ulima.datasets.13359) | 1,046 | CC BY 4.0 | **Test only.** Main detector test (fixed site cameras) |
| Construction Site Safety ([Roboflow Universe](https://universe.roboflow.com/trafik-nesneleri/construction-site-safety-eipvn)) | 717 | CC BY 4.0 | **Test only.** Second detector test; PPE candidate test (S2-1) |

Rules: train on original images only, never Roboflow's augmented or pre-rotated export; MOCS and ACID are research-only and are not used; test images are hand-labeled, never pseudo-labeled.

## Scripts (added by their tasks)

- `pseudo_label.py` (S1-1)
- `configs/data.yaml` (S1-4)
- `export.py`, `parity_check.py` (S1-6)
