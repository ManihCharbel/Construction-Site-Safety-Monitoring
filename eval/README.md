# eval

Evaluation harness (S5-1), baselines (S2-5) and the footage index.

`footage_index.csv` lists every test video: its URL, Drive path, licence or permission, and site. No video is stored in git. Columns: `use` is `tune` or `heldout`; `licence` is the clip's licence (for example `CC BY 4.0`, `Pexels`) or `permission` with a note on where the permission is kept.

Metrics (doc, Evaluation section): event recall with a 95% interval, false alarms per camera-hour, time to alert (median and 95th percentile), coverage. Model-level numbers (per-crop F1 on not-wearing, detector mAP@0.5) are diagnostics.

Results go in `RESULTS.md` in this folder.
