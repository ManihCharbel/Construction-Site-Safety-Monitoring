# eval

Evaluation harness (S5-1), baselines (S2-5), the PPE candidate checks (S0-8, S2-1) and the footage index.

PPE candidates (O8): `ppe_candidates.yaml` lists each candidate's source, licence, weights path and how its classes map to the rule's items. `ppe_candidates.py` scores them on worker crops from Construction-PPE with the node's own crop and rule (`edge_camera/ppe.py`); `benchmark_ppe.py` times a batch of 8 crops at 256 px. The weights are in the shared Drive folder under `weights/ppe/`.

`footage_index.csv` lists every test video: its URL, Drive path, licence or permission, and site. No video is stored in git. Columns: `use` is `tune` or `heldout`; `licence` is the clip's licence (for example `CC BY 4.0`, `Pexels`) or `permission` with a note on where the permission is kept.

Metrics (doc, Evaluation section): event recall with a 95% interval, false alarms per camera-hour, time to alert (median and 95th percentile), coverage. Model-level numbers (per-crop F1 on not-wearing, detector mAP@0.5) are diagnostics.

Results go in `RESULTS.md` in this folder.

## Check and score a locked evaluation

Use the frozen settings and saved replay logs from the team. For the main
comparison, leave the original locked clip selection in place. For the
extended comparison, add `--include-shake` and use a separate output folder.
Both commands use the same scorer and protocol.

```bash
python -m eval.locked_score --truth data/system_eval/truth \
  --runs data/system_eval/runs/test --systems S2 S B1 B2 B3 B4 \
  --primary S2 --check-only
```

Replace `--check-only` with `--out data/system_eval/reports/new_locked` to write a
report after validation passes. Select the systems whose replay artifacts
are present in the supplied run folder. An empty alert file records a run
with zero alerts. A missing alert file or missing judgement frames near
labelled samples stops the command. The report includes hashes of the
protocol, frozen system settings, and current node config.

Keep footage, per-frame labels, logs, and review packets in private project
storage. The independent blind-label review and documented agreement are
separate acceptance checks.
