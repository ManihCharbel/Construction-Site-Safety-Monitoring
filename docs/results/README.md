# Detector results: charts

Charts of the detector scores on the two hand-labelled test sets. Each detector keeps the same colour in every chart: fine-tuned YOLO26n blue, stock COCO YOLO26n orange, YOLOE-26n zero-shot green. A run at 1280 px is hatched. The numbers behind them, the YOLO26m teacher, the fine-tuned YOLOE-26n and the scores on the 130 hand-labelled tune frames are in `training/RESULTS.md`.

## Test sets (S1-3, S1-10)

| Chart | What it shows |
| --- | --- |
| `overview.png` | Precision, recall and mAP@0.5 on the CS_Detection test split (machines) and Peru Construction (reported only) |
| `cs_recall_per_class.png` | Recall per machine class on the CS_Detection test split |
| `recall_by_size.png` | Recall by box size: machines on CS_Detection, people on Peru |
| `mistakes.png` | The fine-tuned YOLO26n's most common mistakes on the CS_Detection test split |

## Drawing them again

The inputs are not in git (`data/`, `weights/`); they are in the shared Drive folder.

```bash
python training/plot_results.py --results data/results/detector --out docs/results
```
