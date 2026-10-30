"""Train a YOLO detector with Ultralytics: the machine teacher for pseudo-labelling, and later
the YOLO26n node detector (S1-5). Settings come from a file in training/configs/.

Runs in Colab or Kaggle. Checkpoints go to --project (Drive on Colab, the saved output folder
on Kaggle) and a dropped session resumes from the last checkpoint when the same command is
run again. A finished run is not trained again, so the scoring cells can be rerun:

    python training/train_detector.py --data-dir /content/data/cs_detection_clean \
        --config training/configs/teacher.yaml \
        --project /content/drive/MyDrive/<shared>/weights/teacher --name yolo26m_cs_v1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml


def dataset_yaml(data_dir: Path, out: Path) -> Path:
    """data.yaml with an absolute `path`: Ultralytics resolves a relative one against its own
    datasets folder, not against the yaml file."""
    cfg = yaml.safe_load((data_dir / "data.yaml").read_text(encoding="utf-8"))
    cfg["path"] = str(data_dir.resolve())
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return out


def finished(last: Path) -> bool:
    """Ultralytics sets a checkpoint's epoch to -1 when the run ends (all epochs done or
    stopped early); such a checkpoint cannot be resumed."""
    import torch

    return torch.load(last, map_location="cpu", weights_only=False).get("epoch", -1) == -1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a YOLO detector")
    parser.add_argument("--data-dir", type=Path, required=True, help="dataset root with data.yaml")
    parser.add_argument("--config", type=Path, required=True, help="training/configs/<run>.yaml")
    parser.add_argument("--project", type=Path, required=True, help="where runs are saved (Drive)")
    parser.add_argument("--name", required=True, help="run name, e.g. yolo26m_cs_v1")
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    from ultralytics import YOLO

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    run = args.project / args.name
    last = run / "weights" / "last.pt"
    if last.exists() and finished(last):
        print(f"already trained: {last}", flush=True)
    elif last.exists():
        print(f"resuming {last}", flush=True)
        YOLO(str(last)).train(resume=True)
    else:
        data = dataset_yaml(args.data_dir, args.project / f"{args.name}_data.yaml")
        extra = {"device": args.device} if args.device else {}
        YOLO(cfg["model"]).train(
            data=str(data),
            project=str(args.project),
            name=args.name,
            exist_ok=True,
            **cfg["train"],
            **extra,
        )
    best = run / "weights" / "best.pt"
    data_yaml = args.project / f"{args.name}_data.yaml"
    if "test" not in yaml.safe_load(data_yaml.read_text(encoding="utf-8")):
        # pseudo-labelled training sets have no test split (rule 6); score them with
        # evaluate_detector.py on hand-labelled sets instead
        print(f"best weights: {best}")
        return 0
    # Ultralytics' own score on the test split, as a cross-check of evaluate_detector.py
    metrics = YOLO(str(best)).val(
        data=str(data_yaml),
        split="test",
        imgsz=cfg["train"].get("imgsz", 640),
        project=str(run),
        name="test_val",
        exist_ok=True,
    )
    summary = {
        "best": str(best),
        "test_map50": float(metrics.box.map50),
        "test_map50_95": float(metrics.box.map),
        "test_precision": float(metrics.box.mp),
        "test_recall": float(metrics.box.mr),
    }
    (run / "test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
