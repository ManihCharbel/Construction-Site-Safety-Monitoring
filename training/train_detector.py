"""Train a YOLO detector with Ultralytics: the machine teacher for pseudo-labelling, and later
the YOLO26n node detector (S1-5). Settings come from a file in training/configs/.

Runs in Colab or Kaggle. Checkpoints go to --project (Drive on Colab, the saved output folder
on Kaggle) and a dropped session resumes from the last checkpoint when the same command is
run again. A finished run is not trained again, so the scoring cells can be rerun:

    python training/train_detector.py --data-dir /content/data/cs_detection_clean \
        --config training/configs/teacher.yaml \
        --project /content/drive/MyDrive/<shared>/weights/teacher --name yolo26m_cs_v1

A config with `trainer: yoloe` fine-tunes YOLOE from the starting weights made by
training/yoloe_start.py, passed with --weights; YOLOE needs its own model class and trainer for
both the start and the resume. --set changes one training setting for a short trial run,
e.g. --set epochs=1 --set fraction=0.05 (use a different --name, so the real run starts clean).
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


def ultralytics_model(trainer: str | None) -> tuple[type, dict]:
    """The model class and extra train() arguments for a config's `trainer`. A YOLOE checkpoint
    resumed as YOLO builds the wrong optimizer groups and fails, so the start and the resume both
    go through this."""
    if trainer is None:
        from ultralytics import YOLO

        return YOLO, {}
    if trainer == "yoloe":
        from ultralytics import YOLOE
        from ultralytics.models.yolo.yoloe import YOLOEPETrainer

        return YOLOE, {"trainer": YOLOEPETrainer}
    raise ValueError(f"unknown trainer: {trainer!r}")


def class_order(names: dict[int, str] | list[str]) -> list[str]:
    return [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)


def overrides(pairs: list[str]) -> dict:
    """--set KEY=VALUE pairs as training settings, each value read as YAML (1, 0.05, true)."""
    out = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            raise ValueError(f"--set expects KEY=VALUE, got {pair!r}")
        out[key] = yaml.safe_load(value)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a YOLO detector")
    parser.add_argument("--data-dir", type=Path, required=True, help="dataset root with data.yaml")
    parser.add_argument("--config", type=Path, required=True, help="training/configs/<run>.yaml")
    parser.add_argument("--project", type=Path, required=True, help="where runs are saved (Drive)")
    parser.add_argument("--name", required=True, help="run name, e.g. yolo26m_cs_v1")
    parser.add_argument("--weights", default=None, help="starting weights in place of the config's")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_class, trainer = ultralytics_model(cfg.get("trainer"))
    run = args.project / args.name
    last = run / "weights" / "last.pt"
    if last.exists() and finished(last):
        print(f"already trained: {last}", flush=True)
    elif last.exists():
        print(f"resuming {last}", flush=True)
        model_class(str(last)).train(resume=True, **trainer)
    else:
        data = dataset_yaml(args.data_dir, args.project / f"{args.name}_data.yaml")
        model = model_class(args.weights or cfg["model"])
        if trainer:
            # the start file's classes are folded into its head in a fixed order; a different
            # order in the training set would train every class under another's weights
            ours = class_order(yaml.safe_load(data.read_text(encoding="utf-8"))["names"])
            if class_order(model.names) != ours:
                raise SystemExit(f"start classes {class_order(model.names)} != training set {ours}")
        extra = {"device": args.device} if args.device else {}
        model.train(
            data=str(data),
            project=str(args.project),
            name=args.name,
            exist_ok=True,
            **(cfg["train"] | overrides(args.set)),
            **trainer,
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
    metrics = model_class(str(best)).val(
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
