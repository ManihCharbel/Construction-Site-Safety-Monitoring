"""Starting weights for fine-tuning YOLOE-26n as the node detector (run yoloe26n_v1).

YOLOE's class head scores each box against an embedding of each class name; the published
weights hold no class-specific weights at all. Before fine-tuning, our class names are embedded
once with YOLOE's text encoder (MobileCLIP), using the same prompts as the zero-shot baseline, and
folded into a detection-only head (the published mask head is not needed). The result is an
ordinary checkpoint with our 12 classes, so training on Kaggle needs no text encoder: the text
embeddings are only where the class weights start, and training moves them like any other weight.

Runs once on a laptop CPU, from the folder that holds yoloe-26n-seg.pt and mobileclip2_b.ts (or
Ultralytics downloads them). The output goes to the shared folder, never to git (AGENTS.md rule 1):

    python training/yoloe_start.py --config training/configs/yoloe26n_v1.yaml \\
        --out weights/detector/yoloe26n_det_start.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ROOT / "training" / "configs" / "training_set.yaml"


def class_prompts(names: list[str], eval_cfg: dict) -> list[str]:
    """The text each class is embedded from: the eval config's prompt, else the name with
    spaces. The same rule as evaluate_detector.py --zero-shot, so the start matches the
    measured baseline."""
    prompts = eval_cfg.get("prompts", {})
    return [prompts.get(n, n.replace("_", " ")) for n in names]


def build(model_yaml: str, weights: str, names: list[str], texts: list[str], out: Path) -> None:
    from ultralytics import YOLOE

    model = YOLOE(model_yaml).load(weights)
    model.set_classes(names, model.get_text_pe(texts))
    model.model.eval()  # the head folds its embeddings in only outside training mode
    model.model.model[-1].fuse(model.model.pe)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(out))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Starting weights for a YOLOE fine-tune")
    parser.add_argument("--config", type=Path, required=True, help="training/configs/<run>.yaml")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    start = yaml.safe_load(args.config.read_text(encoding="utf-8"))["start"]
    names = yaml.safe_load(CLASSES.read_text(encoding="utf-8"))["names"]
    eval_cfg = yaml.safe_load((ROOT / start["prompts"]).read_text(encoding="utf-8"))
    texts = class_prompts(names, eval_cfg)
    build(start["model"], start["weights"], names, texts, args.out)
    for name, text in zip(names, texts, strict=True):
        print(f"{name:15} <- {text!r}")
    print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
