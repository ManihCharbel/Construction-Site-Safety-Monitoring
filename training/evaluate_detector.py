"""Score a detector on a labelled test set: precision, recall, F1, mAP@0.5, mAP@0.5:0.95,
recall by object size with 95% intervals, and a confusion matrix (eval/detection_metrics.py).

The same script scores the machine teacher, the fine-tuned YOLO26n (S1-5) and the YOLOE-26n
zero-shot baseline (S1-10), so their numbers are comparable. A per-dataset config maps the
test set's class names to the model's (training/configs/eval/*.yaml).

Runs in Colab or Kaggle (needs `ultralytics`):

    python training/evaluate_detector.py --weights best.pt \
        --images <peru>/ --eval-config training/configs/eval/peru.yaml --out results/peru.json
    python training/evaluate_detector.py --weights yoloe-26n-seg.pt --zero-shot \
        --images <clean>/test/images --eval-config training/configs/eval/cs_detection.yaml \
        --out results/yoloe_cs_test.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from edge_camera.config import load_config  # noqa: E402
from eval.detection_metrics import Box, ImageBoxes, evaluate  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_images(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)


def label_for(image: Path) -> Path:
    """Roboflow layout (…/images/x.jpg -> …/labels/x.txt) or a .txt next to the image (Peru)."""
    parts = list(image.parts)
    if "images" in parts:
        i = len(parts) - 1 - parts[::-1].index("images")
        parts[i] = "labels"
        candidate = Path(*parts).with_suffix(".txt")
        if candidate.exists():
            return candidate
    return image.with_suffix(".txt")


def read_gt(
    label: Path, w: int, h: int, names: list[str], mapping: dict, model_classes: set[str]
) -> list[Box]:
    """Ground truth in pixels, renamed to the model's classes. A class mapped to `ignore`,
    or to a class the model does not have, becomes an ignore region."""
    boxes = []
    if not label.exists():
        return boxes
    for line in label.read_text(encoding="utf-8").splitlines():
        v = line.split()
        if len(v) != 5:
            continue
        c, cx, cy, bw, bh = int(v[0]), *map(float, v[1:])
        target = mapping.get(names[c], "ignore")
        if target == "drop":
            continue
        ignore = target == "ignore" or target not in model_classes
        boxes.append(
            Box(
                target if not ignore else names[c],
                (cx - bw / 2) * w,
                (cy - bh / 2) * h,
                (cx + bw / 2) * w,
                (cy + bh / 2) * h,
                ignore=ignore,
            )
        )
    return boxes


def prediction_names(
    raw: list[str], rename: dict[str, str] | None, not_labelled: set[str]
) -> tuple[list[str | None], list[str]]:
    """Our name for each model class id (None: its predictions are dropped), and the classes
    scored. A stock COCO model is renamed with a map and its other classes dropped. A class
    the test set does not label (people in CS_Detection) cannot be scored there: its
    predictions would all count as false alarms, so they are dropped too."""
    rename = rename if rename is not None else {n: n for n in raw}
    names = [rename.get(n) for n in raw]
    names = [n if n not in not_labelled else None for n in names]
    return names, list(dict.fromkeys(n for n in names if n))


def load_model(weights: str, zero_shot: bool, prompts: dict[str, str]):
    """Ultralytics model and its class names in our naming. A zero-shot YOLOE model gets our
    classes as text prompts (S1-10)."""
    if zero_shot:
        from ultralytics import YOLOE

        model = YOLOE(weights)
        ours = list(prompts)
        texts = [prompts[c] for c in ours]
        model.set_classes(texts, model.get_text_pe(texts))
        return model, ours
    from ultralytics import YOLO

    model = YOLO(weights)
    return model, [model.names[k] for k in sorted(model.names)]


def to_markdown(name: str, r: dict) -> str:
    o = r["overall"]

    def f(x):
        return "n/a" if x is None else f"{x:.3f}"

    def row(*cells) -> str:
        return "| " + " | ".join(str(c) for c in cells) + " |"

    lo, hi = o["recall_95ci"]
    lines = [
        f"### {name}",
        "",
        f"Operating confidence {r['operating_confidence']}, IoU 0.5 for precision, recall and F1.",
        "",
        row(
            "Precision",
            "Recall (95% interval)",
            "F1",
            "mAP@0.5",
            "mAP@0.5:0.95",
            "Boxes",
            "TP",
            "FP",
            "FN",
        ),
        row(*["---"] * 9),
        row(
            f(o["precision"]),
            f"{f(o['recall'])} ({f(lo)} to {f(hi)})",
            f(o["f1"]),
            f(o["map50"]),
            f(o["map50_95"]),
            o["gt_boxes"],
            o["tp"],
            o["fp"],
            o["fn"],
        ),
        "",
        row("Size (at detector input)", "Recall", "95% interval", "Boxes"),
        row(*["---"] * 4),
    ]
    for s, v in o["recall_by_size"].items():
        ci = v["recall_95ci"]
        lines.append(row(s, f(v["recall"]), f"{f(ci[0])} to {f(ci[1])}", v["gt"]))
    lines += [
        "",
        row(
            "Class",
            "Boxes",
            "Precision",
            "Recall",
            "F1",
            "AP@0.5",
            "AP@0.5:0.95",
            "FP",
            "Recall small / medium / large",
        ),
        row(*["---"] * 9),
    ]
    for c, v in r["per_class"].items():
        if v["gt"] == 0 and v["fp"] == 0:
            continue
        sz = " / ".join(f(v["recall_by_size"][s]) for s in ("small", "medium", "large"))
        lines.append(
            f"| {c} | {v['gt']} | {f(v['precision'])} | {f(v['recall'])} | {f(v['f1'])} "
            f"| {f(v['ap50'])} | {f(v['ap50_95'])} | {v['fp']} | {sz} |"
        )
    confusions = sorted(
        ((k, n) for k, n in r["confusion"].items() if k.split(" -> ")[0] != k.split(" -> ")[1]),
        key=lambda x: -x[1],
    )[:12]
    lines += ["", "Most common mistakes (true class -> predicted class):", ""]
    lines += [f"- {k}: {n}" for k, n in confusions]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score a detector on a labelled test set")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--images", type=Path, required=True, help="folder searched for images")
    parser.add_argument("--eval-config", type=Path, required=True)
    parser.add_argument(
        "--out", type=Path, required=True, help="results .json (a .md is written next to it)"
    )
    parser.add_argument(
        "--zero-shot", action="store_true", help="YOLOE with our classes as text prompts"
    )
    parser.add_argument(
        "--pred-map",
        type=Path,
        help="yaml renaming the model's classes to ours (e.g. stock COCO); unlisted ones dropped",
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument(
        "--conf", type=float, help="operating confidence (default: detector.confidence)"
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    ecfg = yaml.safe_load(args.eval_config.read_text(encoding="utf-8"))
    conf = (
        args.conf if args.conf is not None else load_config(args.config)["detector"]["confidence"]
    )
    prompts = {c: c.replace("_", " ") for c in ecfg["model_classes"]} | ecfg.get("prompts", {})
    model, raw_names = load_model(args.weights, args.zero_shot, prompts)
    rename = yaml.safe_load(args.pred_map.read_text(encoding="utf-8")) if args.pred_map else None
    model_names, classes = prediction_names(raw_names, rename, set(ecfg.get("not_labelled", [])))
    names, mapping = ecfg["dataset_names"], ecfg["map"]
    model_classes = set(classes)

    images = find_images(args.images)
    if not images:
        raise SystemExit(f"no images under {args.images}")
    scored: list[ImageBoxes] = []
    for start in range(0, len(images), args.batch):
        chunk = images[start : start + args.batch]
        results = model.predict(
            [str(p) for p in chunk],
            conf=0.001,
            imgsz=args.imgsz,
            max_det=300,
            verbose=False,
            device=args.device,
        )
        for path, res in zip(chunk, results, strict=True):
            h, w = res.orig_shape
            pred = [
                Box(model_names[int(c)], *map(float, xyxy), conf=float(s))
                for xyxy, c, s in zip(
                    res.boxes.xyxy.tolist(),
                    res.boxes.cls.tolist(),
                    res.boxes.conf.tolist(),
                    strict=True,
                )
                if model_names[int(c)]
            ]
            gt = read_gt(label_for(path), w, h, names, mapping, model_classes)
            scored.append(ImageBoxes(gt, pred, scale=args.imgsz / max(w, h)))
        print(f"{min(start + args.batch, len(images))}/{len(images)}", flush=True)

    result = evaluate(scored, classes, conf)
    result |= {
        "weights": args.weights,
        "zero_shot": args.zero_shot,
        "pred_map": args.pred_map.name if args.pred_map else None,
        "images": len(images),
        "test_set": str(args.images),
        "eval_config": args.eval_config.name,
        "imgsz": args.imgsz,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    md = to_markdown(f"{Path(args.weights).name} on {ecfg['name']}", result)
    args.out.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
