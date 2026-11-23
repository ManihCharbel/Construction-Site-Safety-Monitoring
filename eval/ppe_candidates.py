"""S2-1: score the PPE candidates on worker crops from Construction-PPE (doc 4.3, O8).

Each worker is a `Person` box from the dataset's hand labels, and its truth comes from the same
labels: a `helmet` or `no_helmet` box centred inside the worker's box gives the helmet state, a
`vest` or `none` (no vest) box the vest state. A worker with neither, or both, has no truth for
that item and is not scored on it. PPE models are never trained here (D9) and none of the
candidates was trained on Construction-PPE, so every split can be scored; only photos kept by
the cleaning are used (prepare_construction_ppe.py's manifest), with no rotated copies or
near-duplicates (rule 5). Workers shorter than quality_gate.min_box_height_px are skipped, as
the node's gate would skip them.

Crops are cut as the node cuts them and judged by the node's rule (edge_camera/ppe.py), with the
thresholds in configs/default.yaml, at ppe.crop_size. Per candidate and item: precision, recall
and F1 on "not wearing", and the share of workers left as can't tell. Can't tell is a miss but
never a false alarm. A candidate with no "no vest" class is scored both ways: a missing vest as
can't tell, and as not wearing (ppe.missing_vest_means_not_wearing).

    python eval/ppe_candidates.py \
        --dataset data/datasets/raw/construction_ppe/construction-ppe.zip \
        --manifest data/datasets/clean/construction_ppe/manifest.csv \
        --out data/results/ppe/candidates_construction_ppe.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from edge_camera.config import load_config  # noqa: E402
from edge_camera.ppe import PPEBox, crop_region, decide, item_names  # noqa: E402
from edge_camera.schema import Box, PPEState  # noqa: E402

# Construction-PPE's own class names for each truth.
PERSON = "Person"
TRUTH = {"helmet": ("helmet", "no_helmet"), "vest": ("vest", "none")}
# Boxes below this never reach the rule's own min_box_confidence anyway.
PREDICT_CONFIDENCE = 0.1


@dataclass(frozen=True, slots=True)
class Worker:
    image: str
    split: str
    box: Box
    helmet: PPEState | None
    vest: PPEState | None


def workers_in(
    rows: list[tuple[str, Box]], image: str, split: str, min_height: float
) -> tuple[list[Worker], int]:
    """Workers of one photo from its labels, and how many were too short for the gate.

    Each PPE box belongs to the smallest person box that contains its centre.
    """
    people = [box for name, box in rows if name == PERSON]
    found: list[set[str]] = [set() for _ in people]
    for name, box in rows:
        if name == PERSON or not any(name in pair for pair in TRUTH.values()):
            continue
        cx, cy = (box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2
        inside = [i for i, p in enumerate(people) if p.x1 <= cx <= p.x2 and p.y1 <= cy <= p.y2]
        if inside:
            found[min(inside, key=lambda i: people[i].width * people[i].height)].add(name)
    workers, short = [], 0
    for box, names in zip(people, found, strict=True):
        if box.height < min_height:
            short += 1
            continue
        truth = {}
        for item, (worn, missing) in TRUTH.items():
            if (worn in names) == (missing in names):
                truth[item] = None
            else:
                truth[item] = PPEState.WEARING if worn in names else PPEState.NOT_WEARING
        workers.append(Worker(image, split, box, truth["helmet"], truth["vest"]))
    return workers, short


def score(pairs: list[tuple[PPEState | None, PPEState]]) -> dict[str, Any]:
    """Precision, recall and F1 on not wearing, from (truth, predicted) pairs."""
    pairs = [(t, p) for t, p in pairs if t is not None]
    not_wearing = sum(t is PPEState.NOT_WEARING for t, _ in pairs)
    tp = sum(t is PPEState.NOT_WEARING and p is PPEState.NOT_WEARING for t, p in pairs)
    fp = sum(t is PPEState.WEARING and p is PPEState.NOT_WEARING for t, p in pairs)
    cant_tell = sum(p is PPEState.CANT_TELL for _, p in pairs)
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / not_wearing if not_wearing else None
    f1 = 2 * precision * recall / (precision + recall) if precision and recall else 0.0
    wearing = len(pairs) - not_wearing
    return {
        "workers": len(pairs),
        "not_wearing": not_wearing,
        "true_alarms": tp,
        "false_alarms": fp,
        "missed": not_wearing - tp,
        "cant_tell": cant_tell,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "cant_tell_share": cant_tell / len(pairs) if pairs else None,
        "wearing_confirmed": (
            sum(t is PPEState.WEARING and p is PPEState.WEARING for t, p in pairs) / wearing
            if wearing
            else None
        ),
    }


def read_workers(
    dataset: Path, manifest: Path, min_height: float
) -> tuple[list[Worker], int, zipfile.ZipFile]:
    archive = zipfile.ZipFile(dataset)
    names = yaml.safe_load(archive.read("data.yaml"))["names"]
    kept = [r for r in csv.DictReader(manifest.open(encoding="utf-8")) if r["status"] == "kept"]
    workers, short = [], 0
    for row in kept:
        image = row["image"]
        width, height = int(row["width"]), int(row["height"])
        label = "labels/" + image.removeprefix("images/").rsplit(".", 1)[0] + ".txt"
        rows = []
        for line in archive.read(label).decode("utf-8").splitlines():
            if not line.strip():
                continue
            cls, cx, cy, w, h = line.split()[:5]
            cx, cy, w, h = (float(v) for v in (cx, cy, w, h))
            x1, y1 = max(0.0, (cx - w / 2) * width), max(0.0, (cy - h / 2) * height)
            x2, y2 = min(width, (cx + w / 2) * width), min(height, (cy + h / 2) * height)
            if x2 > x1 and y2 > y1:
                rows.append((names[int(cls)], Box(x1, y1, x2, y2)))
        found, n_short = workers_in(rows, image, row["final_split"], min_height)
        workers += found
        short += n_short
    return workers, short, archive


def predict(
    model: Any, crops: list[np.ndarray], size: int, items: dict[int, str]
) -> list[list[PPEBox]]:
    results = model.predict(crops, imgsz=size, conf=PREDICT_CONFIDENCE, device="cpu", verbose=False)
    out = []
    for r in results:
        boxes = []
        for xyxy, conf, cls in zip(
            r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist(), strict=True
        ):
            if int(cls) in items and xyxy[2] > xyxy[0] and xyxy[3] > xyxy[1]:
                box = Box(*(max(0.0, v) for v in xyxy))
                boxes.append(PPEBox(items[int(cls)], box, float(conf)))
        out.append(boxes)
    return out


def run(args: argparse.Namespace) -> dict[str, Any]:
    from ultralytics import YOLO

    cfg = load_config(args.config)
    ppe = cfg["ppe"]
    candidates = yaml.safe_load(args.candidates.read_text(encoding="utf-8"))["candidates"]
    if args.only:
        candidates = {k: v for k, v in candidates.items() if k in args.only}
    workers, short, archive = read_workers(
        args.dataset, args.manifest, cfg["quality_gate"]["min_box_height_px"]
    )
    sizes = {
        r["image"]: (int(r["width"]), int(r["height"]))
        for r in csv.DictReader(args.manifest.open(encoding="utf-8"))
    }
    models = {}
    for name, c in candidates.items():
        model = YOLO(str(args.weights_root / c["weights"]))
        names = [model.names[i] for i in range(len(model.names))]
        models[name] = (model, item_names(names, c["classes"]), c["classes"])
    variants: dict[str, dict[str, bool]] = {}
    for name, (_, _, classes) in models.items():
        settings = [ppe["missing_vest_means_not_wearing"]]
        if "vest" in classes and "no_vest" not in classes and "person" in classes:
            settings = [False, True]
        variants[name] = {f"{name}|{s}": s for s in settings}
    predicted: dict[str, list[tuple[PPEState, PPEState]]] = {
        k: [] for v in variants.values() for k in v
    }
    by_image: dict[str, list[Worker]] = {}
    for w in workers:
        by_image.setdefault(w.image, []).append(w)
    order = [w for image in by_image for w in by_image[image]]
    for n, (image, group) in enumerate(by_image.items()):
        frame = cv2.imdecode(np.frombuffer(archive.read(image), np.uint8), cv2.IMREAD_COLOR)
        height, width = frame.shape[:2]
        if (width, height) != sizes[image]:
            raise ValueError(f"{image} is {width}x{height}, the manifest says {sizes[image]}")
        crops, local = [], []
        for w in group:
            r = crop_region(w.box, ppe["crop_padding"], width, height)
            x1, y1, x2, y2 = int(r.x1), int(r.y1), int(np.ceil(r.x2)), int(np.ceil(r.y2))
            crops.append(frame[y1:y2, x1:x2])
            local.append(Box(w.box.x1 - x1, w.box.y1 - y1, w.box.x2 - x1, w.box.y2 - y1))
        for name, (model, items, _) in models.items():
            for boxes, worker in zip(
                predict(model, crops, ppe["crop_size"], items), local, strict=True
            ):
                for key, missing_vest in variants[name].items():
                    rule = {**ppe, "missing_vest_means_not_wearing": missing_vest}
                    predicted[key].append(decide(boxes, worker, rule))
        if (n + 1) % 100 == 0:
            print(f"{n + 1}/{len(by_image)} photos", file=sys.stderr)
    groups = {"test": lambda w: w.split == "test", "all": lambda w: True}
    rows = []
    for name, c in candidates.items():
        for i, (key, missing_vest) in enumerate(variants[name].items()):
            # The vest setting does not change helmets, so helmets are reported once.
            items = [x for x in ("helmet", "vest")[min(i, 1) :] if x in c["classes"]]
            for group, keep in groups.items():
                chosen = [(w, p) for w, p in zip(order, predicted[key], strict=True) if keep(w)]
                for item in items:
                    pairs = [(getattr(w, item), p[0 if item == "helmet" else 1]) for w, p in chosen]
                    rows.append(
                        {
                            "candidate": name,
                            "item": item,
                            "missing_vest_means_not_wearing": missing_vest
                            if item == "vest"
                            else None,
                            "group": group,
                            **score(pairs),
                        }
                    )
    return {
        "dataset": "Construction-PPE (Ultralytics), photos kept by the cleaning",
        "workers": len(workers),
        "workers_too_short_for_gate": short,
        "settings": {**ppe, "min_box_height_px": cfg["quality_gate"]["min_box_height_px"]},
        "candidates": {
            k: {f: v[f] for f in ("source", "weights", "licence")} for k, v in candidates.items()
        },
        "rows": rows,
    }


def table(result: dict[str, Any], group: str) -> str:
    def pct(v: float | None) -> str:
        return "n/a" if v is None else f"{100 * v:.0f}%"

    head = ["Candidate", "Item", "Workers (not wearing)", "Precision", "Recall", "F1"]
    head += ["Can't tell", "Wearing confirmed"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in result["rows"]:
        if r["group"] != group:
            continue
        item = r["item"] + (
            ", missing = not wearing" if r["missing_vest_means_not_wearing"] else ""
        )
        cells = [r["candidate"], item, f"{r['workers']} ({r['not_wearing']})"]
        cells += [pct(r["precision"]), pct(r["recall"]), f"{r['f1']:.2f}"]
        cells += [pct(r["cant_tell_share"]), pct(r["wearing_confirmed"])]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--dataset", type=Path, required=True, help="construction-ppe.zip as published"
    )
    parser.add_argument("--manifest", type=Path, required=True, help="manifest.csv of the cleaning")
    parser.add_argument("--candidates", type=Path, default=ROOT / "eval/ppe_candidates.yaml")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument("--weights-root", type=Path, default=ROOT, help="folder holding weights/")
    parser.add_argument("--only", nargs="*", help="score only these candidates")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    result = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"{result['workers']} workers scored, "
        f"{result['workers_too_short_for_gate']} too short for the gate"
    )
    for group in ("test", "all"):
        print(f"\n{group}\n{table(result, group)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
