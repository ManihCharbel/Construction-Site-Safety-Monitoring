"""Add machine boxes from the trained teacher (training/train_detector.py) to a dataset.

Two jobs, one rule:
- Construction_workers labels workers but no machines, so every machine in it would be
  learned as background; the teacher adds them.
- CS_Detection misses some machines, mostly background trucks (about 1 image in 16 in the
  hand audit); the teacher fills them in.

A teacher box is added when its confidence is at least `pseudo_label_machines.keep_confidence`
and it does not overlap an existing box by `existing_box_iou` or more (that machine is
already labelled). Boxes in `review_range` are not added but listed for hand review (S1-2).
Original label files are never changed: the output is a copy of the label tree with the
added lines, existing classes optionally renumbered (`--remap`) into the training set's
class list, plus a review list and stats.

Runs in Colab or Kaggle (needs `ultralytics`):

    python training/pseudo_label_machines.py --data <Construction_workers> \
        --teacher <weights/teacher/run/weights/best.pt> --remap 0:11 --out <labels_out>
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from edge_camera.config import load_config  # noqa: E402
from training.pseudo_label import NormBox, find_images, label_path_for  # noqa: E402


@dataclass(frozen=True, slots=True)
class Machine:
    cls: int
    box: NormBox
    confidence: float


@dataclass(slots=True)
class Stats:
    images: int = 0
    images_with_added: int = 0
    machines_added: int = 0
    already_labelled: int = 0
    review_boxes: int = 0
    review_images: int = 0
    missing_label_files: int = 0


def iou(a: NormBox, b: NormBox) -> float:
    ix = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    iy = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = ix * iy
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def decide(
    candidates: list[Machine],
    existing: list[NormBox],
    keep_confidence: float,
    review_range: tuple[float, float],
    existing_box_iou: float,
) -> tuple[list[Machine], list[Machine], int]:
    """Sort one image's teacher boxes into added and review lists. Returns (added, review,
    number skipped because the machine is already labelled)."""
    low, _ = review_range
    added, review, skipped = [], [], 0
    for cand in sorted(candidates, key=lambda m: -m.confidence):
        taken = existing + [m.box for m in added]
        if any(iou(cand.box, e) >= existing_box_iou for e in taken):
            skipped += cand.confidence >= keep_confidence
            continue
        if cand.confidence >= keep_confidence:
            added.append(cand)
        elif cand.confidence >= low:
            review.append(cand)
    return added, review, skipped


def parse_remap(text: str | None) -> dict[int, int]:
    """'0:11,1:12' -> {0: 11, 1: 12}: renumber existing classes into the training set's list."""
    if not text:
        return {}
    return {int(a): int(b) for a, b in (pair.split(":") for pair in text.split(","))}


def remap_lines(lines: list[str], remap: dict[int, int]) -> list[str]:
    out = []
    for line in lines:
        parts = line.split()
        if not parts:
            continue
        cls = int(parts[0])
        out.append(" ".join([str(remap.get(cls, cls)), *parts[1:]]))
    return out


def machine_lines(added: list[Machine]) -> list[str]:
    return [f"{m.cls} " + " ".join(f"{v:.6f}" for v in m.box.to_yolo()) for m in added]


def run(
    data: Path,
    labels: Path | None,
    out: Path,
    teacher: str,
    remap: dict[int, int],
    batch: int,
    imgsz: int,
    cfg: dict,
) -> Stats:
    from ultralytics import YOLO

    pl = cfg["pseudo_label_machines"]
    low, high = pl["review_range"]
    model = YOLO(teacher)
    stats = Stats()
    out.mkdir(parents=True, exist_ok=True)
    images = list(find_images(data))
    with (out / "review.csv").open("w", newline="", encoding="utf-8") as review_file:
        review_csv = csv.writer(review_file)
        review_csv.writerow(["image", "class", "name", "confidence", "cx", "cy", "w", "h"])
        for start in range(0, len(images), batch):
            chunk = images[start : start + batch]
            results = model.predict([str(p) for p in chunk], conf=low, imgsz=imgsz, verbose=False)
            for image, result in zip(chunk, results, strict=True):
                stats.images += 1
                rel = label_path_for(image).relative_to(data)
                src = (labels / rel) if labels else (data / rel)
                if src.exists():
                    original = remap_lines(src.read_text(encoding="utf-8").splitlines(), remap)
                else:
                    stats.missing_label_files += 1
                    original = []
                existing = [NormBox.from_yolo(*map(float, x.split()[1:5])) for x in original]
                candidates = [
                    Machine(int(c), NormBox(*map(float, xyxy)), float(s))
                    for xyxy, c, s in zip(
                        result.boxes.xyxyn.tolist(),
                        result.boxes.cls.tolist(),
                        result.boxes.conf.tolist(),
                        strict=True,
                    )
                ]
                added, review, skipped = decide(
                    candidates, existing, pl["keep_confidence"], (low, high), pl["existing_box_iou"]
                )
                stats.machines_added += len(added)
                stats.images_with_added += bool(added)
                stats.already_labelled += skipped
                stats.review_boxes += len(review)
                stats.review_images += bool(review)
                for m in review:
                    review_csv.writerow(
                        [
                            image.relative_to(data).as_posix(),
                            m.cls,
                            model.names[m.cls],
                            f"{m.confidence:.3f}",
                            *m.box.to_yolo(),
                        ]
                    )
                dst = out / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                lines = original + machine_lines(added)
                dst.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    summary = {
        "teacher": teacher,
        "remap": {str(k): v for k, v in remap.items()},
        **pl,
        **asdict(stats),
    }
    (out / "stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Add teacher machine boxes to a dataset")
    parser.add_argument("--data", type=Path, required=True, help="dataset root (images/ folders)")
    parser.add_argument("--labels", type=Path, help="label tree to start from (default: --data's)")
    parser.add_argument("--teacher", required=True, help="teacher best.pt")
    parser.add_argument("--remap", help="renumber existing classes, e.g. 0:11")
    parser.add_argument("--out", type=Path, required=True, help="where the new label tree goes")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args(argv)

    data, out = args.data.resolve(), args.out.resolve()
    if out == data or data in out.parents:
        raise SystemExit("--out must be outside --data so original labels are never touched")
    stats = run(
        args.data,
        args.labels,
        args.out,
        args.teacher,
        parse_remap(args.remap),
        args.batch,
        args.imgsz,
        load_config(args.config),
    )
    print(json.dumps(asdict(stats), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
