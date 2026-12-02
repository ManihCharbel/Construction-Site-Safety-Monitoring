"""Add person boxes to CS_Detection by pseudo-labelling (S1-1, doc 4.2).

CS_Detection labels machines but not people. Training on it as-is would teach the
detector that workers are background, so a large COCO YOLO runs over every image and its
person boxes are added:

- the image is read at `pseudo_label.input_size`, larger than the detector's, so crouching,
  half-hidden and far workers are found;
- boxes at or above `pseudo_label.keep_confidence` are kept as a new person class;
- boxes mostly inside a labelled machine box are dropped, since they are operators in
  the cab (`pseudo_label.operator_inside_fraction`);
- boxes inside `pseudo_label.review_range` are not kept but listed for hand review (S1-2).

A dataset that already labels some people (Construction-PPE, whose Person boxes miss some
workers) is run with `--person-class`: its existing boxes of that class are people already
labelled, a candidate overlapping one by `pseudo_label.existing_person_iou` or more is not
added again, and the added boxes use that class id.

Original label files are never changed. The output is a copy of the label tree with the
person lines appended, plus a review list and stats for docs/01-training-data.md.

Runs in Colab or Kaggle (needs `ultralytics`, a GPU helps):

    python training/pseudo_label.py \
        --data /content/drive/MyDrive/<shared>/datasets/raw/cs_detection \
        --out /content/drive/MyDrive/<shared>/datasets/labels/cs_detection_pseudo
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from edge_camera.config import load_config  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True, slots=True)
class NormBox:
    """Box in normalised image coordinates (0 to 1), as YOLO label files store them."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    @classmethod
    def from_yolo(cls, cx: float, cy: float, w: float, h: float) -> NormBox:
        return cls(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)

    @classmethod
    def from_label(cls, values: list[float]) -> NormBox:
        """The numbers after the class on a label line: `cx cy w h`, or a polygon
        `x1 y1 x2 y2 ...` (Roboflow's segmentation export), which becomes its bounding box."""
        if len(values) == 4:
            return cls.from_yolo(*values)
        if len(values) < 6 or len(values) % 2:
            raise ValueError(f"neither a box nor a polygon: {values}")
        xs, ys = values[0::2], values[1::2]
        return cls(min(xs), min(ys), max(xs), max(ys))

    def to_yolo(self) -> tuple[float, float, float, float]:
        return (
            (self.x1 + self.x2) / 2,
            (self.y1 + self.y2) / 2,
            self.x2 - self.x1,
            self.y2 - self.y1,
        )


def box_line(line: str) -> str:
    """A label line as `class cx cy w h`. Polygon lines become their bounding box: Ultralytics
    reads a file with any polygon in it as all polygons, which garbles its box lines."""
    cls, *values = line.split()
    if len(values) == 4:
        return " ".join([cls, *values])
    box = NormBox.from_label([float(v) for v in values])
    return f"{cls} " + " ".join(f"{v:.6f}" for v in box.to_yolo())


@dataclass(frozen=True, slots=True)
class Candidate:
    box: NormBox
    confidence: float


@dataclass(slots=True)
class Decision:
    kept: list[Candidate] = field(default_factory=list)
    operators: list[Candidate] = field(default_factory=list)
    review: list[Candidate] = field(default_factory=list)
    already_labelled: list[Candidate] = field(default_factory=list)


@dataclass(slots=True)
class Stats:
    images: int = 0
    images_with_person: int = 0
    persons_added: int = 0
    already_labelled: int = 0
    operators_dropped: int = 0
    review_boxes: int = 0
    review_images: int = 0
    missing_label_files: int = 0


def inside_fraction(inner: NormBox, outer: NormBox) -> float:
    """Share of `inner`'s area that lies inside `outer`. Area ratios do not change when
    x and y are scaled, so normalised coordinates give the same answer as pixels."""
    if inner.area == 0:
        return 0.0
    ix = max(0.0, min(inner.x2, outer.x2) - max(inner.x1, outer.x1))
    iy = max(0.0, min(inner.y2, outer.y2) - max(inner.y1, outer.y1))
    return ix * iy / inner.area


def iou(a: NormBox, b: NormBox) -> float:
    ix = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    iy = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = ix * iy
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def decide(
    candidates: list[Candidate],
    machines: list[NormBox],
    keep_confidence: float,
    review_range: tuple[float, float],
    operator_inside_fraction: float,
    people: list[NormBox] | None = None,
    existing_person_iou: float = 1.0,
) -> Decision:
    """Sort one image's person candidates into kept, operator and review lists. A
    candidate on a person already labelled (`people`) is set aside, whatever its score."""
    low, high = review_range
    out = Decision()
    for cand in candidates:
        if any(iou(cand.box, p) >= existing_person_iou for p in people or []):
            out.already_labelled.append(cand)
        elif any(inside_fraction(cand.box, m) >= operator_inside_fraction for m in machines):
            # An operator inside a machine is never a worker on foot, whatever the score.
            if cand.confidence >= low:
                out.operators.append(cand)
        elif cand.confidence >= keep_confidence:
            out.kept.append(cand)
        elif low <= cand.confidence < high:
            out.review.append(cand)
    return out


def read_labels(path: Path) -> list[tuple[int, NormBox]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            raise ValueError(f"{path}: expected 'class cx cy w h', got {line!r}")
        cls, *xywh = parts
        rows.append((int(cls), NormBox.from_yolo(*(float(v) for v in xywh))))
    return rows


def person_lines(person_class: int, kept: list[Candidate]) -> list[str]:
    return [f"{person_class} " + " ".join(f"{v:.6f}" for v in c.box.to_yolo()) for c in kept]


def find_images(data: Path) -> Iterator[Path]:
    """Images under any `images` folder, as in Roboflow's YOLO export
    (train/images, valid/images, test/images) or a flat images/ folder."""
    for path in sorted(data.rglob("*")):
        if path.suffix.lower() in IMAGE_SUFFIXES and "images" in path.parts:
            yield path


def label_path_for(image: Path) -> Path:
    parts = list(image.parts)
    idx = len(parts) - 1 - parts[::-1].index("images")
    parts[idx] = "labels"
    return Path(*parts).with_suffix(".txt")


def read_class_count(data: Path) -> int:
    """Number of classes in the dataset's data.yaml; the person class is appended after
    them so original class ids stay unchanged."""
    import yaml

    cfg = yaml.safe_load((data / "data.yaml").read_text(encoding="utf-8"))
    names = cfg["names"]
    return len(names)


def run(
    data: Path,
    out: Path,
    model_name: str,
    batch: int,
    cfg: dict,
    existing_person_class: int | None = None,
) -> Stats:
    from ultralytics import YOLO

    pl = cfg["pseudo_label"]
    low, high = pl["review_range"]
    person_class = (
        read_class_count(data) if existing_person_class is None else existing_person_class
    )
    model = YOLO(model_name)
    coco_person = next(k for k, v in model.names.items() if v == "person")

    stats = Stats()
    out.mkdir(parents=True, exist_ok=True)
    review_path = out / "review.csv"
    images = list(find_images(data))
    with review_path.open("w", newline="", encoding="utf-8") as review_file:
        review = csv.writer(review_file)
        review.writerow(["image", "confidence", "cx", "cy", "w", "h"])
        for start in range(0, len(images), batch):
            chunk = images[start : start + batch]
            results = model.predict(
                [str(p) for p in chunk],
                conf=low,
                classes=[coco_person],
                imgsz=pl["input_size"],
                verbose=False,
            )
            for image, result in zip(chunk, results, strict=True):
                stats.images += 1
                src = label_path_for(image)
                if src.exists():
                    original = src.read_text(encoding="utf-8").splitlines()
                    labelled = read_labels(src)
                else:
                    stats.missing_label_files += 1
                    original, labelled = [], []
                people = [b for c, b in labelled if c == existing_person_class]
                machines = [b for c, b in labelled if c != existing_person_class]
                candidates = [
                    Candidate(NormBox(*map(float, xyxy)), float(conf))
                    for xyxy, conf in zip(
                        result.boxes.xyxyn.tolist(), result.boxes.conf.tolist(), strict=True
                    )
                ]
                decision = decide(
                    candidates,
                    machines,
                    pl["keep_confidence"],
                    (low, high),
                    pl["operator_inside_fraction"],
                    people,
                    pl["existing_person_iou"],
                )
                stats.persons_added += len(decision.kept)
                stats.already_labelled += len(decision.already_labelled)
                stats.operators_dropped += len(decision.operators)
                stats.review_boxes += len(decision.review)
                stats.images_with_person += bool(decision.kept)
                stats.review_images += bool(decision.review)
                for cand in decision.review:
                    rel = image.relative_to(data).as_posix()
                    review.writerow([rel, f"{cand.confidence:.3f}", *cand.box.to_yolo()])

                dst = out / src.relative_to(data)
                dst.parent.mkdir(parents=True, exist_ok=True)
                lines = [line for line in original if line.strip()]
                lines += person_lines(person_class, decision.kept)
                dst.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    summary = {
        "model": model_name,
        "input_size": pl["input_size"],
        "person_class_id": person_class,
        "keep_confidence": pl["keep_confidence"],
        "review_range": [low, high],
        "operator_inside_fraction": pl["operator_inside_fraction"],
        "existing_person_iou": pl["existing_person_iou"],
        **asdict(stats),
    }
    (out / "stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Add pseudo-labelled person boxes (S1-1)")
    parser.add_argument("--data", type=Path, required=True, help="dataset root (data.yaml)")
    parser.add_argument("--out", type=Path, required=True, help="where the new label tree goes")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument("--model", default="yolo26x.pt", help="large COCO-pretrained YOLO")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument(
        "--person-class",
        type=int,
        help="class id of the people the dataset already labels; added boxes use it too",
    )
    args = parser.parse_args(argv)

    data, out = args.data.resolve(), args.out.resolve()
    if out == data or data in out.parents:
        raise SystemExit("--out must be outside --data so original labels are never touched")
    stats = run(
        args.data, args.out, args.model, args.batch, load_config(args.config), args.person_class
    )
    print(json.dumps(asdict(stats), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
