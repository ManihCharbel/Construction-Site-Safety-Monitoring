"""Explore a YOLO-format dataset before training: counts, classes, image sizes, box sizes
at the detector's input size, and a grid of sample images with their boxes drawn.

Reads a dataset folder or a Roboflow zip directly (no need to unzip 5 GB). Writes
`<out>/<name>.json` (numbers for docs/01-training-data.md) and `<out>/<name>_samples.jpg`.

    python training/explore_data.py data/datasets/raw/cs_detection/CS_Detection.v2i.yolov8.zip \
        --out data/reports
    python training/explore_data.py data/datasets/raw/peru_construction --names \
        dump_truck excavator concrete_mixer_truck skid_steer tower_crane truck_crane truck person
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
import yaml

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
# COCO's size groups, applied at the detector input size: what the model actually sees.
SMALL_AREA, MEDIUM_AREA = 32**2, 96**2


@dataclass(frozen=True, slots=True)
class Item:
    image: str
    label: str | None
    split: str


class Source:
    """Uniform read access to a folder or a zip."""

    def __init__(self, path: Path):
        self.path = path
        self.zip = zipfile.ZipFile(path) if path.suffix == ".zip" else None
        if self.zip:
            self.files = [n for n in self.zip.namelist() if not n.endswith("/")]
        else:
            self.files = [p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file()]

    def read(self, name: str) -> bytes:
        if self.zip:
            return self.zip.read(name)
        return (self.path / name).read_bytes()


def pair_items(files: list[str]) -> list[Item]:
    """Pair each image with its label file: Roboflow's split/images + split/labels layout,
    or a .txt next to the image (Peru)."""
    present = set(files)
    items = []
    for name in sorted(files):
        if not name.lower().endswith(IMAGE_SUFFIXES):
            continue
        p = PurePosixPath(name)
        parts = list(p.parts)
        if "images" in parts:
            i = len(parts) - 1 - parts[::-1].index("images")
            split = parts[i - 1] if i > 0 else "all"
            parts[i] = "labels"
            label = str(PurePosixPath(*parts).with_suffix(".txt"))
        else:
            split = "all"
            label = str(p.with_suffix(".txt"))
        items.append(Item(name, label if label in present else None, split))
    return items


def parse_labels(text: str) -> list[tuple[int, float, float, float, float]]:
    """Boxes as (class, cx, cy, w, h). Segmentation exports store a polygon
    (class x1 y1 x2 y2 ...) instead of a box; its bounding box is used."""
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 5:
            c, *xywh = parts
            rows.append((int(c), *(float(v) for v in xywh)))
        elif len(parts) >= 7 and len(parts) % 2 == 1:
            xs = [float(v) for v in parts[1::2]]
            ys = [float(v) for v in parts[2::2]]
            x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
            rows.append((int(parts[0]), (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
    return rows


def size_bucket(w_px: float, h_px: float) -> str:
    area = w_px * h_px
    return "small" if area < SMALL_AREA else "medium" if area < MEDIUM_AREA else "large"


def explore(src: Source, names: list[str], input_size: int, sample: int, seed: int) -> dict:
    items = pair_items(src.files)
    rng = random.Random(seed)
    split_counts = Counter(it.split for it in items)
    missing = sum(it.label is None for it in items)
    class_boxes: Counter[int] = Counter()
    images_with_class: Counter[int] = Counter()
    boxes_per_image = []
    empty = 0
    for it in items:
        if it.label is None:
            continue
        rows = parse_labels(src.read(it.label).decode("utf-8", "replace"))
        if not rows:
            empty += 1
        boxes_per_image.append(len(rows))
        class_boxes.update(r[0] for r in rows)
        images_with_class.update({r[0] for r in rows})

    # Image sizes and pixel box sizes need the image itself, so they use a random sample.
    sampled = rng.sample(items, min(sample, len(items)))
    sizes: Counter[str] = Counter()
    heights: dict[int, list[float]] = defaultdict(list)
    buckets: dict[int, Counter[str]] = defaultdict(Counter)
    for it in sampled:
        img = cv2.imdecode(np.frombuffer(src.read(it.image), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        sizes[f"{w}x{h}"] += 1
        if it.label is None:
            continue
        scale = input_size / max(w, h)
        for c, _, _, bw, bh in parse_labels(src.read(it.label).decode("utf-8", "replace")):
            pw, ph = bw * w * scale, bh * h * scale
            heights[c].append(ph)
            buckets[c][size_bucket(pw, ph)] += 1

    def name(c: int) -> str:
        return names[c] if 0 <= c < len(names) else f"class_{c}"

    classes = {}
    for c in sorted(class_boxes):
        hs = sorted(heights.get(c, []))
        classes[name(c)] = {
            "id": c,
            "boxes": class_boxes[c],
            "images": images_with_class[c],
            f"median_height_px_at_{input_size}": round(statistics.median(hs), 1) if hs else None,
            "size_groups_in_sample": dict(buckets.get(c, {})),
        }
    return {
        "images": len(items),
        "per_split": dict(split_counts),
        "missing_label_files": missing,
        "empty_label_files": empty,
        "boxes_per_image_median": statistics.median(boxes_per_image) if boxes_per_image else 0,
        "image_sizes_in_sample": dict(sizes.most_common(8)),
        "sample_size": len(sampled),
        "input_size": input_size,
        "classes": classes,
    }


def sample_grid(src: Source, names: list[str], n: int, seed: int, tile: int = 480) -> np.ndarray:
    """A grid of random images with their boxes and class names drawn, to look at by eye."""
    items = [it for it in pair_items(src.files) if it.label]
    picks = random.Random(seed + 1).sample(items, min(n, len(items)))
    cols = 4
    rows = (len(picks) + cols - 1) // cols
    grid = np.full((rows * tile, cols * tile, 3), 30, np.uint8)
    for k, it in enumerate(picks):
        img = cv2.imdecode(np.frombuffer(src.read(it.image), np.uint8), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        for c, cx, cy, bw, bh in parse_labels(src.read(it.label).decode("utf-8", "replace")):
            p1 = (int((cx - bw / 2) * w), int((cy - bh / 2) * h))
            p2 = (int((cx + bw / 2) * w), int((cy + bh / 2) * h))
            thick = max(2, w // 400)
            cv2.rectangle(img, p1, p2, (0, 0, 255), thick)
            label = names[c] if 0 <= c < len(names) else str(c)
            cv2.putText(
                img,
                label,
                (p1[0], max(p1[1] - 4, 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                thick / 2.5,
                (0, 255, 255),
                thick,
            )
        s = tile / max(h, w)
        small = cv2.resize(img, (int(w * s), int(h * s)))
        r, col = divmod(k, cols)
        grid[r * tile : r * tile + small.shape[0], col * tile : col * tile + small.shape[1]] = small
    return grid


def read_names(src: Source) -> list[str]:
    yaml_files = [f for f in src.files if PurePosixPath(f).name == "data.yaml"]
    if not yaml_files:
        return []
    names = yaml.safe_load(src.read(min(yaml_files, key=len)))["names"]
    return list(names.values()) if isinstance(names, dict) else list(names)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Explore a YOLO-format dataset")
    parser.add_argument("dataset", type=Path, help="dataset folder or Roboflow zip")
    parser.add_argument("--out", type=Path, default=Path("data/reports"))
    parser.add_argument("--names", nargs="*", help="class names when there is no data.yaml")
    parser.add_argument("--input-size", type=int, default=640)
    parser.add_argument("--sample", type=int, default=1500)
    parser.add_argument("--grid", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    src = Source(args.dataset)
    names = args.names or read_names(src)
    stem = args.dataset.stem if args.dataset.suffix == ".zip" else args.dataset.name
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"dataset": str(args.dataset), "names": names}
    report |= explore(src, names, args.input_size, args.sample, args.seed)
    (args.out / f"{stem}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    cv2.imwrite(
        str(args.out / f"{stem}_samples.jpg"), sample_grid(src, names, args.grid, args.seed)
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
