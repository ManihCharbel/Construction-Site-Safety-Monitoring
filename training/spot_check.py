"""Check the pseudo-labelled training set by eye (S1-2).

`sample` draws every box on a fixed random sample of training images, spread evenly over the
source datasets, and writes an offline HTML page plus a sheet to fill in. For each image the
reviewer writes, for people and for machines apart, how many have no box (`*_missed`) and how
many boxes are wrong (`*_invented`). A box with the wrong class counts as invented for the
class drawn and missed for the true one. `score` turns the filled sheet into miss and invent
rates per source, for people, machines and both. Above `pseudo_label.spot_check_max_rate` the
pseudo-label thresholds are changed, the set rebuilt and the change recorded. Sheets from
before the split (one `missed` and one `invented` column) still score, as both together.

Runs on a laptop, no GPU:

    python training/spot_check.py sample --set train_set_v1.zip --out data/spot_check
    python training/spot_check.py score --sheet data/spot_check/spot_check.csv
"""

from __future__ import annotations

import argparse
import csv
import html
import random
import shutil
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from edge_camera.config import load_config  # noqa: E402
from training.pseudo_label import box_line  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SHOWN = 900  # long side of each drawn image, px
PERSON = "person"
# what -> its columns: boxes drawn, objects missed, boxes wrong
GROUPS = {
    "people": ("people_boxes", "people_missed", "people_invented"),
    "machines": ("machine_boxes", "machines_missed", "machines_invented"),
}
OLD_GROUPS = {"all": ("boxes", "missed", "invented")}  # sheets from before the split
SHEET_FIELDS = ["n", "image", "source", "split", *(c for g in GROUPS.values() for c in g), "note"]
# BGR, one per class id of training/configs/training_set.yaml; person last and green
COLOURS = [
    (0, 140, 255),
    (180, 105, 255),
    (255, 255, 0),
    (0, 215, 255),
    (0, 0, 255),
    (255, 0, 255),
    (128, 128, 0),
    (255, 128, 0),
    (0, 255, 255),
    (128, 0, 255),
    (0, 128, 128),
    (60, 200, 60),
]


def source_of(image: str) -> str:
    """build_training_set.py names each file <source>__<original stem>."""
    return Path(image).name.split("__", 1)[0]


def pick(images: list[str], count: int, seed: int) -> list[str]:
    """`count` images spread evenly over the sources, the same ones on every run."""
    by_source: dict[str, list[str]] = defaultdict(list)
    for image in sorted(images):
        by_source[source_of(image)].append(image)
    rng = random.Random(seed)
    chosen = []
    for i, source in enumerate(sorted(by_source)):
        n = count // len(by_source) + (i < count % len(by_source))
        chosen += sorted(rng.sample(by_source[source], min(n, len(by_source[source]))))
    return chosen


class TrainingSet:
    """The set from build_training_set.py, as its zip or as an unzipped folder."""

    def __init__(self, path: Path) -> None:
        self.zip = zipfile.ZipFile(path) if path.suffix == ".zip" else None
        self.root = path
        if self.zip:
            self._names = {n.removeprefix("./"): n for n in self.zip.namelist()}
        else:
            self._names = {p.relative_to(path).as_posix(): p for p in path.rglob("*")}

    def read(self, rel: str) -> bytes | None:
        name = self._names.get(rel)
        if name is None:
            return None
        return self.zip.read(name) if self.zip else Path(name).read_bytes()

    def images(self) -> list[str]:
        return sorted(
            n for n in self._names if "/images/" in n and Path(n).suffix.lower() in IMAGE_SUFFIXES
        )

    def class_names(self) -> list[str]:
        return yaml.safe_load(self.read("data.yaml"))["names"]

    def boxes(self, image: str) -> list[list[float]]:
        label = str(Path(image.replace("/images/", "/labels/")).with_suffix(".txt").as_posix())
        text = (self.read(label) or b"").decode("utf-8")
        # a set built before polygons were turned into boxes still has some; show their boxes
        return [
            [int(p[0]), *map(float, p[1:])]
            for p in (box_line(line).split() for line in text.splitlines() if line.split())
        ]


def draw(img: np.ndarray, boxes: list[list[float]], names: list[str]) -> np.ndarray:
    scale = SHOWN / max(img.shape[:2])
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    for i, (c, cx, cy, bw, bh) in enumerate(boxes, start=1):
        colour = COLOURS[int(c) % len(COLOURS)]
        p0 = (int((cx - bw / 2) * w), int((cy - bh / 2) * h))
        p1 = (int((cx + bw / 2) * w), int((cy + bh / 2) * h))
        cv2.rectangle(img, p0, p1, colour, 2)
        text = f"{i} {names[int(c)] if int(c) < len(names) else c}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y = max(p0[1], th + 4)
        cv2.rectangle(img, (p0[0], y - th - 4), (p0[0] + tw + 4, y), colour, -1)
        cv2.putText(img, text, (p0[0] + 2, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return img


def sample(set_path: Path, out: Path, count: int, seed: int) -> Path:
    sheet = out / "spot_check.csv"
    if sheet.exists():
        raise SystemExit(f"{sheet} exists; move it away first so no filled-in sheet is lost")
    data = TrainingSet(set_path)
    names = data.class_names()
    shown = out / "images"
    shutil.rmtree(shown, ignore_errors=True)
    shown.mkdir(parents=True, exist_ok=True)
    rows, cards = [], []
    for n, image in enumerate(pick(data.images(), count, seed), start=1):
        boxes = data.boxes(image)
        img = cv2.imdecode(np.frombuffer(data.read(image), np.uint8), cv2.IMREAD_COLOR)
        cv2.imwrite(str(shown / f"{n:03d}.jpg"), draw(img, boxes, names))
        split = image.split("/images/")[0].rsplit("/", 1)[-1]
        people = sum(int(b[0]) < len(names) and names[int(b[0])] == PERSON for b in boxes)
        rows.append(
            {"n": n, "image": Path(image).name, "source": source_of(image), "split": split}
            | dict.fromkeys(SHEET_FIELDS[4:], "")
            | {"people_boxes": people, "machine_boxes": len(boxes) - people}
        )
        title = html.escape(f"{n}. {Path(image).name} ({split}, {len(boxes)} boxes)")
        cards.append(f'<figure><img src="images/{n:03d}.jpg"><figcaption>{title}</figcaption>')
    with sheet.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, SHEET_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    legend = " ".join(
        f'<span style="border-bottom:4px solid rgb{tuple(reversed(COLOURS[i % len(COLOURS)]))}">'
        f"{html.escape(name)}</span>"
        for i, name in enumerate(names)
    )
    page = out / "index.html"
    page.write_text(
        "<!doctype html><meta charset=utf-8><title>Training set spot check</title>"
        "<style>body{font:14px sans-serif;margin:16px}figure{display:inline-block;margin:8px;"
        "vertical-align:top}img{max-width:100%}span{margin-right:12px}</style>"
        f"<h1>Training set spot check</h1><p>{len(rows)} images, seed {seed}. For each image "
        "fill in spot_check.csv, 0 when there are none: <b>people_missed</b> and "
        "<b>machines_missed</b> = people or machines with no box; <b>people_invented</b> and "
        "<b>machines_invented</b> = person or machine boxes on nothing or with the wrong class. "
        "A wrong class counts as invented for the class drawn and missed for the true one: a "
        "machine box on a person is one machine invented and one person missed.</p>"
        f"<p>{legend}</p>" + "\n".join(cards),
        encoding="utf-8",
    )
    return page


def rates(rows: list[dict]) -> dict[str, dict[str, dict]]:
    """Source -> people, machines and all -> miss and invent rates, over the rows a reviewer
    filled in, with "all" sources too. Missed is out of the objects really there (boxes -
    invented + missed). A sheet from before the split has "all" only."""
    totals: dict = defaultdict(
        lambda: defaultdict(lambda: {"images": 0, "boxes": 0, "missed": 0, "invented": 0})
    )
    for row in rows:
        groups = GROUPS if "people_missed" in row else OLD_GROUPS
        if not all(str(row.get(c) or "").strip() for cols in groups.values() for c in cols):
            continue
        parts = {what: [int(row[c]) for c in cols] for what, cols in groups.items()}
        for what, (boxes, _, invented) in parts.items():
            if invented > boxes:
                raise SystemExit(
                    f"row {row.get('n')} ({row.get('image')}): {invented} {what} boxes wrong "
                    f"but only {boxes} drawn; a missing box is missed, not invented"
                )
        if groups is GROUPS:
            parts["all"] = [sum(x) for x in zip(*parts.values(), strict=True)]
        for source in (row["source"], "all"):
            for what, (boxes, missed, invented) in parts.items():
                t = totals[source][what]
                t["images"] += 1
                t["boxes"] += boxes
                t["missed"] += missed
                t["invented"] += invented
    for by_what in totals.values():
        for t in by_what.values():
            objects = t["boxes"] - t["invented"] + t["missed"]
            t["objects"] = objects
            t["miss_rate"] = t["missed"] / objects if objects else None
            t["invent_rate"] = t["invented"] / t["boxes"] if t["boxes"] else None
    return {source: dict(by_what) for source, by_what in totals.items()}


def score(sheet: Path, max_rate: float) -> dict[str, dict[str, dict]]:
    with sheet.open(encoding="utf-8") as f:
        result = rates(list(csv.DictReader(f)))

    def pct(x: float | None) -> str:
        return "n/a" if x is None else f"{x:.1%}"

    print("| Source | What | Images | Boxes | Missed | Invented | Miss rate | Invent rate |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for source in sorted(result, key=lambda s: (s == "all", s)):
        for what, t in result[source].items():
            print(
                f"| {source} | {what} | {t['images']} | {t['boxes']} | {t['missed']} "
                f"| {t['invented']} | {pct(t['miss_rate'])} | {pct(t['invent_rate'])} |"
            )
    over = [
        f"{source} {what} {kind}"
        for source, by_what in result.items()
        for what, t in by_what.items()
        for kind in ("miss_rate", "invent_rate")
        if t[kind] is not None and t[kind] > max_rate
    ]
    print(f"\nabove {max_rate:.0%}: {', '.join(over)}" if over else f"\nall within {max_rate:.0%}")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Spot-check the training set by eye (S1-2)")
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sample", help="draw a random sample and write the sheet to fill in")
    s.add_argument("--set", type=Path, required=True, help="train_set zip or folder")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--count", type=int, default=200)
    s.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("score", help="miss and invent rates from a filled sheet")
    c.add_argument("--sheet", type=Path, required=True)
    c.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    args = parser.parse_args(argv)

    if args.command == "sample":
        print(sample(args.set, args.out, args.count, args.seed))
    else:
        score(args.sheet, load_config(args.config)["pseudo_label"]["spot_check_max_rate"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
