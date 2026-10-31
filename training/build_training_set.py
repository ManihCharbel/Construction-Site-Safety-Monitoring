"""Merge datasets and their pseudo-labelled label trees into one YOLO training set (S1-4).

Each source is given as name=IMAGES_ROOT,LABELS_ROOT, where IMAGES_ROOT holds
<split>/images/ and LABELS_ROOT holds <split>/labels/ with label files already in the
training set's class ids. Splits are mapped per source in training/configs/training_set.yaml.
File names are prefixed with the source name so two sources cannot collide. Polygon lines are
written as their bounding boxes, so every label file holds boxes only.

With `oversample` in the config, every image of the train split that shows its class is added
`extra_copies` more times, as hard links named <stem>__copy<n>, so training sees people as often
as machines. The valid split is never repeated: its scores must count each image once.

    python training/build_training_set.py --config training/configs/training_set.yaml \
        --source cs_detection=/content/data/cs_clean,/content/labels/cs_full \
        --source construction_workers=/content/data/workers,/content/labels/workers_full \
        --out /content/data/train_set
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.pseudo_label import box_line  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def place(src: Path, dst: Path) -> None:
    """Hard link where the file system allows it (no extra disk), else copy."""
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def add_source(
    name: str,
    images_root: Path,
    labels_root: Path,
    spec: dict,
    out: Path,
    nc: int,
    counts: dict,
    repeat: tuple[int, int] | None = None,
) -> None:
    """`repeat` is (class id, extra copies): train images showing that class are repeated."""
    for src_split, dst_split in spec["splits"].items():
        img_dir = images_root / src_split / "images"
        if not img_dir.exists():
            continue
        (out / dst_split / "images").mkdir(parents=True, exist_ok=True)
        (out / dst_split / "labels").mkdir(parents=True, exist_ok=True)
        for img in sorted(img_dir.iterdir()):
            if img.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            lab = labels_root / src_split / "labels" / f"{img.stem}.txt"
            lines = (
                [box_line(x) for x in lab.read_text(encoding="utf-8").splitlines() if x.split()]
                if lab.exists()
                else []
            )
            if not lines and spec.get("drop_empty", False):
                counts["dropped_empty"][name] += 1
                continue
            for x in lines:
                c = int(x.split()[0])
                if not 0 <= c < nc:
                    raise ValueError(f"{lab}: class {c} outside the {nc} training classes")
                counts["boxes"][(dst_split, c)] += 1
            stem = f"{name}__{img.stem}"
            text = "\n".join(lines) + ("\n" if lines else "")
            copies = 0
            if (
                repeat
                and dst_split == "train"
                and any(int(x.split()[0]) == repeat[0] for x in lines)
            ):
                copies = repeat[1]
            for k in range(copies + 1):
                out_stem = stem if k == 0 else f"{stem}__copy{k}"
                place(img, out / dst_split / "images" / f"{out_stem}{img.suffix}")
                (out / dst_split / "labels" / f"{out_stem}.txt").write_text(text, encoding="utf-8")
            counts["images"][(dst_split, name)] += 1
            if copies:
                counts["copies"][name] += copies


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Merge pseudo-labelled datasets into one set")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--source", action="append", required=True, help="name=IMAGES,LABELS")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    names = cfg["names"]
    if args.out.exists():
        shutil.rmtree(args.out)
    over = cfg.get("oversample")
    repeat = (names.index(over["class"]), over["extra_copies"]) if over else None
    counts = {
        "images": Counter(),
        "boxes": Counter(),
        "dropped_empty": Counter(),
        "copies": Counter(),
    }
    for spec_text in args.source:
        name, roots = spec_text.split("=", 1)
        images_root, labels_root = (Path(p) for p in roots.split(","))
        add_source(
            name,
            images_root,
            labels_root,
            cfg["sources"][name],
            args.out,
            len(names),
            counts,
            repeat,
        )
    splits = sorted({s for s, _ in counts["images"]})
    data = {"path": ".", "names": names, "nc": len(names)} | {
        ("val" if s == "valid" else s): f"{s}/images" for s in splits
    }
    (args.out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    summary = {
        "images": {f"{s}/{n}": v for (s, n), v in sorted(counts["images"].items())},
        "boxes": {
            s: {names[c]: counts["boxes"][(s, c)] for c in range(len(names))} for s in splits
        },
        "dropped_empty": dict(counts["dropped_empty"]),
        # images and boxes above count each image once; these are the repeats on top, in train
        "extra_copies": dict(counts["copies"]),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
