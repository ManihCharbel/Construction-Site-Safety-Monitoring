"""Clean the CS_Detection Roboflow export: one good copy per photo (doc 4.2, rule 5).

The v2 export holds up to 9 copies of each training photo: the uploaded images were already
edited (darker, brighter, noisy versions), and the export added turns, mirrors and +-45
degree tilts. Training on it would break rule 5 and leak the same shot across splits. This
script keeps one untilted, correctly oriented, normal-looking copy per photo, removes
photos with no usable copy or known-bad labels, removes near-duplicate shots and keeps
each near-duplicate cluster in one split. Image and label bytes are copied unchanged from
the zip, except the hand-checked label fixes in `training/cleaning/label_fixes.csv`.

Thresholds are in `configs/default.yaml` under `dataset_cleaning`.

    python training/clean_cs_detection.py \
        --zip data/datasets/raw/cs_detection/CS_Detection.v2i.yolov8.zip \
        --out data/datasets/clean/cs_detection

Writes <out>/clean (YOLO layout with data.yaml), <out>/removed/<reason>, <out>/manifest.csv
and <out>/summary.json. Measuring all 75k images takes about 40 minutes on 12 cores and is
cached in <out>/_cache, so later runs (other thresholds) take about a minute.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import zipfile
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from edge_camera.config import load_config  # noqa: E402
from training.cleaning.decide import Photo, decide_all  # noqa: E402
from training.cleaning.measure import dhash, measure, thumbnail  # noqa: E402
from training.cleaning.orientation import best_corr  # noqa: E402

LABEL_FIXES = Path(__file__).resolve().parent / "cleaning" / "label_fixes.csv"

_zip: zipfile.ZipFile | None = None
_cfg: dict | None = None


def label_name(image_path: str) -> str:
    split, _, fname = image_path.split("/", 2)
    return f"{split}/labels/{fname.rsplit('.', 1)[0]}.txt"


def parse_label(text: str) -> list[list]:
    """YOLO boxes as [class, cx, cy, w, h]; a polygon line is reduced to its bounding box."""
    boxes = []
    for line in text.splitlines():
        p = line.split()
        if len(p) == 5:
            c, cx, cy, bw, bh = int(p[0]), *map(float, p[1:])
        elif len(p) >= 7 and len(p) % 2 == 1:
            xs, ys = list(map(float, p[1::2])), list(map(float, p[2::2]))
            c, cx, cy = int(p[0]), (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            bw, bh = max(xs) - min(xs), max(ys) - min(ys)
        else:
            continue
        boxes.append([c, round(cx, 6), round(cy, 6), round(bw, 6), round(bh, 6)])
    return boxes


def _init(zip_path: str, cfg: dict) -> None:
    global _zip, _cfg
    _zip, _cfg = zipfile.ZipFile(zip_path), cfg


def _measure_one(path: str) -> tuple[dict, np.ndarray]:
    buf = _zip.read(path)
    split, _, fname = path.split("/", 2)
    row = {"path": path, "split": split, "file": fname, "md5": hashlib.md5(buf).hexdigest()}
    try:
        row["boxes"] = parse_label(_zip.read(label_name(path)).decode("utf-8", "replace"))
    except KeyError:
        row["boxes"] = []
    img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR) if buf else None
    if img is None:
        raise ValueError(f"{path}: image does not decode")
    m, t = measure(img, _cfg)
    return row | m, t


def measure_zip(
    zip_path: Path, cache: Path, cfg: dict, workers: int
) -> tuple[list[dict], np.ndarray]:
    """Measure every image in the zip, or load the cached measurements. Progress is saved
    every 500 images, so an interrupted run carries on where it stopped."""
    rows_file, thumbs_file = cache / "measure.jsonl", cache / "thumbs.npy"
    if rows_file.exists() and thumbs_file.exists():
        rows = [json.loads(line) for line in rows_file.open(encoding="utf-8")]
        return rows, np.load(thumbs_file).astype(np.float32)
    cache.mkdir(parents=True, exist_ok=True)
    names = sorted(
        n for n in zipfile.ZipFile(zip_path).namelist() if "/images/" in n and not n.endswith("/")
    )
    part_rows, part_thumbs = cache / "measure.partial.jsonl", cache / "thumbs.partial.npy"
    rows = []
    if part_rows.exists() and part_thumbs.exists():
        for line in part_rows.open(encoding="utf-8"):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                break  # the last line of an interrupted run may be cut off
        thumbs = np.lib.format.open_memmap(part_thumbs, mode="r+")
        print(f"resuming after {len(rows)} measured images", flush=True)
    else:
        thumbs = np.lib.format.open_memmap(
            part_thumbs, mode="w+", dtype=np.float16, shape=(len(names), 32, 32)
        )
    done = len(rows)
    with (
        part_rows.open("w", encoding="utf-8") as f,
        Pool(workers, initializer=_init, initargs=(str(zip_path), cfg)) as pool,
    ):
        f.writelines(json.dumps(r) + "\n" for r in rows)
        pending = []
        for i, (row, t) in enumerate(pool.imap(_measure_one, names[done:], chunksize=64), done):
            thumbs[i] = t
            pending.append(row)
            if len(pending) == 500 or i == len(names) - 1:
                # thumbnails reach the disk before the rows that point at them
                thumbs.flush()
                f.writelines(json.dumps(r) + "\n" for r in pending)
                f.flush()
                rows += pending
                pending = []
            if i % 5000 == 0:
                print(f"measured {i}/{len(names)}", flush=True)
    del thumbs
    part_thumbs.replace(thumbs_file)
    part_rows.replace(rows_file)
    return rows, np.load(thumbs_file).astype(np.float32)


def load_fixes() -> dict[str, list[str]]:
    fixes: dict[str, list[str]] = {}
    with LABEL_FIXES.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            fixes.setdefault(r["label_file"], []).append(r["remove_line"].strip())
    return fixes


def write_outputs(
    photos: list[Photo], rows: list[dict], z: zipfile.ZipFile, out: Path
) -> list[dict]:
    for sub in ("clean", "removed"):
        shutil.rmtree(out / sub, ignore_errors=True)
    fixes = load_fixes()
    manifest = []
    for p in photos:
        src = rows[p.chosen]["path"]
        fname = src.rsplit("/", 1)[1]
        stem = fname.rsplit(".", 1)[0]
        if p.removed:
            base_dir, prefix = out / "removed" / p.removed, f"{p.split}__"
        else:
            base_dir, prefix = out / "clean" / p.final_split, ""
        img_out = base_dir / "images" / f"{prefix}{fname}"
        lab_out = base_dir / "labels" / f"{prefix}{stem}.txt"
        img_out.parent.mkdir(parents=True, exist_ok=True)
        lab_out.parent.mkdir(parents=True, exist_ok=True)
        img_out.write_bytes(z.read(src))
        label = z.read(label_name(src))
        if not p.removed and f"{stem}.txt" in fixes:
            drop = fixes[f"{stem}.txt"]
            lines = [
                x for x in label.decode("utf-8").splitlines() if x.split() and x.strip() not in drop
            ]
            label = ("\n".join(lines) + "\n").encode("utf-8")
        lab_out.write_bytes(label)
        manifest.append(
            {
                "photo": p.base,
                "roboflow_split": p.split,
                "status": "removed" if p.removed else "clean",
                "reason": p.removed or "",
                "final_split": p.final_split or "",
                "chosen_copy": src,
                "written_to": img_out.relative_to(out).as_posix(),
                "copies": len(p.copies),
                "untilted_copies": "" if p.untilted_copies is None else p.untilted_copies,
                "orientation": p.orientation,
                "orientation_classes": p.orientation_classes or "",
                "label_versions": "" if p.label_versions is None else p.label_versions,
                "near_dup_cluster": "" if p.cluster is None else p.cluster,
                "cluster_size": "" if p.cluster_size is None else p.cluster_size,
                "duplicate_of": "" if p.duplicate_of is None else rows[p.duplicate_of]["path"],
            }
        )
    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(manifest)
    names = yaml.safe_load(z.read("data.yaml"))["names"]
    data = {
        "path": ".",
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(names),
        "names": names,
    }
    (out / "clean" / "data.yaml").write_text(
        "# CS_Detection v2 (Roboflow, CC BY 4.0), one copy per photo\n"
        "# made by training/clean_cs_detection.py\n" + yaml.safe_dump(data, sort_keys=False),
        encoding="utf-8",
    )
    return manifest


def verify(clean: Path, cfg: dict, allow_empty: bool = False) -> dict:
    """Re-read a cleaned YOLO folder (train, valid, test) from disk and check it,
    independently of the decisions that made it. `allow_empty`: images with no boxes are
    not a problem (people still to be pseudo-labelled)."""
    nc = yaml.safe_load((clean / "data.yaml").read_text(encoding="utf-8"))["nc"]
    problems: Counter[str] = Counter()
    items = []
    for split in ("train", "valid", "test"):
        imgs = sorted((clean / split / "images").iterdir())
        if {p.stem for p in imgs} != {p.stem for p in (clean / split / "labels").iterdir()}:
            problems["image_label_mismatch"] += 1
        for p in imgs:
            buf = p.read_bytes()
            img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                problems["undecodable"] += 1
                continue
            # decoded in colour and converted, as measure.py does: decoding straight to grey
            # shifts the fingerprints slightly and moves borderline pairs across the threshold
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            lines = [
                x.split()
                for x in (clean / split / "labels" / f"{p.stem}.txt").read_text().splitlines()
                if x.split()
            ]
            if not lines and not allow_empty:
                problems["empty_label"] += 1
            for v in lines:
                if len(v) != 5 or not 0 <= int(v[0]) < nc:
                    problems["bad_label_line"] += 1
                    continue
                cx, cy, w, h = map(float, v[1:])
                if (
                    w <= 0
                    or h <= 0
                    or min(cx - w / 2, cy - h / 2) < -1e-3
                    or max(cx + w / 2, cy + h / 2) > 1.001
                ):
                    problems["box_outside_image"] += 1
            if not cfg["dark_mean"] <= img.mean() <= cfg["washed_mean"]:
                problems["dark_or_washed"] += 1
            items.append(
                (
                    split,
                    hashlib.md5(buf).hexdigest(),
                    [dhash(np.rot90(img, k)) for k in range(4)],
                    thumbnail(img).astype(np.float32),
                    len(lines),
                )
            )
    md5 = Counter(i[1] for i in items)
    problems["exact_duplicate"] = sum(v - 1 for v in md5.values() if v > 1)
    H = np.array([i[2] for i in items], dtype=np.uint64)
    lut = np.array([bin(k).count("1") for k in range(256)], dtype=np.uint8)
    for s in range(0, len(items), 400):
        x = H[s : s + 400, :, None] ^ H[None, :, 0][None]
        d = lut[x.view(np.uint8).reshape(*x.shape, 8)].sum(-1).min(1)
        for a, b in zip(*np.nonzero(d <= cfg["near_dup_hamming"]), strict=True):
            a = int(a) + s
            if a < b and best_corr(items[a][3], items[b][3]) >= cfg["near_dup_corr"]:
                problems[
                    "near_duplicate_"
                    + ("cross_split" if items[a][0] != items[b][0] else "within_split")
                ] += 1
    return {
        "images": dict(Counter(i[0] for i in items)),
        "boxes": dict(Counter(s for s, *_, n in items for _ in range(n))),
        "problems": {k: v for k, v in problems.items() if v},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="One clean copy per photo from a Roboflow export")
    parser.add_argument("--zip", type=Path, required=True, help="Roboflow YOLO export zip")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)["dataset_cleaning"]
    rows, thumbs = measure_zip(args.zip, args.out / "_cache", cfg, args.workers)
    photos = decide_all(rows, thumbs, cfg)
    with zipfile.ZipFile(args.zip) as z:
        manifest = write_outputs(photos, rows, z, args.out)
    summary = {
        "files": len(rows),
        "photos": len(photos),
        "clean": dict(Counter(m["final_split"] for m in manifest if m["status"] == "clean")),
        "removed": dict(Counter(m["reason"] for m in manifest if m["status"] == "removed")),
        "verify": verify(args.out / "clean", cfg),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if not summary["verify"]["problems"] else 1


if __name__ == "__main__":
    sys.exit(main())
