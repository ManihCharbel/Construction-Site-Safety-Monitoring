"""Clean the Ultralytics Construction-PPE dataset for detector training (rule 5).

The zip holds 1,416 web photos of workers labelled with 11 classes (Person plus PPE items).
About a quarter are augmented copies: tilted with black padding, and none of these has an
untilted copy left in the zip, so they are removed rather than recovered. Letterboxed
photos are kept with the black bars cropped off and the boxes moved to match. Near-duplicate
shots keep one photo and stay in one split. Photos that match a test set (or another
training set) are removed, so no test photo is trained on. Decisions can be reversed by hand
in `training/cleaning/construction_ppe_overrides.csv`.

Person becomes class 0 `person` (renumbered to 11 when the training set is built, like
Construction_workers). People without a Person box are added later by pseudo-labelling
(pseudo_label.ipynb), which is allowed on training data. The helmet and vest boxes give a
hint for the review page when heads are not above vests (a turned photo).

Thresholds are in `configs/default.yaml` under `dataset_cleaning`, shared with
clean_cs_detection.py.

    python training/prepare_construction_ppe.py \
        --zip data/datasets/raw/construction_ppe/construction-ppe.zip \
        --out data/datasets/clean/construction_ppe \
        --test-set peru=data/datasets/raw/peru_construction \
        --test-set cs_detection_test=data/datasets/clean/cs_detection/clean/test/images \
        --training-set cs_detection=data/datasets/clean/cs_detection/clean/train/images

Writes <out>/clean (YOLO layout with data.yaml), <out>/removed/<reason> (original image,
person labels), <out>/manifest.csv (one row per image: decision, reason and
every measurement, for review and EDA) and <out>/summary.json. Reference sets are
fingerprinted once and cached in <out>/_cache.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from edge_camera.config import load_config  # noqa: E402
from training.clean_cs_detection import verify  # noqa: E402
from training.cleaning.decide import (  # noqa: E402
    Photo,
    dedupe_and_split,
    quality_problem,
    reference_matches,
    tilted,
)
from training.cleaning.measure import dhash, measure, thumbnail  # noqa: E402

OVERRIDES = Path(__file__).resolve().parent / "cleaning" / "construction_ppe_overrides.csv"

# ultralytics/cfg/datasets/construction-ppe.yaml; the zip carries no class list
NAMES = [
    "helmet",
    "gloves",
    "vest",
    "boots",
    "goggles",
    "none",
    "Person",
    "no_helmet",
    "no_goggle",
    "no_gloves",
    "no_boots",
]
PERSON = NAMES.index("Person")
SPLITS = {"train": "train", "val": "valid", "test": "test"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def pair_files(names: list[str]) -> tuple[list[tuple[str, str, str]], list[str]]:
    """(split, image path, label path) for every image, and label files with no image.
    Layout: images/<split>/x.jpg with labels/<split>/x.txt."""
    images = {
        n.rsplit(".", 1)[0].replace("images/", "labels/", 1): n
        for n in names
        if n.startswith("images/") and Path(n).suffix.lower() in IMAGE_SUFFIXES
    }
    labels = {
        n.rsplit(".", 1)[0]: n for n in names if n.startswith("labels/") and n.endswith(".txt")
    }
    pairs = [(k.split("/")[1], img, labels.get(k, "")) for k, img in sorted(images.items())]
    orphans = sorted(v for k, v in labels.items() if k not in images)
    return pairs, orphans


def person_only(boxes: list[list[float]]) -> list[list[float]]:
    """The Person boxes, as class 0."""
    return [[0, *b[1:]] for b in boxes if b[0] == PERSON]


def parse_boxes(text: str) -> list[list[float]]:
    out = []
    for line in text.splitlines():
        p = line.split()
        if len(p) == 5:
            out.append([int(p[0]), *map(float, p[1:])])
    return out


def format_boxes(boxes: list[list[float]]) -> str:
    return "".join(f"{int(b[0])} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}\n" for b in boxes)


def content_rect(img: np.ndarray, bars: list[str], black_level: int) -> tuple[int, int, int, int]:
    """x0, y0, x1, y1 of the photo inside its letterbox bars. Only edges that have a bar are
    moved, so a dark photo edge without a bar is never cut."""
    h, w = img.shape[:2]
    mask = cv2.medianBlur(img.max(axis=2), 5) > black_level
    cols, rows = np.nonzero(mask.any(axis=0))[0], np.nonzero(mask.any(axis=1))[0]
    if not len(cols) or not len(rows):
        return 0, 0, w, h
    x0 = int(cols[0]) if "left" in bars else 0
    x1 = int(cols[-1]) + 1 if "right" in bars else w
    y0 = int(rows[0]) if "top" in bars else 0
    y1 = int(rows[-1]) + 1 if "bottom" in bars else h
    return x0, y0, x1, y1


def crop_boxes(
    boxes: list[list[float]], size: tuple[int, int], rect: tuple[int, int, int, int]
) -> tuple[list[list[float]], int]:
    """Boxes (normalised to the full image of `size` w, h) moved into the crop `rect`,
    clipped to it. Returns the boxes and how many fell entirely outside the crop."""
    w, h = size
    x0, y0, x1, y1 = rect
    cw, ch = x1 - x0, y1 - y0
    out, dropped = [], 0
    for c, cx, cy, bw, bh in boxes:
        bx0 = max((cx - bw / 2) * w - x0, 0.0)
        bx1 = min((cx + bw / 2) * w - x0, float(cw))
        by0 = max((cy - bh / 2) * h - y0, 0.0)
        by1 = min((cy + bh / 2) * h - y0, float(ch))
        if bx1 - bx0 < 1 or by1 - by0 < 1:
            dropped += 1
            continue
        out.append(
            [c, (bx0 + bx1) / 2 / cw, (by0 + by1) / 2 / ch, (bx1 - bx0) / cw, (by1 - by0) / ch]
        )
    return out, dropped


def head_direction(boxes: list[list[float]], size: tuple[int, int], max_gap: float) -> str:
    """Which way heads point, from where each helmet or bare head sits relative to the
    nearest vest or no-vest box: "up" in an upright photo, "left", "right" or "down" in a
    turned one, "mixed" on a tie, "" when no head has a torso within `max_gap` head sizes.
    A hint for the review page only: a held helmet or a bent worker can vote wrong, and
    turned copies with no other copy cannot be found from the pixels."""
    w, h = size
    heads = [b for b in boxes if NAMES[int(b[0])] in ("helmet", "no_helmet")]
    torsos = [b for b in boxes if NAMES[int(b[0])] in ("vest", "none")]
    votes: Counter[str] = Counter()
    for hd in heads:
        if not torsos:
            break
        t = min(torsos, key=lambda t: ((t[1] - hd[1]) * w) ** 2 + ((t[2] - hd[2]) * h) ** 2)
        dx, dy = (t[1] - hd[1]) * w, (t[2] - hd[2]) * h
        if (dx * dx + dy * dy) ** 0.5 > max_gap * max(hd[3] * w, hd[4] * h):
            continue
        if abs(dy) >= abs(dx):
            votes["up" if dy > 0 else "down"] += 1
        else:
            votes["left" if dx > 0 else "right"] += 1
    top = votes.most_common(2)
    if not top:
        return ""
    return "mixed" if len(top) == 2 and top[0][1] == top[1][1] else top[0][0]


def load_overrides(path: Path = OVERRIDES) -> dict[str, tuple[str, str]]:
    """image (zip path) -> (keep | remove, note)."""
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        return {r["image"]: (r["decision"].strip(), r["note"]) for r in csv.DictReader(f)}


def fingerprint(img: np.ndarray) -> tuple[list[int], np.ndarray]:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return [dhash(np.rot90(gray, k)) for k in range(4)], thumbnail(gray).astype(np.float32)


def reference_set(name: str, folder: Path, cache: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Fingerprints of every image under `folder`, cached by set name and image count."""
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    store = cache / f"ref_{name}.npz"
    if store.exists():
        data = np.load(store, allow_pickle=False)
        if len(data["paths"]) == len(files):
            return list(data["paths"]), data["hashes"], data["thumbs"]
    hashes, thumbs = [], []
    for p in files:
        img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"{p}: image does not decode")
        h, t = fingerprint(img)
        hashes.append(h)
        thumbs.append(t)
    paths = [p.as_posix() for p in files]
    H = np.array(hashes, dtype=np.uint64).reshape(-1, 4)
    T = np.array(thumbs, dtype=np.float32).reshape(-1, 32, 32)
    cache.mkdir(parents=True, exist_ok=True)
    np.savez(store, paths=np.array(paths), hashes=H, thumbs=T)
    return paths, H, T


def measure_all(
    z: zipfile.ZipFile, pairs: list[tuple[str, str, str]], cfg: dict
) -> tuple[list[dict], np.ndarray]:
    rows, thumbs = [], []
    for split, img_path, lab_path in pairs:
        img = cv2.imdecode(np.frombuffer(z.read(img_path), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"{img_path}: image does not decode")
        m, t = measure(img, cfg)
        crop = None
        if m["bars"]:
            rect = content_rect(img, m["bars"], cfg["black_level"])
            if rect != (0, 0, img.shape[1], img.shape[0]):
                # brightness, noise and the near-duplicate fingerprint describe the photo
                # that will be kept, without its bars; the tilt fields need the bars
                crop = rect
                mc, t = measure(img[rect[1] : rect[3], rect[0] : rect[2]], cfg)
                m |= {k: mc[k] for k in ("mean", "std", "sp_frac", "dhash")}
        boxes = parse_boxes(z.read(lab_path).decode("utf-8", "replace")) if lab_path else []
        rows.append(
            {"image": img_path, "label": lab_path, "split": SPLITS[split], "boxes": boxes}
            | m
            | {"crop": crop}
        )
        thumbs.append(t.astype(np.float32))
    return rows, np.stack(thumbs)


def decide(
    rows: list[dict],
    thumbs: np.ndarray,
    cfg: dict,
    tests: dict[str, tuple[list[str], np.ndarray, np.ndarray]],
    trains: dict[str, tuple[list[str], np.ndarray, np.ndarray]],
    overrides: dict[str, tuple[str, str]],
) -> list[Photo]:
    """One Photo per image (each has a single copy). Order: tilt and quality, then the hand
    overrides, then matches with reference sets, then near-duplicates within the dataset."""
    photos = [Photo(r["split"], r["image"], [i], chosen=i) for i, r in enumerate(rows)]
    for p, r in zip(photos, rows, strict=True):
        if tilted(r, cfg):
            p.removed = "tilted"
        else:
            p.removed = quality_problem(r, cfg)
        decision, _ = overrides.get(r["image"], ("", ""))
        if decision == "keep":
            p.removed = None
        elif decision == "remove":
            p.removed = "removed_by_hand"
        r["matches"] = ""
    hashes = np.array([r["dhash"] for r in rows], dtype=np.uint64)
    for kind, refs in (("in_test_set", tests), ("in_other_training_set", trains)):
        for name, (paths, ref_h, ref_t) in refs.items():
            live = [i for i, p in enumerate(photos) if p.removed is None]
            hits = reference_matches(hashes[live], thumbs[live], ref_h, ref_t, cfg)
            for pos, ref in hits.items():
                i = live[pos]
                photos[i].removed = kind
                rows[i]["matches"] = f"{name}:{paths[ref]}"
    dedupe_and_split(photos, rows, thumbs, cfg)
    return photos


def write_outputs(
    photos: list[Photo], rows: list[dict], z: zipfile.ZipFile, out: Path, cfg: dict
) -> list[dict]:
    for sub in ("clean", "detector", "ppe", "removed"):
        shutil.rmtree(out / sub, ignore_errors=True)
    overrides = load_overrides()
    manifest = []
    for p in photos:
        r = rows[p.chosen]
        fname = r["image"].rsplit("/", 1)[1]
        stem = fname.rsplit(".", 1)[0]
        buf = z.read(r["image"])
        boxes, crop, dropped = r["boxes"], "", 0
        written_size = (r["w"], r["h"])
        if p.removed:
            base = out / "removed" / p.removed
            targets = [(base, buf, person_only(r["boxes"]))]
        else:
            if r["crop"]:
                rect = r["crop"]
                img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
                boxes, dropped = crop_boxes(boxes, (img.shape[1], img.shape[0]), rect)
                ext = Path(fname).suffix.lower()
                params = (
                    [cv2.IMWRITE_JPEG_QUALITY, cfg["letterbox_jpeg_quality"]]
                    if ext in (".jpg", ".jpeg")
                    else []
                )
                ok, enc = cv2.imencode(ext, img[rect[1] : rect[3], rect[0] : rect[2]], params)
                if not ok:
                    raise ValueError(f"{r['image']}: cropped image does not encode")
                buf, crop = enc.tobytes(), " ".join(map(str, rect))
                written_size = (rect[2] - rect[0], rect[3] - rect[1])
            targets = [(out / "clean" / p.final_split, buf, person_only(boxes))]
        for base, data, bx in targets:
            (base / "images").mkdir(parents=True, exist_ok=True)
            (base / "labels").mkdir(parents=True, exist_ok=True)
            (base / "images" / fname).write_bytes(data)
            (base / "labels" / f"{stem}.txt").write_text(format_boxes(bx), encoding="utf-8")
        manifest.append(
            {
                "image": r["image"],
                "source_split": r["split"],
                "status": "removed" if p.removed else "kept",
                "reason": p.removed or "",
                "final_split": p.final_split or "",
                "written_to": (targets[-1][0] / "images" / fname).relative_to(out).as_posix(),
                "duplicate_of": "" if p.duplicate_of is None else rows[p.duplicate_of]["image"],
                "near_dup_cluster": "" if p.cluster is None else p.cluster,
                "cluster_size": "" if p.cluster_size is None else p.cluster_size,
                "matches": r["matches"],
                "override_note": overrides.get(r["image"], ("", ""))[1],
                "letterbox_crop": crop,
                "boxes_dropped_by_crop": dropped,
                "width": r["w"],
                "height": r["h"],
                "mean": r["mean"],
                "std": r["std"],
                "bars": " ".join(r["bars"]),
                "black_corners": r["black_corners"],
                "sliver_corners": r["sliver_corners"],
                "hull_fill": r["hull_fill"],
                "sp_frac": r["sp_frac"],
                "head_points": head_direction(boxes, written_size, cfg["orientation_hint_max_gap"]),
                "n_person": len(person_only(r["boxes"])),
            }
        )
    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(manifest)
    data = {
        "path": ".",
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": 1,
        "names": ["person"],
    }
    (out / "clean" / "data.yaml").write_text(
        "# Construction-PPE (Ultralytics, AGPL-3.0)\n"
        "# cleaned by training/prepare_construction_ppe.py; person is renumbered 0 -> 11 in\n"
        "# the training set\n" + yaml.safe_dump(data, sort_keys=False),
        encoding="utf-8",
    )
    return manifest


def parse_named(values: list[str]) -> dict[str, Path]:
    out = {}
    for v in values:
        name, sep, folder = v.partition("=")
        if not sep or not name or not Path(folder).is_dir():
            raise SystemExit(f"expected name=existing_folder, got {v!r}")
        out[name] = Path(folder)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clean Construction-PPE for detector training")
    parser.add_argument("--zip", type=Path, required=True, help="construction-ppe.zip")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument(
        "--test-set",
        action="append",
        default=[],
        metavar="NAME=FOLDER",
        help="images that must not be trained on; matching photos are removed",
    )
    parser.add_argument(
        "--training-set",
        action="append",
        default=[],
        metavar="NAME=FOLDER",
        help="images already in training; matching photos are removed as repeats",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)["dataset_cleaning"]
    cache = args.out / "_cache"
    tests = {n: reference_set(n, f, cache) for n, f in parse_named(args.test_set).items()}
    trains = {n: reference_set(n, f, cache) for n, f in parse_named(args.training_set).items()}
    with zipfile.ZipFile(args.zip) as z:
        pairs, orphans = pair_files(z.namelist())
        rows, thumbs = measure_all(z, pairs, cfg)
        photos = decide(rows, thumbs, cfg, tests, trains, load_overrides())
        manifest = write_outputs(photos, rows, z, args.out, cfg)
    kept = [m for m in manifest if m["status"] == "kept"]
    summary = {
        "images": len(manifest),
        "orphan_labels_dropped": orphans,
        "kept": dict(Counter(m["final_split"] for m in kept)),
        "removed": dict(Counter(m["reason"] for m in manifest if m["status"] == "removed")),
        "letterbox_cropped": sum(bool(m["letterbox_crop"]) for m in kept),
        "boxes_dropped_by_crop": sum(m["boxes_dropped_by_crop"] for m in kept),
        "kept_person_boxes": sum(m["n_person"] for m in kept),
        "kept_without_person_box": sum(m["n_person"] == 0 for m in kept),
        "reference_sets": {n: len(v[0]) for n, v in {**tests, **trains}.items()},
        # images with no Person box are expected: pseudo-labelling adds their people
        "verify": verify(args.out / "clean", cfg, allow_empty=True),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if not summary["verify"]["problems"] else 1


if __name__ == "__main__":
    sys.exit(main())
