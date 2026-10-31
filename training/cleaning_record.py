"""Publish what the dataset cleaning kept and removed, for the report and for anyone checking it.

clean_cs_detection.py and prepare_construction_ppe.py write a manifest.csv with one row per
photo and the reason for every removal, next to the images (gitignored, in Drive). This turns
each manifest into two small lists that can live in git, one of kept and one of removed photos
named as in the published dataset, and draws example sheets: a few removed photos per reason
and a few near-duplicates next to the photo that was kept. Photos removed as a licence risk are
listed but never drawn.

    python training/cleaning_record.py --dataset cs_detection \
        --root data/datasets/cs_detection_compare --out docs/data-cleaning
    python training/cleaning_record.py --dataset construction_ppe \
        --root data/datasets/clean/construction_ppe --out docs/data-cleaning
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

# manifest column names per cleaner
LAYOUTS = {
    "cs_detection": {
        "name": "photo",
        "split": "roboflow_split",
        "kept": "clean",
        "copy": "chosen_copy",
    },
    "construction_ppe": {"name": "image", "split": "source_split", "kept": "kept", "copy": "image"},
}
NOT_DRAWN = {"licence_risk_stock_photo"}
THUMB_H, THUMB_W, PER_ROW, LABEL_W = 150, 220, 6, 230
INK, SURFACE = (11, 11, 11), (251, 252, 252)


def split_rows(rows: list[dict], layout: dict) -> tuple[list[dict], list[dict]]:
    """Kept and removed rows, reduced to what a reader needs to find each photo. A removed
    near-duplicate names the kept photo it repeats."""
    name_of = {r[layout["copy"]]: r[layout["name"]] for r in rows}
    kept, removed = [], []
    for r in rows:
        base = {"photo": r[layout["name"]], "original_split": r[layout["split"]]}
        if r["status"] == layout["kept"]:
            kept.append(base | {"final_split": r["final_split"]})
        else:
            twin = name_of.get(r["duplicate_of"], r["duplicate_of"])
            removed.append(base | {"reason": r["reason"], "same_shot_as": twin})
    return kept, removed


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def thumb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        return np.full((THUMB_H, THUMB_W, 3), 200, np.uint8)
    scale = min(THUMB_H / img.shape[0], THUMB_W / img.shape[1])
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    tile = np.full((THUMB_H, THUMB_W, 3), SURFACE, np.uint8)
    y, x = (THUMB_H - img.shape[0]) // 2, (THUMB_W - img.shape[1]) // 2
    tile[y : y + img.shape[0], x : x + img.shape[1]] = img
    return tile


def row_image(label: str, paths: list[Path]) -> np.ndarray:
    tiles = [thumb(p) for p in paths] + [np.full((THUMB_H, THUMB_W, 3), SURFACE, np.uint8)] * (
        PER_ROW - len(paths)
    )
    side = np.full((THUMB_H + 8, LABEL_W, 3), SURFACE, np.uint8)
    for i, line in enumerate(label.split("\n")):
        cv2.putText(
            side, line, (8, 30 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, INK, 1, cv2.LINE_AA
        )
    row = np.hstack(
        [side, *[np.pad(t, ((4, 4), (2, 2), (0, 0)), constant_values=252) for t in tiles]]
    )
    return row


def save_sheet(path: Path, rows: list[np.ndarray]) -> None:
    width = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0)), constant_values=252) for r in rows]
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_WEBP_QUALITY, 70])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lists and example sheets of the cleaning")
    parser.add_argument("--dataset", choices=list(LAYOUTS), required=True)
    parser.add_argument("--root", type=Path, required=True, help="folder holding manifest.csv")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    layout = LAYOUTS[args.dataset]
    with (args.root / "manifest.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    kept, removed = split_rows(rows, layout)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / f"{args.dataset}_kept.csv", kept)
    write_csv(args.out / f"{args.dataset}_removed.csv", removed)
    print(f"{args.dataset}: {len(kept)} kept, {len(removed)} removed")
    for reason, n in Counter(r["reason"] for r in removed).most_common():
        print(f"  {reason}: {n}")

    rng = random.Random(args.seed)
    gone = [r for r in rows if r["status"] != layout["kept"]]
    reasons = Counter(r["reason"] for r in gone)
    sheet = []
    for reason, n in reasons.most_common():
        if reason in NOT_DRAWN:
            continue
        picked = rng.sample([r for r in gone if r["reason"] == reason], min(PER_ROW, n))
        sheet.append(
            row_image(f"{reason}\n{n} photos", [args.root / r["written_to"] for r in picked])
        )
    keep = rng.sample([r for r in rows if r["status"] == layout["kept"]], PER_ROW)
    sheet.append(
        row_image(f"kept\n{len(kept)} photos", [args.root / r["written_to"] for r in keep])
    )
    img = args.out / "img"
    img.mkdir(exist_ok=True)
    save_sheet(img / f"{args.dataset}_removed_examples.webp", sheet)

    by_copy = {r[layout["copy"]]: r for r in rows}
    dups = [r for r in gone if r["reason"] == "near_duplicate" and r["duplicate_of"] in by_copy]
    one_per_group = {r["near_dup_cluster"]: r for r in dups}  # else one video fills the sheet
    groups = sorted(one_per_group.values(), key=lambda r: r[layout["name"]])
    pairs = []
    for r in rng.sample(groups, min(6, len(groups))):
        other = by_copy[r["duplicate_of"]]
        pairs.append(
            row_image(
                "kept | removed",
                [args.root / other["written_to"], args.root / r["written_to"]],
            )[:, : LABEL_W + 2 * (THUMB_W + 4)]
        )
    save_sheet(img / f"{args.dataset}_near_duplicates.webp", pairs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
