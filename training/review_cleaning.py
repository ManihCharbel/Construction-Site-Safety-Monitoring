"""Build an offline HTML page to check a cleaning run by eye: every removed image grouped by
reason, every kept image by split, with its boxes drawn. Near-duplicates are shown next to
the photo that was kept, matches next to the reference image, and letterbox crops as before
and after. Each card shows the line to paste into the overrides file to reverse it.

Reads the outputs of training/prepare_construction_ppe.py:

    python training/review_cleaning.py \
        --zip data/datasets/raw/construction_ppe/construction-ppe.zip \
        --out data/datasets/clean/construction_ppe

Writes <out>/review/index.html and <out>/review/thumbs/. Open index.html in a browser; it
needs no internet.
"""

from __future__ import annotations

import argparse
import csv
import html
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.prepare_construction_ppe import parse_boxes, person_only  # noqa: E402

THUMB = 300
# BGR. Listed classes are drawn thick; any other class thin and grey.
COLOURS = {"person": (60, 180, 60)}
REASON_TEXT = {
    "tilted": "Tilted copy: black rotation padding at the corners, no untilted copy exists",
    "near_duplicate": "Same shot as a kept photo (shown on the right)",
    "too_dark": "Grey mean below dataset_cleaning.dark_mean",
    "washed_out": "Grey mean above dataset_cleaning.washed_mean",
    "no_contrast": "Grey spread below dataset_cleaning.low_std",
    "salt_and_pepper_noise": "Salt-and-pepper noise above dataset_cleaning.noise_sp_frac",
    "in_test_set": "Same shot as a test-set image (shown on the right)",
    "in_other_training_set": "Same shot as an image already in training (shown on the right)",
    "removed_by_hand": "Removed in the overrides file",
    "check orientation": "Heads are not above vests: the photo may be turned. A held helmet or "
    "a worker bending over can also cause this",
}


def read_boxes(path: Path) -> list[list[float]]:
    if not path.exists():
        return []
    return [
        [int(p[0]), *map(float, p[1:])]
        for p in (line.split() for line in path.read_text(encoding="utf-8").splitlines())
        if len(p) == 5
    ]


def draw(img: np.ndarray, boxes: list[list[float]], names: list[str]) -> np.ndarray:
    scale = THUMB / max(img.shape[:2])
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    # thin grey boxes first so the classes that matter are drawn on top
    for b in sorted(boxes, key=lambda b: names[b[0]] in COLOURS if b[0] < len(names) else 0):
        name = names[b[0]] if b[0] < len(names) else "?"
        colour, thick = COLOURS.get(name, (170, 170, 170)), 2 if name in COLOURS else 1
        c, cx, cy, bw, bh = b
        p0 = (int((cx - bw / 2) * w), int((cy - bh / 2) * h))
        p1 = (int((cx + bw / 2) * w), int((cy + bh / 2) * h))
        cv2.rectangle(img, p0, p1, colour, thick)
    return img


def decode(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("image does not decode")
    return img


class Thumbs:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.n = 0
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True, exist_ok=True)

    def save(self, img: np.ndarray, boxes: list[list[float]], names: list[str]) -> str:
        self.n += 1
        name = f"{self.n:05d}.jpg"
        thumb = draw(img, boxes, names)
        cv2.imwrite(str(self.folder / name), thumb, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return f"thumbs/{name}"


def card(src: str, title: str, lines: list[str], override: str, extra: str = "") -> str:
    body = "".join(f"<div>{html.escape(x)}</div>" for x in lines)
    pair = f'<img loading="lazy" src="{src}">' + extra
    return (
        f'<figure class="card"><div class="pair">{pair}</div><figcaption>'
        f"<b>{html.escape(title)}</b>{body}"
        f'<code title="paste into the overrides file">{html.escape(override)}</code>'
        "</figcaption></figure>"
    )


def facts(m: dict) -> list[str]:
    out = [
        f"{m['width']}x{m['height']}  mean {m['mean']}  std {m['std']}  noise {m['sp_frac']}",
        f"corners black {m['black_corners']} sliver {m['sliver_corners']}  hull {m['hull_fill']}"
        + (f"  bars {m['bars']}" if m["bars"] else ""),
        f"person boxes {m['n_person']}",
    ]
    if m["override_note"]:
        out.append(f"override: {m['override_note']}")
    return out


def build(zip_path: Path, out: Path) -> Path:
    names = yaml.safe_load((out / "clean" / "data.yaml").read_text(encoding="utf-8"))["names"]
    with (out / "manifest.csv").open(encoding="utf-8") as f:
        manifest = list(csv.DictReader(f))
    by_image = {m["image"]: m for m in manifest}
    review = out / "review"
    thumbs = Thumbs(review / "thumbs")
    z = zipfile.ZipFile(zip_path)
    in_zip = set(z.namelist())

    def original(m: dict) -> str:
        """The image as published, with its Person boxes (before the letterbox crop)."""
        label = m["image"].replace("images/", "labels/", 1).rsplit(".", 1)[0] + ".txt"
        boxes = person_only(parse_boxes(z.read(label).decode("utf-8"))) if label in in_zip else []
        return thumbs.save(decode(z.read(m["image"])), boxes, names)

    def written(m: dict) -> str:
        img_path = out / m["written_to"]
        lab = img_path.parent.parent / "labels" / (img_path.stem + ".txt")
        return thumbs.save(decode(img_path.read_bytes()), read_boxes(lab), names)

    def reference(spec: str) -> str:
        path = spec.partition(":")[2]
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        return thumbs.save(img, [], names) if img is not None else ""

    sections: dict[str, list[str]] = defaultdict(list)
    removed = [m for m in manifest if m["status"] == "removed"]
    kept = [m for m in manifest if m["status"] == "kept"]
    for m in sorted(removed, key=lambda m: (m["reason"], m["image"])):
        extra = ""
        if m["reason"] == "near_duplicate" and m["duplicate_of"] in by_image:
            extra = f'<img loading="lazy" src="{written(by_image[m["duplicate_of"]])}">'
        elif m["matches"]:
            ref = reference(m["matches"])
            extra = f'<img loading="lazy" src="{ref}">' if ref else ""
        lines = facts(m)
        if m["duplicate_of"]:
            lines.insert(0, f"kept: {m['duplicate_of']}")
        if m["matches"]:
            lines.insert(0, f"matches {m['matches']}")
        sections[f"removed: {m['reason']}"].append(
            card(written(m), m["image"], lines, f"{m['image']},keep,", extra)
        )
    for m in sorted(kept, key=lambda m: m["image"]):
        if m["head_points"] not in ("", "up"):
            sections["kept: check orientation"].append(
                card(
                    written(m),
                    m["image"],
                    [f"heads point: {m['head_points']}", *facts(m)],
                    f"{m['image']},remove,",
                )
            )
        elif m["letterbox_crop"]:
            sections["kept: letterbox cropped (before, after)"].append(
                card(
                    original(m),
                    m["image"],
                    [f"crop x0 y0 x1 y1: {m['letterbox_crop']}", *facts(m)],
                    f"{m['image']},remove,",
                    f'<img loading="lazy" src="{written(m)}">',
                )
            )
        else:
            sections[f"kept: {m['final_split']}"].append(
                card(written(m), m["image"], facts(m), f"{m['image']},remove,")
            )

    order = sorted(sections, key=lambda s: (not s.startswith("removed"), s))
    counts = Counter(m["reason"] or "kept" for m in manifest)
    nav = "".join(
        f'<a href="#s{i}">{html.escape(s)} <span>{len(sections[s])}</span></a>'
        for i, s in enumerate(order)
    )
    body = "".join(
        f'<h2 id="s{i}">{html.escape(s)} ({len(sections[s])})</h2>'
        + (
            f'<p class="note">{html.escape(REASON_TEXT[s.split(": ", 1)[1]])}</p>'
            if s.split(": ", 1)[1] in REASON_TEXT
            else ""
        )
        + f'<div class="grid">{"".join(sections[s])}</div>'
        for i, s in enumerate(order)
    )
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Cleaning review</title>
<style>
:root{{--bg:#fafaf9;--ink:#1c1b19;--muted:#6b6a66;--line:#e4e3df;--card:#fff}}
@media (prefers-color-scheme:dark){{:root{{--bg:#161615;--ink:#ecebe8;--muted:#9a9993;
--line:#2e2d2b;--card:#1f1e1d}}}}
body{{margin:0;font:14px/1.4 system-ui,sans-serif;background:var(--bg);color:var(--ink)}}
header{{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);
padding:12px 16px;z-index:1}}
h1{{font-size:18px;margin:0 0 8px}}
nav{{display:flex;flex-wrap:wrap;gap:6px}}
nav a{{padding:3px 8px;border:1px solid var(--line);border-radius:12px;color:inherit;
text-decoration:none;font-size:13px}}
nav span{{color:var(--muted)}}
main{{padding:0 16px 40px}}
h2{{font-size:16px;margin:28px 0 4px;scroll-margin-top:110px}}
.note{{color:var(--muted);margin:0 0 10px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(310px,1fr));gap:10px}}
.card{{margin:0;background:var(--card);border:1px solid var(--line);border-radius:6px;
padding:6px}}
.pair{{display:flex;gap:4px}}
.pair img{{flex:1;min-width:0;max-height:300px;object-fit:contain;background:#000}}
figcaption{{font-size:12px;color:var(--muted);margin-top:4px;word-break:break-all}}
figcaption b{{color:var(--ink)}}
code{{display:block;margin-top:4px;padding:2px 4px;background:var(--line);border-radius:3px;
user-select:all}}
.legend i{{display:inline-block;width:10px;height:10px;margin:0 3px 0 10px}}
</style>
<header><h1>Cleaning review: {html.escape(out.name)}</h1>
<p class="note legend">{len(kept)} kept, {len(removed)} removed of {len(manifest)}.
Boxes:<i style="background:#3cb43c"></i>person.
To reverse a decision, copy the grey line into
training/cleaning/construction_ppe_overrides.csv, add a note, and run the cleaning again.</p>
<nav>{nav}</nav></header><main>{body}</main></html>"""
    (review / "index.html").write_text(page, encoding="utf-8")
    print(f"{review / 'index.html'}: {dict(counts)}")
    return review / "index.html"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HTML page to check a cleaning run by eye")
    parser.add_argument("--zip", type=Path, required=True, help="the original dataset zip")
    parser.add_argument("--out", type=Path, required=True, help="the cleaning output folder")
    args = parser.parse_args(argv)
    build(args.zip, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
