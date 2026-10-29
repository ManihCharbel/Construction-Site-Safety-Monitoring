"""Exploratory data analysis of a cleaning run: how the kept images compare with the removed
ones, and with the dataset as published. The charts are about people. Every number comes
from the manifest and the label files written by training/prepare_construction_ppe.py, so
the charts show exactly what the cleaning decided.

    python training/eda_cleaning.py --out data/datasets/clean/construction_ppe

Writes <out>/eda/index.html (charts, tables and sample photos per decision), the charts as
PNG and <out>/eda/tables.json with the numbers behind every chart. The page links to
<out>/review/index.html (training/review_cleaning.py), which shows every image.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from edge_camera.config import load_config  # noqa: E402
from training.review_cleaning import decode, draw, read_boxes  # noqa: E402

INPUT = 640  # the detector's input size: box sizes are reported as the detector sees them
SAMPLES = 8  # photos shown per decision on the page (the review page shows all)
# Reference palette (dataviz skill), validated light: kept = blue, removed = orange
KEPT, REMOVED = "#2a78d6", "#eb6834"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
SEQ = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "text.color": INK,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "legend.frameon": False,
        "axes.axisbelow": True,
    }
)


def size_group(w: float, h: float) -> str:
    """COCO size groups by area at the detector input."""
    area = w * h
    return "small" if area < 32**2 else "medium" if area < 96**2 else "large"


def load(out: Path) -> tuple[list[dict], list[str]]:
    """Manifest rows with the boxes of each image as written (kept: cropped and in clean/;
    removed: as published) and the image size those boxes refer to."""
    names = yaml.safe_load((out / "clean" / "data.yaml").read_text(encoding="utf-8"))["names"]
    with (out / "manifest.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        img = out / r["written_to"]
        r["boxes"] = read_boxes(img.parent.parent / "labels" / f"{img.stem}.txt")
        w, h = int(r["width"]), int(r["height"])
        if r["letterbox_crop"]:
            x0, y0, x1, y1 = map(int, r["letterbox_crop"].split())
            w, h = x1 - x0, y1 - y0
        r["size"] = (w, h)
        for k in ("mean", "std", "hull_fill", "sp_frac"):
            r[k] = float(r[k])
    return rows, names


def person_boxes(rows: list[dict], person: int) -> list[dict]:
    """Every Person box with its width and height in pixels at the detector input."""
    out = []
    for r in rows:
        w, h = r["size"]
        scale = INPUT / max(w, h)
        for b in r["boxes"]:
            if b[0] == person:
                bw, bh = b[3] * w * scale, b[4] * h * scale
                out.append(
                    {"status": r["status"], "w": bw, "h": bh, "cx": b[1], "cy": b[2]}
                    | {"group": size_group(bw, bh)}
                )
    return out


def save(fig: plt.Figure, folder: Path, name: str) -> str:
    fig.tight_layout()
    fig.savefig(folder / name, dpi=130)
    plt.close(fig)
    return name


def legend_top(ax: plt.Axes) -> None:
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2)


def split_by_status(rows: list[dict]) -> dict[str, list[dict]]:
    return {s: [r for r in rows if r["status"] == s] for s in ("kept", "removed")}


def charts(rows: list[dict], names: list[str], folder: Path, cfg: dict) -> tuple[list, dict]:
    """(title, file, caption) per chart, and the numbers behind them."""
    person = names.index("person")
    by = split_by_status(rows)
    pboxes = person_boxes(rows, person)
    tables: dict = {}
    out = []

    # 1. what happened to each image
    decisions = Counter(r["reason"] or "kept" for r in rows)
    order = ["kept"] + sorted((k for k in decisions if k != "kept"), key=lambda k: -decisions[k])
    tables["decisions"] = {k: decisions[k] for k in order}
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(order) + 0.8))
    vals = [decisions[k] for k in order][::-1]
    cols = [KEPT if k == "kept" else REMOVED for k in order][::-1]
    ax.barh(order[::-1], vals, color=cols, height=0.6)
    for y, v in enumerate(vals):
        ax.text(v, y, f" {v}", va="center", color=INK2)
    ax.set_title(f"What happened to the {len(rows)} images")
    ax.grid(axis="y", visible=False)
    out.append(
        (
            "Decisions",
            save(fig, folder, "01_decisions.png"),
            "Blue: kept. Orange: removed, by reason.",
        )
    )

    # 2. splits before and after
    src = Counter(r["source_split"] for r in rows)
    fin = Counter(r["final_split"] for r in by["kept"])
    splits = ["train", "valid", "test"]
    tables["splits"] = {"published": dict(src), "kept": dict(fin)}
    fig, ax = plt.subplots(figsize=(7, 3))
    x = np.arange(len(splits))
    ax.bar(x - 0.18, [src[s] for s in splits], 0.34, color=GRID, label="published")
    ax.bar(x + 0.18, [fin[s] for s in splits], 0.34, color=KEPT, label="kept")
    for i, s in enumerate(splits):
        ax.text(i - 0.18, src[s], str(src[s]), ha="center", va="bottom", color=INK2)
        ax.text(i + 0.18, fin[s], str(fin[s]), ha="center", va="bottom", color=INK2)
    ax.set_xticks(x, splits)
    ax.set_title("Images per split", pad=24)
    legend_top(ax)
    out.append(
        (
            "Splits",
            save(fig, folder, "02_splits.png"),
            "Near-duplicate groups are moved into one split, so a kept image can change split.",
        )
    )

    # 3. image size
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for s, c in (("kept", KEPT), ("removed", REMOVED)):
        ws = [r["size"][0] for r in by[s]]
        hs = [r["size"][1] for r in by[s]]
        ax.scatter(ws, hs, s=12, color=c, alpha=0.5, edgecolors="none", label=s)
    ax.set_xlabel("width (px)")
    ax.set_ylabel("height (px)")
    ax.set_title("Image size (kept: after the letterbox crop)", pad=24)
    legend_top(ax)
    tables["image_sizes"] = {
        s: dict(Counter(f"{r['size'][0]}x{r['size'][1]}" for r in by[s]).most_common(10))
        for s in by
    }
    out.append(
        (
            "Image size",
            save(fig, folder, "03_image_size.png"),
            "Most published images are 640x640 squares; cropping the bars restores the "
            "photo's own shape.",
        )
    )

    # 4. brightness and contrast, with the cleaning thresholds
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for s, c in (("removed", REMOVED), ("kept", KEPT)):
        ax.scatter(
            [r["mean"] for r in by[s]],
            [r["std"] for r in by[s]],
            s=12,
            color=c,
            alpha=0.5,
            edgecolors="none",
            label=s,
        )
    for v in (cfg["dark_mean"], cfg["washed_mean"]):
        ax.axvline(v, color=INK2, lw=1, ls="--")
    ax.axhline(cfg["low_std"], color=INK2, lw=1, ls="--")
    ax.set_xlabel("grey mean (dashed: dark_mean, washed_mean)")
    ax.set_ylabel("grey spread (dashed: low_std)")
    ax.set_title("Brightness and contrast", pad=24)
    legend_top(ax)
    out.append(
        (
            "Brightness and contrast",
            save(fig, folder, "04_brightness_contrast.png"),
            "Images outside the dashed lines are removed as too dark, washed out or flat.",
        )
    )

    # 5. tilt evidence
    fig, ax = plt.subplots(figsize=(7, 3.4))
    bins = np.linspace(0.5, 1.0, 51)
    tilted = [r["hull_fill"] for r in rows if r["reason"] == "tilted"]
    other = [r["hull_fill"] for r in rows if r["reason"] != "tilted"]
    ax.hist(np.clip(other, 0.5, 1), bins, color=KEPT, label="not tilted")
    ax.hist(np.clip(tilted, 0.5, 1), bins, color=REMOVED, alpha=0.85, label="removed as tilted")
    ax.axvline(cfg["tilt_hull_fill"], color=INK2, lw=1, ls="--")
    ax.set_yscale("log")
    ax.set_xlabel("content hull fill (dashed: tilt_hull_fill; 1 = an upright rectangle)")
    ax.set_ylabel("images (log scale)")
    ax.set_title("Tilt evidence", pad=24)
    legend_top(ax)
    tables["tilt"] = {
        "removed_as_tilted": len(tilted),
        "with_sliver_corners": sum(
            int(r["sliver_corners"]) >= cfg["tilt_min_corners"]
            for r in rows
            if r["reason"] == "tilted"
        ),
    }
    out.append(
        (
            "Tilt",
            save(fig, folder, "05_tilt.png"),
            "Tilted copies are also caught by black slivers at the corners, so some sit right "
            "of the line.",
        )
    )

    # 6. person size at the detector input
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bins = np.geomspace(4, INPUT, 40)
    for s, c in (("kept", KEPT), ("removed", REMOVED)):
        hs = [p["h"] for p in pboxes if p["status"] == s]
        ax.hist(hs, bins, color=c, histtype="step", lw=2, label=s)
    ax.set_xscale("log")
    ax.set_xlabel(f"Person box height at {INPUT} px input (log scale)")
    ax.set_ylabel("boxes")
    ax.set_title("How big the people are", pad=24)
    legend_top(ax)
    tables["person_size"] = {
        s: {
            "boxes": sum(p["status"] == s for p in pboxes),
            "median_height_px": round(
                float(np.median([p["h"] for p in pboxes if p["status"] == s] or [0])), 1
            ),
            "groups": dict(Counter(p["group"] for p in pboxes if p["status"] == s)),
        }
        for s in by
    }
    out.append(
        (
            "Person size",
            save(fig, folder, "06_person_size.png"),
            "Mostly close-ups: far workers are tested on Peru, not learned here.",
        )
    )

    # 7. people per image
    fig, ax = plt.subplots(figsize=(7, 3.2))
    per = {s: Counter(sum(b[0] == person for b in r["boxes"]) for r in by[s]) for s in by}
    top = max(max(c) for c in per.values())
    x = np.arange(top + 1)
    for s, c, off in (("kept", KEPT, 0.2), ("removed", REMOVED, -0.2)):
        ax.bar(x + off, [per[s][k] for k in x], 0.38, color=c, label=s)
    ax.set_xticks(x)
    ax.set_xlabel("Person boxes in the image")
    ax.set_ylabel("images")
    ax.set_title("People per image", pad=24)
    legend_top(ax)
    tables["people_per_image"] = {s: dict(sorted(per[s].items())) for s in by}
    out.append(
        (
            "People per image",
            save(fig, folder, "07_people_per_image.png"),
            "Images with 0 Person boxes get people added by pseudo-labelling in Colab.",
        )
    )

    # 8. where the people are
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.4))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQ)
    for ax, s in zip(axes, ("kept", "removed"), strict=True):
        pts = [(p["cx"], p["cy"]) for p in pboxes if p["status"] == s]
        grid, *_ = np.histogram2d(
            [p[1] for p in pts], [p[0] for p in pts], bins=12, range=[[0, 1], [0, 1]]
        )
        ax.imshow(grid, cmap=cmap, extent=(0, 1, 1, 0))
        ax.set_title(f"{s} ({len(pts)} people)")
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.grid(False)
    fig.suptitle("Where Person box centres fall in the image", x=0.02, ha="left", weight="bold")
    out.append(
        (
            "Person position",
            save(fig, folder, "08_person_position.png"),
            "Darker: more people. Close-up photos centre the worker.",
        )
    )

    tables["summary"] = {
        "images": len(rows),
        "kept": len(by["kept"]),
        "removed": len(by["removed"]),
        "letterbox_cropped": sum(bool(r["letterbox_crop"]) for r in by["kept"]),
        "kept_without_person_box": per["kept"].get(0, 0),
    }
    return out, tables


def samples(rows: list[dict], names: list[str], out: Path, folder: Path) -> list[tuple]:
    """(decision, count, [(thumbnail file, image)]) for kept and every removal reason."""
    rng = random.Random(0)
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r["reason"] or "kept", []).append(r)
    groups_out = []
    for key in ["kept"] + sorted(k for k in groups if k != "kept"):
        members = groups[key]
        picked = rng.sample(members, min(SAMPLES, len(members)))
        files = []
        for r in picked:
            img = decode((out / r["written_to"]).read_bytes())
            name = f"sample_{key}_{len(files)}.jpg"
            cv2.imwrite(str(folder / name), draw(img, r["boxes"], names))
            files.append((name, r["image"]))
        groups_out.append((key, len(members), files))
    return groups_out


def page(out: Path, chart_list: list, tables: dict, photo_groups: list) -> str:
    s = tables["summary"]
    figs = "".join(
        f'<figure><img src="{f}" alt="{html.escape(t)}"><figcaption>{html.escape(c)}'
        "</figcaption></figure>"
        for t, f, c in chart_list
    )
    rows = "".join(
        f"<tr><td>{html.escape(k)}</td><td>{v}</td></tr>" for k, v in tables["decisions"].items()
    )
    photos = "".join(
        f"<h3>{html.escape(k)} ({n})</h3><div class=strip>"
        + "".join(
            f'<figure><img loading="lazy" src="{f}"><figcaption>{html.escape(src)}'
            "</figcaption></figure>"
            for f, src in files
        )
        + "</div>"
        for k, n, files in photo_groups
    )
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Cleaning EDA</title>
<style>
body{{margin:0 auto;max-width:1100px;padding:16px;font:14px/1.45 system-ui,sans-serif;
background:{SURFACE};color:{INK}}}
h1{{font-size:20px;margin:0 0 4px}}h2{{font-size:16px;margin:32px 0 8px}}
h3{{font-size:14px;margin:18px 0 6px}}
.note{{color:{INK2}}}
.charts{{display:grid;grid-template-columns:repeat(auto-fill,minmax(480px,1fr));gap:18px}}
figure{{margin:0}}img{{max-width:100%;display:block}}
figcaption{{font-size:12px;color:{INK2};margin-top:4px;word-break:break-all}}
table{{border-collapse:collapse}}td{{padding:3px 12px 3px 0;border-bottom:1px solid {GRID}}}
.strip{{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:8px}}
.strip img{{height:160px;width:100%;object-fit:contain;background:#000}}
@media (max-width:520px){{.charts{{grid-template-columns:1fr}}}}
</style>
<h1>Cleaning EDA: {html.escape(out.name)}</h1>
<p class="note">{s["images"]} images: {s["kept"]} kept, {s["removed"]} removed;
{s["letterbox_cropped"]} kept photos had letterbox bars cropped; {s["kept_without_person_box"]}
kept images have no Person box yet. Box sizes are measured at the detector's {INPUT} px input.
Every image, kept or removed, is on the <a href="../review/index.html">review page</a>.
The numbers behind each chart are in <a href="tables.json">tables.json</a>.</p>
<table>{rows}</table>
<h2>Charts</h2><div class="charts">{figs}</div>
<h2>Sample photos per decision ({SAMPLES} at random)</h2>{photos}
</html>"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="EDA of a cleaning run: kept against removed")
    parser.add_argument("--out", type=Path, required=True, help="the cleaning output folder")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)["dataset_cleaning"]
    folder = args.out / "eda"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True, exist_ok=True)
    rows, names = load(args.out)
    chart_list, tables = charts(rows, names, folder, cfg)
    photo_groups = samples(rows, names, args.out, folder)
    (folder / "tables.json").write_text(json.dumps(tables, indent=2), encoding="utf-8")
    (folder / "index.html").write_text(page(args.out, chart_list, tables, photo_groups), "utf-8")
    print(f"{folder / 'index.html'}: {tables['summary']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
