"""Charts of the detector's training data for docs/01-training-data.md.

The numbers are the recorded counts of the cleaning, pseudo-labelling, merge and spot check
(the cleaners' summaries, pseudo_label.py's stats, build_training_set.py and spot_check.py's
score); the raw files are in the shared Drive folder. Draws four PNGs:

- cleaning.png: files, distinct photos and kept photos of the two cleaned datasets
- labels_added.png: people and machines added automatically, per dataset
- boxes_per_class.png: train boxes per class in train_set_v1
- spot_check.png: objects with no box and wrong boxes per source, against the 10% limit

    python training/plot_training_data.py --out docs/results/training_data
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# reference palette, light mode
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
BLUE, ORANGE = "#2a78d6", "#eb6834"

CLEANING = {
    "CS_Detection": [("Files in the export", 75112), ("Distinct photos", 12234), ("Kept", 10327)],
    "Construction-PPE": [("Published photos", 1416), ("Kept", 1026)],
}
# dataset -> (people added, machines added)
LABELS_ADDED = {
    "CS_Detection": (2146, 526),
    "Construction_workers": (0, 1165),
    "Construction-PPE": (1206, 100),
}
TRAIN_BOXES = {
    "person": 6836,
    "dump_truck": 2700,
    "excavator": 2396,
    "wheel_loader": 1290,
    "backhoe_loader": 977,
    "grader": 914,
    "compactor": 881,
    "dozer": 821,
    "mobile_crane": 814,
    "truck": 592,
    "cement_truck": 583,
    "tower_crane": 363,
}
# source -> (objects with no box %, wrong boxes %)
SPOT_CHECK = {
    "Construction-PPE": (0.0, 4.7),
    "Construction_workers": (2.4, 1.6),
    "CS_Detection": (5.2, 0.0),
    "All 200 images": (2.3, 2.2),
}
SPOT_CHECK_LIMIT = 10.0


def style(ax, grid_axis: str = "x") -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def figure(width: float, height: float, title: str):
    fig, ax = plt.subplots(figsize=(width, height), facecolor=SURFACE)
    fig.suptitle(title, x=0.02, ha="left", fontsize=11, color=INK, fontweight="bold")
    return fig, ax


def save(fig, out: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(out / name, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def cleaning(out: Path) -> None:
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(7, 3.4),
        facecolor=SURFACE,
        gridspec_kw={"height_ratios": [3, 2]},
    )
    fig.suptitle(
        "Cleaning: from files to kept photos",
        x=0.02,
        ha="left",
        fontsize=11,
        color=INK,
        fontweight="bold",
    )
    for ax, (dataset, rows) in zip(axes, CLEANING.items(), strict=True):
        style(ax)
        names = [n for n, _ in rows][::-1]
        values = [v for _, v in rows][::-1]
        ax.barh(names, values, height=0.6, color=BLUE, edgecolor=SURFACE, linewidth=2)
        top = max(values)
        for y, v in enumerate(values):
            ax.text(v + top * 0.01, y, f"{v:,}", va="center", fontsize=9, color=INK)
        ax.set_xlim(0, top * 1.15)
        ax.set_title(dataset, loc="left", fontsize=10, color=INK_2)
        ax.xaxis.set_major_formatter(lambda x, _: f"{x:,.0f}")
    save(fig, out, "cleaning.png")


def grouped(title: str, data: dict, series: tuple[str, str], fmt):
    fig, ax = figure(7, 3, title)
    style(ax, "y")
    sources = list(data)
    width = 0.36
    for k, (label, colour) in enumerate(zip(series, (BLUE, ORANGE), strict=True)):
        xs = [i + (k - 0.5) * width for i in range(len(sources))]
        values = [data[s][k] for s in sources]
        ax.bar(xs, values, width=width, color=colour, edgecolor=SURFACE, linewidth=2, label=label)
        for x, v in zip(xs, values, strict=True):
            ax.text(x, v, fmt(v), ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(range(len(sources)), sources)
    ax.yaxis.set_major_formatter(lambda y, _: f"{y:,.0f}")
    ax.legend(
        frameon=False, fontsize=9, labelcolor=INK_2, ncol=2, loc="lower left", bbox_to_anchor=(0, 1)
    )
    ax.margins(y=0.15)
    return fig, ax


def labels_added(out: Path) -> None:
    fig, _ = grouped(
        "Labels added automatically",
        LABELS_ADDED,
        ("People (COCO YOLO26x)", "Machines (YOLO26m teacher)"),
        lambda v: f"{v:,}",
    )
    save(fig, out, "labels_added.png")


def boxes_per_class(out: Path) -> None:
    fig, ax = figure(7, 4, "train_set_v1: train boxes per class")
    style(ax)
    names = list(TRAIN_BOXES)[::-1]
    values = [TRAIN_BOXES[n] for n in names]
    colours = [ORANGE if n == "person" else BLUE for n in names]
    ax.barh(names, values, height=0.65, color=colours, edgecolor=SURFACE, linewidth=2)
    for y, v in enumerate(values):
        ax.text(v + 60, y, f"{v:,}", va="center", fontsize=8.5, color=INK)
    ax.set_xlim(0, max(values) * 1.12)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:,.0f}")
    save(fig, out, "boxes_per_class.png")


def spot_check(out: Path) -> None:
    fig, ax = grouped(
        "Spot check of 200 training images",
        SPOT_CHECK,
        ("Objects with no box", "Wrong boxes"),
        lambda v: f"{v:.1f}%",
    )
    ax.axhline(SPOT_CHECK_LIMIT, color=INK_2, linewidth=1.2, linestyle="--")
    ax.text(
        len(SPOT_CHECK) - 0.5,
        SPOT_CHECK_LIMIT,
        "limit 10%",
        ha="right",
        va="bottom",
        fontsize=9,
        color=INK_2,
    )
    ax.set_ylim(0, 12)
    ax.yaxis.set_major_formatter(lambda y, _: f"{y:.0f}%")
    save(fig, out, "spot_check.png")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=Path("docs/results/training_data"))
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    cleaning(args.out)
    labels_added(args.out)
    boxes_per_class(args.out)
    spot_check(args.out)
    print(f"4 charts written to {args.out}")


if __name__ == "__main__":
    main()
