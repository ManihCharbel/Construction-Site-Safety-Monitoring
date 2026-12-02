"""Chart of the image benchmark for docs/04-system-vs-baselines.md.

Reads the saved outputs of `image_benchmark.py run` and draws one PNG: each system's share of
missing items caught against its share of worn items falsely flagged, with 95% Wilson intervals.
Up and to the left is better.

    python -m eval.plot_image_benchmark --raw data/image_benchmark/raw.pkl \
        --out docs/results/image_benchmark.png
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from edge_camera.config import load_config  # noqa: E402
from eval.image_benchmark import CONFIG, score_system, systems  # noqa: E402
from eval.stats import wilson  # noqa: E402

# reference palette, light mode
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
OURS, BASELINE = "#2a78d6", "#8a8984"

LABELS = {
    "S2": "S2 (node)",
    "S": "S",
    "TinyCLIP zero-shot": "TinyCLIP",
    "B1 colour rule": "B1 colour rule",
    "B3 YOLOE-26n on crops": "B3 YOLOE-26n crops",
    "B4 YOLOE-26s whole frame": "B4 YOLOE-26s frame",
}
# label offsets in points, so no two labels collide
OFFSETS = {
    "S2": (0, 16),
    "S": (0, -20),
    "TinyCLIP zero-shot": (0, 16),
    "B1 colour rule": (0, 16),
    "B3 YOLOE-26n on crops": (0, 16),
    "B4 YOLOE-26s whole frame": (0, -20),
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("docs/results/image_benchmark.png"))
    args = parser.parse_args(argv)
    raw = pickle.loads(args.raw.read_bytes())

    fig, ax = plt.subplots(figsize=(7, 4.2), facecolor=SURFACE)
    fig.suptitle(
        "Missing helmets and vests caught against false alarms, 1,846 images",
        x=0.02,
        ha="left",
        fontsize=11,
        color=INK,
        fontweight="bold",
    )
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)

    for name, fn in systems(load_config(CONFIG)["ppe"], raw["text"]).items():
        s = score_system(raw["images"], fn)
        x, y = 100 * s.false_alarms / s.wearing, 100 * s.caught / s.not_wearing
        x_lo, x_hi = (100 * v for v in wilson(s.false_alarms, s.wearing))
        y_lo, y_hi = (100 * v for v in wilson(s.caught, s.not_wearing))
        ours = name in ("S", "S2")
        colour = OURS if ours else BASELINE
        ax.errorbar(
            x,
            y,
            xerr=[[x - x_lo], [x_hi - x]],
            yerr=[[y - y_lo], [y_hi - y]],
            fmt="o",
            markersize=8,
            color=colour,
            ecolor=colour,
            elinewidth=1.5,
            capsize=0,
            markeredgecolor=SURFACE,
            markeredgewidth=2,
        )
        dx, dy = OFFSETS[name]
        ax.annotate(
            f"{LABELS[name]}  {y:.0f}% / {x:.1f}%",
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            color=INK,
            fontweight="bold" if ours else "normal",
        )

    ax.set_xlim(0, 24)
    ax.set_ylim(45, 90)
    ax.set_xlabel("False alarms on worn items", fontsize=9, color=INK_2)
    ax.set_ylabel("Missing items caught", fontsize=9, color=INK_2)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.text(
        0.6, 88.5, "↖ better: more caught, fewer false alarms", fontsize=9, color=INK_2, va="top"
    )
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150, facecolor=SURFACE)
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
