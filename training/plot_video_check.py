"""Charts of the video check by eye (S1-5, S1-10): the fine-tuned model against the baselines.

Reads one video_check.py run once its sheets are filled in (spot_check.py's people and
machine columns) and its key.json, which says which set is which detector. Draws two
charts, each comparing the three detectors:

- people.png: miss and invent rate for people, and the miss rate per clip
- machines.png: the same for machines

Runs on a laptop:

    python training/plot_video_check.py --check data/video_check_all \
        --out data/reports/video_check_charts
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.plot_results import (  # noqa: E402
    DETECTORS,
    GRID,
    INK_2,
    SURFACE,
    TUNED,
    axes_style,
    figure,
    grouped,
    legend,
    save,
)
from training.spot_check import rates  # noqa: E402

# video_check.py's detector names -> plot_results.py's, so each keeps its colour everywhere
NAMES = {"yolo26n_tuned": TUNED}
ORDER = [TUNED, "yolo26n_stock", "yoloe26n_zeroshot"]
NOTES = {
    "people": "",
    "machines": " Stock YOLO26n knows only truck among our machines, so it misses the rest.",
}


def load(folder: Path) -> dict[str, dict]:
    """Detector -> spot_check.rates() of its sheet, for every sheet with a reviewed row."""
    key = json.loads((folder / "key.json").read_text(encoding="utf-8"))
    out = {}
    # a set is named by its letter, or by its detector once the letters were swapped for names
    for name, detector in key.items():
        sheet = folder / "review" / name / "spot_check.csv"
        if not isinstance(detector, str) or not sheet.exists():
            continue
        with sheet.open(encoding="utf-8") as f:
            r = rates(list(csv.DictReader(f)))
        if r:
            out[NAMES.get(detector, detector)] = r
    return dict(sorted(out.items(), key=lambda kv: ORDER.index(kv[0]) if kv[0] in ORDER else 99))


def across(ax, labels: list[str], series: list[tuple[dict, list]], styles: dict) -> None:
    """Horizontal bars, one row per label (first at the top), one bar per detector with its
    value; no bar where a detector has no count."""
    height = 0.8 / max(len(series), 1)
    for i, (run, values) in enumerate(series):
        for k, v in enumerate(values):
            if v is None:
                continue
            y = len(labels) - 1 - k + 0.4 - height * (i + 0.5)
            ax.barh(y, v, height, facecolor=styles[run["detector"]][1], edgecolor=SURFACE)
            ax.text(v + 0.01, y, f"{v:.2f}", va="center", fontsize=7, color=INK_2)
    ax.set_yticks(range(len(labels)), labels[::-1], color=INK_2)
    ax.set_xlim(0, 1.08)


def chart(results: dict[str, dict], what: str, out: Path) -> Path | None:
    """Left: miss and invent rate over every clip. Right: miss rate per clip."""
    have = {d: r for d, r in results.items() if r["all"].get(what, {}).get("objects")}
    if not have:
        return None
    runs = [{"detector": d, "size": 640} for d in have]
    styles = {d: DETECTORS.get(d, (d, INK_2)) for d in have}
    clips = sorted({c for r in have.values() for c in r if c != "all"})
    fig, (left, right) = figure(13, max(4.4, 0.22 * len(clips) * len(runs) + 1.6), 2)

    overall = [
        (run, [have[run["detector"]]["all"][what][k] for k in ("miss_rate", "invent_rate")])
        for run in runs
    ]
    groups = [f"{what.capitalize()} missed\n(miss rate)", "Boxes wrong\n(invent rate)"]
    grouped(left, groups, overall, styles)
    axes_style(left, f"{what.capitalize()}, all clips")

    per_clip = [
        (run, [have[run["detector"]].get(c, {}).get(what, {}).get("miss_rate") for c in clips])
        for run in runs
    ]
    ref = have.get(TUNED) or next(iter(have.values()))
    labels = [f"{c} ({ref.get(c, {}).get(what, {}).get('objects', 0)})" for c in clips]
    across(right, labels, per_clip, styles)
    axes_style(right, f"{what.capitalize()} missed, by clip (miss rate)")
    right.grid(axis="y", visible=False)
    right.grid(axis="x", color=GRID, linewidth=0.8)
    right.spines["bottom"].set_visible(False)

    legend(fig, runs, styles)
    fig.subplots_adjust(top=1 - 0.9 / fig.get_figheight(), wspace=0.3)
    counts = "; ".join(
        f"{styles[d][0]}: {r['all'][what]['missed']} of {r['all'][what]['objects']} {what} "
        f"missed, {r['all'][what]['invented']} of {r['all'][what]['boxes']} boxes wrong"
        for d, r in have.items()
    )
    note = (
        f"Lower is better. {counts}. Counted by eye on one frame every 2 s; in brackets, the "
        f"{what} really there per clip, as counted on the fine-tuned model's sheet."
    )
    return save(fig, out, note + NOTES[what])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Draw the video check as charts")
    parser.add_argument("--check", type=Path, required=True, help="a video_check.py --out folder")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    results = load(args.check)
    if not results:
        raise SystemExit(f"no filled-in sheet in {args.check / 'review'}")
    args.out.mkdir(parents=True, exist_ok=True)
    for what in ("people", "machines"):
        path = chart(results, what, args.out / f"{what}.png")
        print(path if path else f"{what}: nothing counted")
    return 0


if __name__ == "__main__":
    sys.exit(main())
