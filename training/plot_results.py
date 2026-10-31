"""Charts of the detector scores for the report and the demo (S1-5, S1-10).

Reads the .json files evaluate_detector.py writes (the run's `results/detector` and
`results/teacher` folders) and draws four PNGs:

- overview.png: precision, recall and mAP@0.5 of every detector, CS_Detection test split and
  Peru side by side
- cs_recall_per_class.png: recall per machine class on the CS_Detection test split
- recall_by_size.png: recall by box size, machines on CS_Detection and people on Peru
- mistakes.png: the fine-tuned model's most common mistakes on the CS_Detection test split

Each detector keeps its colour in every chart; a run at 1280 px is hatched. Runs on a laptop:

    python training/plot_results.py --results <results/detector> <results/teacher> \
        --out data/reports/detector_charts
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# file-name prefix -> label and colour (reference palette, slots 1 to 5); dict order is the
# drawing order, so the two fine-tuned runs sit side by side
DETECTORS = {
    "yolo26n_v1": ("Fine-tuned YOLO26n v1", "#2a78d6"),
    "yolo26n_v2": ("Fine-tuned YOLO26n v2", "#e87ba4"),
    "yolo26n_stock": ("Stock YOLO26n", "#eb6834"),
    "yoloe26n_zeroshot": ("YOLOE-26n zero-shot", "#1baf7a"),
    "yolo26m_cs_v1": ("YOLO26m teacher", "#eda100"),
}
SPARE = ["#008300", "#6250d6", "#e34948"]  # slots 6 to 8, for other runs
FINE_TUNED = ["yolo26n_v2", "yolo26n_v1"]  # newest first: the run the single-model charts show
TUNED = FINE_TUNED[0]
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SIZES = ("small", "medium", "large")
BACKGROUND = "background"
TESTS = {"cs_test": "CS_Detection test split (machines)", "peru": "Peru Construction"}


def newest_tuned(runs: list[dict], test: str = "cs_test") -> dict | None:
    """The newest fine-tuned run scored on `test`, at 640 px when there is one."""
    for d in FINE_TUNED:
        found = [r for r in runs if r["detector"] == d and r["test"] == test]
        if found:
            return min(found, key=lambda r: r["size"] != 640)
    return None


def load(dirs: list[Path]) -> list[dict]:
    """One entry per detector, test set and input size; the first file found wins, so the
    same baseline scored by two notebooks is drawn once."""
    runs, seen = [], set()
    for d in dirs:
        for path in sorted(Path(d).glob("*.json")):
            r = json.loads(path.read_text(encoding="utf-8"))
            if "overall" not in r:
                continue
            test = "peru" if "peru" in r.get("eval_config", path.stem) else "cs_test"
            detector = re.split(r"_(?:cs_test|peru)", path.stem)[0]
            imgsz = int(r.get("imgsz", 640))
            if (detector, test, imgsz) in seen:
                continue
            seen.add((detector, test, imgsz))
            runs.append(r | {"detector": detector, "test": test, "size": imgsz})
    order = list(DETECTORS)
    runs.sort(
        key=lambda r: (order.index(r["detector"]) if r["detector"] in order else 99, r["size"])
    )
    return runs


def style(runs: list[dict]) -> dict[str, tuple[str, str]]:
    """Detector -> label and colour; colour follows the detector, never its position."""
    out, spare = {}, iter(SPARE)
    for r in runs:
        d = r["detector"]
        if d not in out:
            out[d] = DETECTORS.get(d) or (d, next(spare, INK_2))
    return out


def name(r: dict, styles: dict) -> str:
    label = styles[r["detector"]][0]
    return label if r["size"] == 640 else f"{label}, {r['size']} px"


def bar_kw(r: dict, styles: dict) -> dict:
    return {
        "facecolor": styles[r["detector"]][1],
        "hatch": "///" if r["size"] != 640 else None,
        "edgecolor": SURFACE,
        "linewidth": 1.5,
    }


def axes_style(ax, title: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=INK, fontsize=11, pad=10)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_2, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def grouped(ax, groups: list[str], series: list[tuple[dict, list]], styles: dict, labels=True):
    """Vertical bars, one cluster per group, one bar per series; None draws no bar."""
    width = 0.8 / max(len(series), 1)
    for i, (r, values) in enumerate(series):
        for g, v in enumerate(values):
            if v is None:
                continue
            x = g - 0.4 + width * (i + 0.5)
            ax.bar(x, v, width, **bar_kw(r, styles))
            if labels:
                ax.text(x, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=INK_2)
    ax.set_xticks(range(len(groups)), groups, color=INK_2)
    ax.set_ylim(0, 1.05)


def legend(fig, runs: list[dict], styles: dict) -> None:
    handles, seen = [], set()
    for r in runs:
        label = name(r, styles)
        if label not in seen:
            seen.add(label)
            handles.append(Patch(label=label, **bar_kw(r, styles)))
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.01, 0.995),
        ncol=len(handles),
        frameon=False,
        fontsize=9,
        labelcolor=INK,
    )


def figure(width: float, height: float, ncols: int = 1):
    fig, axes = plt.subplots(1, ncols, figsize=(width, height), squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    return fig, list(axes[0])


def save(fig, path: Path, note: str | None = None) -> Path:
    if note:
        fig.text(0.01, -0.02, note, fontsize=8, color=INK_2, ha="left", va="top", wrap=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path


def overview(runs: list[dict], styles: dict, out: Path) -> Path:
    metrics = [("precision", "Precision"), ("recall", "Recall"), ("map50", "mAP@0.5")]
    tests = [t for t in TESTS if any(r["test"] == t for r in runs)]
    per_panel = max(sum(r["test"] == t for r in runs) for t in tests)
    # room for every bar's value label once a panel holds more than four bars per metric
    fig, axes = figure(max(6, 1.3 * per_panel) * len(tests), 4.2, len(tests))
    for ax, test in zip(axes, tests, strict=True):
        series = [(r, [r["overall"][k] for k, _ in metrics]) for r in runs if r["test"] == test]
        grouped(ax, [m for _, m in metrics], series, styles)
        axes_style(ax, TESTS[test])
    legend(fig, runs, styles)
    fig.subplots_adjust(top=0.8, wspace=0.12)
    note = (
        "Confidence 0.25, IoU 0.5. Stock YOLO26n knows only `truck` among our machines, so on "
        "CS_Detection it is scored on that class alone. Peru is reported only: most of its "
        "workers are about 12 px tall at 640 px, outside our use case."
    )
    return save(fig, out / "overview.png", note)


def per_class(runs: list[dict], styles: dict, out: Path) -> Path | None:
    cs = [r for r in runs if r["test"] == "cs_test" and r["detector"] != "yolo26n_stock"]
    if not cs:
        return None
    ref = newest_tuned(cs) or cs[0]
    classes = [c for c, v in ref["per_class"].items() if v["gt"]]
    classes.sort(key=lambda c: ref["per_class"][c]["recall"] or 0)
    fig, (ax,) = figure(8, 0.2 * len(classes) * len(cs) + 1.5)
    height = 0.8 / len(cs)
    for i, r in enumerate(cs):
        for k, c in enumerate(classes):
            v = r["per_class"].get(c, {}).get("recall")
            if v is not None:
                ax.barh(k - 0.4 + height * (len(cs) - i - 0.5), v, height, **bar_kw(r, styles))
    ax.set_yticks(range(len(classes)), [f"{c} ({ref['per_class'][c]['gt']})" for c in classes])
    ax.set_xlim(0, 1.0)
    axes_style(ax, "Recall per machine class, CS_Detection test split")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.spines["bottom"].set_visible(False)
    legend(fig, cs, styles)
    fig.subplots_adjust(top=1 - 0.9 / fig.get_figheight())
    note = "Boxes per class in brackets. Stock YOLO26n is left out: it has no machine classes."
    return save(fig, out / "cs_recall_per_class.png", note)


def by_size(runs: list[dict], styles: dict, out: Path) -> Path:
    cs = [r for r in runs if r["test"] == "cs_test" and r["detector"] != "yolo26n_stock"]
    peru = [r for r in runs if r["test"] == "peru" and "person" in r["per_class"]]
    panels = [p for p in ((cs, "machines"), (peru, "people")) if p[0]]
    fig, axes = figure(6 * len(panels), 4.2, len(panels))
    for ax, (group, what) in zip(axes, panels, strict=True):
        if what == "machines":
            counts = group[0]["overall"]["recall_by_size"]
            series = [
                (r, [r["overall"]["recall_by_size"][s]["recall"] for s in SIZES]) for r in group
            ]
            title = "Machines by box size, CS_Detection test split"
        else:
            counts = {s: {"gt": group[0]["per_class"]["person"]["gt_by_size"][s]} for s in SIZES}
            series = [
                (r, [r["per_class"]["person"]["recall_by_size"][s] for s in SIZES]) for r in group
            ]
            title = "People by box size, Peru Construction"
        grouped(ax, [f"{s}\n{counts[s]['gt']:,} boxes" for s in SIZES], series, styles)
        axes_style(ax, title)
        ax.set_ylabel("Recall", color=INK_2)
    legend(fig, [r for r in runs if r in cs or r in peru], styles)
    fig.subplots_adjust(top=0.8, wspace=0.15)
    note = (
        "Box area at the detector input: small under 32 x 32 px, medium up to 96 x 96 px, large "
        "above. Box counts are at 640 px. Peru's people are almost all small, which no detector "
        "finds at 640 px."
    )
    return save(fig, out / "recall_by_size.png", note)


def describe(key: str) -> str:
    true, pred = key.split(" -> ")
    if pred == BACKGROUND:
        return f"missed {true}"
    if true == BACKGROUND:
        return f"false {pred}"
    return f"{true} called {pred}"


def mistakes(runs: list[dict], styles: dict, out: Path, top: int = 10) -> Path | None:
    r = newest_tuned(runs)
    if r is None:
        return None
    wrong = [(k, n) for k, n in r["confusion"].items() if len(set(k.split(" -> "))) == 2]
    wrong = sorted(wrong, key=lambda x: -x[1])[:top][::-1]
    fig, (ax,) = figure(7, 0.35 * len(wrong) + 1.2)
    ax.barh([describe(k) for k, _ in wrong], [n for _, n in wrong], 0.6, **bar_kw(r, styles))
    for y, (_, n) in enumerate(wrong):
        ax.text(n, y, f" {n}", va="center", fontsize=8, color=INK_2)
    axes_style(ax, f"{name(r, styles)}: most common mistakes, CS_Detection test split")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.spines["bottom"].set_visible(False)
    return save(fig, out / "mistakes.png", "Boxes, at confidence 0.25 and IoU 0.5.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Draw the detector scores as charts")
    parser.add_argument("--results", type=Path, nargs="+", required=True, help="folders of .json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    runs = load(args.results)
    if not runs:
        raise SystemExit(f"no evaluate_detector.py results in {args.results}")
    args.out.mkdir(parents=True, exist_ok=True)
    styles = style(runs)
    for chart in (overview, per_class, by_size, mistakes):
        path = chart(runs, styles, args.out)
        print(path if path else f"{chart.__name__}: no results to draw")
    return 0


if __name__ == "__main__":
    sys.exit(main())
