"""Charts of the video check by eye (S1-5, S1-10): the fine-tuned models against the baselines.

Reads one video_check.py run once its sheets are filled in (spot_check.py's people and
machine columns) and its key.json, which says which set is which detector. A key may name
each set's detector directly (yolo26n_v1, yolo26n_stock, ...) or as video_check.py writes it,
`yolo26n_tuned`, whose run is then read from the weights path. Draws:

- people.png: miss and invent rate for people over every reviewed frame
- machines.png: the same for machines
- size_and_speed.png, with --benchmark (benchmark_detectors.py's file): parameters per frame,
  GFLOPs and CPU time of each detector next to the share of people it missed

Runs on a laptop:

    python training/plot_video_check.py --check data/video_check_v2 \
        --benchmark data/results/benchmark/laptop_cpu.json --out docs/results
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
    FINE_TUNED,
    INK_2,
    SURFACE,
    axes_style,
    figure,
    grouped,
    legend,
    save,
)
from training.spot_check import rates  # noqa: E402

TUNED_SET = "yolo26n_tuned"  # video_check.py's name for the fine-tuned set, whichever run
ORDER = [*reversed(FINE_TUNED), "yolo26n_stock", "yoloe26n_zeroshot"]
NOTES = {
    "people": "",
    "machines": " Stock YOLO26n knows only truck among our machines, so it misses the rest.",
}


def run_name(detector: str, weights: dict) -> str:
    """plot_results.py's name for a key's detector, so each keeps its colour everywhere. The
    fine-tuned set is named after the run folder its weights came from (.../yolo26n_v1/...)."""
    if detector != TUNED_SET:
        return detector
    parts = Path(str(weights.get(TUNED_SET, ""))).parts
    return next((p for p in parts if p in FINE_TUNED), FINE_TUNED[-1])


def load(folder: Path) -> dict[str, dict]:
    """Detector -> spot_check.rates() of its sheet, for every sheet with a reviewed row."""
    key = json.loads((folder / "key.json").read_text(encoding="utf-8"))
    weights = key.get("weights", {})
    out = {}
    # a set is named by its letter, or by its detector once the letters were swapped for names
    for name, detector in key.items():
        sheet = folder / "review" / name / "spot_check.csv"
        if not isinstance(detector, str) or not sheet.exists():
            continue
        with sheet.open(encoding="utf-8") as f:
            r = rates(list(csv.DictReader(f)))
        if r:
            out[run_name(detector, weights)] = r
    return dict(sorted(out.items(), key=lambda kv: ORDER.index(kv[0]) if kv[0] in ORDER else 99))


def chart(results: dict[str, dict], what: str, out: Path) -> Path | None:
    """Miss and invent rate over every reviewed frame, one bar per detector."""
    have = {d: r for d, r in results.items() if r["all"].get(what, {}).get("objects")}
    if not have:
        return None
    runs = [{"detector": d, "size": 640} for d in have]
    styles = {d: DETECTORS.get(d, (d, INK_2)) for d in have}
    fig, (ax,) = figure(7, 4.4)
    overall = [
        (run, [have[run["detector"]]["all"][what][k] for k in ("miss_rate", "invent_rate")])
        for run in runs
    ]
    groups = [f"{what.capitalize()} missed\n(miss rate)", "Boxes wrong\n(invent rate)"]
    grouped(ax, groups, overall, styles)
    axes_style(ax, f"{what.capitalize()}, test-video frames")
    legend(fig, runs, styles)
    fig.subplots_adjust(top=0.78)
    counts = "; ".join(
        f"{styles[d][0]}: {r['all'][what]['missed']} of {r['all'][what]['objects']} {what} "
        f"missed, {r['all'][what]['invented']} of {r['all'][what]['boxes']} boxes wrong"
        for d, r in have.items()
    )
    note = f"Lower is better. {counts}. Counted by eye on one frame every 2 s."
    return save(fig, out, note + NOTES[what])


def size_and_speed(results: dict[str, dict], bench: dict, out: Path) -> Path | None:
    """One row per detector: its cost per frame next to the people it missed on the frames."""
    models = bench["models"]
    order = [d for d in ORDER if d in models] + [d for d in models if d not in ORDER]
    if not order:
        return None
    styles = {d: DETECTORS.get(d, (d, INK_2)) for d in order}
    people = {d: results.get(d, {}).get("all", {}).get("people", {}) for d in order}
    panels = [
        ("Parameters per frame (millions)", [models[d]["params_m"] for d in order], "{:.2f}"),
        (f"GFLOPs at {bench['input_size']} px", [models[d]["gflops"] for d in order], "{:.1f}"),
        ("CPU time per frame (ms)", [models[d]["cpu_ms_median"] for d in order], "{:.0f}"),
        ("People missed (miss rate)", [people[d].get("miss_rate") for d in order], "{:.0%}"),
    ]
    fig, axes = figure(15, 0.45 * len(order) + 1.6, len(panels))
    for i, (ax, (title, values, fmt)) in enumerate(zip(axes, panels, strict=True)):
        top = max((v for v in values if v is not None), default=1) or 1
        for k, (d, v) in enumerate(zip(order, values, strict=True)):
            if v is None:
                continue
            y = len(order) - 1 - k
            ax.barh(y, v, 0.6, facecolor=styles[d][1], edgecolor=SURFACE)
            ax.text(v + top * 0.02, y, fmt.format(v), va="center", fontsize=8, color=INK_2)
        labels = [styles[d][0] for d in order][::-1] if i == 0 else [""] * len(order)
        ax.set_yticks(range(len(order)), labels, color=INK_2)
        ax.set_xlim(0, top * 1.25)
        ax.set_xticks([])
        axes_style(ax, title)
        ax.grid(axis="y", visible=False)
        ax.spines["bottom"].set_visible(False)
    fig.subplots_adjust(wspace=0.08)
    counts = "; ".join(
        f"{styles[d][0]}: {people[d]['missed']} of {people[d]['objects']}"
        for d in order
        if people[d]
    )
    note = (
        f"Lower is better in every panel. People missed on the test-video frames ({counts}). "
        f"CPU time: median PyTorch inference step on {bench['cpu']} with "
        f"{next(iter(models.values()))['threads']} threads, not the Pi (S1-6 measures that). "
        "YOLOE's text prompts are fused into its head; its prompt encoders run once, when the "
        "classes are set, and are not counted per frame."
    )
    return save(fig, out, note)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Draw the video check as charts")
    parser.add_argument("--check", type=Path, required=True, help="a video_check.py --out folder")
    parser.add_argument("--benchmark", type=Path, help="benchmark_detectors.py's .json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    results = load(args.check)
    if not results:
        raise SystemExit(f"no filled-in sheet in {args.check / 'review'}")
    args.out.mkdir(parents=True, exist_ok=True)
    for what in ("people", "machines"):
        path = chart(results, what, args.out / f"{what}.png")
        print(path if path else f"{what}: nothing counted")
    if args.benchmark:
        bench = json.loads(args.benchmark.read_text(encoding="utf-8"))
        path = size_and_speed(results, bench, args.out / "size_and_speed.png")
        print(path if path else "size_and_speed: no detectors in the benchmark")
    return 0


if __name__ == "__main__":
    sys.exit(main())
