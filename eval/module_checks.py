"""Module checks for S on the locked test set (eval/docs/PROTOCOL.md, Section 8).

- Machine activity (8.1): on every truth machine sample labelled active or parked, frame
  differencing run on the truth box over the window before the sample (frames read from the
  video, people boxes from the stage cache), and the cached output on the detected box. With
  fewer than 20 parked samples the specificity is reported as not measured.
- Operators (8.3): share of truth operator samples that S flags in a danger or restricted zone.
- Gate rotation (8.3): in frames where more people are eligible for PPE (passed or deferred by
  the gate) than the crop cap, the longest gap between two judgements of the same truth worker.
  Workers are followed through the truth labels, never through the node (D5: no tracker).
- Calibration (8.2) needs metric references per shot; the result says why it was not run.

    python -m eval.module_checks --set test --run data/system_eval/runs/test/S \
        --out data/system_eval/module_checks.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1] if ROOT.parent.name == ".worktrees" else ROOT
DATA = REPO / "data" / "system_eval"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from edge_camera.activity import MachineActivity  # noqa: E402
from edge_camera.schema import Box, Detection  # noqa: E402
from eval.oracles import people_at  # noqa: E402
from eval.truth import ClipTruth, load  # noqa: E402

ZONE_TYPES = ("in_machine_danger_zone", "in_restricted_zone")
ELIGIBLE = (None, "deferred")


def longest_gap(present: list[float], judged: list[float]) -> float:
    """Longest wait without a judgement while the worker is present: from the first presence
    to the first judgement, between judgements, and from the last judgement to the last
    presence. A worker never judged waits the whole presence."""
    if not present:
        return 0.0
    start, end = min(present), max(present)
    marks = sorted(t for t in judged if start <= t <= end)
    if not marks:
        return end - start
    points = [start, *marks, end]
    return max(b - a for a, b in zip(points, points[1:], strict=False))


def crowded_periods(
    frames: list[dict], cap: int, max_step: float = 0.5
) -> list[tuple[float, float, list[dict]]]:
    """Runs of consecutive frames with more than `cap` eligible people."""
    periods: list[tuple[float, float, list[dict]]] = []
    run: list[dict] = []
    for f in sorted(frames, key=lambda f: f["t"]):
        crowded = sum(p["gate"] in ELIGIBLE for p in f["people"]) > cap
        if crowded and run and f["t"] - run[-1]["t"] <= max_step:
            run.append(f)
            continue
        if run:
            periods.append((run[0]["t"], run[-1]["t"], run))
        run = [f] if crowded else []
    if run:
        periods.append((run[0]["t"], run[-1]["t"], run))
    return periods


def _match(box: Box, rows: list[dict], min_iou: float) -> dict | None:
    best = max(rows, key=lambda r: box.iou(Box(*r["box"])), default=None)
    return best if best is not None and box.iou(Box(*best["box"])) >= min_iou else None


def gate_rotation(truth: ClipTruth, frames: list[dict], cap: int, min_iou: float) -> list[dict]:
    out = []
    for start, end, run in crowded_periods(frames, cap):
        present: dict[str, list[float]] = {}
        judged: dict[str, list[float]] = {}
        for f in run:
            for person, box in people_at(truth, f["t"]):
                row = _match(box, f["people"], min_iou)
                if row is None or row["gate"] not in ELIGIBLE:
                    continue
                present.setdefault(person.token, []).append(f["t"])
                if row["gate"] is None:
                    judged.setdefault(person.token, []).append(f["t"])
        for token, times in present.items():
            out.append(
                {
                    "period": [start, end],
                    "token": token,
                    "longest_gap_s": round(longest_gap(times, judged.get(token, [])), 2),
                }
            )
    return out


def operators(truth: ClipTruth, frames: list[dict], min_iou: float) -> dict:
    by_t = {round(f["t"], 1): f for f in frames}
    total = in_zone_view = flagged = 0
    for s in truth.samples:
        for p in s.people:
            if not p.operator:
                continue
            total += 1
            f = by_t.get(round(s.t, 1))
            if f is None:
                continue
            zone_checks = [c for c in f["checks"] if c[0] in ZONE_TYPES]
            if not zone_checks:
                continue
            in_zone_view += 1
            if any(c[2] and p.box.iou(Box(*c[1])) >= min_iou for c in zone_checks):
                flagged += 1
    return {"operator_samples": total, "with_zone_checks": in_zone_view, "flagged": flagged}


def machine_activity(
    truth: ClipTruth, cache: list[dict], video: Path, geo: dict, min_iou: float
) -> list[dict]:
    """Frame differencing on each active or parked truth machine box, and the cached result on
    the detected box at the same frame."""
    by_frame = sorted(cache, key=lambda r: r["t"])
    cap = cv2.VideoCapture(str(video))
    out = []
    window = geo["activity_window_seconds"]
    for s in truth.samples:
        for m in s.machines:
            if m.activity not in ("active", "parked"):
                continue
            module = MachineActivity(
                window, geo["activity_min_change"], geo["activity_min_visible_fraction"]
            )
            label = Detection(0, m.type, m.box, 1.0)
            on_truth = False
            steps = int(round(window / 0.2))
            for k in range(steps, -1, -1):
                t = s.t - k * 0.2
                if t < 0:
                    continue
                cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
                ok, frame = cap.read()
                if not ok:
                    continue
                rec = min(by_frame, key=lambda r: abs(r["t"] - t))
                people = [
                    Detection(0, "person", Box(*d[1:5]), d[5])
                    for d in rec["det"]
                    if d[0] == "person"
                ]
                on_truth = label in module.update(frame, t, [label, *people])
            rec = min(by_frame, key=lambda r: abs(r["t"] - s.t))
            machines = [(i, Box(*d[1:5])) for i, d in enumerate(rec["det"]) if d[0] != "person"]
            hit = [i for i, b in machines if b.iou(m.box) >= min_iou]
            out.append(
                {
                    "t": s.t,
                    "type": m.type,
                    "truth": m.activity,
                    "on_truth_box": on_truth,
                    "detected": bool(hit),
                    "on_detected_box": any(i in rec["active"] for i in hit),
                }
            )
    cap.release()
    return out


def summarise_activity(rows: list[dict]) -> dict:
    active = [r for r in rows if r["truth"] == "active"]
    parked = [r for r in rows if r["truth"] == "parked"]

    def share(xs: list[dict], key: str) -> float | None:
        return round(sum(r[key] for r in xs) / len(xs), 3) if xs else None

    return {
        "active_samples": len(active),
        "parked_samples": len(parked),
        "recall_on_truth_box": share(active, "on_truth_box"),
        "detected_share": share(active, "detected"),
        "recall_on_detected_box": share(active, "on_detected_box"),
        "specificity_on_truth_box": (
            round(1 - share(parked, "on_truth_box"), 3) if len(parked) >= 20 else "not measured"
        ),
    }


def main(argv: list[str] | None = None) -> int:
    from eval.harness import CONFIG, load_config, load_protocol
    from eval.stages import load_cache

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    cfg = load_config(CONFIG)
    min_iou = load_protocol()["matching"]["min_iou"]
    cap = cfg["quality_gate"]["max_crops_per_frame"]
    clips = yaml.safe_load((ROOT / "eval/configs/clips.yaml").read_text(encoding="utf-8"))["clips"]
    activity_rows, rotation_rows = [], []
    ops = {"operator_samples": 0, "with_zone_checks": 0, "flagged": 0}
    for clip, entry in clips.items():
        if entry["set"] != args.set:
            continue
        truth = load(DATA / "truth" / f"{clip}.json")
        path = args.run / f"{clip}.judgements.jsonl"
        frames = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        cache = load_cache(DATA / "cache" / args.set / f"{clip}.jsonl.gz")
        rotation_rows += [dict(r, clip=clip) for r in gate_rotation(truth, frames, cap, min_iou)]
        for k, v in operators(truth, frames, min_iou).items():
            ops[k] += v
        activity_rows += [
            dict(r, clip=clip)
            for r in machine_activity(truth, cache, REPO / entry["video"], cfg["geometry"], min_iou)
        ]
        print(clip, flush=True)
    gaps = [r["longest_gap_s"] for r in rotation_rows]
    result = {
        "set": args.set,
        "run": str(args.run),
        "machine_activity": summarise_activity(activity_rows),
        "operators": ops,
        "gate_rotation": {
            "crop_cap": cap,
            "target_s": 2.0,
            "workers": len(gaps),
            "within_target": sum(g <= 2.0 for g in gaps),
            "median_longest_gap_s": statistics.median(gaps) if gaps else None,
            "max_longest_gap_s": max(gaps) if gaps else None,
        },
        "calibration": (
            "not run: no test shot has metric ground references (internet footage, no site "
            "drawings), and the test truth has no machine danger-zone episode whose decision "
            "could flip; restricted zones were drawn without calibration (DEVIATIONS.md row 9)"
        ),
        "activity_rows": activity_rows,
        "rotation_rows": rotation_rows,
    }
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if not k.endswith("_rows")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
