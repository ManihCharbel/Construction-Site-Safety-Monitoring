"""Stage attribution and the vote-independence check (eval/docs/PROTOCOL.md, Section 9).

For every required episode the proposed system missed, the frames it processed during the
episode are traced: was the worker detected (IoU 0.5 with the labelled box), passed by the gate,
judged not wearing by the PPE step, confirmed by the vote? The miss is assigned to the first
stage that failed on most of the episode's frames.

The vote can only remove PPE errors that do not repeat on the same worker. For every labelled
worker judged on consecutive processed frames, the share of wrong calls and the share of wrong
calls that follow a wrong call are compared.

    python -m eval.attribution --truth TRUTH_DIR --run runs/test/S --out attribution.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from edge_camera.config import load_config  # noqa: E402
from edge_camera.schema import Box  # noqa: E402
from eval.harness import CONFIG, load_protocol  # noqa: E402
from eval.matching import load_alerts, match_clip  # noqa: E402
from eval.oracles import people_at  # noqa: E402
from eval.truth import build_episodes, load_dir  # noqa: E402

ITEM = {"no_helmet": "helmet", "no_vest": "vest"}


def _frames(run: Path, clip: str) -> list[dict]:
    path = run / f"{clip}.judgements.jsonl"
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def attribute(truth_dir: Path, run: Path, clips: list[str] | None = None) -> dict:
    protocol = load_protocol()
    cfg = load_config(CONFIG)
    radii = cfg["geometry"]["danger_radius_m"]
    spread = cfg["geometry"]["calibration_min_spread"]
    after = protocol["matching"]["after_seconds"]
    truths = load_dir(truth_dir, clips)
    misses, stages = [], Counter()
    repeat = {
        "helmet": [0, 0, 0, 0],
        "vest": [0, 0, 0, 0],
    }  # judged, wrong, pairs after wrong, wrong after wrong
    for clip, truth in truths.items():
        eps = build_episodes(truth, protocol, radii, spread)
        alerts_path = run / f"{clip}.alerts.jsonl"
        alerts = load_alerts(alerts_path, run.name) if alerts_path.exists() else []
        m = match_clip(alerts, eps, truth, protocol)
        frames = _frames(run, clip)
        for e in eps:
            if not e.required or e.id in m.hits or e.type not in ITEM:
                continue
            item = ITEM[e.type]
            window = [f for f in frames if e.start <= f["t"] <= e.end + 1e-6]
            n = len(window)
            detected = passed = flagged = 0
            states = Counter()
            reasons = Counter()
            confirmed = False
            for f in window:
                box = next((b for p, b in people_at(truth, f["t"]) if p.token == e.token), None)
                if box is None:
                    continue
                rows = [r for r in f["people"] if Box.from_list(r["box"]).iou(box) >= 0.5]
                if not rows:
                    continue
                detected += 1
                r = max(rows, key=lambda r: Box.from_list(r["box"]).iou(box))
                if r["gate"]:
                    reasons[r["gate"]] += 1
                    continue
                passed += 1
                states[r[item]] += 1
                if r[item] == "not_wearing":
                    flagged += 1
            for f in frames:
                if e.start <= f["t"] <= e.end + after:
                    box = e.box_near(f["t"])
                    for typ, b in f.get("confirmed", []):
                        if typ == e.type and Box.from_list(b).iou(box) >= 0.3:
                            confirmed = True
            if n == 0:
                stage = "not processed"
            elif detected < 0.5 * n:
                stage = "detector"
            elif passed < 0.5 * detected:
                stage = "gate:" + reasons.most_common(1)[0][0]
            elif flagged < 0.5 * passed:
                stage = "ppe:" + (states.most_common(1)[0][0] or "none")
            elif not confirmed:
                stage = "vote"
            else:
                stage = "rules (merged into another event or cooldown)"
            stages[stage] += 1
            misses.append(
                {
                    "episode": e.id,
                    "frames": n,
                    "detected": detected,
                    "passed": passed,
                    "flagged": flagged,
                    "states": dict(states),
                    "gate_reasons": dict(reasons),
                    "stage": stage,
                    "duration_s": e.duration,
                    "height_px": e.height_px,
                }
            )
        # Vote independence: consecutive judgements of one labelled worker.
        last: dict[tuple[str, str], bool] = {}
        for f in frames:
            labelled = people_at(truth, f["t"])
            seen = set()
            for p, box in labelled:
                rows = [
                    r
                    for r in f["people"]
                    if not r["gate"] and Box.from_list(r["box"]).iou(box) >= 0.5
                ]
                if not rows:
                    continue
                r = max(rows, key=lambda r: Box.from_list(r["box"]).iou(box))
                for item in ("helmet", "vest"):
                    truth_state = getattr(p, item)
                    if truth_state == "cant_tell" or r[item] in (None, "cant_tell"):
                        continue
                    wrong = r[item] != truth_state
                    key = (p.token, item)
                    stats = repeat[item]
                    stats[0] += 1
                    stats[1] += wrong
                    if key in last and last[key]:
                        stats[2] += 1
                        stats[3] += wrong
                    last[key] = wrong
                    seen.add(key)
            for key in list(last):
                if key not in seen:
                    del last[key]  # not judged this frame: the next judgement starts a new run
    independence = {}
    for item, (judged, wrong, after_wrong, wrong_after_wrong) in repeat.items():
        independence[item] = {
            "judged": judged,
            "wrong_rate": wrong / judged if judged else None,
            "wrong_after_wrong_rate": wrong_after_wrong / after_wrong if after_wrong else None,
            "pairs_after_wrong": after_wrong,
        }
    return {
        "missed_required_ppe_episodes": len(misses),
        "by_stage": dict(stages),
        "misses": misses,
        "vote_independence": independence,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--clips", nargs="*")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    result = attribute(args.truth, args.run, args.clips)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "misses"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
