"""Tables of the test-video results, rebuilt from the saved scoring reports.

    python -m eval.video_tables --reports data/system_eval/reports

The reports (`<folder>/report.json`) were written by the scoring harness on the `eval-system`
branch on 22 November 2026 (rescored on 2 December with the same numbers). The footage, labels
and reports are private (see the README), so only the team can rebuild these tables; this script
reads the reports and recomputes nothing but the helmet-and-vest totals and their intervals.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.stats import wilson

# (system, report folder, fixed before the test was first scored)
SYSTEMS = [
    ("S", "locked_S_31", True),
    ("B1 colour rule", "locked_S_31", True),
    ("B2 SH17 whole frame", "locked_S_31", True),
    ("S2", "locked_S2_31", False),
    ("B3 YOLOE-26n on crops", "locked_S_31", False),
    ("B4 YOLOE-26s whole frame", "locked_S_31", False),
]
ORACLES = [
    ("S", "None: S as built"),
    ("S_oracle_ppe", "Helmet and vest answers from the labels"),
    ("S_oracle_people", "Worker boxes from the labels"),
    ("S_oracle_activity", "Machine moving or parked from the labels"),
]
PPE_TYPES = ("no_helmet", "no_vest")
MAX_FALSE_ALARMS_PER_HOUR = 6  # README, Definition of success
MIN_RECALL = 0.70
MAX_MEDIAN_ALERT_SECONDS = 10
GLANCE_SECONDS = (5, 10, 30, 60, 300)


def load(reports: Path, folder: str) -> dict:
    return json.loads((reports / folder / "report.json").read_text(encoding="utf-8"))


def metrics(report: dict, system: str) -> dict:
    key = system.split()[0]
    return report["systems"][key]


def pct(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k} of {n} = {100 * k / n:.1f}% ({100 * lo:.1f} to {100 * hi:.1f})"


def rate(block: dict) -> str:
    lo, hi = block["ci"]
    return f"{block['count']} = {block['rate']:.0f} ({lo:.0f} to {hi:.0f})"


def ppe_hits(m: dict) -> tuple[int, int]:
    by = m["recall_by_type"]
    return sum(by[t]["hits"] for t in PPE_TYPES), sum(by[t]["episodes"] for t in PPE_TYPES)


def main_table(reports: Path) -> str:
    rows = [
        "| System | Fixed before the test | Helmet and vest violations caught | False alarms, "
        "helmet and vest, per hour | Every violation type caught | False alarms per "
        "camera-hour, fixed shots | Time to alert, median and p95 |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, folder, frozen in SYSTEMS:
        m = metrics(load(reports, folder), name)
        k, n = ppe_hits(m)
        all_types = (
            pct(m["recall"]["hits"], m["recall"]["episodes"])
            if "in_restricted_zone" in m["types"]
            else "helmets and vests only"
        )
        tta = m["time_to_alert"]
        rows.append(
            f"| {name} | {'yes' if frozen else 'no'} | {pct(k, n)} "
            f"| {rate(m['false_alarms_ppe_all_views'])} | {all_types} "
            f"| {rate(m['false_alarms'])} | {tta['median']:.1f} s, {tta['p95']:.1f} s |"
        )
    return "\n".join(rows)


def comparison_table(reports: Path) -> str:
    report = load(reports, "locked_S_31")
    rows = [
        "| Baseline | Caught, S minus baseline | Holm p | Helmet and vest false alarms per hour, "
        "baseline minus S | Holm p |",
        "|---|---|---|---|---|",
    ]
    for name, _, _ in SYSTEMS:
        key = name.split()[0]
        c = report["comparisons"].get(key)
        if c is None:
            continue
        r, f = c["recall"], c["false_alarms"]
        rows.append(
            f"| {name} | {100 * r['effect']:+.1f} points | {r['p_holm']:.3f} "
            f"| {f['effect']:+.0f} | {f['p_holm']:.3f} |"
        )
    return "\n".join(rows)


def oracle_table(reports: Path) -> str:
    report = load(reports, "test_oracles")
    rows = [
        "| Part replaced by the labels | Every violation type caught | False alarms per "
        "camera-hour, fixed shots | Helmet and vest false alarms |",
        "|---|---|---|---|",
    ]
    for key, label in ORACLES:
        m = report["systems"][key]
        rows.append(
            f"| {label} | {pct(m['recall']['hits'], m['recall']['episodes'])} "
            f"| {rate(m['false_alarms'])} | {m['false_alarms_ppe_all_views']['count']} |"
        )
    return "\n".join(rows)


def success_table(reports: Path) -> str:
    rows = [
        "| System | At least 70% caught | At most 6 false alarms per camera-hour "
        "| Median alert within 10 s | Condition met |",
        "|---|---|---|---|---|",
    ]
    for name, folder, _ in SYSTEMS[:4]:
        m = metrics(load(reports, folder), name)
        k, n = (
            (m["recall"]["hits"], m["recall"]["episodes"])
            if "in_restricted_zone" in m["types"]
            else ppe_hits(m)
        )
        fa, tta = m["false_alarms"]["rate"], m["time_to_alert"]["median"]
        checks = [
            k / n >= MIN_RECALL,
            fa <= MAX_FALSE_ALARMS_PER_HOUR,
            tta <= MAX_MEDIAN_ALERT_SECONDS,
        ]
        marks = ["yes" if c else "no" for c in checks]
        rows.append(
            f"| {name} | {marks[0]} ({100 * k / n:.1f}%) | {marks[1]} ({fa:.0f}) "
            f"| {marks[2]} ({tta:.1f} s) | **{'yes' if all(checks) else 'no'}** |"
        )
    return "\n".join(rows)


def glance_recall(durations: list[float], every: float) -> float:
    """Expected share of violations an officer sees who looks at the camera once every `every`
    seconds at a random moment and judges every look correctly: a violation lasting d seconds
    is seen with probability min(1, d / every)."""
    return sum(min(1.0, d / every) for d in durations) / len(durations)


def manual_table(reports: Path) -> str:
    """The current practice, as an ideal officer who glances at the same footage now and then,
    on the same labelled violations as the systems."""
    lines = (reports / "locked_S_31" / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
    episodes = [json.loads(line) for line in lines if line.strip()]
    durations = [e["end"] - e["start"] for e in episodes if e["required"]]
    rows = [
        "| Officer looks once every | Looks per camera-hour | Violations seen (expected) |",
        "|---|---|---|",
    ]
    for every in GLANCE_SECONDS:
        share = glance_recall(durations, every)
        rows.append(
            f"| {every} s | {3600 // every} | {share * len(durations):.0f} of "
            f"{len(durations)} = {100 * share:.1f}% |"
        )
    return "\n".join(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--reports", type=Path, default=Path("data/system_eval/reports"))
    args = p.parse_args()
    for title, table in (
        ("Results", main_table),
        ("S against each baseline", comparison_table),
        ("Definition of success", success_table),
        ("One part replaced by the labels", oracle_table),
        ("An officer glancing at the same footage", manual_table),
    ):
        print(f"## {title}\n\n{table(args.reports)}\n")


if __name__ == "__main__":
    main()
