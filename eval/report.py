# ruff: noqa: E501  (markdown table templates read better on one line)
"""Compile every result file of the system evaluation into eval/docs/RESULTS.md.

Reads, under data/system_eval: the dev grids (runs/grid_dev/*/grid.json), the frozen systems
(eval/configs/systems.yaml), the dev and test harness reports (reports/*/report.json), the
oracle and CPU-constrained reports, the stage attribution, the delivery trials, the camera-health
check and, when present, the second-labeller agreement. Missing inputs are reported as missing.

    python -m eval.report --out eval/docs/RESULTS.md
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1] if ROOT.parent.name == ".worktrees" else ROOT
DATA = REPO / "data" / "system_eval"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _f(x: Any, pct: bool = False, d: int = 2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    if pct:
        return f"{100 * x:.1f}%"
    return f"{x:.{d}f}" if isinstance(x, float) else str(x)


def _ci(ci: Any, pct: bool = False, d: int = 2) -> str:
    if not ci or ci[0] is None:
        return "n/a"
    return f"{_f(ci[0], pct, d)} to {_f(ci[1], pct, d)}"


def metrics_table(report: dict, names: list[str] | None = None) -> list[str]:
    lines = [
        "| System | Types | Recall (95% Wilson) | Clip bootstrap | False alarms per fixed camera-hour (95%) | PPE false alarms per hour, all views | Median / p95 time to alert (s) | Recall within 10 s | Helmet coverage | Vest coverage |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, m in report["systems"].items():
        if names and name not in names:
            continue
        r, fa, tta = m["recall"], m["false_alarms"], m["time_to_alert"]
        ppe = m.get("false_alarms_ppe_all_views") or {}
        cov = m.get("coverage") or {}
        lines.append(
            f"| {name} | {len(m['types'])} | {r['hits']}/{r['episodes']} = {_f(r['recall'], True)} ({_ci(r['wilson'], True)}) "
            f"| {_ci(r['clip_bootstrap'], True)} | {fa['count']} in {_f(fa['hours'], d=3)} h = {_f(fa['rate'])} ({_ci(fa['ci'])}) "
            f"| {ppe.get('count', 'n/a')} in {_f(ppe.get('hours'), d=3)} h = {_f(ppe.get('rate'))} ({_ci(ppe.get('ci'))}) "
            f"| {_f(tta['median'], d=1)} / {_f(tta['p95'], d=1)} | {_f(tta['recall_within'].get('10'), True)} "
            f"| {_f((cov.get('helmet') or {}).get('coverage'), True)} | {_f((cov.get('vest') or {}).get('coverage'), True)} |"
        )
    return lines


def by_type_table(report: dict, names: list[str] | None = None) -> list[str]:
    types = report["event_types"]
    lines = ["| System | " + " | ".join(types) + " |", "|---|" + "---|" * len(types)]
    for name, m in report["systems"].items():
        if names and name not in names:
            continue
        cells = []
        for t in types:
            r = m["recall_by_type"].get(t)
            fa = m["false_alarms_by_type"].get(t)
            cells.append(
                "not covered"
                if r is None
                else f"recall {r['hits']}/{r['episodes']}; FA {fa['count']}"
            )
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def comparison_table(report: dict) -> list[str]:
    if not report.get("comparisons"):
        return ["No baseline comparison in this report."]
    lines = [
        "| Baseline | Common types | Recall: S vs B, McNemar | False alarms: S vs B (counts), exact test | Time to alert: median gain of S (s), 95% CI | Coverage: gain of S, 95% CI | Overall (Holm, alpha 0.05) |",
        "|---|---|---|---|---|---|---|",
    ]
    for n, c in report["comparisons"].items():
        r, fa, tta, cov = c["recall"], c["false_alarms"], c["time_to_alert"], c["coverage"]
        lines.append(
            f"| {n} | {', '.join(c['types']['common'])} "
            f"| {_f(r['s'], True)} vs {_f(r['b'], True)} (only S {r['only_s']}, only B {r['only_b']}, n {r['episodes']}); p_holm {_f(r.get('p_holm'), d=3)}: **{r['call']}** "
            f"| {fa['count_s']} vs {fa['count_b']}; p_holm {_f(fa.get('p_holm'), d=3)}: **{fa['call']}** "
            f"| {_f(tta['effect'], d=1)} ({_ci(tta['ci'], d=1)}, {tta['shared_hits']} shared hits); p_holm {_f(tta.get('p_holm'), d=3)}: **{tta['call']}** "
            f"| {_f(cov['effect'], True)} ({_ci(cov['ci'], True)}, n {cov['units']}); p_holm {_f(cov.get('p_holm'), d=3)}: **{cov['call']}** "
            f"| **{report['decisions'][n]}** |"
        )
    return lines


GRID_KINDS = ("S", "colour", "B2", "B3", "B4", "S2")  # run_system grid kinds
GRID_NAMES = ("S", "B1", "B2", "B3", "B4", "S2")  # the system each grid tunes


def _grid(set_name: str, kind: str) -> dict | None:
    return _load(DATA / "runs" / f"grid_{set_name}" / kind / "grid.json")


def _frozen() -> dict:
    path = ROOT / "eval" / "configs" / "systems.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))["systems"] if path.exists() else {}


def grid_section() -> list[str]:
    """Dev grids: the chosen point (most hits minus false alarms, v1.4), the two sensitivity
    choices, and the best points by that score."""
    lines = []
    for kind in GRID_KINDS:
        g = _grid("dev", kind)
        if g is None:
            lines.append(f"- {kind}: grid not run.")
            continue
        chosen = g["chosen"]["name"] if g["chosen"] else "none"
        sens = g.get("sensitivity", {})
        names = {k: (v or {}).get("name", "none") for k, v in sens.items()}
        lines.append(
            f"- {kind}: {len(g['rows'])} settings, chosen **{chosen}**; v1.0 rule would pick "
            f"{names.get('as_written')}, v1.0 rule with recall floor {names.get('recall_floor')}."
        )
        best = sorted(g["rows"], key=lambda r: -((r["hits"] or 0) - (r["fa_count"] or 0)))[:5]
        for r in best:
            lines.append(
                f"  - {r['name']}: {r['hits']}/{r['episodes']} hits, {r['fa_count']} PPE false "
                f"alarms in {_f(r['fa_hours'], d=3)} h (hits - false alarms {r['hits'] - r['fa_count']})"
            )
    return lines


def adjudication_section() -> list[str]:
    lines = []
    for set_name in ("dev", "test"):
        folder = DATA / "adjudication" / set_name
        rounds = sorted(folder.glob("items*.json"))
        if not rounds:
            lines.append(f"- {set_name}: not done.")
            continue
        for path in rounds:
            items = _load(path)
            name = "round 1" if path.stem == "items" else f"round {path.stem.split('_')[1]}"
            dec = folder / path.name.replace("items", "decisions").replace(".json", ".yaml")
            if not dec.exists():
                lines.append(f"- {set_name}, {name}: decisions pending.")
                continue
            d = yaml.safe_load(dec.read_text(encoding="utf-8")) or {}
            people = [v for v in d.values() if v.get("person")]
            judgeable = [v for v in people if v.get("helmet") != "cant_tell"]
            lines.append(
                f"- {set_name}, {name}: {len(items['items'])} merged no_person items from "
                f"{items['runs']} runs; {len(people)} real people added ({len(judgeable)} with a "
                f"visible head), {len(d) - len(people)} not a person."
            )
    return lines


def curves_section() -> list[str]:
    """Secondary: every dev grid point replayed on test (recall and false alarms), no choosing."""
    frozen = _frozen()
    lines = []
    for kind, sys_name in zip(GRID_KINDS, GRID_NAMES, strict=True):
        g = _grid("test", kind)
        if g is None:
            lines.append(f"- {sys_name}: not run.")
            continue
        lines += [f"**{sys_name}** ({len(g['rows'])} settings; frozen point marked)", ""]
        lines += [
            "| Setting | Hits | Recall | PPE false alarms | per camera-hour |",
            "|---|---|---|---|---|",
        ]
        spec = frozen.get(sys_name, {})
        for r in sorted(g["rows"], key=lambda r: (-(r["recall"] or 0), r["fa_count"] or 0)):
            mark = all(r["spec"].get(k) == v for k, v in spec.items() if k != "kind")
            lines.append(
                f"| {'**' + r['name'] + '**' if mark else r['name']} | {r['hits']}/{r['episodes']} "
                f"| {_f(r['recall'], True)} | {r['fa_count']} | {_f(r['fa_rate'])} |"
            )
        lines.append("")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    out: list[str] = ["# System evaluation results", ""]
    out += [
        "Every number below comes from files under `data/system_eval/`; `eval/report.py` writes this page. "
        "Protocol: `eval/docs/PROTOCOL.md` (v1.4). Claims about the system use the locked test set only.",
        "",
    ]
    systems = ROOT / "eval" / "configs" / "systems.yaml"
    if systems.exists():
        out += [
            "## Frozen systems",
            "",
            "```yaml",
            systems.read_text(encoding="utf-8").strip(),
            "```",
            "",
        ]
    out += ["## Dev tuning (context only)", ""] + grid_section() + [""]
    out += ["## Blind check of no_person false alarms (v1.4)", ""] + adjudication_section() + [""]
    for set_name, title in (("dev", "Dev set"), ("test", "Locked test set")):
        rep = _load(DATA / "reports" / set_name / "report.json")
        out += [f"## {title}", ""]
        if rep is None:
            out += ["Not scored yet.", ""]
            continue
        out += [
            f"Clips: {', '.join(rep['clips'])}.",
            f"Fixed-shot hours (all types scored): {_f(rep['hours'], d=3)}; fixed and slow-pan hours (PPE types): {_f(rep.get('hours_ppe_views'), d=3)}.",
            f"Required episodes: {dict(rep['episodes']['required'])}; optional: {dict(rep['episodes']['optional'])}.",
            "",
        ]
        out += metrics_table(rep) + [""] + by_type_table(rep) + [""]
        if rep.get("target"):
            t = rep["target"]
            out += [
                f"Target (false alarms per camera-hour at most {t['target']:g}), proposed system: {_f(t['rate'])} per hour, 95% {_ci(t['ci'])}: **{t['call']}**.",
                "",
            ]
        out += comparison_table(rep) + [""]
        prim = rep["systems"].get(rep["primary"])
        if prim:
            out += ["False-alarm causes (S): " + json.dumps(prim["false_alarm_causes"]), ""]
            out += ["Slices (S, required episodes):", ""]
            for name, groups in prim["slices"].items():
                if name == "false_alarms_by_site":
                    continue
                cells = ", ".join(f"{g}: {v['hits']}/{v['episodes']}" for g, v in groups.items())
                out.append(f"- {name}: {cells}")
            out.append("")
    for name, title in (
        (
            "test_b3",
            "S against B3, zero-shot YOLOE prompts on the crops (added after the test set had "
            "been scored; compared on its own, outside the B1 and B2 family)",
        ),
        (
            "test_b4",
            "S against B4, zero-shot YOLOE prompts on the whole frame, no cascade (added after "
            "the test set had been scored; compared on its own, outside the B1 and B2 family)",
        ),
        ("test_s_v1", "S against S_v1, the earlier detector (secondary)"),
        (
            "test_s2",
            "S2 (detector 800 px, gate 40 px, missing vest read as not wearing) against S and "
            "B1 to B4 (added after the test set had been scored; exploratory)",
        ),
    ):
        rep = _load(DATA / "reports" / name / "report.json")
        out += [f"## {title}", ""]
        out += (
            (metrics_table(rep) + [""] + by_type_table(rep) + [""] + comparison_table(rep) + [""])
            if rep
            else ["Not run yet.", ""]
        )
    out += ["## Test curves over every dev grid point (secondary, chooses nothing)", ""]
    out += curves_section()
    for name, title in (
        ("test_oracles", "Oracle runs on the test set (true people, true PPE, true activity)"),
        ("test_cpu", "CPU-constrained replay on the test set"),
        ("test_cpu_s2", "CPU-constrained replay of S2 on the test set"),
    ):
        rep = _load(DATA / "reports" / name / "report.json")
        out += [f"## {title}", ""]
        out += (metrics_table(rep) + [""]) if rep else ["Not run yet.", ""]
    for name, title in (
        ("timing_e4.json", "Timing, 4 E-cores"),
        (
            "timing_e4_b4.json",
            "Timing, 4 E-cores, B4 next to the cascade (separate run; compare within it)",
        ),
        ("timing_e4_s2.json", "Timing, 4 E-cores, S2 with the detector at 800 px (separate run)"),
        ("timing_p4.json", "Timing, 4 P-core threads"),
    ):
        t = _load(DATA / name)
        out += [f"## {title}", ""]
        if t is None:
            out += ["Not measured yet.", ""]
            continue
        out.append(
            f"CPUs {t['cpus']}, {t['threads']} threads, {t['frames']} frames, PPE model {t['ppe_model']}. Pi 5 scale factor {_f(t['pi5_ratio'])}."
        )
        out.append("")
        out.append("| Stage | Median ms | p95 ms | p99 ms | Pi 5 estimate, median ms |")
        out.append("|---|---|---|---|---|")
        for k, v in t.items():
            if isinstance(v, dict) and "median_ms" in v:
                out.append(
                    f"| {k} | {_f(v['median_ms'], d=1)} | {_f(v['p95_ms'], d=1)} | {_f(v['p99_ms'], d=1)} | {_f(v['median_ms'] * t['pi5_ratio'], d=1)} |"
                )
        out.append("")
    for name, system in (("attribution_test.json", "S"), ("attribution_test_s2.json", "S2")):
        a = _load(DATA / "reports" / name)
        out += [f"## Stage attribution of missed PPE episodes (test, {system})", ""]
        if a:
            out += [
                f"Missed required PPE episodes: {a['missed_required_ppe_episodes']}; by stage: {json.dumps(a['by_stage'])}.",
                "",
            ]
            out += ["Vote independence: " + json.dumps(a["vote_independence"]), ""]
        else:
            out += ["Not run yet.", ""]
    d = _load(DATA / "delivery.json")
    out += ["## Delivery fault trials", ""]
    if d:
        for fault in ("outage", "kill", "restart"):
            if fault in d:
                s = d[fault]["summary"]
                out.append(
                    f"- {fault}: {s['trials']} trials, lost {s['lost']}, stored twice {s['duplicated']}, delay median {_f(s['delay_median_s'], d=1)} s, max {_f(s['delay_max_s'], d=1)} s."
                )
        out += [f"- ntfy: {d.get('ntfy')}", ""]
    else:
        out += ["Not run yet.", ""]
    h = _load(DATA / "camera_health.json")
    out += ["## Camera health", ""]
    if h:
        out.append(f"Module: {h['health_module']}. Target: {h['target']}.")
        for r in h["results"]:
            out.append(
                f"- {r['fault']}: fault event raised: {r['fault_event_raised']}; alerts during the fault: {len(r['alerts_during_fault'])}; people detected during the fault: {r['people_detected_during_fault']} over {r['fault_frames']} frames."
            )
        out.append("")
    else:
        out += ["Not run yet.", ""]
    m = _load(DATA / "module_checks.json")
    out += ["## Module checks (test, S)", ""]
    if m:
        a, o, r = m["machine_activity"], m["operators"], m["gate_rotation"]
        out += [
            f"- Machine activity: {a['active_samples']} active and {a['parked_samples']} parked truth "
            f"samples; flagged active on the truth box {_f(a['recall_on_truth_box'], True)}, detector "
            f"finds the machine {_f(a['detected_share'], True)}, flagged active on the detected box "
            f"{_f(a['recall_on_detected_box'], True)}; specificity {a['specificity_on_truth_box']}.",
            f"- Operators: {o['operator_samples']} truth operator samples, {o['with_zone_checks']} in "
            f"frames with zone checks, {o['flagged']} flagged in a zone.",
            f"- Gate rotation (crop cap {r['crop_cap']}): {r['within_target']} of {r['workers']} workers "
            f"in crowded frames judged at least every {r['target_s']:g} s; median longest gap "
            f"{_f(r['median_longest_gap_s'], d=1)} s, max {_f(r['max_longest_gap_s'], d=1)} s.",
            f"- Calibration: {m['calibration']}.",
            "",
        ]
    else:
        out += ["Not run yet.", ""]
    g = _load(DATA / "agreement.json")
    out += ["## Second labeller (blind 20%)", ""]
    out += (
        [json.dumps(g, indent=1)]
        if g
        else ["Pending: needs the user's blind labels (eval/agreement.py export, then score)."]
    ) + [""]
    args.out.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
