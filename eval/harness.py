"""Score systems against the truth and compare them (eval/docs/PROTOCOL.md, Sections 7 and 13).

    python -m eval.harness --truth data/system_eval/truth --runs data/system_eval/runs/test \
        --primary S --out data/system_eval/reports/test

A run folder holds one sub-folder per system with `meta.json` (`types`: the event types the
system covers) and, per clip, `<clip>.alerts.jsonl` (events) and `<clip>.judgements.jsonl`
(per processed frame, the PPE judgement of every person detection, for coverage).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from edge_camera.config import load_config  # noqa: E402
from edge_camera.schema import Box  # noqa: E402
from eval import stats  # noqa: E402
from eval.matching import (  # noqa: E402
    DUPLICATE,
    FALSE_ALARM,
    HIT,
    NEUTRAL,
    UNSCORED,
    UPDATE_HIT,
    Alert,
    ClipMatch,
    load_alerts,
    match_clip,
)
from eval.truth import (  # noqa: E402
    PPE_VIEWS,
    ZONE_VIEWS,
    ClipTruth,
    Episode,
    build_episodes,
    load_dir,
)

PROTOCOL = ROOT / "eval" / "configs" / "protocol.yaml"
CONFIG = ROOT / "configs" / "default.yaml"
ITEM_OF = {"no_helmet": "helmet", "no_vest": "vest"}


def load_protocol(path: Path = PROTOCOL) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------------------------
# Judgements (coverage)


@dataclass(frozen=True, slots=True)
class Judged:
    box: Box
    gate: str | None
    helmet: str | None
    vest: str | None


def load_judgements(path: Path) -> dict[float, list[Judged]]:
    frames: dict[float, list[Judged]] = {}
    if not Path(path).exists():
        return frames
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        frames[float(r["t"])] = [
            Judged(Box.from_list(p["box"]), p.get("gate"), p.get("helmet"), p.get("vest"))
            for p in r.get("people", [])
        ]
    return frames


# --------------------------------------------------------------------------------------------
# One system on one set


@dataclass(slots=True)
class SystemResult:
    name: str
    types: list[str]
    hours: float  # fixed-shot hours: every event type is scored there (protocol v1.1)
    episodes: list[Episode]
    matches: dict[str, ClipMatch]
    tta: dict[str, float] = field(default_factory=dict)  # required episode id -> seconds
    coverage_units: list[dict[str, Any]] = field(default_factory=list)
    doc_coverage: dict[str, list[int]] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    hours_by_type: dict[str, float] = field(default_factory=dict)
    sites: dict[str, str] = field(default_factory=dict)

    def site(self, clip: str) -> str:
        """Bootstrap cluster of a clip: its site (protocol v1.2), so parts of one video or
        clips from one site are resampled together."""
        return self.sites.get(clip) or clip

    def required(self, types: set[str] | None = None) -> list[Episode]:
        types = types or set(self.types)
        return [e for e in self.episodes if e.required and e.type in types]

    def hit(self, episode_id: str) -> bool:
        clip = episode_id.split("/", 1)[0]
        return episode_id in self.matches[clip].hits

    def false_alarms(self, types: set[str] | None = None, views: set[str] | None = None) -> int:
        """False alarms of these types; with `views`, only those in shots of those views."""
        types = types or set(self.types)
        return sum(m.count(FALSE_ALARM, types, views) for m in self.matches.values())


def evaluate_system(
    name: str,
    types: list[str],
    alerts: dict[str, list[Alert]],
    judgements: dict[str, dict[float, list[Judged]]],
    truths: dict[str, ClipTruth],
    episodes: dict[str, list[Episode]],
    protocol: dict[str, Any],
) -> SystemResult:
    min_shot = protocol["shots"]["min_scored_seconds"]
    hours = sum(t.scored_hours(min_shot, ZONE_VIEWS) for t in truths.values())
    all_episodes = [e for clip in truths for e in episodes[clip] if e.type in types]
    matches = {}
    for clip, truth in truths.items():
        clip_alerts = [a for a in alerts.get(clip, []) if a.type in types]
        clip_eps = [e for e in episodes[clip] if e.type in types]
        matches[clip] = match_clip(clip_alerts, clip_eps, truth, protocol)
    result = SystemResult(name, list(types), hours, all_episodes, matches)
    result.sites = {clip: t.site for clip, t in truths.items()}
    result.hours_by_type = {
        t: sum(c.hours_for(t, min_shot) for c in truths.values()) for t in types
    }
    for e in result.required():
        alert = matches[e.clip].hits.get(e.id)
        if alert is not None:
            result.tta[e.id] = alert.confirmed - e.start
    covered_items = [ITEM_OF[t] for t in types if t in ITEM_OF]
    if covered_items:
        result.coverage_units, result.doc_coverage = coverage(
            truths, judgements, covered_items, protocol
        )
    result.metrics = metrics(result, truths, protocol)
    return result


def coverage(
    truths: dict[str, ClipTruth],
    judgements: dict[str, dict[float, list[Judged]]],
    items: list[str],
    protocol: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, list[int]]]:
    """Truth-based coverage units (one per person-sample and item) and the doc's coverage
    counts (confident judgements over person detections), Section 7.1."""
    window = protocol["coverage"]["window_seconds"]
    iou_min = protocol["coverage"]["match_iou"]
    min_shot = protocol["shots"]["min_scored_seconds"]
    units = []
    doc = {item: [0, 0] for item in items}
    for clip, truth in truths.items():
        frames = judgements.get(clip, {})
        times = sorted(frames)
        for t in times:
            if truth.shot_at(t, min_shot, PPE_VIEWS) is None:
                continue
            for j in frames[t]:
                for item in items:
                    doc[item][1] += 1
                    if getattr(j, item) in ("wearing", "not_wearing"):
                        doc[item][0] += 1
        scored = {s.id for s in truth.scored_shots(min_shot, PPE_VIEWS)}
        for sample in truth.samples:
            if sample.shot not in scored:
                continue
            near = [frames[t] for t in times if abs(t - sample.t) <= window + 1e-9]
            for person in sample.people:
                if person.operator:
                    continue
                matched = [j for frame in near for j in frame if j.box.iou(person.box) >= iou_min]
                for item in items:
                    confident = [
                        j for j in matched if getattr(j, item) in ("wearing", "not_wearing")
                    ]
                    if confident:
                        cause = None
                    elif not matched:
                        cause = "not_detected"
                    elif all(j.gate for j in matched):
                        cause = "gate:" + Counter(j.gate for j in matched).most_common(1)[0][0]
                    else:
                        cause = "cant_tell"
                    units.append(
                        {
                            "clip": clip,
                            "t": sample.t,
                            "token": person.token,
                            "item": item,
                            "judgeable": person.judgeable,
                            "covered": cause is None,
                            "cause": cause,
                        }
                    )
    return units, doc


def _rate(k: int, hours: float, alpha: float) -> dict[str, Any]:
    lo, hi = stats.poisson_ci(k, alpha)
    if hours <= 0:
        return {"count": k, "hours": hours, "rate": None, "ci": [None, None]}
    return {"count": k, "hours": hours, "rate": k / hours, "ci": [lo / hours, hi / hours]}


def _recall_block(
    eps: list[Episode], result: SystemResult, protocol: dict[str, Any]
) -> dict[str, Any]:
    st = protocol["statistics"]
    n = len(eps)
    k = sum(result.hit(e.id) for e in eps)
    by_clip: dict[str, list[bool]] = defaultdict(list)
    for e in eps:
        by_clip[result.site(e.clip)].append(result.hit(e.id))
    lo_b, hi_b, _ = stats.cluster_bootstrap(
        by_clip,
        lambda groups: (
            sum(sum(g) for g in groups) / sum(len(g) for g in groups)
            if sum(len(g) for g in groups)
            else math.nan
        ),
        st["bootstrap_resamples"],
        st["bootstrap_seed"],
        st["alpha"],
    )
    lo, hi = stats.wilson(k, n)
    return {
        "hits": k,
        "episodes": n,
        "recall": k / n if n else None,
        "wilson": [lo, hi] if n else [None, None],
        "clip_bootstrap": [lo_b, hi_b] if n else [None, None],
        "clips": len(by_clip),
    }


def metrics(result: SystemResult, truths: dict[str, ClipTruth], protocol: dict[str, Any]) -> dict:
    st = protocol["statistics"]
    alpha = st["alpha"]
    required = result.required()
    out: dict[str, Any] = {"system": result.name, "types": result.types, "hours": result.hours}
    out["recall"] = _recall_block(required, result, protocol)
    out["recall_by_type"] = {
        t: _recall_block([e for e in required if e.type == t], result, protocol)
        for t in result.types
    }
    # Primary: fixed shots, where every type the system covers is scored (deployment view).
    fa = result.false_alarms(views={"fixed"})
    out["false_alarms"] = _rate(fa, result.hours, alpha)
    out["false_alarms_by_type"] = {
        t: _rate(result.false_alarms({t}), result.hours_by_type[t], alpha) for t in result.types
    }
    ppe = [t for t in result.types if t in ("no_helmet", "no_vest")]
    if ppe:
        ppe_hours = result.hours_by_type[ppe[0]]
        out["false_alarms_ppe_all_views"] = _rate(result.false_alarms(set(ppe)), ppe_hours, alpha)
    person_seconds = sum(
        len([p for p in s.people if not p.operator]) * t.sample_period
        for t in truths.values()
        for s in t.samples
        if t.shot_at(s.t, protocol["shots"]["min_scored_seconds"], PPE_VIEWS) is not None
    )
    out["false_alarms_per_worker_hour"] = _rate(fa, person_seconds / 3600, alpha)
    causes = Counter(
        o.cause for m in result.matches.values() for o in m.outcomes if o.outcome == FALSE_ALARM
    )
    out["false_alarm_causes"] = dict(causes)
    outcome_counts = Counter(o.outcome for m in result.matches.values() for o in m.outcomes)
    out["alerts"] = {
        k: outcome_counts.get(k, 0)
        for k in (HIT, DUPLICATE, NEUTRAL, FALSE_ALARM, UNSCORED, UPDATE_HIT)
    }
    hits = out["alerts"][HIT]
    out["duplicates_per_hit"] = out["alerts"][DUPLICATE] / hits if hits else None
    # Time to alert.
    ttas = list(result.tta.values())
    by_clip: dict[str, list[float]] = defaultdict(list)
    for eid, v in result.tta.items():
        by_clip[result.site(eid.split("/", 1)[0])].append(v)

    def pooled(stat):
        return lambda groups: stat([v for g in groups for v in g]) if any(groups) else math.nan

    med_ci = stats.cluster_bootstrap(
        by_clip, pooled(stats.median), st["bootstrap_resamples"], st["bootstrap_seed"], alpha
    )
    p95_ci = stats.cluster_bootstrap(
        by_clip,
        pooled(lambda v: stats.nearest_rank(v, 95)),
        st["bootstrap_resamples"],
        st["bootstrap_seed"],
        alpha,
    )
    out["time_to_alert"] = {
        "hits": len(ttas),
        "median": stats.median(ttas) if ttas else None,
        "median_ci": list(med_ci[:2]) if ttas else [None, None],
        "p95": stats.nearest_rank(ttas, 95) if ttas else None,
        "p95_ci": list(p95_ci[:2]) if ttas else [None, None],
        "recall_within": {
            str(s): (sum(v <= s for v in ttas) / len(required) if required else None)
            for s in protocol["time_to_alert"]["recall_within_seconds"]
        },
    }
    # Coverage.
    if result.coverage_units:
        cov = {}
        for item in sorted({u["item"] for u in result.coverage_units}):
            units = [u for u in result.coverage_units if u["item"] == item]
            judgeable = [u for u in units if u["judgeable"]]
            k = sum(u["covered"] for u in units)
            kj = sum(u["covered"] for u in judgeable)
            doc_k, doc_n = result.doc_coverage.get(item, [0, 0])
            cov[item] = {
                "covered": k,
                "samples": len(units),
                "coverage": k / len(units) if units else None,
                "wilson": list(stats.wilson(k, len(units))) if units else [None, None],
                "judgeable_coverage": kj / len(judgeable) if judgeable else None,
                "judgeable_samples": len(judgeable),
                "doc_definition": doc_k / doc_n if doc_n else None,
                "uncovered_causes": dict(Counter(u["cause"] for u in units if not u["covered"])),
            }
        out["coverage"] = cov
    else:
        out["coverage"] = None
    out["evidence_on_worker"] = None  # filled by attribution when traces are available
    out["slices"] = slices(result, truths, protocol)
    return out


def _height_bin(h: float, bins: list[float]) -> str:
    edges = [0, *bins, math.inf]
    for lo, hi in zip(edges, edges[1:], strict=False):
        if lo <= h < hi:
            return f"{lo:g}-{hi:g}px" if hi != math.inf else f">={lo:g}px"
    return "unknown"


def slices(result: SystemResult, truths: dict[str, ClipTruth], protocol: dict[str, Any]) -> dict:
    cfg = protocol["slices"]
    sites = {clip: (t.site or clip) for clip, t in truths.items()}
    keys = {
        "site": lambda e: sites[e.clip],
        "height": lambda e: _height_bin(e.height_px, cfg["height_bins_px"]),
        "occluded": lambda e: str(e.occluded),
        "lighting": lambda e: e.lighting,
        "crowd": lambda e: str(e.crowd),
        "head_covering": lambda e: str(e.head_covering),
    }
    out: dict[str, Any] = {}
    for name, key in keys.items():
        groups: dict[str, list[Episode]] = defaultdict(list)
        for e in result.required():
            groups[key(e)].append(e)
        out[name] = {}
        for g, eps in sorted(groups.items()):
            k = sum(result.hit(e.id) for e in eps)
            row: dict[str, Any] = {"hits": k, "episodes": len(eps)}
            if len(eps) >= cfg["min_episodes_for_rates"]:
                row["recall"] = k / len(eps)
                row["wilson"] = list(stats.wilson(k, len(eps)))
            out[name][g] = row
    min_shot = protocol["shots"]["min_scored_seconds"]
    fa_site: dict[str, list[float]] = defaultdict(lambda: [0, 0.0])
    for clip, truth in truths.items():
        fa_site[sites[clip]][0] += result.matches[clip].count(FALSE_ALARM, set(result.types))
        fa_site[sites[clip]][1] += truth.scored_hours(min_shot, PPE_VIEWS)
    out["false_alarms_by_site"] = {
        s: {"count": int(k), "hours": h, "rate": k / h if h else None}
        for s, (k, h) in sorted(fa_site.items())
    }
    return out


# --------------------------------------------------------------------------------------------
# Comparisons and decisions


def compare(
    s: SystemResult, b: SystemResult, protocol: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """Raw paired comparisons of S against one baseline on the types both cover. Effects are
    signed so that a positive value favours S."""
    st = protocol["statistics"]
    common = sorted(set(s.types) & set(b.types))
    eps = s.required(set(common))
    out: dict[str, dict[str, Any]] = {"types": {"common": common}}
    only_s = sum(s.hit(e.id) and not b.hit(e.id) for e in eps)
    only_b = sum(b.hit(e.id) and not s.hit(e.id) for e in eps)
    rs = sum(s.hit(e.id) for e in eps) / len(eps) if eps else math.nan
    rb = sum(b.hit(e.id) for e in eps) / len(eps) if eps else math.nan
    out["recall"] = {
        "s": rs,
        "b": rb,
        "effect": rs - rb,
        "only_s": only_s,
        "only_b": only_b,
        "episodes": len(eps),
        "p": stats.mcnemar_exact(only_s, only_b) if eps else math.nan,
    }
    # Each type is scored on the same shots for both systems, so the exposures are equal and
    # the counts are compared directly; the effect sums per-type rate differences.
    ks, kb = s.false_alarms(set(common)), b.false_alarms(set(common))
    rate_s = sum(s.false_alarms({t}) / s.hours_by_type[t] for t in common if s.hours_by_type.get(t))
    rate_b = sum(b.false_alarms({t}) / b.hours_by_type[t] for t in common if b.hours_by_type.get(t))
    exposure = any(s.hours_by_type.get(t) for t in common)
    out["false_alarms"] = {
        "s": rate_s if exposure else math.nan,
        "b": rate_b if exposure else math.nan,
        "effect": rate_b - rate_s if exposure else math.nan,
        "count_s": ks,
        "count_b": kb,
        "p": stats.rate_test(ks, kb) if exposure else math.nan,
    }
    shared = [e for e in eps if e.id in s.tta and e.id in b.tta]
    by_clip: dict[str, list[float]] = defaultdict(list)
    for e in shared:
        by_clip[s.site(e.clip)].append(b.tta[e.id] - s.tta[e.id])  # positive: S faster
    lo, hi, values = stats.cluster_bootstrap(
        by_clip,
        lambda groups: stats.median([v for g in groups for v in g]) if any(groups) else math.nan,
        st["bootstrap_resamples"],
        st["bootstrap_seed"],
        st["alpha"],
    )
    diffs = [v for g in by_clip.values() for v in g]
    out["time_to_alert"] = {
        "effect": stats.median(diffs) if diffs else math.nan,
        "ci": [lo, hi],
        "shared_hits": len(shared),
        "p": stats.bootstrap_p(values) if values else math.nan,
    }
    items = sorted({ITEM_OF[t] for t in common if t in ITEM_OF})
    if items and s.coverage_units and b.coverage_units:
        key = lambda u: (u["clip"], u["t"], u["token"], u["item"])  # noqa: E731
        bmap = {key(u): u["covered"] for u in b.coverage_units if u["item"] in items}
        cov_clip: dict[str, list[int]] = defaultdict(list)
        for u in s.coverage_units:
            if u["item"] in items and key(u) in bmap:
                cov_clip[s.site(u["clip"])].append(int(u["covered"]) - int(bmap[key(u)]))
        lo, hi, values = stats.cluster_bootstrap(
            cov_clip,
            lambda groups: (
                sum(sum(g) for g in groups) / sum(len(g) for g in groups)
                if sum(len(g) for g in groups)
                else math.nan
            ),
            st["bootstrap_resamples"],
            st["bootstrap_seed"],
            st["alpha"],
        )
        n = sum(len(g) for g in cov_clip.values())
        out["coverage"] = {
            "effect": sum(sum(g) for g in cov_clip.values()) / n if n else math.nan,
            "ci": [lo, hi],
            "units": n,
            "p": stats.bootstrap_p(values) if values else math.nan,
        }
    else:
        out["coverage"] = {
            "effect": math.nan,
            "ci": [math.nan, math.nan],
            "units": 0,
            "p": math.nan,
        }
    return out


METRICS = ("recall", "false_alarms", "time_to_alert", "coverage")


def decide(comparisons: dict[str, dict[str, dict[str, Any]]], alpha: float) -> dict[str, Any]:
    """Holm across baselines per metric, then the overall call of Section 13.2."""
    names = sorted(comparisons)
    for metric in METRICS:
        adjusted = stats.holm([comparisons[n][metric]["p"] for n in names])
        for n, p in zip(names, adjusted, strict=True):
            c = comparisons[n][metric]
            c["p_holm"] = p
            if math.isnan(p) or p >= alpha or math.isnan(c["effect"]) or c["effect"] == 0:
                c["call"] = "not different" if not math.isnan(p) else "not measured"
            else:
                c["call"] = "better" if c["effect"] > 0 else "worse"
    overall = {}
    for n in names:
        calls = [comparisons[n][m]["call"] for m in METRICS]
        better, worse = calls.count("better"), calls.count("worse")
        if better and not worse:
            overall[n] = "S beats the baseline"
        elif worse and not better:
            overall[n] = "the baseline beats S"
        elif better and worse:
            overall[n] = "mixed"
        else:
            overall[n] = "inconclusive"
    return overall


def target_check(k: int, hours: float, target: float, alpha: float) -> dict[str, Any]:
    if hours <= 0:
        return {"rate": None, "ci": [None, None], "target": target, "call": "not measured"}
    lo, hi = stats.poisson_ci(k, alpha)
    rate = k / hours if hours else math.inf
    lo, hi = (lo / hours, hi / hours) if hours else (math.nan, math.inf)
    if hi <= target:
        call = "demonstrated"
    elif rate <= target:
        call = "met on the estimate only"
    elif lo > target:
        call = "clearly not met"
    else:
        call = "not met"
    return {"rate": rate, "ci": [lo, hi], "target": target, "call": call}


# --------------------------------------------------------------------------------------------
# Loading runs, reporting, CLI


def load_run(folder: Path, truths: dict[str, ClipTruth]) -> tuple[list[str], dict, dict]:
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    alerts, judgements = {}, {}
    for clip in truths:
        path = folder / f"{clip}.alerts.jsonl"
        alerts[clip] = load_alerts(path, folder.name) if path.exists() else []
        judgements[clip] = load_judgements(folder / f"{clip}.judgements.jsonl")
    return meta["types"], alerts, judgements


def _fmt(x: Any, pct: bool = False, digits: int = 2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    if pct:
        return f"{100 * x:.1f}%"
    return f"{x:.{digits}f}" if isinstance(x, float) else str(x)


def _ci(ci: list, pct: bool = False, digits: int = 2) -> str:
    if not ci or ci[0] is None:
        return "n/a"
    return f"{_fmt(ci[0], pct, digits)} to {_fmt(ci[1], pct, digits)}"


def markdown(report: dict[str, Any]) -> str:
    lines = [f"# System evaluation report: {report['set']}", ""]
    lines.append(
        f"Generated {report['generated']}, commit {report['commit']}, protocol "
        f"{report['protocol_sha256'][:12]}."
    )
    lines.append(
        f"Clips: {report['clips']}; fixed-shot hours (all types): "
        f"{_fmt(report['hours'], digits=3)}; fixed and slow-pan hours (PPE types): "
        f"{_fmt(report.get('hours_ppe_views'), digits=3)}."
    )
    lines.append("")
    lines.append("## Event metrics")
    lines.append("")
    lines.append(
        "| System | Recall (Wilson 95%) | Clip bootstrap | FA per camera-hour (95%) | "
        "Median TTA s | p95 TTA s | Recall within 10 s | Helmet coverage | Vest coverage |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for name, m in report["systems"].items():
        r, fa, tta = m["recall"], m["false_alarms"], m["time_to_alert"]
        cov = m["coverage"] or {}
        lines.append(
            f"| {name} | {r['hits']}/{r['episodes']} = {_fmt(r['recall'], True)} "
            f"({_ci(r['wilson'], True)}) | {_ci(r['clip_bootstrap'], True)} | "
            f"{fa['count']} in {_fmt(fa['hours'], digits=3)} h = {_fmt(fa['rate'])} "
            f"({_ci(fa['ci'])}) | {_fmt(tta['median'], digits=1)} | {_fmt(tta['p95'], digits=1)} | "
            f"{_fmt(tta['recall_within'].get('10'), True)} | "
            f"{_fmt((cov.get('helmet') or {}).get('coverage'), True)} | "
            f"{_fmt((cov.get('vest') or {}).get('coverage'), True)} |"
        )
    lines.append("")
    lines.append("## Recall by type")
    lines.append("")
    lines.append("| System | " + " | ".join(report["event_types"]) + " |")
    lines.append("|---|" + "---|" * len(report["event_types"]))
    for name, m in report["systems"].items():
        cells = []
        for t in report["event_types"]:
            r = m["recall_by_type"].get(t)
            cells.append(
                "-" if r is None else f"{r['hits']}/{r['episodes']} ({_ci(r['wilson'], True)})"
            )
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("## False alarms by type and cause")
    lines.append("")
    for name, m in report["systems"].items():
        by_type = ", ".join(f"{t} {v['count']}" for t, v in m["false_alarms_by_type"].items())
        causes = ", ".join(f"{c} {n}" for c, n in sorted(m["false_alarm_causes"].items()))
        lines.append(f"- {name}: {by_type}; causes: {causes or 'none'}; alerts {m['alerts']}")
    if report.get("target"):
        t = report["target"]
        lines += [
            "",
            "## Target: false alarms per camera-hour at most "
            f"{t['target']:g} ({report['primary']})",
            "",
            f"{_fmt(t['rate'])} per hour, 95% {_ci(t['ci'])}: **{t['call']}**.",
        ]
    if report.get("comparisons"):
        lines += ["", f"## {report['primary']} against each baseline", ""]
        lines.append(
            "| Baseline | Types | Recall | False alarms | Time to alert | Coverage | Overall |"
        )
        lines.append("|---|---|---|---|---|---|---|")
        for n, c in report["comparisons"].items():
            cells = []
            for metric in METRICS:
                x = c[metric]
                p_holm = _fmt(x.get("p_holm"), digits=3)
                cells.append(f"{x['call']} (effect {_fmt(x['effect'])}, p_holm {p_holm})")
            lines.append(
                f"| {n} | {', '.join(c['types']['common'])} | "
                + " | ".join(cells)
                + f" | **{report['decisions'][n]}** |"
            )
    lines += ["", "## Slices (primary system)", ""]
    prim = report["systems"].get(report["primary"])
    if prim:
        for name, groups in prim["slices"].items():
            if name == "false_alarms_by_site":
                continue
            cells = ", ".join(f"{g}: {v['hits']}/{v['episodes']}" for g, v in groups.items())
            lines.append(f"- {name}: {cells}")
    return "\n".join(lines) + "\n"


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def append_run_log(log: Path, record: dict[str, Any]) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")


def score(
    truth_dir: Path,
    runs_dir: Path,
    primary: str,
    systems: list[str] | None,
    clips: list[str] | None,
    protocol_path: Path = PROTOCOL,
    config_path: Path = CONFIG,
    set_name: str = "",
) -> dict[str, Any]:
    protocol = load_protocol(protocol_path)
    cfg = load_config(config_path)
    radii = cfg["geometry"]["danger_radius_m"]
    min_spread = cfg["geometry"]["calibration_min_spread"]
    truths = load_dir(truth_dir, clips)
    if not truths:
        raise SystemExit(f"no truth files in {truth_dir}")
    episodes = {c: build_episodes(t, protocol, radii, min_spread) for c, t in truths.items()}
    names = systems or sorted(p.name for p in runs_dir.iterdir() if (p / "meta.json").exists())
    results = {}
    for name in names:
        types, alerts, judgements = load_run(runs_dir / name, truths)
        results[name] = evaluate_system(name, types, alerts, judgements, truths, episodes, protocol)
    alpha = protocol["statistics"]["alpha"]
    report: dict[str, Any] = {
        "set": set_name or runs_dir.name,
        "generated": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": git_commit(),
        "protocol_sha256": sha256(protocol_path),
        "clips": sorted(truths),
        "hours": sum(
            t.scored_hours(protocol["shots"]["min_scored_seconds"], ZONE_VIEWS)
            for t in truths.values()
        ),
        "hours_ppe_views": sum(
            t.scored_hours(protocol["shots"]["min_scored_seconds"], PPE_VIEWS)
            for t in truths.values()
        ),
        "event_types": protocol["event_types"],
        "primary": primary,
        "episodes": {
            "required": Counter(e.type for v in episodes.values() for e in v if e.required),
            "optional": Counter(e.type for v in episodes.values() for e in v if not e.required),
        },
        "systems": {n: r.metrics for n, r in results.items()},
    }
    if primary in results:
        s = results[primary]
        report["target"] = target_check(
            s.false_alarms(views={"fixed"}),
            s.hours,
            protocol["target"]["max_false_alarms_per_camera_hour"],
            alpha,
        )
        comparisons = {n: compare(s, r, protocol) for n, r in results.items() if n != primary}
        if comparisons:
            report["decisions"] = decide(comparisons, alpha)
            report["comparisons"] = comparisons
    report["_results"] = results
    return report


def write_report(report: dict[str, Any], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    results = report.pop("_results", None)
    (out / "report.json").write_text(
        json.dumps(
            report, indent=2, default=lambda o: dict(o) if isinstance(o, Counter) else str(o)
        ),
        encoding="utf-8",
    )
    (out / "report.md").write_text(markdown(report), encoding="utf-8")
    if results:
        rows = []
        for name, r in results.items():
            for clip, m in r.matches.items():
                for o in m.outcomes:
                    rows.append(
                        {
                            "system": name,
                            "clip": clip,
                            "type": o.alert.type,
                            "confirmed_s": o.alert.confirmed,
                            "box": o.alert.box.as_list(),
                            "outcome": o.outcome,
                            "episode": o.episode,
                            "cause": o.cause,
                        }
                    )
        (out / "outcomes.jsonl").write_text(
            "".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8"
        )
        all_eps = {e.id: e for r in results.values() for e in r.episodes}
        (out / "episodes.jsonl").write_text(
            "".join(
                json.dumps(
                    {
                        "id": e.id,
                        "type": e.type,
                        "start": e.start,
                        "end": e.end,
                        "required": e.required,
                        "judgeable_flags": e.judgeable_flags,
                        "height_px": e.height_px,
                        "hit_by": [n for n, r in results.items() if e.id in r.tta],
                        "tta": {n: r.tta[e.id] for n, r in results.items() if e.id in r.tta},
                    }
                )
                + "\n"
                for e in all_eps.values()
            ),
            encoding="utf-8",
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score systems against the truth")
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--primary", default="S")
    parser.add_argument("--systems", nargs="*")
    parser.add_argument("--clips", nargs="*")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--set-name", default="")
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--log", type=Path, help="run log to append to")
    args = parser.parse_args(argv)
    report = score(
        args.truth,
        args.runs,
        args.primary,
        args.systems,
        args.clips,
        args.protocol,
        args.config,
        args.set_name,
    )
    write_report(report, args.out)
    if args.log:
        append_run_log(
            args.log,
            {
                "time": report["generated"],
                "action": "score",
                "commit": report["commit"],
                "protocol_sha256": report["protocol_sha256"],
                "set": report["set"],
                "systems": list(report["systems"]),
                "out": str(args.out),
            },
        )
    print((args.out / "report.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
