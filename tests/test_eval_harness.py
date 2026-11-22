import json
import math

import pytest

from edge_camera.config import load_config
from edge_camera.schema import Box
from eval import harness
from eval.matching import (
    DUPLICATE,
    FALSE_ALARM,
    HIT,
    NEUTRAL,
    UNSCORED,
    UPDATE_HIT,
    Alert,
    match_clip,
)
from eval.truth import TruthError, build_episodes, parse

PROTOCOL = harness.load_protocol()
CFG = load_config(harness.CONFIG)
RADII = CFG["geometry"]["danger_radius_m"]
SPREAD = CFG["geometry"]["calibration_min_spread"]

WORKER = [400.0, 500.0, 480.0, 700.0]
FAR = [100.0, 100.0, 140.0, 200.0]


def person(token, box, helmet="wearing", vest="wearing", judgeable=True, **extra):
    return {
        "token": token,
        "box": box,
        "helmet": helmet,
        "vest": vest,
        "judgeable": judgeable,
        **extra,
    }


def clip_truth(samples, shots=None, clip="c1", camera=None):
    """One 60 s fixed shot, samples at whole seconds."""
    shot = {"id": "s1", "start": 0.0, "end": 60.0, "fixed_view": True}
    if camera:
        shot["camera"] = camera
    return {
        "clip": clip,
        "fps": 25.0,
        "size": [1000, 1000],
        "sample_period_s": 1.0,
        "site": "site_" + clip,
        "shots": shots or [shot],
        "samples": [
            {"t": float(t), "frame": int(t * 25), "shot": "s1", "people": people, "machines": m}
            for t, people, m in samples
        ],
    }


def episodes_of(data):
    truth = parse(data)
    return truth, build_episodes(truth, PROTOCOL, RADII, SPREAD)


def no_helmet_run(start, end, token="w1", box=WORKER, **kw):
    return [
        (t, [person(token, box, helmet="not_wearing", **kw)], []) for t in range(start, end + 1)
    ]


# ---------------------------------------------------------------- truth and episodes


def test_a_four_second_no_helmet_run_is_one_required_episode():
    _, eps = episodes_of(clip_truth(no_helmet_run(10, 14)))
    helmet = [e for e in eps if e.type == "no_helmet"]
    assert len(helmet) == 1
    assert helmet[0].start == 10 and helmet[0].end == 14 and helmet[0].required
    assert not [e for e in eps if e.type == "no_vest"]


def test_cant_tell_bridges_a_short_gap_but_wearing_breaks_the_run():
    samples = no_helmet_run(0, 3)
    samples += [(4, [person("w1", WORKER, helmet="cant_tell")], [])]
    samples += [(5, [person("w1", WORKER, helmet="not_wearing")], [])]
    samples += [(6, [person("w1", WORKER, helmet="wearing")], [])]
    samples += no_helmet_run(7, 10)
    _, eps = episodes_of(clip_truth(samples))
    spans = sorted((e.start, e.end) for e in eps if e.type == "no_helmet")
    assert spans == [(0, 5), (7, 10)]


def test_a_one_second_glimpse_is_optional():
    _, eps = episodes_of(clip_truth(no_helmet_run(10, 11)))
    assert len(eps) == 1 and not eps[0].required


def test_unjudgeable_flags_make_a_ppe_episode_optional():
    _, eps = episodes_of(clip_truth(no_helmet_run(10, 15, judgeable=False)))
    assert len(eps) == 1 and not eps[0].required


def test_short_or_moving_shots_are_not_scored():
    shots = [
        {"id": "s1", "start": 0.0, "end": 8.0, "fixed_view": True},
        {"id": "s2", "start": 8.0, "end": 60.0, "fixed_view": False},
    ]
    data = clip_truth(no_helmet_run(1, 6), shots=shots)
    truth, eps = episodes_of(data)
    assert eps == []
    assert truth.scored_hours(PROTOCOL["shots"]["min_scored_seconds"]) == 0


def test_truth_validation_rejects_bad_states_and_order():
    bad = clip_truth(no_helmet_run(1, 3))
    bad["samples"][0]["people"][0]["helmet"] = "maybe"
    with pytest.raises(TruthError):
        parse(bad)
    bad = clip_truth(no_helmet_run(1, 3))
    bad["samples"][1]["t"] = 0.5
    with pytest.raises(TruthError):
        parse(bad)


def test_restricted_zone_episode_from_foot_point_and_operators_never_count():
    camera = {
        "image_size": [1000, 1000],
        "restricted_zones": {"trench": [[300, 650], [600, 650], [600, 800], [300, 800]]},
    }
    inside = [(t, [person("w1", WORKER)], []) for t in range(5, 10)]
    cab = [(t, [person("w1", WORKER, operator=True)], []) for t in range(10, 15)]
    _, eps = episodes_of(clip_truth(inside + cab, camera=camera))
    zone = [e for e in eps if e.type == "in_restricted_zone"]
    assert len(zone) == 1 and (zone[0].start, zone[0].end) == (5, 9) and zone[0].zone == "trench"


CALIBRATED = {
    "image_size": [1000, 1000],
    "reference_pixels": [[0, 0], [999, 0], [999, 999], [0, 999]],
    "reference_ground_m": [[0.0, 0.0], [9.99, 0.0], [9.99, 9.99], [0.0, 9.99]],
}


def machine(token, box, activity, type_="excavator"):
    return {"token": token, "box": box, "type": type_, "activity": activity}


def test_danger_episode_needs_an_active_machine_within_its_radius():
    exc = [450.0, 300.0, 650.0, 500.0]  # foot point (550, 500) -> (5.5, 5.0) m
    near = WORKER  # foot (440, 700) -> (4.4, 7.0) m: 2.2 m away, inside 8 m
    samples = [(t, [person("w1", near)], [machine("m1", exc, "active")]) for t in range(0, 5)]
    samples += [(t, [person("w1", near)], [machine("m1", exc, "parked")]) for t in range(5, 10)]
    _, eps = episodes_of(clip_truth(samples, camera=CALIBRATED))
    danger = [e for e in eps if e.type == "in_machine_danger_zone"]
    assert [(e.start, e.end, e.required) for e in danger] == [(0, 4, True)]


def test_danger_episodes_are_not_built_without_calibration():
    exc = [450.0, 300.0, 650.0, 500.0]
    samples = [(t, [person("w1", WORKER)], [machine("m1", exc, "active")]) for t in range(0, 5)]
    _, eps = episodes_of(clip_truth(samples, camera={"image_size": [1000, 1000]}))
    assert not [e for e in eps if e.type == "in_machine_danger_zone"]


# ---------------------------------------------------------------- matching


def alert(t, box=WORKER, type_="no_helmet", system="S"):
    return Alert(system, "c1", type_, float(t), Box(*box))


def test_matching_hit_duplicate_neutral_false_alarm_and_unscored():
    samples = no_helmet_run(10, 20) + no_helmet_run(30, 31, token="w2", box=FAR)
    samples += [(t, [person("w3", [700.0, 500.0, 780.0, 700.0])], []) for t in range(40, 45)]
    truth, eps = episodes_of(clip_truth(samples))
    alerts = [
        alert(12),  # hit
        alert(25),  # same worker, 5 s after the end: duplicate
        alert(31, FAR),  # optional episode: neutral
        alert(42, [700.0, 500.0, 780.0, 700.0]),  # compliant worker: false alarm
        alert(50, [10.0, 10.0, 20.0, 20.0]),  # nobody there: false alarm
    ]
    m = match_clip(alerts, eps, truth, PROTOCOL)
    outcomes = [o.outcome for o in m.outcomes]
    assert outcomes == [HIT, DUPLICATE, NEUTRAL, FALSE_ALARM, FALSE_ALARM]
    assert [o.cause for o in m.outcomes][3:] == ["compliant", "no_person"]
    late = match_clip([alert(61)], eps, truth, PROTOCOL)
    assert late.outcomes[0].outcome == UNSCORED


def test_an_alert_before_the_window_is_not_a_hit():
    truth, eps = episodes_of(clip_truth(no_helmet_run(10, 20)))
    m = match_clip([alert(7)], eps, truth, PROTOCOL)
    assert m.outcomes[0].outcome == FALSE_ALARM
    assert m.outcomes[0].cause == "late_or_early"


def test_wrong_place_is_not_a_hit():
    samples = no_helmet_run(10, 20)
    samples = [(t, p + [person("w9", FAR)], m) for t, p, m in samples]
    truth, eps = episodes_of(clip_truth(samples))
    m = match_clip([alert(12, FAR)], eps, truth, PROTOCOL)
    assert m.outcomes[0].outcome == FALSE_ALARM and m.outcomes[0].cause == "compliant"


def test_an_event_update_can_hit_but_never_counts_as_an_alarm():
    # The worker's track breaks for 10 s at the same place: two required episodes. The rules
    # engine merges the second confirmation into the open event instead of alerting again.
    samples = no_helmet_run(10, 20) + no_helmet_run(30, 40, token="w2")
    samples += [(t, [person("w3", FAR)], []) for t in range(50, 55)]
    truth, eps = episodes_of(clip_truth(samples))
    merge = [
        Alert("S", "c1", "no_helmet", 32.0, Box(*WORKER), kind="merge"),  # fresh episode: hit
        Alert("S", "c1", "no_helmet", 34.0, Box(*WORKER), kind="merge"),  # already hit: ignored
        Alert("S", "c1", "no_helmet", 52.0, Box(*FAR), kind="escalation"),  # compliant: ignored
    ]
    m = match_clip([alert(12), *merge], eps, truth, PROTOCOL)
    assert [o.outcome for o in m.outcomes] == [HIT, UPDATE_HIT]
    assert len(m.hits) == 2 and m.count(FALSE_ALARM) == 0


# ---------------------------------------------------------------- harness end to end


def write_run(folder, name, types, alerts, judgements=None):
    d = folder / name
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"types": types}))
    by_clip = {}
    for a in alerts:
        by_clip.setdefault(a["clip"], []).append(a)
    for clip, rows in by_clip.items():
        (d / f"{clip}.alerts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for clip, rows in (judgements or {}).items():
        (d / f"{clip}.judgements.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def row(clip, t, box=WORKER, type_="no_helmet"):
    return {"clip": clip, "type": type_, "confirmed_s": t, "box": box}


def test_harness_scores_compares_and_decides(tmp_path):
    truth_dir = tmp_path / "truth"
    truth_dir.mkdir()
    for clip in ("c1", "c2"):
        data = clip_truth(no_helmet_run(10, 20) + no_helmet_run(35, 45), clip=clip)
        (truth_dir / f"{clip}.json").write_text(json.dumps(data))
    runs = tmp_path / "runs"
    judged = {
        clip: [
            {
                "t": float(t),
                "people": [
                    {"box": WORKER, "gate": None, "helmet": "not_wearing", "vest": "cant_tell"}
                ],
            }
            for t in list(range(10, 21)) + list(range(35, 46))
        ]
        for clip in ("c1", "c2")
    }
    write_run(
        runs,
        "S",
        ["no_helmet", "no_vest"],
        [row("c1", 12), row("c1", 37), row("c2", 11), row("c2", 36)],
        judged,
    )
    write_run(
        runs,
        "B2",
        ["no_helmet", "no_vest"],
        [row("c1", 18), row("c2", 50, [10, 10, 30, 30]), row("c2", 52, [10, 10, 30, 30])],
    )
    report = harness.score(truth_dir, runs, "S", None, None)
    s, b = report["systems"]["S"], report["systems"]["B2"]
    assert s["recall"]["hits"] == 4 and s["recall"]["episodes"] == 4
    assert b["recall"]["hits"] == 1
    assert s["false_alarms"]["count"] == 0 and b["false_alarms"]["count"] == 2
    assert s["time_to_alert"]["median"] == pytest.approx(1.5)
    assert s["coverage"]["helmet"]["coverage"] == 1.0
    assert s["coverage"]["vest"]["coverage"] == 0.0
    assert s["coverage"]["vest"]["uncovered_causes"] == {"cant_tell": 44}
    c = report["comparisons"]["B2"]
    assert c["recall"]["only_s"] == 3 and c["recall"]["only_b"] == 0
    assert report["decisions"]["B2"] in {"inconclusive", "S beats the baseline"}
    assert report["target"]["call"] == "met on the estimate only"
    out = tmp_path / "report"
    harness.write_report(report, out)
    assert "Event metrics" in (out / "report.md").read_text(encoding="utf-8")


def test_target_check_categories():
    assert harness.target_check(0, 10.0, 1.0, 0.05)["call"] == "demonstrated"
    assert harness.target_check(1, 2.0, 1.0, 0.05)["call"] == "met on the estimate only"
    assert harness.target_check(3, 2.0, 1.0, 0.05)["call"] == "not met"
    assert harness.target_check(30, 2.0, 1.0, 0.05)["call"] == "clearly not met"


def test_decide_overall_rules():
    def comp(effects, ps):
        return {
            m: {"effect": e, "p": p} for m, e, p in zip(harness.METRICS, effects, ps, strict=True)
        }

    comparisons = {
        "B1": comp([0.3, 1.0, 0.0, 0.1], [0.001, 0.001, 1.0, 0.5]),
        "B2": comp([-0.3, 0.0, 0.0, 0.0], [0.001, 1.0, 1.0, 1.0]),
        "B3": comp([0.3, -1.0, 0.0, 0.0], [0.001, 0.001, 1.0, 1.0]),
    }
    overall = harness.decide(comparisons, 0.05)
    assert overall == {
        "B1": "S beats the baseline",
        "B2": "the baseline beats S",
        "B3": "mixed",
    }
    assert not math.isnan(comparisons["B1"]["recall"]["p_holm"])


def test_slow_pan_shots_score_ppe_but_not_zones_or_the_primary_false_alarm_rate(tmp_path):
    camera = {
        "image_size": [1000, 1000],
        "restricted_zones": {"pit": [[300, 650], [600, 650], [600, 800], [300, 800]]},
    }
    shots = [
        {"id": "s1", "start": 0.0, "end": 30.0, "view": "fixed", "camera": camera},
        {"id": "s2", "start": 30.0, "end": 60.0, "view": "slow_pan", "camera": camera},
    ]
    data = clip_truth(no_helmet_run(5, 10), shots=shots)
    data["samples"] += [
        {
            "t": float(t),
            "frame": t * 25,
            "shot": "s2",
            "people": [person("w2", WORKER, helmet="not_wearing")],
            "machines": [],
        }
        for t in range(35, 41)
    ]
    truth, eps = episodes_of(data)
    kinds = sorted((e.shot, e.type) for e in eps)
    assert ("s1", "in_restricted_zone") in kinds and ("s2", "no_helmet") in kinds
    assert ("s2", "in_restricted_zone") not in kinds
    truth_dir = tmp_path / "truth"
    truth_dir.mkdir()
    (truth_dir / "c1.json").write_text(json.dumps(data))
    runs = tmp_path / "runs"
    nobody = [10, 10, 30, 30]
    write_run(
        runs,
        "S",
        ["no_helmet", "no_vest", "in_restricted_zone"],
        [
            row("c1", 6),
            row("c1", 36),
            row("c1", 50, nobody),
            row("c1", 20, nobody, "in_restricted_zone"),
        ],
    )
    report = harness.score(truth_dir, runs, "S", None, None)
    m = report["systems"]["S"]
    assert m["recall_by_type"]["no_helmet"]["hits"] == 2
    assert m["false_alarms"]["count"] == 1  # only the fixed-shot zone false alarm
    assert m["false_alarms_ppe_all_views"]["count"] == 1  # the slow-pan PPE false alarm
    assert report["hours"] == pytest.approx(30 / 3600)
    assert report["hours_ppe_views"] == pytest.approx(60 / 3600)
