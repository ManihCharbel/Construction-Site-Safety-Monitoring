import copy
from datetime import UTC, datetime

from edge_camera.config import load_config
from edge_camera.rules import RulesEngine
from edge_camera.schema import Box, Confirmation, EventType, Severity

CFG = load_config("configs/default.yaml")
START = datetime(2026, 1, 1, tzinfo=UTC)
A = Box(100, 100, 150, 250)
B = Box(600, 100, 650, 250)


def confirm(t, box=A, kind=EventType.NO_HELMET, first=None):
    return Confirmation(kind, box, first if first is not None else t - 1, t)


def engine():
    return RulesEngine(CFG, "cam1", START)


def test_a_violation_that_goes_on_raises_one_alert_and_escalates_once():
    rules = engine()
    kinds = [rules.add(confirm(t)).kind for t in range(10, 200)]
    assert kinds.count("new") == 1
    assert kinds.count("escalation") == 1
    first = kinds.index("escalation") + 10
    assert first == 10 + CFG["rules"]["escalate_after_seconds"]


def test_same_place_alerts_again_only_after_the_cooldown():
    rules = engine()
    assert rules.add(confirm(10)).kind == "new"
    assert rules.add(confirm(10 + CFG["rules"]["cooldown_seconds"])).kind == "merge"
    gap = 10 + 2 * CFG["rules"]["cooldown_seconds"] + 1
    assert rules.add(confirm(gap)).kind == "new"


def test_other_places_and_types_are_separate_events():
    rules = engine()
    assert rules.add(confirm(10, A)).kind == "new"
    assert rules.add(confirm(11, B)).kind == "new"
    assert rules.add(confirm(12, A, EventType.NO_VEST)).kind == "new"
    assert rules.add(confirm(13, A)).kind == "merge"


def test_event_fields_follow_the_config_and_the_clock():
    rules = engine()
    out = rules.add(confirm(10, kind=EventType.IN_MACHINE_DANGER_ZONE, first=8), zone="excavator")
    e = out.event
    assert e.severity is Severity.URGENT
    assert (e.confirmed_at - START).total_seconds() == 10
    assert (e.first_seen - START).total_seconds() == 8
    assert e.zone == "excavator"
    assert e.event_id.startswith("cam1-")


def test_the_place_follows_a_walking_worker():
    rules = engine()
    rules.add(confirm(10, Box(100, 100, 150, 250)))
    out = [
        rules.add(confirm(10 + k, Box(100 + 10 * k, 100, 150 + 10 * k, 250))) for k in range(1, 20)
    ]
    assert all(o.kind == "merge" for o in out)


def test_a_worker_who_moves_further_than_the_overlap_keeps_one_alert():
    rules = engine()
    assert rules.add(confirm(10, Box(100, 100, 150, 250))).kind == "new"
    # 60 px to the right of a 150 px tall box: no overlap left, 0.4 box heights moved
    assert rules.add(confirm(11, Box(160, 100, 210, 250))).kind == "merge"


def test_a_worker_far_away_is_a_new_alert():
    rules = engine()
    assert rules.add(confirm(10, Box(100, 100, 150, 250))).kind == "new"
    # 300 px away: two box heights
    assert rules.add(confirm(11, Box(400, 100, 450, 250))).kind == "new"


def test_overlap_alone_when_the_allowance_is_zero():
    cfg = copy.deepcopy(CFG)
    cfg["rules"]["same_place_max_move"] = 0
    rules = RulesEngine(cfg, "cam1", START)
    assert rules.add(confirm(10, Box(100, 100, 150, 250))).kind == "new"
    assert rules.add(confirm(11, Box(160, 100, 210, 250))).kind == "new"
