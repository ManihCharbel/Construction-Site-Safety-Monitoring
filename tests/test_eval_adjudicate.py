"""Blind check of no_person false alarms (protocol v1.4)."""

import json

import pytest

from edge_camera.config import load_config
from eval import harness
from eval.adjudicate import additions, pool_items
from eval.truth import parse

PROTOCOL = harness.load_protocol()
CFG = load_config(harness.CONFIG)
WORKER = [400.0, 500.0, 480.0, 700.0]
MISSED = [700.0, 500.0, 780.0, 700.0]


def truth():
    person = {
        "token": "w1",
        "box": WORKER,
        "helmet": "wearing",
        "vest": "wearing",
        "judgeable": True,
    }
    return parse(
        {
            "clip": "c1",
            "fps": 25.0,
            "size": [1000, 1000],
            "sample_period_s": 1.0,
            "site": "s",
            "shots": [{"id": "s1", "start": 0.0, "end": 60.0, "fixed_view": True}],
            "samples": [
                {"t": float(t), "frame": t * 25, "shot": "s1", "people": [person], "machines": []}
                for t in range(60)
            ],
        }
    )


def write_run(folder, name, alerts):
    run = folder / name
    run.mkdir(parents=True)
    (run / "meta.json").write_text(json.dumps({"types": ["no_helmet", "no_vest"]}))
    (run / "c1.alerts.jsonl").write_text(
        "".join(
            json.dumps({"clip": "c1", "type": ty, "confirmed_s": t, "box": b, "kind": "new"}) + "\n"
            for ty, t, b in alerts
        )
    )
    return run


def test_pool_merges_runs_at_the_same_place_and_sample(tmp_path):
    a = write_run(tmp_path, "A", [("no_helmet", 10.2, MISSED), ("no_helmet", 30.0, WORKER)])
    b = write_run(tmp_path, "B", [("no_vest", 9.9, MISSED)])
    items = pool_items([a, b], {"c1": truth()}, PROTOCOL, CFG, 0.3)
    # The alert on the labelled (compliant) worker is not a no_person item.
    assert len(items) == 1
    assert items[0]["t"] == 10.0 and items[0]["alerts"] == 2
    assert sorted(items[0]["types"]) == ["no_helmet", "no_vest"]
    assert "A" not in json.dumps(items) and "B" not in json.dumps(items[0]["types"])


def test_additions_keep_confirmed_people_only_and_check_states():
    items = [
        {"id": "001", "clip": "c1", "t": 10.0, "box": MISSED},
        {"id": "002", "clip": "c1", "t": 20.0, "box": MISSED},
    ]
    adds = additions(
        items,
        {1: {"person": True, "helmet": "not_wearing", "vest": "cant_tell"}, 2: {"person": False}},
    )
    assert list(adds["c1"]) == ["ADJ_001"]
    assert adds["c1"]["ADJ_001"]["keyframes"] == {10.0: MISSED}
    with pytest.raises(SystemExit):
        additions(items, {1: {"person": True, "helmet": "maybe"}})


def test_a_later_round_skips_items_an_earlier_round_decided(tmp_path):
    a = write_run(tmp_path, "A", [("no_helmet", 10.2, MISSED)])
    first = pool_items([a], {"c1": truth()}, PROTOCOL, CFG, 0.3)
    other = [100.0, 100.0, 160.0, 250.0]
    b = write_run(tmp_path, "B", [("no_vest", 10.1, MISSED), ("no_vest", 20.0, other)])
    second = pool_items([b], {"c1": truth()}, PROTOCOL, CFG, 0.3, first, first_id=10001)
    assert [(i["t"], i["id"]) for i in second] == [(20.0, "10001")]
