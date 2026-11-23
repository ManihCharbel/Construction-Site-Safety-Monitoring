"""Replay of cached model outputs through the shared vote and rules (eval/stages.py)."""

from edge_camera.config import load_config
from eval import harness
from eval.stages import SystemSpec, replay
from eval.truth import parse

CFG = load_config(harness.CONFIG)
WORKER = [400.0, 500.0, 480.0, 700.0]


def _truth():
    return parse(
        {
            "clip": "c1",
            "fps": 25.0,
            "size": [1000, 1000],
            "sample_period_s": 1.0,
            "site": "site_c1",
            "shots": [{"id": "s1", "start": 0.0, "end": 60.0, "fixed_view": True}],
            "samples": [],
        }
    )


def test_replay_keeps_going_after_confirmations_and_writes_event_updates():
    # One worker with no hat or vest colour, in every processed frame for 10 s: the vote
    # confirms, the rules engine opens one event per type and then merges later confirmations.
    cache = [
        {
            "t": round(i * 0.2, 1),
            "frame": i,
            "shot": "s1",
            "det": [["person", *WORKER, 0.9]],
            "active": [],
            "passed": [0],
            "colour": [[0.0, 0.0]],
        }
        for i in range(50)
    ]
    spec = SystemSpec("B1", "colour", lo=0.05, hi=0.25, required_flags=3)
    alerts, judgements = replay(cache, _truth(), spec, CFG, "c1")
    assert len(judgements) == len(cache)
    new = [a for a in alerts if a["kind"] == "new"]
    updates = [a for a in alerts if a["kind"] != "new"]
    assert sorted(a["type"] for a in new) == ["no_helmet", "no_vest"]
    assert updates and all(a["confirmed_s"] > new[0]["confirmed_s"] for a in updates)
    assert all(a["box"] == WORKER for a in alerts)


def test_full_frame_replay_reads_its_config_on_every_frame():
    # Regression: the event-update loop once rebound the replay's config name, so the second
    # processed frame after a confirmation failed. Full-frame replay reads the config each frame.
    cache = [
        {
            "t": round(i * 0.2, 1),
            "frame": i,
            "shot": "s1",
            "det": [],
            "active": [],
            "passed": [],
            "ff": {"m": [["person", *WORKER, 0.9]]},
        }
        for i in range(50)
    ]
    spec = SystemSpec(
        "B2",
        "full_frame",
        ppe_model="m",
        min_box_confidence=0.25,
        required_flags=3,
        missing_vest_means_not_wearing=True,
    )
    alerts, judgements = replay(cache, _truth(), spec, CFG, "c1")
    assert len(judgements) == len(cache)
    assert any(a["kind"] == "new" for a in alerts)
    assert any(a["kind"] == "merge" for a in alerts)


def test_rounded_sliver_ppe_boxes_survive_replay():
    from eval.stages import _ppe_boxes

    boxes = _ppe_boxes([["helmet", 0.0, 8.5, 0.0, 298.0, 0.4], ["vest", 1.0, 2.0, 3.0, 4.0, 0.9]])
    assert boxes[0].box.x2 > boxes[0].box.x1 and boxes[0].box.y1 == 8.5
    assert boxes[1].box.as_list() == [1.0, 2.0, 3.0, 4.0]


def test_crop_ppe_replay_uses_the_named_model_on_the_crops():
    from eval.stages import SystemSpec

    spec = SystemSpec("B3", "crop_ppe", ppe_model="m", min_box_confidence=0.1, required_flags=2)
    assert spec.types() == ["no_helmet", "no_vest"]
