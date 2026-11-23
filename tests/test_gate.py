from pathlib import Path

import pytest

from edge_camera.config import load_config
from edge_camera.gate import QualityGate, covered_fraction
from edge_camera.schema import Box, Detection, GateReason

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "default.yaml")


def person(x1, y1, x2, y2, confidence=0.9):
    return Detection(frame_index=0, label="person", box=Box(x1, y1, x2, y2), confidence=confidence)


def reasons(results):
    return [r.reason for r in results]


def test_clear_person_passes():
    [r] = QualityGate(CFG).judge([person(100, 100, 160, 300)])
    assert r.passed
    assert r.occlusion == 0.0


def test_machines_are_not_judged():
    machine = Detection(0, "excavator", Box(0, 0, 500, 400), 0.9)
    assert QualityGate(CFG).judge([machine]) == []


def test_low_confidence_fails():
    [r] = QualityGate(CFG).judge([person(100, 100, 160, 300, confidence=0.27)])
    assert r.reason == GateReason.LOW_CONFIDENCE


def test_small_box_fails():
    height = CFG["quality_gate"]["min_box_height_px"] - 1
    [r] = QualityGate(CFG).judge([person(100, 100, 130, 100 + height)])
    assert r.reason == GateReason.TOO_SMALL


def test_only_the_worker_behind_is_penalised():
    behind = person(100, 100, 200, 300)  # feet higher in the image: farther away
    front = person(150, 150, 250, 350)  # covers half of the rear box's width
    rear, near = QualityGate(CFG).judge([behind, front])
    assert rear.reason == GateReason.OCCLUDED
    assert rear.occlusion == pytest.approx(0.375)  # 50 x 150 of 100 x 200
    assert near.passed
    assert near.occlusion == 0.0


def test_small_overlap_is_tolerated():
    behind = person(100, 100, 200, 300)
    front = person(190, 120, 290, 320)  # covers a 10 px strip of the rear box's side
    rear, _ = QualityGate(CFG).judge([behind, front])
    assert rear.passed
    assert rear.occlusion == pytest.approx(0.09)


def test_two_blockers_over_the_same_spot_count_once():
    region = Box(0, 0, 100, 100)
    same_spot = [Box(0, 0, 50, 100), Box(0, 0, 50, 100), Box(25, 0, 50, 100)]
    assert covered_fraction(region, same_spot) == pytest.approx(0.5)


def test_union_of_partly_overlapping_blockers():
    region = Box(0, 0, 100, 100)
    blockers = [Box(0, 0, 60, 60), Box(40, 40, 100, 100)]  # 3600 + 3600 - 400
    assert covered_fraction(region, blockers) == pytest.approx(0.68)


def test_box_cut_by_the_top_of_the_image_fails_head_check():
    [r] = QualityGate(CFG).judge([person(100, 0, 160, 200)])
    assert r.reason == GateReason.HEAD_NOT_IN_VIEW


def test_head_hidden_by_someone_in_front_is_caught_as_occluded():
    # A box in front ends below the rear worker's feet, so hiding the head hides the
    # same columns all the way down.
    rear = person(100, 100, 200, 400)
    front = person(80, 90, 220, 410)
    assert QualityGate(CFG).judge([rear, front])[0].reason == GateReason.OCCLUDED


def test_box_overlapping_the_head_from_behind_is_ignored():
    # Feet higher than the worker's own: farther from the camera, so it hides nothing.
    rear = person(100, 100, 200, 400)
    above = person(80, 40, 220, 150)
    assert QualityGate(CFG).judge([rear, above])[0].passed


def test_head_check_can_be_turned_off():
    cfg = {**CFG, "quality_gate": {**CFG["quality_gate"], "require_head_in_view": False}}
    [r] = QualityGate(cfg).judge([person(100, 0, 160, 200)])
    assert r.passed


def test_crowd_is_capped_and_everyone_is_judged_in_turn():
    cap = CFG["quality_gate"]["max_crops_per_frame"]
    crowd = [person(i * 70, 100, i * 70 + 60, 300) for i in range(20)]  # side by side
    gate = QualityGate(CFG)
    judged = set()
    for _ in range(3):  # ceil(20 / 8) frames
        results = gate.judge(crowd)
        picked = [i for i, r in enumerate(results) if r.passed]
        assert len(picked) == cap
        assert all(r.reason in (None, GateReason.DEFERRED) for r in results)
        judged.update(picked)
    assert judged == set(range(20))


def test_rejected_people_are_not_turned_into_deferred():
    cap = CFG["quality_gate"]["max_crops_per_frame"]
    crowd = [person(i * 70, 100, i * 70 + 60, 300) for i in range(cap + 2)]
    blurry = person(5000, 100, 5060, 300, confidence=0.1)
    results = QualityGate(CFG).judge([*crowd, blurry])
    assert results[-1].reason == GateReason.LOW_CONFIDENCE
    assert reasons(results).count(GateReason.DEFERRED) == 2


def test_results_keep_input_order():
    people = [person(300, 100, 360, 300), person(100, 100, 160, 300)]
    results = QualityGate(CFG).judge(people)
    assert [r.detection for r in results] == people
