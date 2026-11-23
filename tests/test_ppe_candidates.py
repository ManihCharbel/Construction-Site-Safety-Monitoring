import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from edge_camera.ppe import item_names  # noqa: E402
from edge_camera.schema import Box, PPEState  # noqa: E402
from eval.ppe_candidates import score, workers_in  # noqa: E402

W, N, C = PPEState.WEARING, PPEState.NOT_WEARING, PPEState.CANT_TELL


def test_truth_comes_from_the_ppe_boxes_inside_each_person():
    rows = [
        ("Person", Box(0, 0, 100, 300)),
        ("helmet", Box(30, 0, 70, 30)),
        ("vest", Box(10, 80, 90, 200)),
        ("Person", Box(200, 0, 300, 300)),
        ("no_helmet", Box(230, 0, 270, 30)),
        ("vest", Box(210, 80, 290, 200)),
        ("none", Box(210, 80, 290, 200)),  # both: no vest truth for this worker
    ]
    workers, short = workers_in(rows, "a.jpg", "test", min_height=80)
    assert short == 0
    assert [(w.helmet, w.vest) for w in workers] == [(W, W), (N, None)]


def test_a_box_inside_two_people_belongs_to_the_smaller_one_and_short_people_are_skipped():
    rows = [
        ("Person", Box(0, 0, 400, 400)),
        ("Person", Box(100, 100, 200, 300)),
        ("no_helmet", Box(130, 100, 170, 130)),
        ("Person", Box(300, 0, 340, 50)),
    ]
    workers, short = workers_in(rows, "a.jpg", "train", min_height=80)
    assert short == 1
    assert [w.helmet for w in workers] == [None, N]


def test_cant_tell_is_a_miss_but_never_a_false_alarm():
    s = score([(N, N), (N, C), (N, W), (W, N), (W, C), (W, W), (None, N)])
    counts = ("workers", "not_wearing", "true_alarms", "false_alarms", "missed")
    assert [s[k] for k in counts] == [6, 3, 1, 1, 2]
    assert s["precision"] == 0.5
    assert s["recall"] == pytest.approx(1 / 3)
    assert s["f1"] == pytest.approx(0.4)
    assert s["cant_tell_share"] == pytest.approx(2 / 6)
    assert s["wearing_confirmed"] == pytest.approx(1 / 3)


def test_no_alarms_scores_zero_not_an_error():
    s = score([(N, C), (W, W)])
    assert s["precision"] is None
    assert s["f1"] == 0.0


def test_every_candidate_maps_only_known_items():
    candidates = yaml.safe_load((ROOT / "eval" / "ppe_candidates.yaml").read_text(encoding="utf-8"))
    for c in candidates["candidates"].values():
        names = [n for listed in c["classes"].values() for n in listed]
        assert set(item_names(names, c["classes"]).values()) == set(c["classes"])
        assert {"weights", "licence", "source"} <= set(c)
