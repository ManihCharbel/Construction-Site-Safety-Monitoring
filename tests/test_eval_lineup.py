"""System line-up of the tuning grids and the cache augment (eval/run_system.py, eval/stages.py)."""

import cv2
import numpy as np

from edge_camera.config import load_config
from edge_camera.ppe import PPEBox
from edge_camera.schema import Box
from eval import harness, run_system
from eval.stages import augment_cache, load_cache

PROTOCOL = harness.load_protocol()


def test_grids_follow_the_line_up(monkeypatch):
    monkeypatch.setattr(run_system, "no_vest_class", lambda m: m == "chd")
    tune = PROTOCOL["tuning"]
    s = run_system.grid_specs("S", PROTOCOL)
    b2 = run_system.grid_specs("B2", PROTOCOL)
    assert {x.kind for x in s} == {"S"} and {x.ppe_model for x in s} == {tune["s_ppe_model"]}
    assert {x.kind for x in b2} == {"full_frame"}
    assert {x.ppe_model for x in b2} == {tune["b2_ppe_model"]}
    assert all(x.name.startswith("B2__") for x in b2) and len(b2) == 9
    # A model with a "no vest" class never reads a missing vest box as not wearing.
    assert not any(x.missing_vest_means_not_wearing for x in s)
    assert all(x.missing_vest_means_not_wearing for x in b2)


class FakeModel:
    def __init__(self):
        self.calls = []

    def detect(self, images, size):
        self.calls.append(([im.shape for im in images], size))
        return [[PPEBox("helmet", Box(1.0, 1.0, 5.0, 5.0), 0.9)] for _ in images]


def test_augment_adds_models_on_the_cached_crops_and_full_frames(tmp_path):
    import gzip
    import json

    video = tmp_path / "v.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    for k in range(6):
        writer.write(np.full((240, 320, 3), 20 * k, np.uint8))
    writer.release()
    person = ["person", 100.0, 50.0, 140.0, 200.0, 0.9]
    records = [
        {"t": 0.0, "frame": 0, "det": [person], "active": [], "passed": [0]},
        {"t": 0.4, "frame": 4, "det": [person], "active": [], "passed": []},
    ]
    cache = tmp_path / "c.jsonl.gz"
    with gzip.open(cache, "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in records)
    cfg = load_config(harness.CONFIG)
    crops, full = FakeModel(), FakeModel()
    augment_cache(cache, video, cfg, {"m": crops}, {"m": full})
    out = load_cache(cache)
    assert out[0]["ppe"]["m"] == [[["helmet", 1.0, 1.0, 5.0, 5.0, 0.9]]]
    assert "ppe" not in out[1] and out[1]["ff"]["m"] == [["helmet", 1.0, 1.0, 5.0, 5.0, 0.9]]
    # The crop is the padded person box (15%: rows 38 to 212, columns 97 to 143), at crop size.
    assert crops.calls == [([(174, 46, 3)], cfg["ppe"]["crop_size"])]
    assert [c[1] for c in full.calls] == [640, 640]
