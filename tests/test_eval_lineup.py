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


def test_b3_runs_the_prompted_model_on_the_crops(monkeypatch):
    monkeypatch.setattr(run_system, "no_vest_class", lambda m: False)
    b3 = run_system.grid_specs("B3", PROTOCOL)
    assert len(b3) == 9 and {x.kind for x in b3} == {"crop_ppe"}
    assert {x.ppe_model for x in b3} == {PROTOCOL["tuning"]["b3_ppe_model"]}
    assert b3[0].types() == ["no_helmet", "no_vest"]
    assert all(x.missing_vest_means_not_wearing for x in b3)


def test_b4_runs_the_prompted_model_on_the_whole_frame(monkeypatch):
    monkeypatch.setattr(run_system, "no_vest_class", lambda m: False)
    b4 = run_system.grid_specs("B4", PROTOCOL)
    assert len(b4) == 9 and {x.kind for x in b4} == {"full_frame"}
    assert {x.ppe_model for x in b4} == {PROTOCOL["tuning"]["b4_ppe_model"]}
    assert all(x.name.startswith("B4__") for x in b4)
    assert b4[0].types() == ["no_helmet", "no_vest"]
    assert all(x.missing_vest_means_not_wearing for x in b4)


def test_s2_is_s_with_its_fixed_small_worker_settings(monkeypatch):
    monkeypatch.setattr(run_system, "no_vest_class", lambda model: model == "chd")
    s2_cfg = PROTOCOL["tuning"]["s2"]
    s2 = run_system.grid_specs("S2", PROTOCOL)
    assert len(s2) == 9 and {x.kind for x in s2} == {"S"}
    assert {x.ppe_model for x in s2} == {s2_cfg["ppe_model"]}
    assert all(x.gate_min_height == s2_cfg["gate_min_height"] for x in s2)
    assert all(x.missing_vest_means_not_wearing for x in s2)
    assert s2[0].types() == run_system.grid_specs("S", PROTOCOL)[0].types()


def test_spec_gate_minimum_overrides_the_config_only_for_that_system():
    from eval.stages import SystemSpec

    cfg = load_config(harness.CONFIG)
    before = cfg["quality_gate"]["min_box_height_px"]
    c = SystemSpec("x", "S", gate_min_height=40).config(cfg)
    assert c["quality_gate"]["min_box_height_px"] == 40
    assert cfg["quality_gate"]["min_box_height_px"] == before
    assert SystemSpec("y", "S").config(cfg)["quality_gate"]["min_box_height_px"] == before


def test_ppe_model_ignores_mask_coefficients_after_the_class_scores(tmp_path):
    import hashlib
    import json

    import onnx
    from onnx import TensorProto, helper

    from edge_camera.ppe_model import PPEModel

    # One anchor at the crop centre: two classes, then 32 mask coefficients far larger than any
    # class score. Reading them as classes would give a class index the model does not have.
    values = [16.0, 16.0, 8.0, 8.0, 0.2, 0.9] + [5.0] * 32
    out = helper.make_tensor("v", TensorProto.FLOAT, [1, 38, 1], values)
    graph = helper.make_graph(
        [helper.make_node("Constant", [], ["output0"], value=out)],
        "g",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 32, 32])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 38, 1])],
    )
    path = tmp_path / "m.onnx"
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8  # what the installed ONNX Runtime reads
    onnx.save(model, path)
    manifest = {
        "names": ["hard hat", "safety vest"],
        "classes": {"helmet": ["hard hat"], "vest": ["safety vest"]},
        "input_size": 32,
        "input_name": "images",
        "output_name": "output0",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    path.with_suffix(".json").write_text(json.dumps(manifest))
    boxes = PPEModel(path).detect([np.zeros((32, 32, 3), np.uint8)], 32)[0]
    assert [(b.item, round(b.confidence, 2)) for b in boxes] == [("vest", 0.9)]
