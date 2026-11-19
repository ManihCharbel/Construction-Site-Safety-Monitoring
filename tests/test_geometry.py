import cv2
import numpy as np
import pytest

from edge_camera.geometry import CameraGeometry
from edge_camera.schema import Box, Detection, ZoneKind

SETTINGS = {"operator_inside_fraction": 0.7, "danger_radius_m": {"excavator": 3}}


def camera_config():
    return {
        "image_size": [120, 120],
        "reference_pixels": [[0, 0], [100, 0], [100, 100], [0, 100]],
        "reference_ground_m": [[0, 0], [10, 0], [10, 10], [0, 10]],
        "restricted_zones": {"work area": [[10, 10], [50, 10], [50, 60], [10, 60]]},
    }


def detected(label, box, frame=0):
    return Detection(frame, label, Box(*box), 0.9)


def test_oblique_mapping_checked_on_independent_point():
    cfg = camera_config()
    cfg["reference_pixels"] = [[20, 20], [80, 20], [100, 100], [0, 100]]
    camera = CameraGeometry.from_config(cfg)
    assert camera.calibration.ground((50, 50)) == pytest.approx((5, 5))
    assert camera.calibration.ground_rmse_m < 1e-6


def test_degenerate_calibration_requires_explicit_fallback():
    cfg = camera_config()
    cfg["reference_pixels"] = [[10, 0], [10, 20], [10, 30], [10, 80]]
    with pytest.raises(ValueError, match="span"):
        CameraGeometry.from_config(cfg)
    fallback = CameraGeometry.from_config(cfg, image_space=True)
    person = detected("person", (22, 25, 28, 45))
    machine = detected("excavator", (55, 25, 65, 45))
    facts = fallback.evaluate([person, machine], [machine], SETTINGS)
    assert [fact.kind for fact in facts] == [ZoneKind.RESTRICTED]
    assert facts[0].distance_m is None


def test_polygon_boundary_and_exit_and_bottom_clipping():
    camera = CameraGeometry.from_config(camera_config())
    samples = [
        detected("person", (7, 20, 13, 35)),
        detected("person", (48, 20, 56, 35)),
        detected("person", (20, 95, 30, 120)),
    ]
    facts = camera.evaluate(samples, [], SETTINGS)
    assert [(f.detection, f.zone) for f in facts] == [(samples[0], "work area")]


def test_crossed_polygon_rejected():
    cfg = camera_config()
    cfg["restricted_zones"]["crossed"] = [[2, 2], [85, 60], [5, 90], [60, 2]]
    with pytest.raises(ValueError, match="intersect"):
        CameraGeometry.from_config(cfg)


def test_moving_machine_warns_nearby_worker_but_not_operator_or_out_of_range():
    camera = CameraGeometry.from_config(camera_config())
    machine = detected("excavator", (55, 25, 65, 45))
    operator = detected("person", (56, 27, 64, 44))
    nearby = detected("person", (64, 27, 74, 45))
    far = detected("person", (95, 26, 105, 45))
    detections = [machine, operator, nearby, far]
    assert not camera.evaluate(detections, [], SETTINGS)
    (fact,) = camera.evaluate(detections, [machine], SETTINGS)
    assert fact.kind == ZoneKind.MACHINE_DANGER
    assert fact.detection == nearby and fact.machine == machine
    assert fact.distance_m == pytest.approx(0.9)


def test_tower_crane_has_no_configured_danger_radius():
    camera = CameraGeometry.from_config(camera_config())
    crane = detected("tower_crane", (60, 20, 70, 50))
    person = detected("person", (70, 25, 80, 50))
    assert camera.evaluate([crane, person], [crane], SETTINGS) == []


def test_replay_runs_on_original_frames_with_shared_detection_log(tmp_path):
    import json
    from pathlib import Path

    from edge_camera.config import load_config
    from edge_camera.run import run_video
    from scripts.replay_geometry import replay

    video = tmp_path / "fixture.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 5, (120, 120))
    assert writer.isOpened()
    for step in range(3):
        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        if step:
            frame[25:45, 55:66] = 160
        writer.write(frame)
    writer.release()
    rows = [
        {
            "frame_index": step,
            "seconds": step / 5,
            "detections": [
                {"label": "excavator", "box": [55, 25, 65, 45], "confidence": 0.9},
                {
                    "label": "person",
                    "box": [20 + step * 23, 24, 28 + step * 23, 45],
                    "confidence": 0.9,
                },
            ],
        }
        for step in range(3)
    ]

    class FixtureDetector:
        def detect(self, frame, index):
            return [
                detected(item["label"], item["box"], index) for item in rows[index]["detections"]
            ]

    out = tmp_path / "geometry.jsonl"
    cfg = load_config(Path(__file__).parents[1] / "configs/default.yaml")
    cfg["geometry"].update(SETTINGS)
    cfg["node"]["target_fps"] = 5
    camera = CameraGeometry.from_config(camera_config())
    run = tmp_path / "run"
    summary = run_video(video, run, "fixture", cfg, FixtureDetector(), camera_geometry=camera)
    assert summary["event_id"] is None
    log = run / "detections.jsonl"
    replay(video, log, camera, cfg, out)
    results = [json.loads(line) for line in out.read_text().splitlines()]
    for line, replayed in zip(log.read_text().splitlines(), results, strict=True):
        online = json.loads(line)
        del online["detections"]
        assert online == replayed
    assert [[fact["kind"] for fact in row["zone_facts"]] for row in results] == [
        ["restricted"],
        ["restricted", "machine_danger"],
        ["machine_danger"],
    ]
