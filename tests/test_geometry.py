import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from edge_camera.geometry import CameraGeometry, leave_one_out_m  # noqa: E402
from edge_camera.schema import Box, Detection, ZoneKind  # noqa: E402

SETTINGS = {
    "operator_inside_fraction": 0.7,
    "operator_foot_band": 0.2,
    "danger_radius_m": {"excavator": 3},
}
SPREAD = 0.03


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
    camera = CameraGeometry.from_config(cfg, min_spread=SPREAD)
    assert camera.calibration.ground((50, 50)) == pytest.approx((5, 5))
    assert camera.calibration.ground_rmse_m < 1e-6


def test_degenerate_calibration_requires_explicit_fallback():
    cfg = camera_config()
    cfg["reference_pixels"] = [[10, 0], [10, 20], [10, 30], [10, 80]]
    with pytest.raises(ValueError, match="span"):
        CameraGeometry.from_config(cfg, min_spread=SPREAD)
    fallback = CameraGeometry.from_config(cfg, image_space=True, min_spread=SPREAD)
    person = detected("person", (22, 25, 28, 45))
    machine = detected("excavator", (55, 25, 65, 45))
    facts = fallback.evaluate([person, machine], [machine], SETTINGS)
    assert [fact.kind for fact in facts] == [ZoneKind.RESTRICTED]
    assert facts[0].distance_m is None


def test_polygon_boundary_and_exit_and_bottom_clipping():
    camera = CameraGeometry.from_config(camera_config(), min_spread=SPREAD)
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
        CameraGeometry.from_config(cfg, min_spread=SPREAD)


def test_moving_machine_warns_nearby_worker_but_not_operator_or_out_of_range():
    camera = CameraGeometry.from_config(camera_config(), min_spread=SPREAD)
    machine = detected("excavator", (55, 25, 65, 45))
    operator = detected("person", (57, 28, 63, 38))
    nearby = detected("person", (64, 27, 74, 45))
    far = detected("person", (95, 26, 105, 45))
    detections = [machine, operator, nearby, far]
    assert not camera.evaluate(detections, [], SETTINGS)
    (fact,) = camera.evaluate(detections, [machine], SETTINGS)
    assert fact.kind == ZoneKind.MACHINE_DANGER
    assert fact.detection == nearby and fact.machine == machine
    assert fact.distance_m == pytest.approx(0.9)


def test_tower_crane_has_no_configured_danger_radius():
    camera = CameraGeometry.from_config(camera_config(), min_spread=SPREAD)
    crane = detected("tower_crane", (60, 20, 70, 50))
    person = detected("person", (70, 25, 80, 50))
    assert camera.evaluate([crane, person], [crane], SETTINGS) == []


def test_replay_runs_on_original_frames_with_shared_detection_log(tmp_path):
    import json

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
    cfg = load_config(ROOT / "configs/default.yaml")
    cfg["geometry"].update(SETTINGS)
    cfg["node"]["target_fps"] = 5
    camera = CameraGeometry.from_config(camera_config(), min_spread=SPREAD)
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


def test_machine_cut_off_at_the_bottom_still_has_a_danger_zone():
    camera = CameraGeometry.from_config(camera_config(), min_spread=SPREAD)
    machine = detected("excavator", (40, 60, 80, 120))
    worker = detected("person", (82, 90, 88, 110))
    (fact,) = camera.evaluate([machine, worker], [machine], SETTINGS)
    assert fact.kind == ZoneKind.MACHINE_DANGER and fact.detection == worker
    assert fact.distance_m == pytest.approx(2.67, abs=0.01)


def test_worker_under_a_tower_crane_is_still_checked():
    camera = CameraGeometry.from_config(camera_config(), min_spread=SPREAD)
    crane = detected("tower_crane", (0, 0, 119, 100))
    worker = detected("person", (20, 30, 28, 50))
    (fact,) = camera.evaluate([crane, worker], [], SETTINGS)
    assert fact.kind == ZoneKind.RESTRICTED and fact.detection == worker


def test_worker_standing_in_front_of_a_parked_truck_is_not_its_driver():
    settings = {**SETTINGS, "danger_radius_m": {"excavator": 3, "dump_truck": 3}}
    camera = CameraGeometry.from_config(camera_config(), min_spread=SPREAD)
    excavator = detected("excavator", (60, 40, 80, 70))
    truck = detected("dump_truck", (75, 40, 115, 80))
    on_ground = detected("person", (85, 55, 91, 79))
    in_cab = detected("person", (80, 40, 86, 55))
    facts = camera.evaluate([excavator, truck, on_ground, in_cab], [excavator], settings)
    assert [(f.detection, f.machine) for f in facts] == [(on_ground, excavator)]


def test_references_nearly_in_a_row_are_rejected():
    cfg = camera_config()
    cfg["reference_pixels"] = [[0, 0], [50, 1], [100, 0], [50, 100]]
    cfg["reference_ground_m"] = [[0, 0], [5, 0.1], [10, 0], [5, 10]]
    with pytest.raises(ValueError, match="in a row"):
        CameraGeometry.from_config(cfg, min_spread=SPREAD)


def test_extra_references_may_lie_in_a_row():
    cfg = camera_config()
    cfg["reference_pixels"] = [[0, 0], [50, 0], [100, 0], [100, 100], [0, 100]]
    cfg["reference_ground_m"] = [[0, 0], [5, 0], [10, 0], [10, 10], [0, 10]]
    camera = CameraGeometry.from_config(cfg, min_spread=SPREAD)
    assert camera.calibration.ground((50, 50)) == pytest.approx((5, 5))


def test_leave_one_out_finds_a_mistyped_reference():
    pixels = np.array([[0, 0], [100, 0], [100, 100], [0, 100], [50, 30]], dtype=float)
    ground = pixels / 10
    assert leave_one_out_m(pixels, ground, SPREAD) == pytest.approx([0] * 5, abs=1e-6)
    ground[4] = [5, 5]
    errors = leave_one_out_m(pixels, ground, SPREAD)
    assert errors[4] == pytest.approx(2, abs=1e-6)


def test_leave_one_out_marks_points_that_cannot_be_checked():
    pixels = np.array([[0, 0], [50, 0], [100, 0], [100, 100], [0, 100]], dtype=float)
    errors = leave_one_out_m(pixels, pixels / 10, SPREAD)
    assert errors[3] is None and errors[4] is None
    assert errors[1] == pytest.approx(0, abs=1e-6)


def test_calibrating_with_four_points_needs_an_independent_check(tmp_path, capsys):
    import yaml

    from scripts.calibrate import main

    image = tmp_path / "frame.png"
    cv2.imwrite(str(image), np.zeros((120, 120, 3), dtype=np.uint8))
    references = {
        "reference_pixels": [[0, 0], [100, 0], [100, 100], [0, 100]],
        "reference_ground_m": [[0, 0], [10, 0], [10, 10], [0, 10]],
    }
    plain = tmp_path / "plain.yaml"
    plain.write_text(yaml.safe_dump(references))
    with pytest.raises(SystemExit, match="independent distance check"):
        main([str(image), str(tmp_path / "out1.yaml"), "--references", str(plain)])
    assert not (tmp_path / "out1.yaml").exists()
    checked = tmp_path / "checked.yaml"
    checked.write_text(
        yaml.safe_dump(
            {**references, "distance_checks": [{"pixels": [[0, 50], [100, 50]], "metres": 10}]}
        )
    )
    main([str(image), str(tmp_path / "out2.yaml"), "--references", str(checked)])
    assert (tmp_path / "out2.yaml").exists()

    for pixels, metres, message in (
        ([[0, 0], [100, 0]], 10, "at least one unused point"),
        ([[0, 50], [100, 50]], 12, "distance error exceeds 1 m"),
    ):
        checked.write_text(
            yaml.safe_dump(
                {**references, "distance_checks": [{"pixels": pixels, "metres": metres}]}
            )
        )
        rejected = tmp_path / "rejected.yaml"
        with pytest.raises(SystemExit):
            main([str(image), str(rejected), "--references", str(checked)])
        assert message in capsys.readouterr().err
        assert not rejected.exists()
