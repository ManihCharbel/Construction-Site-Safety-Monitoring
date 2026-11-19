import pytest

from edge_camera.geometry import CameraGeometry
from edge_camera.schema import Box, Detection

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


def test_polygon_boundary_and_exit_and_bottom_clipping():
    camera = CameraGeometry.from_config(camera_config())
    samples = [
        detected("person", (7, 20, 13, 35)),
        detected("person", (48, 20, 56, 35)),
        detected("person", (20, 95, 30, 120)),
    ]
    facts = camera.evaluate(samples)
    assert [(f.detection, f.zone) for f in facts] == [(samples[0], "work area")]


def test_crossed_polygon_rejected():
    cfg = camera_config()
    cfg["restricted_zones"]["crossed"] = [[2, 2], [85, 60], [5, 90], [60, 2]]
    with pytest.raises(ValueError, match="intersect"):
        CameraGeometry.from_config(cfg)
