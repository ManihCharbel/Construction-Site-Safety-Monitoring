from pathlib import Path

import pytest
import yaml

from edge_camera.config import ConfigError, load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("node", "target_fps", float("nan")),
        ("node", "target_fps", float("inf")),
        ("rules", "clip_before_seconds", float("inf")),
        ("rules", "clip_after_seconds", float("nan")),
        ("rules", "clip_crf", True),
        ("rules", "clip_preset", ["veryfast"]),
        ("rules", "photos_per_event", 4),
        ("detector", "nms_iou", True),
        ("detector", "nms_agnostic", "yes"),
        ("detector", "confidence", "invalid"),
        ("delivery", "retry_seconds", 0),
        ("geometry", "activity_min_visible_fraction", 0),
        ("geometry", "operator_foot_band", 1),
        ("geometry", "calibration_min_spread", 0.3),
        ("geometry", "calibration_max_distance_error_m", 0),
        ("geometry", "calibration_max_distance_error_m", float("nan")),
        ("geometry", "use_image_space_zones", "false"),
    ],
)
def test_invalid_runtime_values_fail_at_config_load(tmp_path, section, key, value):
    cfg = yaml.safe_load((ROOT / "configs/default.yaml").read_text())
    cfg[section][key] = value
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ConfigError):
        load_config(path)


@pytest.mark.parametrize(
    "section,key",
    [
        ("detector", "threads"),
        ("detector", "nms_agnostic"),
        ("rules", "clip_crf"),
        ("geometry", "operator_foot_band"),
        ("geometry", "calibration_min_spread"),
    ],
)
def test_old_local_configs_get_a_useful_error(tmp_path, section, key):
    cfg = yaml.safe_load((ROOT / "configs/default.yaml").read_text())
    del cfg[section][key]
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ConfigError, match="update the local config"):
        load_config(path)
