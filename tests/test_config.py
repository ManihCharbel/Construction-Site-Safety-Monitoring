from pathlib import Path

import pytest
import yaml

from edge_camera.config import ConfigError, load_config

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "configs" / "default.yaml"


def test_default_config_loads_with_doc_starting_values():
    cfg = load_config(DEFAULT)
    assert cfg["quality_gate"]["max_occlusion_fraction"] == 0.2
    assert cfg["quality_gate"]["max_crops_per_frame"] == 8
    assert cfg["ppe"]["crop_size"] == 256
    assert cfg["vote"]["required_flags"] == 4
    assert cfg["vote"]["window_checks"] == 5
    assert cfg["rules"]["cooldown_seconds"] == 30
    assert cfg["node"]["target_fps"] == 5


def test_missing_section_is_rejected(tmp_path):
    cfg = yaml.safe_load(DEFAULT.read_text(encoding="utf-8"))
    del cfg["vote"]
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ConfigError, match="vote"):
        load_config(bad)


def test_vote_threshold_cannot_exceed_window(tmp_path):
    cfg = yaml.safe_load(DEFAULT.read_text(encoding="utf-8"))
    cfg["vote"]["required_flags"] = 6
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ConfigError, match="required_flags"):
        load_config(bad)


def write(tmp_path, cfg):
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def test_misspelt_key_is_rejected(tmp_path):
    cfg = yaml.safe_load(DEFAULT.read_text(encoding="utf-8"))
    cfg["rules"]["cooldown_second"] = cfg["rules"].pop("cooldown_seconds")
    with pytest.raises(ConfigError, match="unknown keys in rules"):
        load_config(write(tmp_path, cfg))


def test_unknown_section_is_rejected(tmp_path):
    cfg = yaml.safe_load(DEFAULT.read_text(encoding="utf-8"))
    cfg["tracker"] = {"type": "bytetrack"}
    with pytest.raises(ConfigError, match="unknown sections"):
        load_config(write(tmp_path, cfg))


def test_severity_must_cover_every_event_type(tmp_path):
    cfg = yaml.safe_load(DEFAULT.read_text(encoding="utf-8"))
    del cfg["rules"]["severity"]["no_vest"]
    with pytest.raises(ConfigError, match="rules.severity"):
        load_config(write(tmp_path, cfg))


def test_severity_tier_must_exist(tmp_path):
    cfg = yaml.safe_load(DEFAULT.read_text(encoding="utf-8"))
    cfg["rules"]["severity"]["no_vest"] = "critical"
    with pytest.raises(ConfigError, match="unknown tiers"):
        load_config(write(tmp_path, cfg))


def test_danger_radius_must_name_a_detector_class(tmp_path):
    cfg = yaml.safe_load(DEFAULT.read_text(encoding="utf-8"))
    cfg["geometry"]["danger_radius_m"]["forklift"] = 5.0
    with pytest.raises(ConfigError, match="forklift"):
        load_config(write(tmp_path, cfg))
