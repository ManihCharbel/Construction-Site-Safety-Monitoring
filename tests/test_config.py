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
    assert cfg["vote"]["required_flags"] == 3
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
