"""Load and validate the YAML config. All thresholds live there, not in code."""

from pathlib import Path
from typing import Any

import yaml

REQUIRED_SECTIONS = (
    "detector",
    "quality_gate",
    "ppe",
    "vote",
    "geometry",
    "rules",
    "delivery",
    "node",
)


class ConfigError(ValueError):
    pass


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    missing = [s for s in REQUIRED_SECTIONS if s not in cfg]
    if missing:
        raise ConfigError(f"{path}: missing sections {missing}")
    _check_ranges(cfg)
    return cfg


def _check_ranges(cfg: dict[str, Any]) -> None:
    gate = cfg["quality_gate"]
    if not 0.0 <= gate["max_occlusion_fraction"] <= 1.0:
        raise ConfigError("quality_gate.max_occlusion_fraction must be in [0, 1]")
    if gate["max_crops_per_frame"] < 1:
        raise ConfigError("quality_gate.max_crops_per_frame must be at least 1")
    vote = cfg["vote"]
    if vote["required_flags"] > vote["window_checks"]:
        raise ConfigError("vote.required_flags cannot exceed vote.window_checks")
    if cfg["rules"]["cooldown_seconds"] < 0:
        raise ConfigError("rules.cooldown_seconds must be non-negative")
