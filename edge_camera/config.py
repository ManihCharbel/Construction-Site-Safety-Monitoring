"""Load and validate the YAML config. All thresholds live there, not in code."""

import math
from pathlib import Path
from typing import Any

import yaml

from edge_camera.schema import EventType, Severity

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

# Every key the code may read. A misspelt key would otherwise be ignored silently and the
# code would run on a default the team never chose, so unknown keys are rejected.
ALLOWED_KEYS: dict[str, frozenset[str]] = {
    "detector": frozenset(
        {
            "model",
            "input_size",
            "precision",
            "confidence",
            "classes",
            "nms_iou",
            "nms_agnostic",
            "max_detections",
            "threads",
        }
    ),
    "quality_gate": frozenset(
        {
            "max_occlusion_fraction",
            "min_box_height_px",
            "min_confidence",
            "require_head_in_view",
            "max_crops_per_frame",
        }
    ),
    "ppe": frozenset(
        {
            "model",
            "crop_size",
            "crop_padding",
            "head_region_fraction",
            "torso_region",
            "min_box_confidence",
            "weak_box_confidence",
            "missing_vest_means_not_wearing",
            "fallback_full_frame_hz",
        }
    ),
    "vote": frozenset({"window_checks", "required_flags", "max_window_seconds", "same_place_iou"}),
    "geometry": frozenset(
        {
            "activity_window_seconds",
            "activity_min_change",
            "activity_min_visible_fraction",
            "operator_inside_fraction",
            "operator_foot_band",
            "calibration_min_spread",
            "calibration_max_distance_error_m",
            "use_image_space_zones",
            "danger_radius_m",
        }
    ),
    "rules": frozenset(
        {
            "cooldown_seconds",
            "escalate_after_seconds",
            "clip_before_seconds",
            "clip_after_seconds",
            "photos_per_event",
            "clip_crf",
            "clip_preset",
            "clip_threads",
            "severity",
            "same_place_max_move",
        }
    ),
    "delivery": frozenset(
        {"hub_url", "ntfy_url", "ntfy_topic", "queue_dir", "retry_seconds", "heartbeat_seconds"}
    ),
    "node": frozenset(
        {
            "target_fps",
            "buzzer_gpio",
            "evidence_dir",
            "camera_size",
            "max_pending_events",
            "max_queued_clips",
        }
    ),
    # Read only by training/; optional for nodes.
    "pseudo_label": frozenset(
        {
            "keep_confidence",
            "review_range",
            "operator_inside_fraction",
            "existing_person_iou",
            "spot_check_max_rate",
            "input_size",
        }
    ),
    "pseudo_label_machines": frozenset({"keep_confidence", "review_range", "existing_box_iou"}),
    "dataset_cleaning": frozenset(
        {
            "black_level",
            "tilt_sliver_min_run_px",
            "tilt_sliver_min_cross_px",
            "tilt_min_corners",
            "tilt_hull_fill",
            "same_orientation_corr",
            "dark_mean",
            "washed_mean",
            "low_std",
            "noise_sp_frac",
            "near_dup_hamming",
            "near_dup_corr",
            "drop_name_patterns",
            "video_name_pattern",
            "letterbox_jpeg_quality",
            "orientation_hint_max_gap",
        }
    ),
}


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
    _check_keys(cfg, path)
    _check_ranges(cfg)
    _check_names(cfg)
    return cfg


def _check_keys(cfg: dict[str, Any], path: str | Path) -> None:
    unknown_sections = sorted(set(cfg) - set(ALLOWED_KEYS))
    if unknown_sections:
        raise ConfigError(f"{path}: unknown sections {unknown_sections}")
    for section, keys in cfg.items():
        if not isinstance(keys, dict):
            raise ConfigError(f"{path}: section {section} must be a mapping")
        unknown = sorted(set(keys) - ALLOWED_KEYS[section])
        if unknown:
            raise ConfigError(f"{path}: unknown keys in {section}: {unknown}")


def _check_ranges(cfg: dict[str, Any]) -> None:
    detector = cfg["detector"]
    missing = {"nms_iou", "nms_agnostic", "max_detections", "threads"} - detector.keys()
    if missing:
        raise ConfigError(
            f"missing detector runtime settings {sorted(missing)}; update the local config"
        )
    rules = cfg["rules"]
    missing = {"clip_crf", "clip_preset", "same_place_max_move"} - rules.keys()
    if missing:
        raise ConfigError(f"missing rules settings {sorted(missing)}; update the local config")
    geometry = cfg["geometry"]
    missing = {
        "activity_min_visible_fraction",
        "operator_foot_band",
        "calibration_min_spread",
    } - geometry.keys()
    if missing:
        raise ConfigError(f"missing geometry settings {sorted(missing)}; update the local config")

    def finite(value: Any) -> bool:
        return (
            isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)
        )

    for key, low, high in (
        ("activity_min_visible_fraction", 0, 1),
        ("calibration_min_spread", 0, 0.25),
    ):
        if not finite(geometry[key]) or not low < geometry[key] <= high:
            raise ConfigError(f"geometry.{key} must be in ({low}, {high}]")
    if not finite(geometry["operator_foot_band"]) or not 0 <= geometry["operator_foot_band"] < 1:
        raise ConfigError("geometry.operator_foot_band must be in [0, 1)")
    if not isinstance(geometry.get("use_image_space_zones"), bool):
        raise ConfigError("geometry.use_image_space_zones must be true or false")
    if "calibration_max_distance_error_m" in geometry:
        limit = geometry["calibration_max_distance_error_m"]
        if not finite(limit) or limit <= 0:
            raise ConfigError(
                "geometry.calibration_max_distance_error_m must be positive and finite"
            )

    for key in ("confidence", "nms_iou"):
        if key in detector and (not finite(detector[key]) or not 0 <= detector[key] <= 1):
            raise ConfigError(f"detector.{key} must be in [0, 1]")
    if not isinstance(detector["nms_agnostic"], bool):
        raise ConfigError("detector.nms_agnostic must be true or false")
    for key in ("input_size", "max_detections", "threads"):
        if key in detector and (
            not isinstance(detector[key], int)
            or isinstance(detector[key], bool)
            or detector[key] < 1
        ):
            raise ConfigError(f"detector.{key} must be a positive integer")
    if not finite(cfg["node"]["target_fps"]) or cfg["node"]["target_fps"] <= 0:
        raise ConfigError("node.target_fps must be positive")
    size = cfg["node"].get("camera_size")
    if (
        not isinstance(size, list)
        or len(size) != 2
        or any(not isinstance(v, int) or isinstance(v, bool) or v < 1 for v in size)
    ):
        raise ConfigError("node.camera_size must contain positive width and height")
    pending = cfg["node"].get("max_pending_events")
    if not isinstance(pending, int) or isinstance(pending, bool) or pending < 1:
        raise ConfigError("node.max_pending_events must be a positive integer")
    queued = cfg["node"].get("max_queued_clips", pending)
    if type(queued) is not int or queued < 1:
        raise ConfigError("node.max_queued_clips must be a positive integer")
    for key in ("clip_before_seconds", "clip_after_seconds"):
        if not finite(rules[key]) or rules[key] < 0:
            raise ConfigError(f"rules.{key} must be non-negative")
    if not finite(rules["same_place_max_move"]) or rules["same_place_max_move"] < 0:
        raise ConfigError("rules.same_place_max_move must be non-negative")
    if not finite(rules["clip_crf"]) or not 0 <= rules["clip_crf"] <= 51:
        raise ConfigError("rules.clip_crf must be in [0, 51]")
    if "clip_threads" in rules and (
        type(rules["clip_threads"]) is not int or rules["clip_threads"] < 1
    ):
        raise ConfigError("rules.clip_threads must be a positive integer")
    presets = {
        "ultrafast",
        "superfast",
        "veryfast",
        "faster",
        "fast",
        "medium",
        "slow",
        "slower",
        "veryslow",
    }
    if not isinstance(rules["clip_preset"], str) or rules["clip_preset"] not in presets:
        raise ConfigError("rules.clip_preset must be an x264 preset")
    if rules["photos_per_event"] != 3:
        raise ConfigError("rules.photos_per_event must be 3 to match the shared event schema")
    if not finite(cfg["delivery"]["retry_seconds"]) or cfg["delivery"]["retry_seconds"] <= 0:
        raise ConfigError("delivery.retry_seconds must be positive and finite")
    heartbeat = cfg["delivery"].get("heartbeat_seconds")
    if heartbeat is None:
        raise ConfigError("missing delivery.heartbeat_seconds; update the local config")
    if not finite(heartbeat) or heartbeat <= 0:
        raise ConfigError("delivery.heartbeat_seconds must be positive and finite")
    gate = cfg["quality_gate"]
    if not 0.0 <= gate["max_occlusion_fraction"] <= 1.0:
        raise ConfigError("quality_gate.max_occlusion_fraction must be in [0, 1]")
    if gate["max_crops_per_frame"] < 1:
        raise ConfigError("quality_gate.max_crops_per_frame must be at least 1")
    ppe = cfg["ppe"]
    for key in ("crop_padding", "head_region_fraction", "min_box_confidence"):
        if not 0.0 <= ppe[key] <= 1.0:
            raise ConfigError(f"ppe.{key} must be in [0, 1]")
    if not 0.0 <= ppe["weak_box_confidence"] <= ppe["min_box_confidence"]:
        raise ConfigError("ppe.weak_box_confidence must be in [0, ppe.min_box_confidence]")
    low, high = ppe["torso_region"]
    if not 0.0 <= low < high <= 1.0:
        raise ConfigError("ppe.torso_region must be [low, high] with 0 <= low < high <= 1")
    if not isinstance(ppe["missing_vest_means_not_wearing"], bool):
        raise ConfigError("ppe.missing_vest_means_not_wearing must be true or false")
    vote = cfg["vote"]
    if vote["required_flags"] > vote["window_checks"]:
        raise ConfigError("vote.required_flags cannot exceed vote.window_checks")
    if cfg["rules"]["cooldown_seconds"] < 0:
        raise ConfigError("rules.cooldown_seconds must be non-negative")


def _check_names(cfg: dict[str, Any]) -> None:
    """Names used across sections must match the detector classes and the event message."""
    classes = cfg["detector"]["classes"]
    if "person" not in classes:
        raise ConfigError("detector.classes must include person")
    unknown_machines = sorted(set(cfg["geometry"]["danger_radius_m"]) - set(classes))
    if unknown_machines:
        raise ConfigError(f"geometry.danger_radius_m names unknown classes {unknown_machines}")
    severity = cfg["rules"]["severity"]
    types = {t.value for t in EventType}
    if set(severity) != types:
        raise ConfigError(f"rules.severity must list exactly the event types {sorted(types)}")
    tiers = {s.value for s in Severity}
    bad_tiers = sorted({v for v in severity.values() if v not in tiers})
    if bad_tiers:
        raise ConfigError(f"rules.severity uses unknown tiers {bad_tiers}; allowed {sorted(tiers)}")
