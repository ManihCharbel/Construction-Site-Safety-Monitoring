from pathlib import Path

from edge_camera.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_pi3_demo_config_is_valid_and_differs_only_where_marked():
    default = load_config(ROOT / "configs/default.yaml")
    pi3 = load_config(ROOT / "configs/pi3.yaml")
    assert pi3["detector"]["input_size"] == 640
    assert pi3["detector"]["model"].endswith("yoloe26n_v2_ncnn_model/model.ncnn.param")
    changed = {
        (section, key)
        for section in default
        for key in default[section]
        if default[section][key] != pi3[section][key]
    }
    assert changed == {
        ("detector", "model"),
        ("detector", "input_size"),
        ("quality_gate", "max_crops_per_frame"),
        ("rules", "clip_threads"),
        ("node", "target_fps"),
        ("node", "max_pending_events"),
        ("node", "max_queued_clips"),
    }
