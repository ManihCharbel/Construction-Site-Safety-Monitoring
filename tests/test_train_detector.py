import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.train_detector import class_order, overrides, ultralytics_model  # noqa: E402
from training.yoloe_start import class_prompts  # noqa: E402


def test_set_pairs_become_typed_training_settings():
    assert overrides(["epochs=1", "fraction=0.05", "cos_lr=false", "optimizer=AdamW"]) == {
        "epochs": 1,
        "fraction": 0.05,
        "cos_lr": False,
        "optimizer": "AdamW",
    }


@pytest.mark.parametrize("bad", ["epochs", "=1", ""])
def test_set_pairs_without_key_and_value_are_refused(bad):
    with pytest.raises(ValueError):
        overrides([bad])


def test_an_unknown_trainer_is_refused_before_anything_is_imported():
    with pytest.raises(ValueError, match="unknown trainer"):
        ultralytics_model("yolo-world")


def test_class_order_reads_ultralytics_names_and_data_yaml_lists_alike():
    assert class_order({1: "person", 0: "excavator"}) == ["excavator", "person"]
    assert class_order(["excavator", "person"]) == ["excavator", "person"]


def test_prompts_use_the_eval_config_else_the_name_with_spaces():
    cfg = {"prompts": {"cement_truck": "concrete mixer truck"}}
    texts = class_prompts(["cement_truck", "dump_truck", "person"], cfg)
    assert texts == ["concrete mixer truck", "dump truck", "person"]


def test_the_yoloe_run_starts_from_the_zero_shot_prompts_and_freezes_the_backbone():
    cfg = yaml.safe_load((ROOT / "training/configs/yoloe26n_v1.yaml").read_text(encoding="utf-8"))
    yolo = yaml.safe_load((ROOT / "training/configs/yolo26n_v1.yaml").read_text(encoding="utf-8"))
    assert cfg["trainer"] == "yoloe"
    assert cfg["start"]["prompts"] == "training/configs/eval/cs_detection.yaml"
    assert cfg["train"]["freeze"] == 11
    # only the starting weights and the frozen backbone differ from the YOLO26n run
    assert {k: v for k, v in cfg["train"].items() if k != "freeze"} == yolo["train"]


def test_the_second_yoloe_run_changes_only_the_learning_rate():
    first = yaml.safe_load((ROOT / "training/configs/yoloe26n_v1.yaml").read_text(encoding="utf-8"))
    cfg = yaml.safe_load((ROOT / "training/configs/yoloe26n_v2.yaml").read_text(encoding="utf-8"))
    assert cfg["train"]["lr0"] == 0.003
    assert cfg | {"train": cfg["train"] | {"lr0": first["train"]["lr0"]}} == first
