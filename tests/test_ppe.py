from pathlib import Path

import numpy as np
import pytest
import yaml

from edge_camera.config import ConfigError, load_config
from edge_camera.ppe import PPEBox, crop_region, decide, item_names
from edge_camera.ppe_model import PPEModel
from edge_camera.schema import Box, PPEState

ROOT = Path(__file__).resolve().parents[1]
PPE = load_config(ROOT / "configs" / "default.yaml")["ppe"]
PPE["min_box_confidence"] = 0.5  # the rule is tested at fixed thresholds, whatever the node default
PPE["missing_vest_means_not_wearing"] = False
WORKER = Box(100, 100, 200, 400)  # 100 px wide, 300 tall: head band ends at 205, torso 175-325
W, N, C = PPEState.WEARING, PPEState.NOT_WEARING, PPEState.CANT_TELL


def box(item, x1, y1, x2, y2, conf=0.9):
    return PPEBox(item, Box(x1, y1, x2, y2), conf)


HELMET = box("helmet", 130, 100, 170, 130)
NO_HELMET = box("no_helmet", 130, 100, 170, 130)
HEAD = box("head", 130, 105, 170, 140)
VEST = box("vest", 110, 180, 190, 300)
NO_VEST = box("no_vest", 110, 180, 190, 300)
PERSON = box("person", 100, 100, 200, 400)


@pytest.mark.parametrize(
    "boxes,helmet",
    [
        ([HELMET], W),
        ([NO_HELMET], N),
        ([HELMET, NO_HELMET], C),
        ([], C),
        ([HEAD], N),  # a bare head, for models with a head class
        ([HEAD, HELMET], W),
        ([HEAD, box("helmet", 130, 100, 170, 130, conf=0.2)], C),  # a weak helmet: not bare
        ([box("helmet", 130, 100, 170, 130, conf=0.3)], C),  # not confident enough
        ([box("helmet", 230, 100, 270, 130)], C),  # a neighbour's helmet in the padding
        ([box("helmet", 120, 330, 160, 360)], C),  # carried in the hand
    ],
)
def test_helmet_rule(boxes, helmet):
    assert decide(boxes, WORKER, PPE)[0] is helmet


@pytest.mark.parametrize(
    "boxes,vest",
    [
        ([VEST], W),
        ([NO_VEST], N),
        ([VEST, NO_VEST], C),
        ([box("vest", 110, 100, 190, 140)], C),  # centre above the torso band
        ([PERSON], C),  # a missing vest is can't tell unless the config says otherwise
    ],
)
def test_vest_rule(boxes, vest):
    assert decide(boxes, WORKER, PPE)[1] is vest


def test_missing_vest_can_mean_not_wearing_when_the_model_sees_the_person():
    rule = {**PPE, "missing_vest_means_not_wearing": True}
    assert decide([PERSON], WORKER, rule)[1] is N
    assert decide([PERSON, VEST], WORKER, rule)[1] is W
    assert decide([], WORKER, rule)[1] is C  # the PPE model did not see anyone
    weak_vest = box("vest", 110, 180, 190, 300, conf=0.2)
    assert decide([PERSON, weak_vest], WORKER, rule)[1] is C  # a weak vest blocks the alarm


def test_crop_region_grows_half_the_padding_on_each_side_and_stays_in_the_frame():
    assert crop_region(Box(100, 100, 200, 400), 0.2, 1000, 1000) == Box(90, 70, 210, 430)
    assert crop_region(Box(5, 0, 100, 380), 0.2, 105, 400) == Box(0, 0, 105, 400)


def test_item_names_maps_model_classes_and_drops_the_rest():
    assert item_names(
        ["Hardhat", "Mask", "NO-Hardhat"], {"helmet": ["Hardhat"], "no_helmet": ["NO-Hardhat"]}
    ) == {
        0: "helmet",
        2: "no_helmet",
    }
    with pytest.raises(ValueError, match="no classes"):
        item_names(["helmet"], {"vest": ["safety-vest"]})
    with pytest.raises(ValueError, match="unknown PPE items"):
        item_names(["helmet"], {"hat": ["helmet"]})


@pytest.mark.parametrize(
    "key,value",
    [
        ("torso_region", [0.75, 0.25]),
        ("head_region_fraction", 1.5),
        ("missing_vest_means_not_wearing", "yes"),
        ("weak_box_confidence", 0.6),  # above min_box_confidence
    ],
)
def test_bad_ppe_settings_fail_at_config_load(tmp_path, key, value):
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    cfg["ppe"][key] = value
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ConfigError, match="ppe"):
        load_config(path)


def test_fixed_batch_reuse_preserves_crop_order_and_zeroes_padding():
    batches = []

    class Session:
        def run(self, outputs, feed):
            batch = feed["images"]
            batches.append(batch.copy())
            result = np.zeros((len(batch), 5, 1), dtype=np.float32)
            result[:, :4, 0] = [4, 4, 2, 2]
            result[:, 4, 0] = batch[:, 0, 4, 4]
            return [result]

    model = PPEModel.__new__(PPEModel)
    model.meta = {"input_name": "images", "output_name": "boxes"}
    model.size = 8
    model.names = ["hardhat"]
    model.items = {0: "helmet"}
    model.nms_iou = 0.6
    model.fixed_batch = 2
    model.session = Session()
    images = [np.full((8, 8, 3), value, np.uint8) for value in (128, 192, 255)]

    boxes = model.detect(images)

    assert [row[0].confidence for row in boxes] == pytest.approx([128 / 255, 192 / 255, 1])
    assert [batch.shape for batch in batches] == [(2, 3, 8, 8), (2, 3, 8, 8)]
    assert not batches[1][1].any()
