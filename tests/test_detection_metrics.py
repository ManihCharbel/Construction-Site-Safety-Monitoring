from eval.detection_metrics import Box, ImageBoxes, evaluate, match, size_group, wilson

CLASSES = ["excavator", "dump_truck"]


def gt(cls, x1, y1, x2, y2, ignore=False):
    return Box(cls, x1, y1, x2, y2, ignore=ignore)


def pred(cls, x1, y1, x2, y2, conf):
    return Box(cls, x1, y1, x2, y2, conf=conf)


def test_perfect_predictions_score_one():
    im = ImageBoxes(
        [gt("excavator", 0, 0, 100, 100), gt("dump_truck", 200, 200, 300, 300)],
        [pred("excavator", 0, 0, 100, 100, 0.9), pred("dump_truck", 200, 200, 300, 300, 0.8)],
    )
    r = evaluate([im], CLASSES, 0.25)["overall"]
    assert r["precision"] == r["recall"] == r["f1"] == 1.0
    assert r["map50"] == r["map50_95"] == 1.0


def test_missed_box_lowers_recall_not_precision():
    im = ImageBoxes(
        [gt("excavator", 0, 0, 100, 100), gt("excavator", 200, 0, 300, 100)],
        [pred("excavator", 0, 0, 100, 100, 0.9)],
    )
    r = evaluate([im], CLASSES, 0.25)
    assert r["overall"]["recall"] == 0.5
    assert r["overall"]["precision"] == 1.0
    assert r["confusion"]["excavator -> background"] == 1


def test_wrong_class_is_a_false_alarm_and_a_miss():
    im = ImageBoxes([gt("excavator", 0, 0, 100, 100)], [pred("dump_truck", 0, 0, 100, 100, 0.9)])
    r = evaluate([im], CLASSES, 0.25)
    assert r["per_class"]["excavator"]["fn"] == 1
    assert r["per_class"]["dump_truck"]["fp"] == 1
    assert r["confusion"]["excavator -> dump_truck"] == 1


def test_prediction_on_ignored_box_is_neither_hit_nor_false_alarm():
    im = ImageBoxes(
        [gt("skid_steer", 0, 0, 100, 100, ignore=True), gt("excavator", 200, 0, 300, 100)],
        [pred("excavator", 0, 0, 100, 100, 0.9), pred("excavator", 200, 0, 300, 100, 0.9)],
    )
    r = evaluate([im], CLASSES, 0.25)
    assert r["per_class"]["excavator"]["fp"] == 0
    assert r["per_class"]["excavator"]["gt"] == 1
    assert r["overall"]["precision"] == 1.0
    assert "background -> excavator" not in r["confusion"]


def test_low_confidence_counts_for_ap_but_not_at_the_operating_point():
    im = ImageBoxes([gt("excavator", 0, 0, 100, 100)], [pred("excavator", 0, 0, 100, 100, 0.1)])
    r = evaluate([im], CLASSES, 0.25)
    assert r["overall"]["recall"] == 0.0
    assert r["per_class"]["excavator"]["ap50"] == 1.0


def test_each_ground_truth_box_is_claimed_once():
    g = [gt("excavator", 0, 0, 100, 100)]
    p = [pred("excavator", 0, 0, 100, 100, 0.9), pred("excavator", 2, 2, 100, 100, 0.8)]
    matched, _ = match(g, p, 0.5)
    assert matched == [0, None]


def test_loose_box_matches_at_iou_half_but_not_at_ninety_five():
    im = ImageBoxes([gt("excavator", 0, 0, 100, 100)], [pred("excavator", 0, 0, 100, 140, 0.9)])
    r = evaluate([im], CLASSES, 0.25)["per_class"]["excavator"]
    assert r["ap50"] == 1.0
    assert r["ap50_95"] < 1.0


def test_size_groups_use_the_detector_input_scale():
    box = gt("excavator", 0, 0, 100, 100)  # 100 px square in the original image
    assert size_group(box, 1.0) == "large"
    assert size_group(box, 0.25) == "small"  # 25 px at the detector input


def test_recall_by_size():
    im = ImageBoxes(
        [gt("dump_truck", 0, 0, 20, 20), gt("dump_truck", 100, 100, 400, 400)],
        [pred("dump_truck", 100, 100, 400, 400, 0.9)],
    )
    r = evaluate([im], CLASSES, 0.25)["overall"]["recall_by_size"]
    assert r["small"]["recall"] == 0.0
    assert r["large"]["recall"] == 1.0


def test_wilson_interval():
    lo, hi = wilson(0, 10)
    assert lo == 0.0 and 0.27 < hi < 0.29
    lo, hi = wilson(50, 100)
    assert 0.40 < lo < 0.41 and 0.59 < hi < 0.60
