import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.evaluate_detector import label_for, read_gt  # noqa: E402

PERU = [
    "dump_truck",
    "excavator",
    "concrete_mixer_truck",
    "skid_steer",
    "tower_crane",
    "truck_crane",
    "truck",
    "person",
]
MAP = {
    "dump_truck": "dump_truck",
    "concrete_mixer_truck": "cement_truck",
    "skid_steer": "ignore",
    "truck_crane": "mobile_crane",
    "person": "person",
}
MODEL = {"dump_truck", "cement_truck", "mobile_crane", "excavator"}


def test_label_next_to_image_and_roboflow_layout(tmp_path):
    peru = tmp_path / "IMG1.jpg"
    assert label_for(peru) == tmp_path / "IMG1.txt"
    (tmp_path / "test" / "labels").mkdir(parents=True)
    (tmp_path / "test" / "labels" / "a.txt").write_text("")
    assert (
        label_for(tmp_path / "test" / "images" / "a.jpg") == tmp_path / "test" / "labels" / "a.txt"
    )


def test_ground_truth_is_renamed_scaled_and_ignored_where_unknown(tmp_path):
    lab = tmp_path / "IMG1.txt"
    lab.write_text(
        "2 0.5 0.5 0.2 0.4\n3 0.1 0.1 0.1 0.1\n7 0.9 0.9 0.05 0.1\n0 0.25 0.25 0.5 0.5\n"
    )
    boxes = read_gt(lab, 1000, 500, PERU, MAP, MODEL)
    mixer, skid, person, dump = boxes
    assert (mixer.cls, mixer.ignore) == ("cement_truck", False)
    assert (mixer.x1, mixer.y1, mixer.x2, mixer.y2) == (400.0, 150.0, 600.0, 350.0)
    assert skid.ignore
    assert person.ignore  # the model has no person class
    assert (dump.cls, dump.ignore) == ("dump_truck", False)


def test_stock_coco_classes_are_renamed_and_the_rest_dropped():
    from training.evaluate_detector import prediction_names

    names, classes = prediction_names(
        ["person", "car", "truck"], {"person": "person", "truck": "truck"}, set()
    )
    assert names == ["person", None, "truck"]
    assert classes == ["person", "truck"]


def test_classes_the_test_set_does_not_label_are_not_scored():
    from training.evaluate_detector import prediction_names

    names, classes = prediction_names(["excavator", "person"], None, {"person"})
    assert names == ["excavator", None]
    assert classes == ["excavator"]
