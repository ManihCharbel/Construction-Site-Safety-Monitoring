import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.pseudo_label import (  # noqa: E402
    Candidate,
    NormBox,
    box_line,
    decide,
    find_images,
    inside_fraction,
    label_path_for,
    person_lines,
    read_labels,
)

KEEP, REVIEW, OPERATOR = 0.5, (0.25, 0.5), 0.7
EXCAVATOR = NormBox(0.10, 0.10, 0.50, 0.60)


def run_decide(candidates, machines=(EXCAVATOR,)):
    return decide(list(candidates), list(machines), KEEP, REVIEW, OPERATOR)


def test_confident_worker_on_foot_is_kept():
    worker = Candidate(NormBox(0.70, 0.40, 0.75, 0.60), 0.80)
    d = run_decide([worker])
    assert d.kept == [worker] and not d.operators and not d.review


def test_operator_in_the_cab_is_dropped_even_when_confident():
    operator = Candidate(NormBox(0.20, 0.20, 0.25, 0.30), 0.95)
    d = run_decide([operator])
    assert d.operators == [operator] and not d.kept


def test_worker_partly_overlapping_a_machine_is_kept():
    # Half inside the excavator box: standing next to it, not in the cab.
    worker = Candidate(NormBox(0.45, 0.30, 0.55, 0.50), 0.70)
    assert inside_fraction(worker.box, EXCAVATOR) == pytest.approx(0.5)
    assert run_decide([worker]).kept == [worker]


def test_borderline_boxes_go_to_review_and_weak_boxes_are_ignored():
    borderline = Candidate(NormBox(0.80, 0.10, 0.85, 0.20), 0.30)
    weak = Candidate(NormBox(0.60, 0.70, 0.62, 0.75), 0.10)
    d = run_decide([borderline, weak])
    assert d.review == [borderline] and not d.kept and not d.operators


def test_box_at_exactly_keep_confidence_is_kept():
    worker = Candidate(NormBox(0.70, 0.40, 0.75, 0.60), KEEP)
    d = run_decide([worker])
    assert d.kept == [worker] and not d.review


def test_yolo_round_trip():
    box = NormBox.from_yolo(0.5, 0.4, 0.2, 0.3)
    assert box.to_yolo() == pytest.approx((0.5, 0.4, 0.2, 0.3))
    assert person_lines(13, [Candidate(box, 0.9)]) == ["13 0.500000 0.400000 0.200000 0.300000"]


def test_polygon_lines_become_their_bounding_box():
    # Construction_workers is a Roboflow segmentation export: its workers are polygons
    assert box_line("11 0.2 0.1 0.4 0.3 0.3 0.5") == "11 0.300000 0.300000 0.200000 0.400000"
    assert box_line("5 0.5 0.5 0.2 0.2") == "5 0.5 0.5 0.2 0.2"
    with pytest.raises(ValueError):
        box_line("5 0.1 0.2 0.3 0.4 0.5")


def test_read_labels_rejects_malformed_lines(tmp_path):
    good = tmp_path / "good.txt"
    good.write_text("3 0.5 0.5 0.2 0.2\n\n", encoding="utf-8")
    assert read_labels(good) == [(3, NormBox.from_yolo(0.5, 0.5, 0.2, 0.2))]
    bad = tmp_path / "bad.txt"
    bad.write_text("3 0.5 0.5 0.2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="class cx cy w h"):
        read_labels(bad)


def test_images_and_labels_are_paired_like_roboflow_exports(tmp_path):
    for split in ("train", "valid"):
        (tmp_path / split / "images").mkdir(parents=True)
        (tmp_path / split / "images" / f"{split}_1.jpg").write_bytes(b"")
    (tmp_path / "README.txt").write_text("x", encoding="utf-8")
    images = list(find_images(tmp_path))
    assert [p.name for p in images] == ["train_1.jpg", "valid_1.jpg"]
    assert label_path_for(images[0]) == tmp_path / "train" / "labels" / "train_1.txt"


def test_person_already_labelled_is_not_added_again():
    labelled = NormBox(0.70, 0.40, 0.76, 0.60)
    same = Candidate(NormBox(0.71, 0.41, 0.76, 0.61), 0.90)
    missing = Candidate(NormBox(0.20, 0.70, 0.26, 0.90), 0.90)
    d = decide([same, missing], [], KEEP, REVIEW, OPERATOR, [labelled], 0.5)
    assert d.already_labelled == [same]
    assert d.kept == [missing]


def test_people_are_not_treated_as_machines_when_their_class_is_given():
    # A labelled person must not turn a worker standing in front of them into an operator.
    labelled = NormBox(0.30, 0.20, 0.60, 0.90)
    in_front = Candidate(NormBox(0.40, 0.40, 0.50, 0.85), 0.80)
    d = decide([in_front], [], KEEP, REVIEW, OPERATOR, [labelled], 0.5)
    assert d.kept == [in_front] and not d.operators
