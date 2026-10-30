import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.build_training_set import main as build  # noqa: E402
from training.pseudo_label import NormBox  # noqa: E402
from training.pseudo_label_machines import Machine, decide, parse_remap, remap_lines  # noqa: E402

KEEP, REVIEW, EXISTING = 0.5, (0.25, 0.5), 0.5
EXCAVATOR = NormBox(0.10, 0.10, 0.50, 0.60)


def test_new_confident_machine_is_added():
    truck = Machine(9, NormBox(0.60, 0.20, 0.90, 0.50), 0.8)
    added, review, skipped = decide([truck], [EXCAVATOR], KEEP, REVIEW, EXISTING)
    assert added == [truck] and review == [] and skipped == 0


def test_machine_that_is_already_labelled_is_not_added_twice():
    same = Machine(5, NormBox(0.11, 0.10, 0.50, 0.62), 0.9)
    added, _, skipped = decide([same], [EXCAVATOR], KEEP, REVIEW, EXISTING)
    assert added == [] and skipped == 1


def test_borderline_machine_goes_to_review_and_weak_one_is_dropped():
    borderline = Machine(9, NormBox(0.60, 0.20, 0.90, 0.50), 0.3)
    weak = Machine(9, NormBox(0.60, 0.60, 0.90, 0.90), 0.1)
    added, review, _ = decide([borderline, weak], [], KEEP, REVIEW, EXISTING)
    assert added == [] and review == [borderline]


def test_two_teacher_boxes_on_one_machine_add_one():
    a = Machine(4, NormBox(0.60, 0.20, 0.90, 0.50), 0.9)
    b = Machine(9, NormBox(0.61, 0.21, 0.90, 0.50), 0.7)
    added, _, _ = decide([b, a], [], KEEP, REVIEW, EXISTING)
    assert added == [a]


def test_remap_renumbers_existing_classes():
    assert parse_remap("0:11") == {0: 11}
    assert remap_lines(["0 0.5 0.5 0.1 0.2", "", "3 0.1 0.1 0.1 0.1"], {0: 11}) == [
        "11 0.5 0.5 0.1 0.2",
        "3 0.1 0.1 0.1 0.1",
    ]


def test_remap_turns_polygons_into_boxes_the_teacher_can_be_compared_with():
    assert remap_lines(["0 0.2 0.1 0.4 0.3 0.3 0.5"], {0: 11}) == [
        "11 0.300000 0.300000 0.200000 0.400000"
    ]


def write_set(root: Path, split: str, items: dict[str, str]) -> None:
    (root / split / "images").mkdir(parents=True, exist_ok=True)
    (root / split / "labels").mkdir(parents=True, exist_ok=True)
    for stem, label in items.items():
        (root / split / "images" / f"{stem}.jpg").write_bytes(b"jpg")
        (root / split / "labels" / f"{stem}.txt").write_text(label)


def test_training_set_merges_sources_without_a_test_split(tmp_path):
    cs, workers = tmp_path / "cs", tmp_path / "workers"
    write_set(cs, "train", {"a": "5 0.5 0.5 0.2 0.2\n11 0.1 0.1 0.05 0.1\n"})
    write_set(cs, "test", {"t": "5 0.5 0.5 0.2 0.2\n"})
    write_set(workers, "train", {"w": "11 0.5 0.5 0.1 0.3\n", "empty": ""})
    write_set(workers, "test", {"wt": "11 0.5 0.5 0.1 0.3\n"})
    cfg = {
        "names": ["a"] * 11 + ["person"],
        "sources": {
            "cs": {"splits": {"train": "train", "valid": "valid"}},
            "workers": {"splits": {"train": "train", "test": "valid"}, "drop_empty": True},
        },
    }
    (tmp_path / "set.yaml").write_text(yaml.safe_dump(cfg))
    out = tmp_path / "out"
    build(
        [
            "--config",
            str(tmp_path / "set.yaml"),
            "--source",
            f"cs={cs},{cs}",
            "--source",
            f"workers={workers},{workers}",
            "--out",
            str(out),
        ]
    )
    data = yaml.safe_load((out / "data.yaml").read_text())
    assert "test" not in data and data["val"] == "valid/images" and data["nc"] == 12
    assert sorted(p.name for p in (out / "train" / "images").iterdir()) == [
        "cs__a.jpg",
        "workers__w.jpg",
    ]
    assert [p.name for p in (out / "valid" / "images").iterdir()] == ["workers__wt.jpg"]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["dropped_empty"] == {"workers": 1}
    assert summary["boxes"]["train"]["person"] == 2


def test_training_set_holds_boxes_only(tmp_path):
    # a polygon next to a box makes Ultralytics read the box as a polygon too
    workers = tmp_path / "workers"
    write_set(workers, "train", {"w": "11 0.2 0.1 0.4 0.3 0.3 0.5\n5 0.5 0.5 0.2 0.2\n"})
    cfg = {"names": ["a"] * 11 + ["person"], "sources": {"workers": {"splits": {"train": "train"}}}}
    (tmp_path / "set.yaml").write_text(yaml.safe_dump(cfg))
    out = tmp_path / "out"
    build(
        ["--config", str(tmp_path / "set.yaml"), "--source", f"workers={workers},{workers}"]
        + ["--out", str(out)]
    )
    assert (out / "train/labels/workers__w.txt").read_text().splitlines() == [
        "11 0.300000 0.300000 0.200000 0.400000",
        "5 0.5 0.5 0.2 0.2",
    ]
