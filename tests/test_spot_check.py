import csv
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.spot_check import (  # noqa: E402
    SHEET_FIELDS,
    TrainingSet,
    pick,
    rates,
    sample,
    score,
    source_of,
)


def test_source_comes_from_the_file_name_prefix():
    assert source_of("train/images/construction_ppe__image12.jpg") == "construction_ppe"


def test_pick_spreads_over_sources_and_repeats():
    images = [f"train/images/a__{i}.jpg" for i in range(50)] + [
        f"train/images/b__{i}.jpg" for i in range(3)
    ]
    chosen = pick(images, 10, seed=0)
    assert chosen == pick(images, 10, seed=0)
    assert sum(source_of(x) == "a" for x in chosen) == 5
    assert sum(source_of(x) == "b" for x in chosen) == 3  # all it has


def test_rates_skip_unfilled_rows():
    rows = [
        {"source": "a", "boxes": "10", "missed": "1", "invented": "2"},
        {"source": "a", "boxes": "5", "missed": "", "invented": ""},
        {"source": "b", "boxes": "0", "missed": "2", "invented": "0"},
    ]
    r = rates(rows)  # a sheet from before the split: people and machines together
    assert list(r["a"]) == ["all"]
    assert r["a"]["all"]["images"] == 1
    assert r["a"]["all"]["invent_rate"] == pytest.approx(2 / 10)
    assert r["a"]["all"]["miss_rate"] == pytest.approx(1 / 9)  # 10 boxes - 2 wrong + 1 missed
    assert r["b"]["all"]["invent_rate"] is None
    assert r["b"]["all"]["miss_rate"] == 1.0
    assert r["all"]["all"]["boxes"] == 10


def split_row(source, people, machines):
    """people and machines: (boxes, missed, invented), as strings; "" is not filled in."""
    cols = ("boxes", "missed", "invented")
    return (
        {"source": source}
        | {f"people_{c}": v for c, v in zip(cols, people, strict=True)}
        | {
            ("machine_boxes" if c == "boxes" else f"machines_{c}"): v
            for c, v in zip(cols, machines, strict=True)
        }
    )


def test_rates_keep_people_and_machines_apart():
    rows = [
        split_row("korea", ("3", "2", "1"), ("4", "0", "1")),
        split_row("ce1", ("0", "1", "0"), ("2", "1", "0")),
        split_row("ce1", ("1", "", "0"), ("1", "0", "0")),  # not finished: left out
    ]
    r = rates(rows)
    assert r["korea"]["people"]["miss_rate"] == pytest.approx(2 / 4)  # 3 - 1 wrong + 2 missed
    assert r["korea"]["machines"]["invent_rate"] == pytest.approx(1 / 4)
    assert r["all"]["people"] == r["all"]["people"] | {
        "images": 2,
        "boxes": 3,
        "missed": 3,
        "objects": 5,
    }
    assert r["all"]["machines"]["miss_rate"] == pytest.approx(1 / 6)  # 6 - 1 + 1
    assert r["all"]["all"]["boxes"] == 9 and r["all"]["all"]["missed"] == 4


def make_set(path: Path) -> Path:
    ok, jpg = cv2.imencode(".jpg", np.full((64, 96, 3), 128, np.uint8))
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("data.yaml", "names: [excavator, person]\nnc: 2\n")
        for src in ("cs", "ppe"):
            for i in range(3):
                z.writestr(f"train/images/{src}__{i}.jpg", jpg.tobytes())
                z.writestr(f"train/labels/{src}__{i}.txt", "1 0.5 0.5 0.2 0.4\n0 0.3 0.3 0.1 0.1\n")
    return path


def test_sample_writes_page_and_sheet_and_refuses_to_overwrite(tmp_path):
    page = sample(make_set(tmp_path / "set.zip"), tmp_path / "out", count=4, seed=1)
    assert page.exists()
    with (tmp_path / "out/spot_check.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4 and {r["source"] for r in rows} == {"cs", "ppe"}
    assert all(r["people_boxes"] == "1" and r["machine_boxes"] == "1" for r in rows)
    assert all(r["people_missed"] == "" for r in rows)
    assert len(list((tmp_path / "out/images").glob("*.jpg"))) == 4
    with pytest.raises(SystemExit):
        sample(tmp_path / "set.zip", tmp_path / "out", count=4, seed=1)


def test_score_reports_rates_over_the_limit(tmp_path, capsys):
    sheet = tmp_path / "s.csv"
    sheet.write_text(
        "n,image,source,split,boxes,missed,invented,note\n1,x,cs,train,10,0,3,\n", encoding="utf-8"
    )
    score(sheet, 0.10)
    assert "above 10%: cs all invent_rate" in capsys.readouterr().out


def test_score_names_people_or_machines_over_the_limit(tmp_path, capsys):
    sheet = tmp_path / "s.csv"
    with sheet.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, SHEET_FIELDS)
        w.writeheader()
        w.writerow(
            {"n": 1, "image": "x", "source": "korea", "split": "video"}
            | dict(zip(SHEET_FIELDS[4:10], ["5", "5", "0", "10", "0", "0"], strict=True))
        )
    score(sheet, 0.10)
    out = capsys.readouterr().out
    assert "korea people miss_rate" in out and "machines miss_rate" not in out


def test_polygons_in_an_older_set_are_drawn_as_boxes(tmp_path):
    label = tmp_path / "set/train/labels/cs__0.txt"
    label.parent.mkdir(parents=True)
    label.write_text("1 0.2 0.1 0.4 0.3 0.3 0.5\n")
    boxes = TrainingSet(tmp_path / "set").boxes("train/images/cs__0.jpg")
    assert boxes == [[1, 0.3, 0.3, 0.2, 0.4]]


def test_rates_stop_on_more_wrong_boxes_than_drawn():
    with pytest.raises(SystemExit, match="1 machines boxes wrong but only 0 drawn"):
        rates([split_row("korea", ("1", "0", "0"), ("0", "0", "1"))])
