import csv
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.spot_check import TrainingSet, pick, rates, sample, score, source_of  # noqa: E402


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
    r = rates(rows)
    assert r["a"]["images"] == 1
    assert r["a"]["invent_rate"] == pytest.approx(2 / 10)
    assert r["a"]["miss_rate"] == pytest.approx(1 / 9)  # 10 boxes - 2 wrong + 1 missed
    assert r["b"]["invent_rate"] is None
    assert r["b"]["miss_rate"] == 1.0
    assert r["all"]["boxes"] == 10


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
    assert all(r["boxes"] == "2" for r in rows)
    assert len(list((tmp_path / "out/images").glob("*.jpg"))) == 4
    with pytest.raises(SystemExit):
        sample(tmp_path / "set.zip", tmp_path / "out", count=4, seed=1)


def test_score_reports_rates_over_the_limit(tmp_path, capsys):
    sheet = tmp_path / "s.csv"
    sheet.write_text(
        "n,image,source,split,boxes,missed,invented,note\n1,x,cs,train,10,0,3,\n", encoding="utf-8"
    )
    score(sheet, 0.10)
    assert "above 10%: cs invent_rate" in capsys.readouterr().out


def test_polygons_in_an_older_set_are_drawn_as_boxes(tmp_path):
    label = tmp_path / "set/train/labels/cs__0.txt"
    label.parent.mkdir(parents=True)
    label.write_text("1 0.2 0.1 0.4 0.3 0.3 0.5\n")
    boxes = TrainingSet(tmp_path / "set").boxes("train/images/cs__0.jpg")
    assert boxes == [[1, 0.3, 0.3, 0.2, 0.4]]
