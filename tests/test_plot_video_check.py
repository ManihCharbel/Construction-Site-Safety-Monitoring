import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.plot_video_check import load, main  # noqa: E402
from training.spot_check import SHEET_FIELDS  # noqa: E402


def row(n: int, clip: str, counts: list[str]) -> dict:
    """counts: people boxes, missed, invented, then machine boxes, missed, invented."""
    return {"n": n, "image": f"{clip}__f{n:06d}.jpg", "source": clip, "split": "video"} | dict(
        zip(SHEET_FIELDS[4:10], counts, strict=True)
    )


def write_run(folder: Path, sheets: dict[str, list[dict]]) -> Path:
    key = {"A": "yolo26n_tuned", "B": "yolo26n_stock", "C": "yoloe26n_zeroshot"}
    folder.mkdir(parents=True)
    (folder / "key.json").write_text(json.dumps(key | {"weights": {}, "only": []}), "utf-8")
    for letter, rows in sheets.items():
        sheet = folder / "review" / letter / "spot_check.csv"
        sheet.parent.mkdir(parents=True)
        with sheet.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, SHEET_FIELDS)
            w.writeheader()
            w.writerows(rows)
    return folder


def test_unfilled_sheets_are_left_out_and_detectors_keep_their_order(tmp_path):
    run = write_run(
        tmp_path / "run",
        {
            "C": [row(1, "a", ["1", "1", "0", "2", "0", "0"])],
            "A": [row(1, "a", ["1", "0", "0", "2", "0", "0"])],
            "B": [row(1, "a", ["1", "", "", "2", "", ""])],
        },
    )
    assert list(load(run)) == ["yolo26n_v1", "yoloe26n_zeroshot"]


def test_both_charts_are_written(tmp_path):
    rows = [
        row(1, "korea_1-1", ["2", "1", "0", "1", "0", "1"]),
        row(2, "ce1-1", ["1", "0", "1", "2", "1", "0"]),
    ]
    run = write_run(tmp_path / "run", dict.fromkeys("ABC", rows))
    out = tmp_path / "charts"
    assert main(["--check", str(run), "--out", str(out)]) == 0
    assert {p.name for p in out.glob("*.png")} == {"people.png", "machines.png"}


def test_sets_renamed_from_letters_to_detector_names_are_read(tmp_path):
    run = tmp_path / "run"
    sheet = run / "review" / "fine_tuned_yolo26n" / "spot_check.csv"
    sheet.parent.mkdir(parents=True)
    key = {"fine_tuned_yolo26n": "yolo26n_tuned", "weights": {}, "only": []}
    (run / "key.json").write_text(json.dumps(key), "utf-8")
    with sheet.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, SHEET_FIELDS)
        w.writeheader()
        w.writerow(row(1, "a", ["1", "0", "0", "2", "1", "0"]))
    assert list(load(run)) == ["yolo26n_v1"]
