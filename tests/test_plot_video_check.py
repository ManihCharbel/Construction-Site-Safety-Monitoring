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


def test_the_fine_tuned_set_is_named_after_its_run():
    from training.plot_video_check import run_name

    tuned = {"yolo26n_tuned": "D:/x/weights/detector/yolo26n_v1/weights/best.pt"}
    assert run_name("yolo26n_tuned", tuned) == "yolo26n_v1"
    assert run_name("yolo26n_tuned", {}) == "yolo26n_v1"
    assert run_name("yolo26n_stock", tuned) == "yolo26n_stock"


def test_size_and_speed_chart_is_written_with_a_benchmark(tmp_path):
    rows = [row(1, "korea_1-1", ["2", "1", "0", "1", "0", "1"])]
    run = write_run(tmp_path / "run", dict.fromkeys("ABC", rows))
    cost = {"params_m": 2.5, "gflops": 6.1, "cpu_ms_median": 52.0, "threads": 4}
    bench = {
        "cpu": "test cpu",
        "input_size": 640,
        "models": {"yolo26n_v1": cost, "yoloe26n_zeroshot": cost | {"gflops": 10.4}},
    }
    (tmp_path / "bench.json").write_text(json.dumps(bench), "utf-8")
    out = tmp_path / "charts"
    args = ["--check", str(run), "--benchmark", str(tmp_path / "bench.json"), "--out", str(out)]
    assert main(args) == 0
    assert (out / "size_and_speed.png").exists()
