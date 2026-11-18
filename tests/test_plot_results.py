import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.plot_results import describe, load, main  # noqa: E402

SIZES = ("small", "medium", "large")


def result(classes: dict[str, float], eval_config: str, imgsz: int = 640) -> dict:
    per_class = {
        c: {
            "gt": 10,
            "recall": r,
            "recall_by_size": dict.fromkeys(SIZES, r),
            "gt_by_size": {"small": 6, "medium": 3, "large": 1},
        }
        for c, r in classes.items()
    }
    by_size = {s: {"recall": 0.5, "gt": 10, "recall_95ci": [0.3, 0.7]} for s in SIZES}
    return {
        "overall": {"precision": 0.8, "recall": 0.7, "map50": 0.6, "recall_by_size": by_size},
        "per_class": per_class,
        "confusion": {"excavator -> background": 4, "background -> truck": 2, "truck -> truck": 9},
        "eval_config": eval_config,
        "imgsz": imgsz,
    }


def write(folder: Path, stem: str, r: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{stem}.json").write_text(json.dumps(r), encoding="utf-8")


def test_same_detector_and_test_in_two_folders_is_drawn_once(tmp_path):
    cs = result({"excavator": 0.9}, "cs_detection.yaml")
    write(tmp_path / "detector", "yoloe26n_zeroshot_cs_test_640", cs)
    write(tmp_path / "teacher", "yoloe26n_zeroshot_cs_test", cs)
    write(tmp_path / "teacher", "yolo26m_cs_v1_peru_1280", result({}, "peru.yaml", 1280))
    runs = load([tmp_path / "detector", tmp_path / "teacher"])
    assert [(r["detector"], r["test"], r["size"]) for r in runs] == [
        ("yoloe26n_zeroshot", "cs_test", 640),
        ("yolo26m_cs_v1", "peru", 1280),
    ]


def test_mistakes_are_described_plainly():
    assert describe("excavator -> background") == "missed excavator"
    assert describe("background -> truck") == "false truck"
    assert describe("dump_truck -> truck") == "dump_truck called truck"


def test_all_four_charts_are_written(tmp_path):
    machines = {"excavator": 0.9, "dozer": 0.4}
    people = {"person": 0.1, "tower_crane": 0.3}
    res = tmp_path / "results"
    for stem in ("yolo26n_v1", "yoloe26n_zeroshot", "yolo26n_stock"):
        write(res, f"{stem}_cs_test_640", result(machines, "cs_detection.yaml"))
        write(res, f"{stem}_peru_640", result(people, "peru.yaml"))
    write(res, "yolo26n_v1_peru_1280", result(people, "peru.yaml", 1280))
    write(res, "yolo26m_cs_v1_cs_test", result(machines, "cs_detection.yaml"))
    out = tmp_path / "charts"
    assert main(["--results", str(res), "--out", str(out)]) == 0
    assert sorted(p.name for p in out.glob("*.png")) == [
        "cs_recall_per_class.png",
        "mistakes.png",
        "overview.png",
        "recall_by_size.png",
    ]


def test_single_model_charts_show_the_newest_fine_tuned_run():
    from training.plot_results import newest_tuned

    runs = [
        {"detector": "yolo26n_stock", "test": "cs_test", "size": 640},
        {"detector": "yolo26n_v1", "test": "cs_test", "size": 1280},
        {"detector": "yolo26n_v1", "test": "cs_test", "size": 640},
    ]
    assert newest_tuned(runs) == runs[2]
    assert newest_tuned(runs[:2]) == runs[1]
    assert newest_tuned(runs[:1]) is None
    assert newest_tuned(runs, "peru") is None
