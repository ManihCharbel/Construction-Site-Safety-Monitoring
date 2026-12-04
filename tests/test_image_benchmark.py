import csv
import zipfile

import cv2
import numpy as np
import pytest

from edge_camera.config import load_config
from edge_camera.schema import Box, PPEState
from eval import image_benchmark as ib

CFG = load_config(ib.CONFIG)
W, NW, CT = PPEState.WEARING, PPEState.NOT_WEARING, PPEState.CANT_TELL


def test_read_labels_converts_yolo_boxes_to_pixels(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("1 0.5 0.5 0.25 0.5\n\n3 0.25 0.25 0.1 0.1\n")
    rows = ib.read_labels(path, size=640)
    assert rows[0] == [1, 240.0, 160.0, 400.0, 480.0]
    assert len(rows) == 2


def test_truth_of_reads_the_labels_inside_the_worker_box():
    worker = Box(100, 100, 300, 500)
    labels = [[0, 150, 100, 250, 160], [2, 150, 250, 250, 350]]  # helmet worn, vest missing
    assert ib.truth_of(worker, labels) == {"helmet": "wear", "vest": "no"}
    # labels outside the box give no truth; a worn and a missing helmet cancel out
    assert ib.truth_of(Box(0, 0, 50, 50), labels) == {"helmet": None, "vest": None}
    conflict = labels + [[1, 150, 100, 250, 160]]
    assert ib.truth_of(worker, conflict)["helmet"] is None


def test_colour_share_counts_pixels_in_the_given_ranges():
    image = np.zeros((10, 10, 3), np.uint8)
    image[:, :5] = (0, 255, 255)  # BGR yellow
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    assert ib.colour_share(hsv, ib.HAT_COLOURS) == pytest.approx(0.5)
    assert ib.colour_share(hsv[:0], ib.HAT_COLOURS) == 0.0


def test_colour_features_reads_the_head_and_torso_strips():
    frame = np.zeros((100, 100, 3), np.uint8)
    frame[:20] = (0, 255, 255)  # yellow hat colour in the head strip
    frame[40:60, :] = (0, 255, 255)  # fluorescent yellow in the torso strip
    hat, vest = ib.colour_features(frame, Box(0, 0, 100, 100), CFG["ppe"])
    assert hat > 0.4
    assert vest > 0.3
    assert ib.colour_state(0.5) is W
    assert ib.colour_state(0.0) is NW
    assert ib.colour_state(0.2) is CT


def raw_worker(item_rows):
    return {
        "det": [["person", 100, 0, 200, 300, 0.9]],
        "passed": [0],
        "regions": [[90, 0, 210, 300]],
        "chd": [item_rows],
    }


def test_crop_workers_uses_the_nodes_rule_on_the_ppe_boxes():
    cfg = ib.ppe_cfg(CFG["ppe"], 0.25, False)
    # crop coordinates: the worker box starts at x 10, so a helmet at x 40 to 80 is on the head
    worn = raw_worker([["helmet", 40, 5, 80, 30, 0.9], ["vest", 30, 100, 90, 160, 0.9]])
    ((box, helmet, vest),) = ib.crop_workers(worn, "chd", cfg)
    assert box == Box(100, 0, 200, 300)
    assert (helmet, vest) == (W, W)
    bare = raw_worker([["no_helmet", 40, 5, 80, 30, 0.9], ["no_vest", 30, 100, 90, 160, 0.9]])
    ((_, helmet, vest),) = ib.crop_workers(bare, "chd", cfg)
    assert (helmet, vest) == (NW, NW)
    # a missing vest box reads as not wearing only when the setting says so
    only_person = raw_worker([["helmet", 40, 5, 80, 30, 0.9], ["person", 10, 0, 110, 300, 0.9]])
    ((_, _, vest_default),) = ib.crop_workers(only_person, "chd", cfg)
    ((_, _, vest_missing),) = ib.crop_workers(
        only_person, "chd", ib.ppe_cfg(CFG["ppe"], 0.25, True)
    )
    assert vest_default is CT
    assert vest_missing is NW


def test_full_frame_workers_are_the_models_person_boxes():
    cfg = ib.ppe_cfg(CFG["ppe"], 0.15, True)
    rec = {
        "ff": [
            ["person", 100, 0, 200, 300, 0.9],
            ["person", 400, 0, 450, 100, 0.05],  # below the confidence floor
            ["helmet", 120, 5, 180, 40, 0.8],
        ]
    }
    workers = ib.full_frame_workers(rec, "ff", cfg)
    assert len(workers) == 1
    assert workers[0][1] is W


def test_clip_workers_say_not_wearing_when_closer_to_the_missing_phrase():
    text = {
        "helmet": np.array([[1.0, 0.0], [0.0, 1.0]]),
        "vest": np.array([[1.0, 0.0], [0.0, 1.0]]),
    }
    rec = {
        "det": [["person", 0, 0, 100, 200, 0.9]],
        "passed": [0],
        "clip": {"head": np.array([[0.0, 1.0]]), "torso": np.array([[1.0, 0.0]])},
    }
    ((_, helmet, vest),) = ib.clip_workers(rec, text)
    assert (helmet, vest) == (NW, W)
    assert ib.clip_workers({**rec, "clip": None}, text) == []


def test_score_system_counts_false_alarms_and_catches_per_item():
    labels = [[0, 10, 0, 50, 30], [2, 10, 100, 50, 160]]  # helmet worn, vest missing
    images = {
        "a": {"source": "GDUT-HWD", "labels": labels},
        "b": {"source": "Other", "labels": labels},
    }
    box = Box(0, 0, 100, 300)

    def says(helmet, vest):
        return lambda rec: [(box, helmet, vest)]

    both_flagged = ib.score_system(images, says(NW, NW))
    assert (both_flagged.wearing, both_flagged.false_alarms) == (2, 2)
    assert (both_flagged.not_wearing, both_flagged.caught, both_flagged.missed) == (2, 2, 0)
    quiet = ib.score_system(images, says(CT, W), source="GDUT")
    assert (quiet.wearing, quiet.false_alarms, quiet.caught, quiet.missed) == (1, 0, 0, 1)


def ppe(item, y1, y2, confidence):
    return ib.PPEBox(item, Box(30, y1, 90, y2), confidence)


def test_miss_cause_names_the_one_reason_an_item_was_not_flagged():
    worker = Box(10, 0, 110, 300)  # head band y 0 to 105, torso band y 75 to 225
    cfg = ib.ppe_cfg(CFG["ppe"], 0.25, True)

    def cause(boxes, item):
        return ib.miss_cause(boxes, worker, item, cfg)

    assert cause([ppe("helmet", 5, 30, 0.9)], "helmet") == ib.READ_AS_WORN
    both = [ppe("helmet", 5, 30, 0.9), ppe("no_helmet", 5, 30, 0.8)]
    assert cause(both, "helmet") == ib.BOTH
    assert cause([ppe("no_helmet", 5, 30, 0.2)], "helmet") == ib.BELOW_CONFIDENCE
    assert cause([], "helmet") == ib.NO_BOX
    # S2: a person with no vest box is not wearing one, unless even a weak vest box is there
    person = ib.PPEBox("person", Box(10, 0, 110, 300), 0.9)
    assert cause([person, ppe("vest", 100, 160, 0.15)], "vest") == ib.WEAK_BLOCK
    assert cause([ppe("vest", 100, 160, 0.9)], "vest") == ib.READ_AS_WORN


def test_count_misses_splits_judged_misses_from_workers_never_judged():
    labels = [
        [1, 120, 0, 160, 30],  # missing helmet on the judged worker
        [1, 320, 0, 360, 30],  # missing helmet on a person the gate dropped
        [2, 520, 100, 560, 160],  # missing vest where nobody was detected
    ]
    rec = {
        "det": [["person", 100, 0, 200, 300, 0.9], ["person", 300, 0, 400, 300, 0.2]],
        "passed": [0],
        "regions": [[90, 0, 210, 300]],
        "chd": [[["helmet", 40, 5, 80, 30, 0.9]]],
    }
    images = {"a": {"labels": labels, "s2": rec}}
    out = ib.count_misses(images, "S2", CFG["ppe"])
    assert out["helmet"] == {ib.READ_AS_WORN: 1, ib.FAILED_GATE: 1}
    assert out["vest"] == {ib.NOT_DETECTED: 1}


def test_results_table_lists_every_system(tmp_path):
    text = {"helmet": np.eye(2), "vest": np.eye(2)}
    rec = {"source": "GDUT-HWD", "labels": [], "s2": {"det": [], "passed": [], "regions": []}}
    rec["s"] = {"det": [], "passed": [], "regions": [], "chd": [], "zs_n": [], "colour": []}
    rec["ff_zs_s"] = []
    table = ib.results_table({"text": text, "images": {"a": rec}})
    for name in ("S2", "S", "TinyCLIP", "B1", "B3", "B4"):
        assert f"| {name}" in table
    assert "B2" not in table


def test_mcnemar_items_pairs_the_same_workers_and_truth():
    labels = [[1, 10, 0, 50, 30]]  # helmet missing
    images = {str(i): {"labels": labels} for i in range(8)}
    box = Box(0, 0, 100, 300)
    flags = ib.item_calls(images, lambda rec: [(box, NW, CT)])
    quiet = ib.item_calls(images, lambda rec: [(box, W, CT)])
    assert len(flags) == 8 and all(v == ("no", True) for v in flags.values())
    # 8 discordant pairs all one way: exact two-sided p = 2 / 2**8
    assert ib.mcnemar_items(flags, quiet, "no") == pytest.approx(2 / 256)
    assert ib.mcnemar_items(flags, quiet, "wear") == 1.0


def test_bootstrap_rates_resample_images_for_both_systems_alike():
    a = np.array([[1, 1, 0, 1]] * 20, dtype=float)
    b = np.array([[0, 1, 1, 1]] * 20, dtype=float)
    caught, alarms = ib.bootstrap_rates(a, b, resamples=50)
    assert np.allclose(caught, 1.0) and np.allclose(alarms, -1.0)
    same_c, _ = ib.bootstrap_rates(a, a, resamples=50)
    assert np.allclose(same_c, 0.0)


def test_compare_table_lists_every_baseline_for_each_system():
    text = {"helmet": np.eye(2), "vest": np.eye(2)}
    labels = [[1, 10, 0, 50, 30]]
    rec = {"source": "GDUT-HWD", "labels": labels, "s2": {"det": [], "passed": [], "regions": []}}
    rec["s"] = {"det": [], "passed": [], "regions": [], "chd": [], "zs_n": [], "colour": []}
    rec["ff_zs_s"] = []
    table = ib.compare_table({"text": text, "images": {"a": rec, "b": rec}})
    for base in ib.BASELINES:
        assert f"| S2 | {base} |" in table and f"| S | {base} |" in table


def make_dataset(tmp_path):
    root = tmp_path / "download"
    rows = [
        ("0001_x.txt", "train", "Author-Collected (Taiwan)", "0001.jpg"),
        ("0002_x.txt", "val", "GDUT-HWD", "00002.jpg"),
        ("0003_x.txt", "train", "GDUT-HWD", "00003.jpg"),
    ]
    root.mkdir()
    with open(root / "provenance_manifest.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["label_filename", "split", "source_dataset", "original_filename"])
        writer.writerows(rows)
    for name, split, source, _ in rows:
        folder = root / "Author-Collected (Taiwan)" / ("train" if split == "train" else "valid")
        (folder / "labels").mkdir(parents=True, exist_ok=True)
        (folder / "labels" / name).write_text("0 0.5 0.5 0.1 0.1\n")
        if source.startswith("Author"):
            (folder / "images").mkdir(exist_ok=True)
            cv2.imwrite(
                str(folder / "images" / (name[:-4] + ".jpg")), np.zeros((640, 640, 3), np.uint8)
            )
    return root


def test_prepare_resizes_gdut_images_and_image_list_finds_them(tmp_path):
    root = make_dataset(tmp_path)
    archive = tmp_path / "gdut.zip"
    ok, jpg = cv2.imencode(".jpg", np.full((480, 800, 3), 90, np.uint8))
    assert ok
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("JPEGImages/00002.jpg", jpg.tobytes())
        z.writestr("JPEGImages/00003.jpg", jpg.tobytes())
    out = tmp_path / "gdut"
    ib.prepare(root, archive, out)
    resized = cv2.imread(str(out / "valid" / "images" / "0002_x.jpg"))
    assert resized.shape == (640, 640, 3)
    listed = ib.image_list(root, out)
    assert [name for name, *_ in listed] == ["0001_x.txt", "0002_x.txt", "0003_x.txt"]
    assert [source for _, source, *_ in listed] == [
        "Author-Collected (Taiwan)",
        "GDUT-HWD",
        "GDUT-HWD",
    ]


def test_regated_keeps_only_the_workers_a_stricter_gate_passes():
    rec = {
        "det": [["person", 100, 10, 200, 300, 0.9], ["person", 300, 10, 340, 70, 0.9]],
        "passed": [0, 1],
        "regions": [[90, 0, 210, 300], [290, 0, 350, 70]],
        "chd": [["tall"], ["short"]],
    }
    kept = ib.regated(rec, 80)
    assert kept["passed"] == [0]
    assert kept["chd"] == [["tall"]]
    assert ib.regated(rec, 40)["passed"] == [0, 1]
    assert [name for name, _ in ib.ablation_steps(CFG["ppe"])][-1] == "+ 40 px gate = S2"
