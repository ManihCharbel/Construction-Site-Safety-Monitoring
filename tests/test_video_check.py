import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.video_check import (  # noqa: E402
    blind,
    extract,
    frame_numbers,
    keep_only,
    parse_models,
    tune_clips,
)


def row(clip_id: str, use: str, licence: str = "CC BY 4.0") -> dict:
    return {"id": clip_id, "use": use, "licence": licence}


def test_only_tune_clips_are_used():
    rows = [row("a", "tune"), row("b", "heldout"), row("c", " tune ")]
    assert [r["id"] for r in tune_clips(rows)] == ["a", "c"]


def test_a_tune_clip_without_licence_stops_the_run():
    with pytest.raises(SystemExit, match="b"):
        tune_clips([row("a", "tune"), row("b", "tune", licence=" ")])


def test_a_heldout_clip_without_licence_is_not_checked_here():
    assert tune_clips([row("a", "heldout", licence="")]) == []


def test_frames_every_two_seconds_on_a_short_clip():
    assert frame_numbers(total=300, fps=30, every=2, cap=40) == [30, 90, 150, 210, 270]


def test_a_long_clip_is_capped_and_spread_over_its_length():
    frames = frame_numbers(total=30 * 3600, fps=30, every=2, cap=40)
    assert len(frames) == 40
    assert frames[-1] > 30 * 3500


def test_blind_letters_cover_every_detector_and_repeat_with_a_seed():
    key = blind(["tuned", "stock", "zero"], seed=3)
    assert sorted(key) == ["A", "B", "C"]
    assert sorted(key.values()) == ["stock", "tuned", "zero"]
    assert key == blind(["tuned", "stock", "zero"], seed=3)


def test_extract_names_frames_by_clip_and_frame(tmp_path):
    video = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 24))
    for i in range(50):
        writer.write(np.full((24, 32, 3), i * 5, np.uint8))
    writer.release()
    out = tmp_path / "frames"
    out.mkdir()
    frames = extract(video, "k01", out, every=2, cap=40)
    assert [p.name for p in frames] == ["k01__f000010.jpg", "k01__f000030.jpg"]
    assert all(p.exists() for p in frames)


def test_only_keeps_the_named_classes():
    assert keep_only(["person", "truck", None], ["person"]) == ["person", None, None]
    assert keep_only(["person", "truck"], []) == ["person", "truck"]


def test_models_are_read_as_name_weights_pairs_in_order():
    models = parse_models(["yolo26n_v1=a/best.pt", "yoloe26n_v2=C:/w/b.pt"])
    assert models == {"yolo26n_v1": "a/best.pt", "yoloe26n_v2": "C:/w/b.pt"}
    assert list(models) == ["yolo26n_v1", "yoloe26n_v2"]


@pytest.mark.parametrize("specs", [["best.pt"], ["=best.pt"], ["run="], ["run=a.pt", "run=b.pt"]])
def test_a_malformed_or_repeated_model_stops_the_run(specs):
    with pytest.raises(SystemExit):
        parse_models(specs)
