import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.cleaning_record import LAYOUTS, split_rows  # noqa: E402


def test_removed_duplicate_names_the_kept_photo_not_its_zip_copy():
    rows = [
        {
            "photo": "a.jpg",
            "roboflow_split": "train",
            "status": "clean",
            "reason": "",
            "final_split": "train",
            "chosen_copy": "train/images/a.rf.1.jpg",
            "duplicate_of": "",
        },
        {
            "photo": "b.jpg",
            "roboflow_split": "test",
            "status": "removed",
            "reason": "near_duplicate",
            "final_split": "",
            "chosen_copy": "test/images/b.rf.2.jpg",
            "duplicate_of": "train/images/a.rf.1.jpg",
        },
    ]
    kept, removed = split_rows(rows, LAYOUTS["cs_detection"])
    assert kept == [{"photo": "a.jpg", "original_split": "train", "final_split": "train"}]
    assert removed == [
        {
            "photo": "b.jpg",
            "original_split": "test",
            "reason": "near_duplicate",
            "same_shot_as": "a.jpg",
        }
    ]
