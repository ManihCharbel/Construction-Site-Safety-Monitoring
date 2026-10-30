import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.build_training_set import main  # noqa: E402


def make_source(root: Path, split: str, labels: dict[str, str]) -> Path:
    for stem, text in labels.items():
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        (root / split / "labels").mkdir(parents=True, exist_ok=True)
        (root / split / "images" / f"{stem}.jpg").write_bytes(b"jpg")
        (root / split / "labels" / f"{stem}.txt").write_text(text, encoding="utf-8")
    return root


def build(tmp_path: Path, oversample: dict | None) -> tuple[Path, dict]:
    src = tmp_path / "cs"
    make_source(src, "train", {"people": "1 0.5 0.5 0.2 0.4\n", "digger": "0 0.5 0.5 0.4 0.4\n"})
    make_source(src, "valid", {"people_v": "1 0.5 0.5 0.2 0.4\n"})
    cfg = {
        "names": ["excavator", "person"],
        "sources": {"cs": {"splits": {"train": "train", "valid": "valid"}}},
    } | ({"oversample": oversample} if oversample else {})
    config = tmp_path / "set.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    out = tmp_path / "out"
    main(["--config", str(config), "--source", f"cs={src},{src}", "--out", str(out)])
    return out, json.loads((out / "summary.json").read_text(encoding="utf-8"))


def stems(folder: Path) -> list[str]:
    return sorted(p.stem for p in folder.iterdir())


def test_train_images_with_the_class_are_repeated_and_valid_is_not(tmp_path):
    out, summary = build(tmp_path, {"class": "person", "extra_copies": 2})
    assert stems(out / "train" / "images") == [
        "cs__digger",
        "cs__people",
        "cs__people__copy1",
        "cs__people__copy2",
    ]
    assert stems(out / "train" / "labels") == stems(out / "train" / "images")
    assert (out / "train" / "labels" / "cs__people__copy2.txt").read_text() == "1 0.5 0.5 0.2 0.4\n"
    assert stems(out / "valid" / "images") == ["cs__people_v"]
    assert summary["images"]["train/cs"] == 2  # each image once
    assert summary["extra_copies"] == {"cs": 2}


def test_without_oversample_every_image_is_added_once(tmp_path):
    out, summary = build(tmp_path, None)
    assert stems(out / "train" / "images") == ["cs__digger", "cs__people"]
    assert summary["extra_copies"] == {}
