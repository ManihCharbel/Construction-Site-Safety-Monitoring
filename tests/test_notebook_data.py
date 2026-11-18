import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.notebook_data import find_file, locate, restore, stage  # noqa: E402


def make_zip(path: Path, files: dict[str, str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    return path


def write(path: Path, text: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_stage_unzips_a_drive_zip(tmp_path):
    make_zip(tmp_path / "drive/datasets/clean/cs.zip", {"data.yaml": "nc: 1", "train/a.txt": "0"})
    dest = stage("cs", tmp_path / "local/cs", [tmp_path / "drive"])
    assert (dest / "data.yaml").read_text() == "nc: 1"
    assert (dest / "train/a.txt").exists()


def test_zip_wins_over_a_folder_of_the_same_name(tmp_path):
    # on Drive, Construction_workers.zip sits in a folder called Construction_workers
    archive = make_zip(tmp_path / "raw/Construction_workers/Construction_workers.zip", {"x": ""})
    assert locate("Construction_workers", [tmp_path]) == archive


def test_stage_copies_a_folder_kaggle_unzipped(tmp_path):
    write(tmp_path / "input/team-data/peru_construction/peru_construction/IMG1.txt", "0")
    dest = stage("peru_construction", tmp_path / "local/peru", [tmp_path / "input"])
    assert (dest / "IMG1.txt").exists()


def test_a_single_zip_dataset_is_found_by_its_classes(tmp_path):
    # Kaggle unzips a dataset's only zip into the dataset's folder, named after its title
    write(tmp_path / "input/training-set/data.yaml", "names: [excavator, person]")
    write(tmp_path / "input/training-set/train/images/a.jpg")
    write(tmp_path / "input/cs-detection-clean/data.yaml", "names: [excavator]")
    classes = ["excavator", "person"]
    dest = stage("train_set_v1", tmp_path / "local/set", [tmp_path / "input"], classes)
    assert (dest / "train/images/a.jpg").exists()
    with pytest.raises(FileNotFoundError):
        locate("train_set_v1", [tmp_path / "input"], ["person", "excavator"])


def test_stage_replaces_old_contents(tmp_path):
    make_zip(tmp_path / "in/cs.zip", {"new.txt": ""})
    write(tmp_path / "local/cs/old.txt")
    dest = stage("cs", tmp_path / "local/cs", [tmp_path / "in"])
    assert [p.name for p in dest.iterdir()] == ["new.txt"]


def test_missing_and_ambiguous_inputs_fail_loudly(tmp_path):
    with pytest.raises(FileNotFoundError):
        locate("cs", [tmp_path])
    make_zip(tmp_path / "a/cs.zip", {"x": ""})
    make_zip(tmp_path / "b/cs.zip", {"x": ""})
    with pytest.raises(FileExistsError):
        locate("cs", [tmp_path])


def test_find_file_matches_the_end_of_the_path(tmp_path):
    best = write(tmp_path / "input/teacher-nb/weights/teacher/yolo26m_cs_v1/weights/best.pt")
    write(tmp_path / "input/teacher-nb/weights/teacher/yolo26m_cs_v1/weights/last.pt")
    assert find_file("yolo26m_cs_v1/weights/best.pt", [tmp_path / "input"]) == best


def test_restore_copies_an_earlier_run_once(tmp_path):
    write(tmp_path / "input/earlier/weights/teacher/run/weights/last.pt", "epoch 7")
    dest = tmp_path / "working/weights/teacher"
    assert restore("weights/teacher", [tmp_path / "input"], dest)
    assert (dest / "run/weights/last.pt").read_text() == "epoch 7"
    assert not restore("weights/teacher", [tmp_path / "input"], dest)


def test_restore_without_an_earlier_run_does_nothing(tmp_path):
    dest = tmp_path / "working/weights/teacher"
    assert not restore("weights/teacher", [tmp_path / "input"], dest)
