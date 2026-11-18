"""Find a training notebook's inputs on Colab or Kaggle and copy them to the local disk.

On Colab the inputs are zips in the shared Drive folder. On Kaggle they are a private Kaggle
dataset holding the same zips, which Kaggle may have unzipped on upload, plus the outputs of
earlier notebooks added as inputs. A dataset is named by its zip's file name without `.zip`,
so the notebooks do not need to know which of the two layouts they got.
"""

from __future__ import annotations

import shutil
import zipfile
from collections.abc import Iterable
from pathlib import Path


def _search(roots: Iterable[str | Path], pattern: str) -> list[Path]:
    found: set[Path] = set()
    for root in map(Path, roots):
        if root.is_dir():
            found.update(root.rglob(pattern))
    return sorted(found)


def _one(matches: list[Path], what: str) -> Path | None:
    if len(matches) > 1:
        listed = "\n  ".join(map(str, matches))
        raise FileExistsError(f"more than one {what}; remove or rename the extra ones:\n  {listed}")
    return matches[0] if matches else None


def _content_dir(folder: Path) -> Path:
    """Kaggle can put an unzipped archive one folder deeper than expected; step into
    folders that hold nothing but one folder."""
    while True:
        entries = list(folder.iterdir())
        if len(entries) != 1 or not entries[0].is_dir():
            return folder
        folder = entries[0]


def _with_classes(roots: list[Path | str], classes: list[str]) -> list[Path]:
    """Folders whose data.yaml lists exactly `classes`, in order."""
    import yaml

    found = []
    for path in _search(roots, "data.yaml"):
        if path.is_file():
            names = yaml.safe_load(path.read_text(encoding="utf-8")).get("names")
            names = [names[k] for k in sorted(names)] if isinstance(names, dict) else names
            if names == classes:
                found.append(path.parent)
    return found


def locate(name: str, roots: Iterable[str | Path], classes: list[str] | None = None) -> Path:
    """`<name>.zip`, or failing that a folder called `name` (an unzipped upload). With
    `classes`, failing both, the one folder whose data.yaml lists exactly those classes: a
    Kaggle dataset holding a single zip is unzipped into the dataset's own folder, which takes
    the dataset's title, not the zip's name."""
    roots = list(roots)
    archive = _one([p for p in _search(roots, f"{name}.zip") if p.is_file()], f"{name}.zip")
    if archive:
        return archive
    folders = [p for p in _search(roots, name) if p.is_dir()]
    # an unzipped upload can repeat the name one level down (name/name/...): keep the outer one
    outer = [p for p in folders if not any(q in p.parents for q in folders)]
    folder = _one(outer, f"folder {name}")
    if folder:
        return _content_dir(folder)
    if classes:
        folder = _one(_with_classes(roots, classes), f"dataset with the classes {classes}")
        if folder:
            return folder
    where = ", ".join(map(str, roots))
    raise FileNotFoundError(f"no {name}.zip and no folder {name} under {where}")


def stage(
    name: str, dest: str | Path, roots: Iterable[str | Path], classes: list[str] | None = None
) -> Path:
    """Copy the dataset `name` to `dest`, replacing what was there; reading thousands of
    images per epoch from Drive or a mounted input is slow."""
    source, dest = locate(name, roots, classes), Path(dest)
    shutil.rmtree(dest, ignore_errors=True)
    if source.suffix == ".zip":
        with zipfile.ZipFile(source) as archive:
            archive.extractall(dest)
    else:
        shutil.copytree(source, dest)
    print(f"{name}: {source} -> {dest}")
    return dest


def find_file(relative: str, roots: Iterable[str | Path]) -> Path:
    """The one file whose path ends with `relative`, e.g. `yolo26m_cs_v1/weights/best.pt`."""
    roots = list(roots)
    found = _one([p for p in _search(roots, relative) if p.is_file()], relative)
    if found is None:
        raise FileNotFoundError(f"no {relative} under {', '.join(map(str, roots))}")
    return found


def restore(relative: str, roots: Iterable[str | Path], dest: str | Path) -> bool:
    """Copy an earlier session's run folder (e.g. `weights/teacher`) to `dest` so training
    resumes from its last checkpoint. Does nothing when `dest` exists or there is none."""
    dest = Path(dest)
    if dest.exists():
        return False
    source = _one([p for p in _search(roots, relative) if p.is_dir()], relative)
    if source is None:
        return False
    shutil.copytree(source, dest)
    print(f"restored {source} -> {dest}")
    return True
