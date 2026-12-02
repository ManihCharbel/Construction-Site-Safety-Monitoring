"""Download the released models and benchmark outputs and put them where the code expects them.

The files are attached to a GitHub release of this repository, never committed. Every file is
checked against the release's SHA256SUMS.txt before it is placed; the NCNN folders are unzipped.

    python -m scripts.fetch_release                  # release v1.0
    python -m scripts.fetch_release --tag v1.0 --only node
    python -m scripts.fetch_release --from-dir data/release   # a local copy of the release files
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "ManihCharbel/Construction-Site-Safety-Monitoring"
SUMS = "SHA256SUMS.txt"

# release file -> (group, destination folders relative to the repo root)
FILES = {
    "yoloe26n_v2_800_ncnn_model.zip": ("node", ["weights/detector/export"]),
    "chd.onnx": ("node", ["weights/ppe", "data/system_eval/models"]),
    "chd.json": ("node", ["weights/ppe", "data/system_eval/models"]),
    "yoloe26n_v2_ncnn_model.zip": ("detector", ["weights/detector/export"]),
    "yoloe26n_v2.pt": ("detector", ["weights/detector/export"]),
    "yoloe26n_v2.onnx": ("detector", ["weights/detector/export"]),
    "yoloe26n_v2.json": ("detector", ["weights/detector/export"]),
    "yoloe26n_v2_800.onnx": ("detector", ["weights/detector/export"]),
    "yoloe26n_v2_800.json": ("detector", ["weights/detector/export"]),
    "yolo26n_v1.pt": ("detector", ["weights/detector/export"]),
    "yolo26n_v1.onnx": ("detector", ["weights/detector/export"]),
    "yolo26n_v1.json": ("detector", ["weights/detector/export"]),
    "parity_onnx.json": ("detector", ["weights/detector/export"]),
    "parity_ncnn.json": ("detector", ["weights/detector/export"]),
    "yoloe26n_zs.onnx": ("benchmark", ["data/system_eval/models"]),
    "yoloe26n_zs.json": ("benchmark", ["data/system_eval/models"]),
    "yoloe26s_zs.onnx": ("benchmark", ["data/system_eval/models"]),
    "yoloe26s_zs.json": ("benchmark", ["data/system_eval/models"]),
    "image_benchmark_raw.pkl": ("benchmark", ["data/image_benchmark"]),
}
# a file whose name in the release differs from the name the code reads
RENAME = {"image_benchmark_raw.pkl": "raw.pkl"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_sums(text: str) -> dict[str, str]:
    """`<hash>  <name>` lines, as sha256sum writes them."""
    sums = {}
    for line in text.splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            sums[name.lstrip("*")] = digest
    return sums


def fetch(name: str, source: str | Path, dest: Path) -> None:
    if isinstance(source, Path):
        shutil.copyfile(source / name, dest)
    else:
        with urllib.request.urlopen(f"{source}/{name}") as r, open(dest, "wb") as f:
            shutil.copyfileobj(r, f)


def place(name: str, downloaded: Path, root: Path) -> list[Path]:
    placed = []
    for folder in FILES[name][1]:
        target_dir = root / folder
        target_dir.mkdir(parents=True, exist_ok=True)
        if name.endswith(".zip"):
            with zipfile.ZipFile(downloaded) as z:
                z.extractall(target_dir)
            placed.append(target_dir / name[: -len(".zip")])
        else:
            target = target_dir / RENAME.get(name, name)
            shutil.copyfile(downloaded, target)
            placed.append(target)
    return placed


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tag", default="v1.0")
    parser.add_argument("--only", nargs="+", choices=["node", "detector", "benchmark"])
    parser.add_argument("--from-dir", type=Path, help="a folder holding the release files")
    args = parser.parse_args(argv)
    source = args.from_dir or f"https://github.com/{REPO}/releases/download/{args.tag}"
    staging = root / "data" / "release_download"
    staging.mkdir(parents=True, exist_ok=True)

    fetch(SUMS, source, staging / SUMS)
    sums = read_sums((staging / SUMS).read_text(encoding="utf-8"))
    wanted = [n for n, (group, _) in FILES.items() if not args.only or group in args.only]
    # check every file before placing any, so a bad download never leaves a half-updated tree
    for name in wanted:
        fetch(name, source, staging / name)
        if name not in sums or sha256(staging / name) != sums[name]:
            print(f"{name}: checksum does not match {SUMS}; nothing placed", file=sys.stderr)
            return 1
    for name in wanted:
        for target in place(name, staging / name, root):
            print(f"{name} -> {target.relative_to(root)}")
    shutil.rmtree(staging)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
