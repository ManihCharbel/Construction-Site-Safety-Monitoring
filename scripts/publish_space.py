"""Put the API and the officer dashboard on a Hugging Face Space, so anyone can try them from a
link: the Space builds demo/Dockerfile and runs it on Hugging Face's CPU.

The Space gets the code the image needs, the two models the node runs (from the v1.0 release,
never from git) and a README that Hugging Face reads as the Space's settings. Needs a Hugging Face
account and `pip install huggingface_hub`, then once `hf auth login`:

    python -m scripts.fetch_release --only node
    python -m scripts.publish_space <user>/site-safety            # upload and build
    python -m scripts.publish_space <user>/site-safety --dry-run  # only write data/space/
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ["pyproject.toml", "edge_camera", "site_server", "eval", "demo", "configs"]
MODELS = [
    "weights/detector/export/yoloe26n_v2_800_ncnn_model/model.ncnn.param",
    "weights/detector/export/yoloe26n_v2_800_ncnn_model/model.ncnn.bin",
    "weights/detector/export/yoloe26n_v2_800_ncnn_model/model.ncnn.json",
    "weights/ppe/chd.onnx",
    "weights/ppe/chd.json",
]
README = """---
title: Construction Site Safety Monitoring
emoji: 🦺
colorFrom: yellow
colorTo: gray
sdk: docker
app_port: 8000
license: agpl-3.0
short_description: Helmet and vest checks on construction photos and videos
---

The safety officer's dashboard and the API of an offline construction-site safety monitor.

- **Dashboard:** open the **Test a video or photo** tab and upload a construction video or photo.
  A video runs through the camera node's pipeline at the node's sampling rate, and each confirmed
  violation becomes an alert with three photos and a clip. A photo is one check: each worker's
  helmet and vest, without an alert.
- **API:** `/docs` lists every endpoint. `POST /demo/detect` checks one photo,
  `POST /demo/videos` starts a video.

This Space runs on a shared CPU, slower than the system's camera node. Uploads are processed on
Hugging Face and deleted when the Space restarts; use test footage only, never footage of real
workers without their consent. One video runs at a time.

Models: a YOLOE-26n detector fine-tuned for people and construction machines, and the
Construction-Hazard-Detection YOLO26n PPE model, both AGPL-3.0. Source: {source}
"""
SOURCE = "https://github.com/ManihCharbel/Construction-Site-Safety-Monitoring"


def stage(out: Path) -> None:
    """The Space's files: the code git tracks (local footage and outputs stay out), the
    models, the Dockerfile at the root and the README."""
    missing = [m for m in MODELS if not (ROOT / m).exists()]
    if missing:
        raise SystemExit(
            f"missing models {missing}; run: python -m scripts.fetch_release --only node"
        )
    tracked = (
        subprocess.run(
            ["git", "ls-files", "-z", "--", *CODE], cwd=ROOT, capture_output=True, check=True
        )
        .stdout.decode()
        .split("\0")
    )
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    for name in [*filter(None, tracked), *MODELS]:
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, out / name)
    shutil.copy2(ROOT / "demo" / "Dockerfile", out / "Dockerfile")
    shutil.copy2(ROOT / "LICENSE", out / "LICENSE")
    (out / "README.md").write_text(README.format(source=SOURCE), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("space", help="the Space's id, <user or team>/<name>")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "space")
    parser.add_argument("--private", action="store_true", help="only the owner can open it")
    parser.add_argument("--dry-run", action="store_true", help="write the files, upload nothing")
    args = parser.parse_args(argv)
    stage(args.out)
    print(f"Space files: {args.out}")
    if args.dry_run:
        return
    try:
        from huggingface_hub import HfApi
    except ImportError:
        raise SystemExit("pip install huggingface_hub, then hf auth login") from None
    api = HfApi()
    api.create_repo(
        args.space, repo_type="space", space_sdk="docker", private=args.private, exist_ok=True
    )
    api.upload_folder(
        folder_path=args.out,
        repo_id=args.space,
        repo_type="space",
        commit_message="Update the Space from the repository",
    )
    print(f"Uploaded. It builds in a few minutes: https://huggingface.co/spaces/{args.space}")


if __name__ == "__main__":
    main()
