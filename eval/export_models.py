"""Export the PPE models (candidates, Construction-Hazard-Detection, zero-shot YOLOE) to ONNX
with the manifest edge_camera/ppe_model.py reads. Laptop only (needs `ultralytics`); the node never
loads PyTorch.

    python eval/export_models.py --weights-root . --out data/system_eval/models

Exports are dynamic in batch and size, so one file serves 256 px crops (proposed pipeline) and
640 px full frames (full-frame baseline). The raw Ultralytics head is kept (`end2end=False`
where the model has an NMS-free head), so every export decodes the same way.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = ROOT / "eval" / "ppe_candidates.yaml"

CHD = {
    "weights": "weights/baselines/chd_yihong1120/yolo26n.pt",
    "source": "https://github.com/yihong1120/Construction-Hazard-Detection (released yolo26n)",
    "licence": "AGPL-3.0",
    "classes": {
        "helmet": ["Hardhat"],
        "no_helmet": ["NO-Hardhat"],
        "vest": ["Safety Vest"],
        "no_vest": ["NO-Safety Vest"],
        "person": ["Person"],
    },
}


# Zero-shot YOLOE with text prompts: 26n on the crops (B3), 26s on the whole frame (B4). The
# prompts are fixed here, before any run, and are the same for both; the text embeddings are
# baked into the export, so the ONNX file runs offline like any other model.
YOLOE_PROMPTS = ["person", "hard hat", "head", "safety vest"]
YOLOE_ZS = {
    name: {
        "weights": f"weights/baselines/yoloe-26{size}-seg.pt",
        "source": f"Ultralytics YOLOE-26{size}-seg, zero-shot with text prompts "
        "(MobileCLIP2 text encoder)",
        "licence": "AGPL-3.0",
        "prompts": YOLOE_PROMPTS,
        "classes": {
            "person": ["person"],
            "helmet": ["hard hat"],
            "head": ["head"],
            "vest": ["safety vest"],
        },
    }
    for name, size in (("yoloe26n_zs", "n"), ("yoloe26s_zs", "s"))
}


def prompted(weights: Path, prompts: list[str]):
    """YOLOE with its vocabulary set to the text prompts. Ultralytics looks for the text encoder
    (mobileclip2_b.ts) in the working directory, so it runs from the weights' folder."""
    import os

    from ultralytics import YOLOE

    here = Path.cwd()
    os.chdir(weights.parent)
    try:
        model = YOLOE(str(weights))
        model.set_classes(prompts, model.get_text_pe(prompts))
    finally:
        os.chdir(here)
    return model


def export(name: str, weights: Path, classes: dict, out: Path, extra: dict, model=None) -> Path:
    from ultralytics import YOLO

    model = model or YOLO(str(weights))
    kwargs = {"format": "onnx", "dynamic": True, "imgsz": 640, "simplify": False}
    try:
        exported = Path(model.export(**kwargs, end2end=False))
    except TypeError:
        exported = Path(model.export(**kwargs))
    dest = out / f"{name}.onnx"
    out.mkdir(parents=True, exist_ok=True)
    shutil.move(str(exported), dest)
    import onnxruntime as ort

    session = ort.InferenceSession(str(dest), providers=["CPUExecutionProvider"])
    output = session.get_outputs()[0]
    names = [model.names[k] for k in sorted(model.names)]
    # The channel count is dynamic in the graph; a dummy crop shows it.
    import numpy as np

    probe = session.run(
        [output.name], {session.get_inputs()[0].name: np.zeros((1, 3, 256, 256), np.float32)}
    )[0]
    extra_channels = probe.shape[1] - 4 - len(names)
    # A segmentation head appends 32 mask coefficients after the class scores; they are ignored.
    layout = {0: "raw", 32: "raw+mask32"}.get(extra_channels, "unknown")
    manifest = {
        "names": names,
        "classes": classes,
        "input_size": 256,
        "input_name": session.get_inputs()[0].name,
        "output_name": output.name,
        "output_layout": layout,
        "output_shape": [str(s) for s in output.shape],
        "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
        "source_weights": str(weights),
        "source_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        **extra,
    }
    dest.with_suffix(".json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(name, layout, manifest["output_shape"], flush=True)
    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args(argv)
    cands = yaml.safe_load(CANDIDATES.read_text(encoding="utf-8"))["candidates"]
    for name, c in cands.items():
        if args.only and name not in args.only:
            continue
        weights = args.weights_root / c["weights"]
        export(
            name, weights, c["classes"], args.out, {"source": c["source"], "licence": c["licence"]}
        )
    for name, z in YOLOE_ZS.items():
        if args.only and name not in args.only:
            continue
        weights = args.weights_root / z["weights"]
        export(
            name,
            weights,
            z["classes"],
            args.out,
            {"source": z["source"], "licence": z["licence"], "prompts": z["prompts"]},
            model=prompted(weights.resolve(), z["prompts"]),
        )
    if not args.only or "chd" in args.only:
        export(
            "chd",
            args.weights_root / CHD["weights"],
            CHD["classes"],
            args.out,
            {"source": CHD["source"], "licence": CHD["licence"]},
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
