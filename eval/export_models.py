"""Export the PPE candidates and the Construction-Hazard-Detection model to ONNX with the
manifest edge_camera/ppe_model.py reads. Laptop only (needs `ultralytics`); the node never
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


def export(name: str, weights: Path, classes: dict, out: Path, extra: dict) -> Path:
    from ultralytics import YOLO

    model = YOLO(str(weights))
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
    layout = "raw" if output.shape[1] == 4 + len(names) else "unknown"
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
