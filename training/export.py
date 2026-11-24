"""S1-6: export local detector weights off-device, with ordered class metadata.

Run on the training machine, never on a Pi. No datasets or model weights are
downloaded by this script. Ultralytics may install conversion dependencies.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def write_manifest(
    model: Path, names: list[str], size: int, layout: str, input_name: str, output_name: str
) -> Path:
    manifest = model.with_suffix(".json")
    if manifest.exists():
        raise FileExistsError(f"refusing to overwrite export manifest: {manifest}")
    files = [model] + ([model.with_suffix(".bin")] if model.suffix == ".param" else [])
    content = {
        "names": names,
        "input_size": size,
        "output_layout": layout,
        "input_name": input_name,
        "output_name": output_name,
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    }
    manifest.write_text(json.dumps(content, indent=2), encoding="utf-8")
    return manifest


def output_layout(shape: tuple, classes: int) -> str:
    if len(shape) == 3 and shape[0] == 1:
        shape = shape[1:]
    if len(shape) == 2 and shape[-1] == 6:
        return "end2end"
    if len(shape) == 2 and shape[0] == 4 + classes:
        return "raw"
    raise ValueError(f"unsupported exported output shape: {shape}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--format", choices=("onnx", "ncnn"), required=True)
    parser.add_argument("--input-size", type=int, default=640)
    args = parser.parse_args(argv)
    if not args.weights.is_file():
        raise FileNotFoundError(args.weights)
    if args.input_size < 1:
        raise ValueError("input size must be positive")
    suffix = ".onnx" if args.format == "onnx" else "_ncnn_model"
    expected = (
        args.weights.with_suffix(suffix)
        if args.format == "onnx"
        else args.weights.with_name(args.weights.stem + suffix)
    )
    if expected.exists():
        raise FileExistsError(f"use a new weights filename; export already exists: {expected}")
    from ultralytics import YOLO
    from ultralytics.cfg import DEFAULT_CFG_DICT

    detector = YOLO(str(args.weights))
    if detector.task != "detect":
        raise ValueError("only detection models are supported")
    names = [detector.names[i] for i in range(len(detector.names))]
    # Older YOLO26 releases select the head with end2end; current releases use nms.
    # Use one-to-many consistently across formats, especially NCNN's fallback.
    head = {"end2end": False} if "end2end" in DEFAULT_CFG_DICT else {"nms": None}
    exported = Path(
        detector.export(
            format=args.format,
            imgsz=args.input_size,
            batch=1,
            dynamic=False,
            half=False,
            device="cpu",
            **head,
        )
    )
    if args.format == "onnx":
        import onnxruntime as ort

        session = ort.InferenceSession(str(exported), providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name
        output = session.get_outputs()[0]
        output_name = output.name
        layout = output_layout(tuple(output.shape), len(names))
    else:
        import ncnn
        import numpy as np

        exported = exported / "model.ncnn.param"
        with ncnn.Net() as net:
            if net.load_param(str(exported)) or net.load_model(str(exported.with_suffix(".bin"))):
                raise ValueError("NCNN could not load the export")
            input_name = net.input_names()[0]
            output_name = net.output_names()[0]
            with net.create_extractor() as extractor:
                # NCNN wraps the NumPy buffer. Keep it alive until the clone has copied it.
                tensor = np.zeros((3, args.input_size, args.input_size), dtype=np.float32)
                if extractor.input(input_name, ncnn.Mat(tensor).clone()):
                    raise ValueError("NCNN export smoke inference could not accept the input")
                code, output = extractor.extract(output_name)
                if code:
                    raise ValueError("NCNN export smoke inference failed")
                layout = output_layout(tuple(np.array(output).shape), len(names))
    print(write_manifest(exported, names, args.input_size, layout, input_name, output_name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
