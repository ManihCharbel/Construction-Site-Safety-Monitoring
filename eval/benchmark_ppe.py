"""S0-8: time each PPE candidate on a laptop CPU as the node runs it: one batch of 8 crops at
256 px (quality_gate.max_crops_per_frame, ppe.crop_size), in ONNX Runtime.

Each candidate is exported to a static ONNX file next to its weights (git-ignored, rule 1) and
timed over random batches after a warm-up; the median per batch is reported. The model's own
work is timed, not cropping or decoding. A laptop time ranks the candidates; the Pi's time is
S1-8.

    python eval/benchmark_ppe.py --out data/results/ppe/laptop_cpu.json
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from edge_camera.config import load_config  # noqa: E402

WARM_UP = 5


def measure(weights: Path, size: int, batch: int, rounds: int, threads: int) -> dict[str, Any]:
    import onnxruntime as ort
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops

    model = YOLO(str(weights))
    params = sum(p.numel() for p in model.model.parameters())
    gflops = get_flops(model.model, size)
    exported = model.export(
        format="onnx", imgsz=size, batch=batch, dynamic=False, half=False, device="cpu"
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    session = ort.InferenceSession(
        exported, sess_options=options, providers=["CPUExecutionProvider"]
    )
    name = session.get_inputs()[0].name
    rng = np.random.default_rng(0)
    times = []
    for i in range(WARM_UP + rounds):
        crops = rng.random((batch, 3, size, size), dtype=np.float32)
        start = time.perf_counter()
        session.run(None, {name: crops})
        if i >= WARM_UP:
            times.append((time.perf_counter() - start) * 1000)
    return {
        "params_m": round(params / 1e6, 2),
        "gflops_per_crop": round(gflops, 2),
        "classes": len(model.names),
        "onnx_mb": round(Path(exported).stat().st_size / 1e6, 1),
        "ms_per_batch_median": round(statistics.median(times), 1),
        "ms_per_batch_p90": round(sorted(times)[int(0.9 * len(times)) - 1], 1),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--candidates", type=Path, default=ROOT / "eval/ppe_candidates.yaml")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument("--weights-root", type=Path, default=ROOT, help="folder holding weights/")
    parser.add_argument("--only", nargs="*", help="time only these candidates")
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--threads", type=int, default=4, help="the Pi 5 has 4 cores")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    from ultralytics.utils.torch_utils import get_cpu_info

    cfg = load_config(args.config)
    size, batch = cfg["ppe"]["crop_size"], cfg["quality_gate"]["max_crops_per_frame"]
    candidates = yaml.safe_load(args.candidates.read_text(encoding="utf-8"))["candidates"]
    result = {
        "cpu": get_cpu_info() or platform.processor(),
        "runtime": "ONNX Runtime, CPU",
        "threads": args.threads,
        "input": size,
        "batch": batch,
        "models": {},
    }
    for name, c in candidates.items():
        if args.only and name not in args.only:
            continue
        timing = measure(args.weights_root / c["weights"], size, batch, args.rounds, args.threads)
        result["models"][name] = {"licence": c["licence"], **timing}
        print(name, result["models"][name], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
