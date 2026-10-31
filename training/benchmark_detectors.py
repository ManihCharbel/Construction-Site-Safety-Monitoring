"""Size and speed of each detector, for the report next to its scores (S1-5, S1-10).

For every detector: the parameters that run on each frame, GFLOPs at the node's input size,
the weights file size, and the inference time per frame on this machine's CPU (median over
the frames given, after a warm-up). A zero-shot YOLOE model gets our class names as text
prompts and has them fused into its head first, as an export for the node would; its prompt
encoders run only once, when the classes are set, so they are not counted per frame.

The time is the PyTorch inference step only, on a laptop or desktop CPU: it ranks the
detectors against each other but is not the Pi's time (S1-6 measures that with NCNN).

    python training/benchmark_detectors.py --frames data/video_check_all/frames \
        --model yolo26n_v1=weights/detector/yolo26n_v1/weights/best.pt \
        --model yolo26n_v2=weights/detector/yolo26n_v2/weights/best.pt \
        --model yolo26n_stock=weights/baselines/yolo26n.pt \
        --model yoloe26n_zeroshot=weights/baselines/yoloe-26n-seg.pt \
        --out data/results/benchmark/laptop_cpu.json
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from edge_camera.config import load_config  # noqa: E402
from training.video_check import detector  # noqa: E402

# run once when the classes are set, never per frame
SETUP_ONLY = ("savpe", "reprta")
WARM_UP = 3


def per_frame_params(model) -> int:
    params = model.named_parameters()
    return sum(p.numel() for n, p in params if not any(s in n for s in SETUP_ONLY))


def fuse_prompts(model) -> None:
    """Fold a YOLOE model's text prompts into its classification head (no-op otherwise)."""
    head = model.model.model[-1]
    if getattr(head, "is_fused", True) or not hasattr(model.model, "pe"):
        return
    model.model.eval()
    head.fuse(model.model.pe)


def measure(
    name: str, weights: Path, frames: list[str], imgsz: int, conf: float, rounds: int, threads: int
):
    import torch
    from ultralytics.utils.torch_utils import get_flops

    model, _ = detector(name, str(weights))
    fuse_prompts(model)
    model.predict(frames[:WARM_UP], imgsz=imgsz, conf=conf, verbose=False, device="cpu")
    torch.set_num_threads(threads)  # after the first predict, which resets it to every core
    times = [
        model.predict(f, imgsz=imgsz, conf=conf, verbose=False, device="cpu")[0].speed["inference"]
        for _ in range(rounds)
        for f in frames
    ]
    return {
        "weights": weights.as_posix(),
        "params_m": round(per_frame_params(model.model) / 1e6, 3),
        "gflops": round(get_flops(model.model, imgsz), 2),
        "file_mb": round(weights.stat().st_size / 1e6, 2),
        "cpu_ms_median": round(statistics.median(times), 1),
        "timed_frames": len(times),
        "threads": torch.get_num_threads(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Size and CPU speed of each detector")
    parser.add_argument(
        "--model", action="append", required=True, help="NAME=WEIGHTS, NAME as in video_check.py"
    )
    parser.add_argument("--frames", type=Path, required=True, help="folder of .jpg frames")
    parser.add_argument("--count", type=int, default=40, help="frames timed per round")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4, help="the Pi 5 has 4 cores")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    from ultralytics.utils.torch_utils import get_cpu_info

    cfg = load_config(args.config)["detector"]
    every = sorted(str(p) for p in args.frames.glob("*.jpg"))
    if not every:
        raise SystemExit(f"no .jpg frames in {args.frames}")
    frames = every[:: max(1, len(every) // args.count)][: args.count]
    models = {}
    for spec in args.model:
        name, _, weights = spec.partition("=")
        models[name] = measure(
            name,
            Path(weights),
            frames,
            cfg["input_size"],
            cfg["confidence"],
            args.rounds,
            args.threads,
        )
        print(name, models[name])
    record = {
        "cpu": get_cpu_info() or platform.processor(),
        "input_size": cfg["input_size"],
        "models": models,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
