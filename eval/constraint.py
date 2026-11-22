"""CPU constraint (eval/docs/PROTOCOL.md, Section 10): per-stage timing on 4 pinned CPUs, a
Pi 5 estimate, and a virtual-clock replay of the proposed system at the rate it can reach.

    python -m eval.constraint time --cpus 4 5 6 7 --ppe chd --out timing_e4.json
    python -m eval.constraint time --cpus 4 5 6 7 --ppe chd --full-frame yoloe26s_zs --out ...
    python -m eval.constraint replay --timing data/system_eval/timing_e4.json --set test ...

The Pi 5 estimate multiplies every stage by r = 67 ms / (this machine's NCNN inference time for
stock YOLO26n at 640 px), 67 ms being the published Pi 5 CPU figure the repo plans with. It is
an estimate: no Pi was available.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1] if ROOT.parent.name == ".worktrees" else ROOT
DATA = REPO / "data" / "system_eval"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _pin(cpus: list[int]) -> None:
    import psutil

    psutil.Process().cpu_affinity(cpus)


def _summary(values: list[float]) -> dict[str, float]:
    v = sorted(values)

    def q(p: float) -> float:
        return v[min(len(v) - 1, max(0, int(np.ceil(p / 100 * len(v))) - 1))]

    return {
        "n": len(v),
        "median_ms": statistics.median(v),
        "p95_ms": q(95),
        "p99_ms": q(99),
        "mean_ms": statistics.fmean(v),
    }


def _frames(limit: int) -> list[np.ndarray]:
    import cv2

    paths = sorted(DATA.glob("frames/*/*.jpg"))
    step = max(1, len(paths) // limit)
    return [cv2.imread(str(p)) for p in paths[::step][:limit]]


def stock_ncnn(threads: int) -> Any:
    """Stock COCO YOLO26n exported to NCNN (exported once with Ultralytics)."""
    import ncnn

    folder = DATA / "models" / "yolo26n_ncnn_model"
    if not folder.exists():
        from ultralytics import YOLO

        out = Path(
            YOLO(str(REPO / "weights/baselines/yolo26n.pt")).export(format="ncnn", imgsz=640)
        )
        out.rename(folder)
    net = ncnn.Net()
    net.opt.use_vulkan_compute = False
    net.opt.num_threads = threads
    net.load_param(str(folder / "model.ncnn.param"))
    net.load_model(str(folder / "model.ncnn.bin"))
    return net


def time_stages(
    cpus: list[int],
    threads: int,
    ppe_name: str,
    n_frames: int,
    warmup: int = 10,
    full_frame: tuple[str, ...] = (),
    input_size: int = 640,
) -> dict:
    """Per-stage times. `full_frame` models (baselines without the cascade) are timed once per
    frame at 640 px in the same run, so they compare with the detector and crops directly.
    `input_size` picks the detector export of that size (`yoloe26n_v2_<size>` unless 640)."""
    import ncnn

    from edge_camera.activity import MachineActivity
    from edge_camera.config import load_config
    from edge_camera.detector import ExportedDetector, letterbox
    from edge_camera.ppe_model import PPEModel

    _pin(cpus)
    cfg = load_config(ROOT / "configs" / "default.yaml")
    frames = _frames(n_frames)
    det_cfg = dict(cfg["detector"], threads=threads, input_size=input_size)
    stem = "yoloe26n_v2" if input_size == 640 else f"yoloe26n_v2_{input_size}"
    det_ncnn = REPO / f"weights/detector/export/{stem}_ncnn_model/model.ncnn.param"
    det_onnx = REPO / f"weights/detector/export/{stem}.onnx"
    results: dict[str, Any] = {
        "cpus": cpus,
        "threads": threads,
        "frames": len(frames),
        "detector_input_size": input_size,
    }

    # Stock YOLO26n, NCNN inference only (the figure the Pi estimate is anchored to).
    net = stock_ncnn(threads)
    times = []
    for i, f in enumerate(frames[: max(warmup + 50, len(frames) // 2)]):
        tensor = letterbox(f, 640)[0]
        t0 = time.perf_counter()
        with net.create_extractor() as ex:
            ex.input("in0", ncnn.Mat(tensor).clone())
            ex.extract("out0")
        if i >= warmup:
            times.append((time.perf_counter() - t0) * 1000)
    results["stock_yolo26n_ncnn_inference"] = _summary(times)

    for name, model in (("detector_ncnn", det_ncnn), ("detector_onnx", det_onnx)):
        detector = ExportedDetector(model, det_cfg)
        times = []
        for i, f in enumerate(frames):
            t0 = time.perf_counter()
            detector.detect(f, i)
            if i >= warmup:
                times.append((time.perf_counter() - t0) * 1000)
        results[name] = _summary(times)

    ppe = PPEModel(DATA / "models" / f"{ppe_name}.onnx", threads=threads)
    rng = np.random.default_rng(0)
    for k in range(1, 9):
        times = []
        for i, f in enumerate(frames[: warmup + 40]):
            h, w = f.shape[:2]
            crops = []
            for _ in range(k):
                ch, cw = int(rng.integers(120, min(480, h))), int(rng.integers(60, min(240, w)))
                y, x = int(rng.integers(0, h - ch)), int(rng.integers(0, w - cw))
                crops.append(f[y : y + ch, x : x + cw])
            t0 = time.perf_counter()
            ppe.detect(crops, cfg["ppe"]["crop_size"])
            if i >= warmup:
                times.append((time.perf_counter() - t0) * 1000)
        results[f"ppe_batch_{k}"] = _summary(times)

    for name in full_frame:
        model = PPEModel(DATA / "models" / f"{name}.onnx", threads=threads)
        times = []
        for i, f in enumerate(frames):
            t0 = time.perf_counter()
            model.detect([f], 640)
            if i >= warmup:
                times.append((time.perf_counter() - t0) * 1000)
        results[f"full_frame_{name}"] = _summary(times)

    # Frame differencing needs consecutive frames of one camera, so it is timed clip by clip
    # (frames 0.2 s apart on the virtual clock, so the history fills a whole window), only on
    # frames with at least one machine, where the stage does work.
    import cv2

    geo = cfg["geometry"]
    detector = ExportedDetector(det_onnx, det_cfg)
    times, seen = [], 0
    for folder in sorted(p for p in (DATA / "frames").iterdir() if p.is_dir()):
        activity = MachineActivity(
            geo["activity_window_seconds"],
            geo["activity_min_change"],
            geo["activity_min_visible_fraction"],
        )
        for i, path in enumerate(sorted(folder.glob("*.jpg"))[:40]):
            f = cv2.imread(str(path))
            dets = detector.detect(f, i)
            t0 = time.perf_counter()
            activity.update(f, i * 0.2, dets)
            elapsed = (time.perf_counter() - t0) * 1000
            if any(not d.is_person for d in dets):
                seen += 1
                if seen > warmup:
                    times.append(elapsed)
        if len(times) >= 100:
            break
    results["activity"] = _summary(times) if times else None
    ratio = 67.0 / results["stock_yolo26n_ncnn_inference"]["median_ms"]
    results["pi5_ratio"] = ratio
    results["ppe_model"] = ppe_name
    return results


def frame_ms(
    timing: dict, passed: int, scale: float = 1.0, detector: str = "detector_ncnn"
) -> float:
    """Median processing time of one frame with `passed` people sent to PPE."""
    ms = timing[detector]["median_ms"]
    if passed:
        ms += timing[f"ppe_batch_{min(passed, 8)}"]["median_ms"]
    if timing.get("activity"):
        ms += timing["activity"]["median_ms"]
    ms += 2.0  # gate, rule, checks, vote and rules: under 2 ms in replay timing
    return ms * scale


def virtual_clock(
    cache: list[dict], timing: dict, scale: float, max_gap: float = 1.0
) -> tuple[set[int], float]:
    """Frames a live node would process: after each frame it takes the next frame available
    once it is done (frames in between are dropped). The cache is already the node's 5 fps
    sampling, so the cap is that sampling; a second cap here would drop frames whose sampled
    gap is a little under 0.2 s (24 fps sources). The rate is over the footage the cache
    covers: gaps over `max_gap` (between scored shots) are not footage."""
    kept: set[int] = set()
    ready = -1e9
    records = sorted(cache, key=lambda r: r["t"])
    for rec in records:
        if rec["t"] + 1e-9 < ready:
            continue
        kept.add(rec["frame"])
        ready = rec["t"] + frame_ms(timing, len(rec["passed"]), scale) / 1000
    gaps = [b["t"] - a["t"] for a, b in zip(records, records[1:], strict=False)]
    inside = [g for g in gaps if g <= max_gap]
    step = statistics.median(inside) if inside else 0.0
    covered = sum(inside) + step * (len(gaps) - len(inside) + 1) if records else 0.0
    return kept, (len(kept) / covered if covered else 0.0)


def cmd_time(args: argparse.Namespace) -> None:
    result = time_stages(
        args.cpus,
        args.threads,
        args.ppe,
        args.frames,
        full_frame=tuple(args.full_frame),
        input_size=args.input_size,
    )
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                k: (v["median_ms"] if isinstance(v, dict) and "median_ms" in v else v)
                for k, v in result.items()
            },
            indent=1,
        )
    )


def cmd_replay(args: argparse.Namespace) -> None:
    import yaml

    from edge_camera.config import load_config
    from eval.run_system import clips_of
    from eval.stages import SystemSpec, load_cache, replay, write_run
    from eval.truth import load

    cfg = load_config(ROOT / "configs" / "default.yaml")
    timing = json.loads(args.timing.read_text(encoding="utf-8"))
    spec_cfg = yaml.safe_load(args.systems.read_text(encoding="utf-8"))["systems"][args.system]
    for label, scale in (("laptop", 1.0), ("pi5_estimate", timing["pi5_ratio"])):
        spec = SystemSpec(name=f"{args.system}_cpu_{label}", **spec_cfg)
        per_clip, rates = {}, {}
        for clip in clips_of(args.set):
            folder = f"{args.set}_{args.tag}" if args.tag else args.set
            path = DATA / "cache" / folder / f"{clip}.jsonl.gz"
            if not path.exists():
                continue
            cache = load_cache(path)
            kept, fps = virtual_clock(cache, timing, scale)
            truth = load(DATA / "truth" / f"{clip}.json")
            per_clip[clip] = replay(
                cache, truth, spec, cfg, clip.replace("_", "-").lower()[:60], keep_frames=kept
            )
            rates[clip] = fps
        write_run(
            args.out / spec.name,
            spec,
            per_clip,
            {"set": args.set, "achieved_fps": rates, "scale": scale},
        )
        print(spec.name, {k: round(v, 2) for k, v in rates.items()})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("time")
    t.add_argument("--cpus", type=int, nargs="+", required=True)
    t.add_argument("--threads", type=int, default=4)
    t.add_argument("--ppe", required=True)
    t.add_argument("--frames", type=int, default=320)
    t.add_argument("--full-frame", nargs="*", default=[], help="full-frame models to time too")
    t.add_argument("--input-size", type=int, default=640, help="detector export size to time")
    t.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("replay")
    r.add_argument("--timing", type=Path, required=True)
    r.add_argument("--set", required=True)
    r.add_argument("--systems", type=Path, required=True)
    r.add_argument("--system", default="S")
    r.add_argument("--tag", default="", help="cache tag of the system (S2: s2)")
    r.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    {"time": cmd_time, "replay": cmd_replay}[args.cmd](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
