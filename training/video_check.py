"""Check the detectors by eye on the tune clips (S1-5, S1-10).

Takes one frame every few seconds from each `tune` clip in eval/footage_index.csv (never a
`heldout` one), runs the fine-tuned detector and the two baselines (stock COCO YOLO26n,
YOLOE-26n with our class names as text prompts) on the same frames at the node's input size and
confidence, and writes one set per detector in the layout spot_check.py reads. The sets are
named A, B, C in a shuffled order so the reviewer does not know which detector drew which
boxes; key.json says which is which and is opened only after every sheet is filled in.

The CS_Detection test split gives the machine numbers but labels no people, so this is also
the S1-5 person check: with `--only person` only person boxes are drawn, and the fine-tuned
model must miss no more people than stock YOLO26n.

With `--model NAME=WEIGHTS` (repeatable) the sets are drawn for exactly those detectors instead
of the three above, and `--frames` reuses frames already taken, so a new detector is reviewed on
the same frames as the earlier ones. A NAME the script knows (`yolo26n_stock`,
`yoloe26n_zeroshot`) keeps its class mapping; any other is a model trained on our classes.

Runs on a laptop (needs `ultralytics`; CPU is enough):

    python training/video_check.py --tuned best.pt --only person --out data/video_check
    python training/spot_check.py sample --set data/video_check/sets/A \
        --out data/video_check/review/A
    python training/spot_check.py score --sheet data/video_check/review/A/spot_check.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import sys
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from edge_camera.config import load_config  # noqa: E402
from training.evaluate_detector import load_model, prediction_names  # noqa: E402

INDEX = ROOT / "eval" / "footage_index.csv"
CLASSES = ROOT / "training" / "configs" / "training_set.yaml"
EVAL_CONFIGS = ROOT / "training" / "configs" / "eval"
BATCH = 16


def tune_clips(rows: list[dict]) -> list[dict]:
    """The clips this check may look at: `tune` only, each with its licence recorded."""
    clips = [r for r in rows if r["use"].strip() == "tune"]
    missing = [r["id"] for r in clips if not r["licence"].strip()]
    if missing:
        raise SystemExit(f"no licence recorded for {', '.join(missing)} (CONTRIBUTING.md)")
    return clips


def frame_numbers(total: int, fps: float, every: float, cap: int) -> list[int]:
    """One frame every `every` seconds, spaced wider on a long clip so it gives at most `cap`.
    Neighbouring frames are near copies, so taking more would only repeat the same scene.
    Starts half a step in, past any fade-in."""
    step = max(round(every * fps), math.ceil(total / cap), 1)
    return list(range(step // 2, total, step))[:cap]


def keep_only(model_names: list[str | None], only: list[str]) -> list[str | None]:
    """Drop every class not in `only` (all are kept when it is empty)."""
    return [n if not only or n in only else None for n in model_names]


def parse_models(specs: list[str]) -> dict[str, str]:
    """`NAME=WEIGHTS` pairs from --model, in the order given."""
    models: dict[str, str] = {}
    for spec in specs:
        name, sep, weights = spec.partition("=")
        if not sep or not name or not weights:
            raise SystemExit(f"--model {spec!r}: expected NAME=WEIGHTS")
        if name in models:
            raise SystemExit(f"--model {name} given twice")
        models[name] = weights
    return models


def blind(detectors: list[str], seed: int | None) -> dict[str, str]:
    """Letter -> detector, in a shuffled order."""
    order = list(detectors)
    random.Random(seed).shuffle(order)
    return {chr(ord("A") + i): name for i, name in enumerate(order)}


def extract(video: Path, clip_id: str, out: Path, every: float, cap: int) -> list[Path]:
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise SystemExit(f"cannot open {video}")
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    for n in frame_numbers(total, fps, every, cap):
        capture.set(cv2.CAP_PROP_POS_FRAMES, n)
        ok, img = capture.read()
        if not ok:
            continue
        path = out / f"{clip_id}__f{n:06d}.jpg"
        cv2.imwrite(str(path), img)
        frames.append(path)
    capture.release()
    return frames


def detector(name: str, weights: str) -> tuple[object, list[str | None]]:
    """The model and our class name for each of its class ids (None: dropped)."""
    if name == "yoloe26n_zeroshot":
        ecfg = yaml.safe_load((EVAL_CONFIGS / "cs_detection.yaml").read_text(encoding="utf-8"))
        prompts = {c: c.replace("_", " ") for c in ecfg["model_classes"]} | ecfg["prompts"]
        model, raw = load_model(weights, True, prompts)
        return model, prediction_names(raw, None, set())[0]
    model, raw = load_model(weights, False, {})
    rename = None
    if name == "yolo26n_stock":
        rename = yaml.safe_load((EVAL_CONFIGS / "coco_to_ours.yaml").read_text(encoding="utf-8"))
    return model, prediction_names(raw, rename, set())[0]


def write_set(
    model,
    model_names: list[str | None],
    ours: list[str],
    frames: list[Path],
    conf: float,
    imgsz: int,
    dest: Path,
) -> int:
    images, labels = dest / "video" / "images", dest / "video" / "labels"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    (dest / "data.yaml").write_text(yaml.safe_dump({"names": ours}, sort_keys=False))
    boxes = 0
    for start in range(0, len(frames), BATCH):
        chunk = frames[start : start + BATCH]
        results = model.predict([str(p) for p in chunk], conf=conf, imgsz=imgsz, verbose=False)
        for path, res in zip(chunk, results, strict=True):
            shutil.copy(path, images / path.name)
            lines = [
                f"{ours.index(model_names[int(c)])} " + " ".join(f"{v:.6f}" for v in xywh)
                for c, xywh in zip(res.boxes.cls.tolist(), res.boxes.xywhn.tolist(), strict=True)
                if model_names[int(c)]
            ]
            boxes += len(lines)
            (labels / f"{path.stem}.txt").write_text("".join(f"{x}\n" for x in lines))
    return boxes


def extract_all(args: argparse.Namespace) -> list[Path]:
    with args.index.open(encoding="utf-8") as f:
        clips = tune_clips(list(csv.DictReader(f)))
    if not clips:
        raise SystemExit(f"no tune clips in {args.index}")
    frames_dir = args.out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for clip in clips:
        got = extract(
            args.footage / clip["drive_path"],
            clip["id"],
            frames_dir,
            args.every,
            args.max_per_clip,
        )
        print(f"{clip['id']}: {len(got)} frames")
        frames += got
    return frames


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Draw detectors on the tune clips")
    parser.add_argument("--tuned", help="fine-tuned YOLO26n weights (.pt)")
    parser.add_argument("--stock", default="yolo26n.pt", help="stock COCO YOLO26n weights")
    parser.add_argument("--zero-shot", default="yoloe-26n-seg.pt", help="YOLOE-26n weights")
    parser.add_argument(
        "--model",
        action="append",
        default=[],
        help="NAME=WEIGHTS, repeatable; draws these detectors instead of the three above",
    )
    parser.add_argument("--frames", type=Path, help="reuse the frames in this folder")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--index", type=Path, default=INDEX)
    parser.add_argument(
        "--footage", type=Path, default=ROOT, help="local folder laid out like the Drive folder"
    )
    parser.add_argument("--every", type=float, default=2.0, help="seconds between frames")
    parser.add_argument("--max-per-clip", type=int, default=40)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument("--only", nargs="+", default=[], help="draw only these classes")
    parser.add_argument("--seed", type=int, help="letter order; random when left out")
    args = parser.parse_args(argv)
    if not args.model and not args.tuned:
        raise SystemExit("give --tuned, or the detectors to draw with --model")

    key_file = args.out / "key.json"
    if key_file.exists():
        raise SystemExit(f"{key_file} exists; its sheets would no longer match the letters")
    cfg = load_config(args.config)["detector"]
    ours = yaml.safe_load(CLASSES.read_text(encoding="utf-8"))["names"]
    unknown = set(args.only) - set(ours)
    if unknown:
        raise SystemExit(f"--only: unknown classes {sorted(unknown)}; ours are {ours}")

    if args.frames:
        frames = sorted(args.frames.glob("*.jpg"))
        if not frames:
            raise SystemExit(f"no .jpg frames in {args.frames}")
    else:
        frames = extract_all(args)

    weights = parse_models(args.model) or {
        "yolo26n_tuned": args.tuned,
        "yolo26n_stock": args.stock,
        "yoloe26n_zeroshot": args.zero_shot,
    }
    key = blind(list(weights), args.seed)
    for letter, name in key.items():
        model, model_names = detector(name, weights[name])
        model_names = keep_only(model_names, args.only)
        dest = args.out / "sets" / letter
        shutil.rmtree(dest, ignore_errors=True)
        boxes = write_set(
            model, model_names, ours, frames, cfg["confidence"], cfg["input_size"], dest
        )
        print(f"set {letter}: {boxes} boxes on {len(frames)} frames")
    record = key | {"weights": weights, "only": args.only, "frames": len(frames)}
    key_file.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"\nkey in {key_file}; open it only after every sheet is filled in")
    for letter in key:
        print(
            f"python training/spot_check.py sample --set {args.out / 'sets' / letter} "
            f"--out {args.out / 'review' / letter}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
