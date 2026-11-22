"""Cut a clip into shots and classify each as fixed, slow_pan or moving (eval/docs/PROTOCOL.md,
Section 4.2, v1.1).

Frames are read at 5 per second, shrunk to 320 px wide and blurred. Between consecutive frames
the camera's motion is a similarity transform fitted to background feature flow with RANSAC
(phase correlation when the scene has too little texture), so moving machines and people do
not count as camera motion. A cut is a histogram correlation below `CUT_CORR`; fast motion is a
step that moves a frame corner by more than `MOVE_FRAC` of the width.

Each run between cuts and fast steps is split greedily into segments whose drift since their
start stays within `DRIFT_FRAC` of the width. Segments at least `min_fixed` long are `fixed`;
the rest of a run is `slow_pan` (the camera creeps: harmless for PPE, not for zones, frame
differencing or the homography). Fast-moving parts are `moving`. The result is checked by eye
on a contact sheet (`--sheet`).

    python -m eval.shots --video footage/x.mp4 --out data/system_eval/shots/x.json --sheet x.jpg
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

WIDTH = 320
CUT_CORR = 0.6
MOVE_FRAC = 0.005  # step shift above this share of the width: fast motion
DRIFT_FRAC = 0.01  # drift within a fixed segment stays within this share of the width
SHAKE_MAX_STEPS = (
    2  # protocol v1.2: up to this many isolated fast steps (0.4 s) are hand-held shake
)


@dataclass
class FrameStat:
    t: float
    shift_px: float  # full-resolution pixels a corner moved since the previous sampled frame
    hist_corr: float
    step: list[list[float]] = field(default_factory=list)  # 3x3 step transform, full-res px


def _prep(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (WIDTH, round(h * WIDTH / w)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return cv2.GaussianBlur(gray, (5, 5), 0)


def _hist(gray: np.ndarray) -> np.ndarray:
    h = cv2.calcHist([gray.astype(np.uint8)], [0], None, [64], [0, 256])
    return cv2.normalize(h, h).flatten()


def _camera_motion(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray | None, float]:
    pts = cv2.goodFeaturesToTrack(a.astype(np.uint8), 400, 0.01, 6)
    if pts is None or len(pts) < 20:
        return None, 0.0
    nxt, status, _ = cv2.calcOpticalFlowPyrLK(a.astype(np.uint8), b.astype(np.uint8), pts, None)
    good = status.ravel() == 1
    if good.sum() < 20:
        return None, 0.0
    m, inliers = cv2.estimateAffinePartial2D(
        pts[good], nxt[good], method=cv2.RANSAC, ransacReprojThreshold=0.5
    )
    if m is None:
        return None, 0.0
    return m, float(inliers.mean())


def _step_transform(
    prev: np.ndarray, g: np.ndarray, window: np.ndarray, scale: float
) -> np.ndarray:
    """3x3 camera transform between consecutive frames, in full-resolution pixels."""
    m, share = _camera_motion(prev, g)
    if m is None or share < 0.3:
        (dx, dy), _ = cv2.phaseCorrelate(prev, g, window)
        m = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]])
    m = m.copy()
    m[:, 2] *= scale
    return np.vstack([m, [0.0, 0.0, 1.0]])


def corner_shift(m: np.ndarray, size: tuple[int, int]) -> float:
    w, h = size
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64)
    moved = corners @ np.asarray(m)[:2, :2].T + np.asarray(m)[:2, 2]
    return float(np.max(np.linalg.norm(moved - corners, axis=1)))


def analyse(
    video: Path, rate: float = 5.0
) -> tuple[list[FrameStat], float, float, tuple[int, int]]:
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    size = (int(cap.get(3)), int(cap.get(4)))
    scale = size[0] / WIDTH
    step = max(1, round(fps / rate))
    stats: list[FrameStat] = []
    prev = prev_hist = window = None
    index = 0
    while True:
        if not cap.grab():
            break
        if index % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            g = _prep(frame)
            hist = _hist(g)
            if window is None:
                window = cv2.createHanningWindow(g.shape[::-1], cv2.CV_32F)
            if prev is None:
                stats.append(FrameStat(index / fps, 0.0, 1.0, np.eye(3).tolist()))
            else:
                corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
                t = _step_transform(prev, g, window, scale)
                stats.append(FrameStat(index / fps, corner_shift(t, size), corr, t.tolist()))
            prev, prev_hist = g, hist
        index += 1
    cap.release()
    return stats, fps, total / fps if fps else 0.0, size


def absorb_shake(
    stats: list[FrameStat], width: int, max_steps: int = SHAKE_MAX_STEPS
) -> list[FrameStat]:
    """Protocol v1.2: a run of at most `max_steps` fast steps between calm frames, with no cut,
    is hand-held shake, not a camera move; those steps are set to no motion so shake does not
    split a view. The view still drifts, so such a run is usually `slow_pan` (PPE types only)."""
    fast = [
        i > 0 and s.shift_px > MOVE_FRAC * width and s.hist_corr >= CUT_CORR
        for i, s in enumerate(stats)
    ]
    out = list(stats)
    i = 0
    while i < len(stats):
        if not fast[i]:
            i += 1
            continue
        j = i
        while j < len(stats) and fast[j]:
            j += 1
        if j - i <= max_steps and i > 0 and j < len(stats):
            for k in range(i, j):
                out[k] = FrameStat(stats[k].t, 0.0, stats[k].hist_corr, np.eye(3).tolist())
        i = j
    return out


def segment(
    stats: list[FrameStat], duration: float, size: tuple[int, int], min_fixed: float = 10.0
) -> list[dict]:
    """Shots with `view` in {fixed, slow_pan, moving}; see the module docstring."""
    if not stats:
        return []
    w = size[0]

    def t_of(i: int) -> float:
        return stats[i].t if i < len(stats) else duration

    # Runs of calm frames: a cut starts a new run at the cut frame; a fast step is moving.
    runs: list[tuple[int, int]] = []
    start = 0
    for i in range(1, len(stats)):
        fast = stats[i].shift_px > MOVE_FRAC * w
        cut = stats[i].hist_corr < CUT_CORR
        if fast or cut:
            if i > start:
                runs.append((start, i))
            start = i + 1 if fast else i
    if start < len(stats):
        runs.append((start, len(stats)))

    pieces: list[tuple[float, float, str]] = []
    covered = 0.0
    for a, b in runs:
        if t_of(a) > covered + 1e-6:
            pieces.append((covered, t_of(a), "moving"))
        segs, seg_start, cum = [], a, np.eye(3)
        for i in range(a + 1, b):
            cum = np.array(stats[i].step) @ cum
            if corner_shift(cum, size) > DRIFT_FRAC * w:
                segs.append((seg_start, i))
                seg_start, cum = i, np.eye(3)
        segs.append((seg_start, b))
        if len(segs) == 1:
            pieces.append((t_of(a), t_of(b), "fixed"))
        else:
            slow_from = None
            for s0, s1 in segs:
                if t_of(s1) - t_of(s0) >= min_fixed:
                    if slow_from is not None:
                        pieces.append((t_of(slow_from), t_of(s0), "slow_pan"))
                        slow_from = None
                    pieces.append((t_of(s0), t_of(s1), "fixed"))
                elif slow_from is None:
                    slow_from = s0
            if slow_from is not None:
                pieces.append((t_of(slow_from), t_of(b), "slow_pan"))
        covered = t_of(b)
    if duration > covered + 1e-6:
        pieces.append((covered, duration, "moving"))
    shots = []
    for k, (s0, s1, view) in enumerate(p for p in pieces if p[1] - p[0] > 1e-6):
        shots.append(
            {
                "id": f"s{k + 1}",
                "start": round(s0, 3),
                "end": round(s1, 3),
                "view": view,
                "fixed_view": view == "fixed" and s1 - s0 >= min_fixed,
            }
        )
    return shots


def contact_sheet(
    video: Path, shots: list[dict], out: Path, every: float = 2.0, cols: int = 8
) -> None:
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    tiles = []
    t = 0.0
    while t < duration and len(tiles) < 96:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, frame = cap.read()
        if not ok:
            break
        tile = cv2.resize(frame, (240, round(frame.shape[0] * 240 / frame.shape[1])))
        shot = next((s for s in shots if s["start"] <= t < s["end"]), None)
        tag = {"fixed": "F", "slow_pan": "P", "moving": "M"}[shot["view"]] if shot else "-"
        cv2.rectangle(tile, (0, 0), (150, 18), (0, 0, 0), -1)
        label = f"{t:.0f}s {shot['id'] if shot else '-'} {tag}"
        cv2.putText(tile, label, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        tiles.append(tile)
        t += every
    cap.release()
    if not tiles:
        return
    h = max(x.shape[0] for x in tiles)
    tiles = [cv2.copyMakeBorder(x, 0, h - x.shape[0], 0, 0, cv2.BORDER_CONSTANT) for x in tiles]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sheet", type=Path)
    parser.add_argument("--every", type=float, default=2.0)
    parser.add_argument("--min-fixed", type=float, default=10.0)
    parser.add_argument("--shake", action="store_true", help="protocol v1.2 shake tolerance")
    args = parser.parse_args(argv)
    stats, fps, duration, size = analyse(args.video)
    calm = absorb_shake(stats, size[0]) if args.shake else stats
    shots = segment(calm, duration, size, args.min_fixed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "video": str(args.video),
        "fps": fps,
        "duration": duration,
        "size": list(size),
        "shots": shots,
        "stats": [asdict(s) for s in stats],
    }
    args.out.write_text(json.dumps(record), encoding="utf-8")
    if args.sheet:
        contact_sheet(args.video, shots, args.sheet, args.every)
    secs = {
        v: sum(s["end"] - s["start"] for s in shots if s["view"] == v)
        for v in ("fixed", "slow_pan", "moving")
    }
    print(
        f"{args.video.name}: {len(shots)} shots; fixed {secs['fixed']:.1f} s, slow_pan "
        f"{secs['slow_pan']:.1f} s, moving {secs['moving']:.1f} s of {duration:.1f} s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
