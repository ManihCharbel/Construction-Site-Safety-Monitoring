"""Oracle runs (eval/docs/PROTOCOL.md, Section 9): the proposed system with one stage replaced
by the truth, to measure what that stage costs.

- O1 true people: the detector's person boxes are replaced by the labelled ones (interpolated
  between truth samples); machines still come from the detector. Needs a new model cache,
  because the PPE crops change.
- O2 true PPE: the PPE model and rule are replaced by the labelled helmet and vest states.
- O3 true activity: frame differencing is replaced by the labelled active or parked state.

    python -m eval.oracles cache --set test --ppe chd
    python -m eval.oracles replay --set test --systems eval/configs/systems.yaml --out runs/test
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1] if ROOT.parent.name == ".worktrees" else ROOT
DATA = REPO / "data" / "system_eval"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from edge_camera.schema import Box, Detection, PPEResult, PPEState  # noqa: E402
from eval.truth import ClipTruth  # noqa: E402


def _lerp(a: Box, b: Box, w: float) -> Box:
    return Box(*(x + w * (y - x) for x, y in zip(a.as_list(), b.as_list(), strict=True)))


def people_at(
    truth: ClipTruth, t: float, max_gap: float = 2.0, snap: float = 0.6
) -> list[tuple[Any, Box]]:
    """Labelled people at time t: a token's box interpolated between its two samples around t
    (at most `max_gap` apart), or its nearest sample within `snap` seconds."""
    shot = next((s for s in truth.shots.values() if s.start <= t <= s.end), None)
    if shot is None:
        return []
    samples = [s for s in truth.samples if s.shot == shot.id]
    by_token: dict[str, list[tuple[float, Any]]] = {}
    for s in samples:
        for p in s.people:
            by_token.setdefault(p.token, []).append((s.t, p))
    out = []
    for seq in by_token.values():
        before = [x for x in seq if x[0] <= t]
        after = [x for x in seq if x[0] >= t]
        if before and after:
            (t0, p0), (t1, p1) = before[-1], after[0]
            if t1 - t0 <= max_gap:
                w = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
                out.append((p0 if t - t0 <= t1 - t else p1, _lerp(p0.box, p1.box, w)))
                continue
        nearest = min(seq, key=lambda x: abs(x[0] - t))
        if abs(nearest[0] - t) <= snap:
            out.append((nearest[1], nearest[1].box))
    return out


def machines_at(truth: ClipTruth, t: float, snap: float = 0.6) -> list[tuple[Any, Box]]:
    shot = next((s for s in truth.shots.values() if s.start <= t <= s.end), None)
    if shot is None:
        return []
    near = [s for s in truth.samples if s.shot == shot.id and abs(s.t - t) <= snap]
    if not near:
        return []
    s = min(near, key=lambda x: abs(x.t - t))
    return [(m, m.box) for m in s.machines]


class OracleDetector:
    """The detector's machines plus the labelled people (confidence 1)."""

    def __init__(self, base: Any, truth: ClipTruth) -> None:
        self.base, self.truth = base, truth

    def detect(self, frame, frame_index: int) -> list[Detection]:
        t = frame_index / self.truth.fps
        machines = [d for d in self.base.detect(frame, frame_index) if not d.is_person]
        people = [Detection(frame_index, "person", box, 1.0) for _, box in people_at(self.truth, t)]
        return machines + people


def ppe_oracle(truth: ClipTruth):
    def judge(t: float, people: list[Detection]) -> list[PPEResult]:
        labelled = people_at(truth, t)
        out = []
        for d in people:
            best = max(labelled, key=lambda x: x[1].iou(d.box), default=None)
            if best is None or best[1].iou(d.box) < 0.5:
                out.append(PPEResult(d, PPEState.CANT_TELL, PPEState.CANT_TELL))
            else:
                p = best[0]
                out.append(PPEResult(d, PPEState(p.helmet), PPEState(p.vest)))
        return out

    return judge


def activity_oracle(truth: ClipTruth):
    def active(t: float, dets: list[Detection]) -> list[Detection]:
        labelled = machines_at(truth, t)
        out = []
        for d in dets:
            if d.is_person:
                continue
            best = max(labelled, key=lambda x: x[1].iou(d.box), default=None)
            if best is not None and best[1].iou(d.box) >= 0.3 and best[0].activity == "active":
                out.append(d)
        return out

    return active


def cmd_cache(args: argparse.Namespace) -> None:
    from edge_camera.config import load_config
    from edge_camera.detector import ExportedDetector
    from edge_camera.ppe_model import PPEModel
    from eval.run_system import clips_of
    from eval.stages import build_cache
    from eval.truth import load

    cfg = load_config(ROOT / "configs" / "default.yaml")
    base = ExportedDetector(
        REPO / "weights/detector/export/yoloe26n_v2.onnx", dict(cfg["detector"])
    )
    ppe = {args.ppe: PPEModel(DATA / "models" / f"{args.ppe}.onnx")}
    for clip, info in clips_of(args.set).items():
        out = DATA / "cache" / f"{args.set}_oracle_people" / f"{clip}.jsonl.gz"
        if out.exists():
            continue
        truth = load(DATA / "truth" / f"{clip}.json")
        build_cache(REPO / info["video"], truth, cfg, OracleDetector(base, truth), ppe, {}, out)
        print(clip, "oracle-people cache", flush=True)


def cmd_replay(args: argparse.Namespace) -> None:
    import yaml

    from edge_camera.config import load_config
    from eval.run_system import clips_of
    from eval.stages import SystemSpec, load_cache, replay, write_run
    from eval.truth import load

    cfg = load_config(ROOT / "configs" / "default.yaml")
    spec_cfg = yaml.safe_load(args.systems.read_text(encoding="utf-8"))["systems"]["S"]
    runs = {
        "S_oracle_people": ("oracle_people", {}),
        "S_oracle_ppe": ("", {"ppe": True}),
        "S_oracle_activity": ("", {"activity": True}),
    }
    for name, (tag, hooks) in runs.items():
        spec = SystemSpec(name=name, **spec_cfg)
        per_clip = {}
        for clip in clips_of(args.set):
            folder = f"{args.set}_{tag}" if tag else args.set
            path = DATA / "cache" / folder / f"{clip}.jsonl.gz"
            if not path.exists():
                continue
            truth = load(DATA / "truth" / f"{clip}.json")
            per_clip[clip] = replay(
                load_cache(path),
                truth,
                spec,
                cfg,
                clip.replace("_", "-").lower()[:60],
                ppe_override=ppe_oracle(truth) if hooks.get("ppe") else None,
                active_override=activity_oracle(truth) if hooks.get("activity") else None,
            )
        write_run(args.out / name, spec, per_clip, {"set": args.set, "oracle": name})
        print(name, "replayed", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cache")
    c.add_argument("--set", required=True)
    c.add_argument("--ppe", required=True)
    r = sub.add_parser("replay")
    r.add_argument("--set", required=True)
    r.add_argument("--systems", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    {"cache": cmd_cache, "replay": cmd_replay}[args.cmd](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
