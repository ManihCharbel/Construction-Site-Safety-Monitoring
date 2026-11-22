"""Run systems on a set of clips: build model caches, replay systems, run tuning grids.

    python -m eval.run_system cache --set dev
    python -m eval.run_system augment --set dev --ppe chd
    python -m eval.run_system replay --set dev --systems systems.yaml --out runs/dev
    python -m eval.run_system grid --set dev --kind S

Clip sets come from eval/configs/clips.yaml (clip id -> video path, set, site); truth files
from data/system_eval/truth. Every action appends to data/system_eval/run_log.jsonl.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1] if ROOT.parent.name == ".worktrees" else ROOT
DATA = REPO / "data" / "system_eval"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from edge_camera.config import load_config  # noqa: E402
from eval.harness import append_run_log, git_commit, load_protocol, sha256  # noqa: E402
from eval.stages import (  # noqa: E402
    SystemSpec,
    augment_cache,
    build_cache,
    load_cache,
    replay,
    write_run,
)
from eval.truth import load  # noqa: E402

CLIPS = ROOT / "eval" / "configs" / "clips.yaml"
CONFIG = ROOT / "configs" / "default.yaml"


def clips_of(set_name: str) -> dict[str, dict]:
    clips = yaml.safe_load(CLIPS.read_text(encoding="utf-8"))["clips"]
    return {k: v for k, v in clips.items() if v["set"] == set_name}


def cache_path(set_name: str, clip: str) -> Path:
    return DATA / "cache" / set_name / f"{clip}.jsonl.gz"


def cmd_cache(args: argparse.Namespace) -> None:
    from edge_camera.detector import ExportedDetector
    from edge_camera.ppe_model import PPEModel

    cfg = load_config(CONFIG)
    # A variant system (S2) is cached with its own detector input size and gate minimum; its
    # replays set the same gate minimum, so the cached gate decisions stay valid.
    if args.input_size:
        cfg["detector"]["input_size"] = args.input_size
    if args.gate_min_height:
        cfg["quality_gate"]["min_box_height_px"] = args.gate_min_height
    det_cfg = dict(cfg["detector"])
    detector = ExportedDetector(REPO / args.detector, det_cfg)
    models = DATA / "models"
    ppe = {n: PPEModel(models / f"{n}.onnx") for n in args.ppe}
    ff = {n: PPEModel(models / f"{n}.onnx") for n in args.full_frame}
    for clip, info in clips_of(args.set).items():
        if args.clips and clip not in args.clips:
            continue
        out = (
            cache_path(args.set, clip)
            if not args.tag
            else DATA / "cache" / f"{args.set}_{args.tag}" / f"{clip}.jsonl.gz"
        )
        if out.exists() and not args.force:
            print(f"{clip}: cached", flush=True)
            continue
        truth = load(DATA / "truth" / f"{clip}.json")
        print(f"{clip}: caching", flush=True)
        build_cache(REPO / info["video"], truth, cfg, detector, ppe, ff, out, progress=True)
    append_run_log(
        DATA / "run_log.jsonl",
        {
            "time": datetime.now(UTC).isoformat(timespec="seconds"),
            "action": "cache",
            "commit": git_commit(),
            "set": args.set,
            "detector": args.detector,
            "ppe": args.ppe,
            "full_frame": args.full_frame,
            "tag": args.tag,
            "input_size": cfg["detector"]["input_size"],
            "gate_min_height": cfg["quality_gate"]["min_box_height_px"],
        },
    )


def cmd_augment(args: argparse.Namespace) -> None:
    from edge_camera.ppe_model import PPEModel

    cfg = load_config(CONFIG)
    models = DATA / "models"
    ppe = {n: PPEModel(models / f"{n}.onnx") for n in args.ppe}
    ff = {n: PPEModel(models / f"{n}.onnx") for n in args.full_frame}
    folder = DATA / "cache" / (f"{args.set}_{args.tag}" if args.tag else args.set)
    for clip, info in clips_of(args.set).items():
        path = folder / f"{clip}.jsonl.gz"
        if (args.clips and clip not in args.clips) or not path.exists():
            continue
        print(
            f"{clip}: adding {args.ppe} on crops, {args.full_frame} on the full frame", flush=True
        )
        augment_cache(path, REPO / info["video"], cfg, ppe, ff)
    append_run_log(
        DATA / "run_log.jsonl",
        {
            "time": datetime.now(UTC).isoformat(timespec="seconds"),
            "action": "augment",
            "commit": git_commit(),
            "set": args.set,
            "tag": args.tag,
            "ppe": args.ppe,
            "full_frame": args.full_frame,
        },
    )


def run_spec(spec: SystemSpec, set_name: str, out: Path, cfg: dict, tag: str = "") -> None:
    per_clip = {}
    for clip in clips_of(set_name):
        path = DATA / "cache" / (f"{set_name}_{tag}" if tag else set_name) / f"{clip}.jsonl.gz"
        if not path.exists():
            continue
        truth = load(DATA / "truth" / f"{clip}.json")
        per_clip[clip] = replay(
            load_cache(path), truth, spec, cfg, clip.replace("_", "-").lower()[:60]
        )
    write_run(out / spec.name, spec, per_clip, {"set": set_name, "commit": git_commit()})


def no_vest_class(model: str) -> bool:
    """Whether a PPE model has an explicit "no vest" class (from its export manifest). A model
    without one reads a person it sees with no vest box as not wearing."""
    manifest = json.loads((DATA / "models" / f"{model}.json").read_text(encoding="utf-8"))
    return bool(manifest["classes"].get("no_vest"))


def grid_specs(kind: str, protocol: dict) -> list[SystemSpec]:
    """Dev grid of one system (protocol Section 6). S runs `s_ppe_model` on the gated crops, B2
    `b2_ppe_model` on the whole frame, B3 `b3_ppe_model` on the gated crops, B4 `b4_ppe_model` on
    the whole frame."""
    tune = protocol["tuning"]
    specs = []
    if kind == "S":
        g, model = tune["s_grid"], tune["s_ppe_model"]
        for conf, flags in itertools.product(g["ppe_min_box_confidence"], g["vote_required_flags"]):
            specs.append(
                SystemSpec(
                    f"S__{model}__c{conf}__v{flags}",
                    "S",
                    ppe_model=model,
                    min_box_confidence=conf,
                    required_flags=flags,
                    missing_vest_means_not_wearing=not no_vest_class(model),
                )
            )
    elif kind == "colour":
        g = tune["b1_grid"]
        for lo, hi, flags in itertools.product(g["lo"], g["hi"], g["vote_required_flags"]):
            if lo < hi:
                specs.append(
                    SystemSpec(
                        f"B1__lo{lo}__hi{hi}__v{flags}",
                        "colour",
                        lo=lo,
                        hi=hi,
                        required_flags=flags,
                    )
                )
    elif kind == "B3":
        # Same detector, gate and crops as S, another PPE model on the crops; PPE events only.
        g, model = tune["b3_grid"], tune["b3_ppe_model"]
        for conf, flags in itertools.product(g["ppe_min_box_confidence"], g["vote_required_flags"]):
            specs.append(
                SystemSpec(
                    f"B3__{model}__c{conf}__v{flags}",
                    "crop_ppe",
                    ppe_model=model,
                    min_box_confidence=conf,
                    required_flags=flags,
                    missing_vest_means_not_wearing=not no_vest_class(model),
                )
            )
    elif kind == "S2":
        # S with the small-worker settings fixed in advance (detector input size, gate minimum)
        # and a missing vest box read as not wearing; replayed from its own cache.
        s2 = tune["s2"]
        for conf, flags in itertools.product(
            s2["grid"]["ppe_min_box_confidence"], s2["grid"]["vote_required_flags"]
        ):
            specs.append(
                SystemSpec(
                    f"S2__{s2['ppe_model']}__c{conf}__v{flags}",
                    "S",
                    ppe_model=s2["ppe_model"],
                    min_box_confidence=conf,
                    required_flags=flags,
                    missing_vest_means_not_wearing=s2["missing_vest_means_not_wearing"],
                    gate_min_height=s2["gate_min_height"],
                )
            )
    elif kind in ("B2", "B4"):
        g, model = tune[f"{kind.lower()}_grid"], tune[f"{kind.lower()}_ppe_model"]
        for conf, flags in itertools.product(g["ppe_min_box_confidence"], g["vote_required_flags"]):
            specs.append(
                SystemSpec(
                    f"{kind}__{model}__c{conf}__v{flags}",
                    "full_frame",
                    ppe_model=model,
                    min_box_confidence=conf,
                    required_flags=flags,
                    missing_vest_means_not_wearing=not no_vest_class(model),
                )
            )
    return specs


def cmd_grid(args: argparse.Namespace) -> None:
    from eval.harness import score

    cfg = load_config(CONFIG)
    protocol = load_protocol()
    out = DATA / "runs" / f"grid_{args.set}" / args.kind
    specs = grid_specs(args.kind, protocol)
    tag = protocol["tuning"]["s2"]["cache_tag"] if args.kind == "S2" else ""
    for spec in specs:
        run_spec(spec, args.set, out, cfg, tag)
    report = score(
        DATA / "truth",
        out,
        primary="",
        systems=[s.name for s in specs],
        clips=list(clips_of(args.set)),
    )
    rows = []
    max_fa = protocol["tuning"]["max_dev_false_alarms_per_camera_hour"]
    for spec in specs:
        m = report["systems"][spec.name]
        # Dev is almost all slow-pan footage, where only PPE types are scored, and every grid
        # parameter acts on PPE events: tuning uses the PPE false-alarm rate over all views.
        fa = m.get("false_alarms_ppe_all_views")
        rows.append(
            {
                "name": spec.name,
                "spec": spec.__dict__,
                "recall": m["recall"]["recall"],
                "hits": m["recall"]["hits"],
                "episodes": m["recall"]["episodes"],
                "fa_rate": fa["rate"] if fa else None,
                "fa_count": fa["count"] if fa else None,
                "fa_hours": fa["hours"] if fa else None,
            }
        )
    chosen = select(rows)
    floor = protocol["tuning"]["recall_floor_fraction"]
    result = {
        "set": args.set,
        "kind": args.kind,
        "rule": protocol["tuning"]["selection"],
        "rows": rows,
        "chosen": chosen,
        "sensitivity": {
            "as_written": select_as_written(rows, max_fa),
            "recall_floor": select_as_written(rows, max_fa, floor),
        },
    }
    (out / "grid.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    for r in rows:
        print(
            f"{r['name']:45s} recall {r['hits']}/{r['episodes']}  "
            f"FA {r['fa_count']} ({r['fa_rate']})"
        )
    print("chosen:", chosen["name"] if chosen else None)
    append_run_log(
        DATA / "run_log.jsonl",
        {
            "time": datetime.now(UTC).isoformat(timespec="seconds"),
            "action": "grid",
            "commit": git_commit(),
            "set": args.set,
            "kind": args.kind,
            "chosen": chosen["name"] if chosen else None,
        },
    )


def _tie(r: dict) -> tuple:
    spec = r["spec"]
    return (
        spec.get("required_flags") or 0,
        spec.get("min_box_confidence") or spec.get("confidence") or spec.get("hi") or 0,
    )


def select(rows: list[dict]) -> dict | None:
    """Protocol v1.4, 6.4: the most (hits - false alarms) on dev; ties: higher recall, then
    higher vote threshold, then higher confidence."""
    scored = [r for r in rows if r["fa_count"] is not None and r["hits"] is not None]
    if not scored:
        return None
    return max(scored, key=lambda r: (r["hits"] - r["fa_count"], r["recall"] or 0, *_tie(r)))


def select_as_written(rows: list[dict], max_fa: float, floor: float = 0.0) -> dict | None:
    """Protocol v1.0 rule, kept as a sensitivity check: highest recall among points with FA rate
    at most max_fa; otherwise the lowest FA rate, ties by recall; remaining ties: higher vote,
    then higher confidence. `floor` (v1.4 sensitivity) first drops points whose recall is below
    that fraction of the system's best recall."""
    rows = [r for r in rows if r["recall"] is not None and r["fa_rate"] is not None]
    if not rows:
        return None
    best = max(r["recall"] for r in rows)
    rows = [r for r in rows if r["recall"] >= floor * best - 1e-12]
    ok = [r for r in rows if r["fa_rate"] <= max_fa]
    if ok:
        return max(ok, key=lambda r: (r["recall"], *_tie(r)))
    return min(rows, key=lambda r: (r["fa_rate"], -r["recall"], *(-x for x in _tie(r))))


def cmd_replay(args: argparse.Namespace) -> None:
    cfg = load_config(CONFIG)
    systems = yaml.safe_load(args.systems.read_text(encoding="utf-8"))["systems"]
    out = args.out
    for name, spec in systems.items():
        if args.only and name not in args.only:
            continue
        s = SystemSpec(name=name, **spec)
        run_spec(s, args.set, out, cfg, args.tag)
        print(f"{name}: replayed on {args.set}", flush=True)
    append_run_log(
        DATA / "run_log.jsonl",
        {
            "time": datetime.now(UTC).isoformat(timespec="seconds"),
            "action": "replay",
            "commit": git_commit(),
            "set": args.set,
            "systems_file": str(args.systems),
            "systems_sha256": sha256(args.systems),
            "config_sha256": sha256(CONFIG),
            "protocol_sha256": hashlib.sha256(
                (ROOT / "eval/configs/protocol.yaml").read_bytes()
            ).hexdigest(),
            "out": str(out),
        },
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cache")
    c.add_argument("--set", required=True)
    c.add_argument("--clips", nargs="*")
    c.add_argument("--detector", default="weights/detector/export/yoloe26n_v2.onnx")
    c.add_argument("--ppe", nargs="*", default=[])
    c.add_argument("--full-frame", nargs="*", default=[])
    c.add_argument("--tag", default="")
    c.add_argument("--force", action="store_true")
    c.add_argument("--input-size", type=int, help="detector input size (default: config)")
    c.add_argument("--gate-min-height", type=int, help="gate minimum height (default: config)")
    a = sub.add_parser("augment")
    a.add_argument("--set", required=True)
    a.add_argument("--tag", default="")
    a.add_argument("--clips", nargs="*")
    a.add_argument("--ppe", nargs="*", default=[])
    a.add_argument("--full-frame", nargs="*", default=[])
    g = sub.add_parser("grid")
    g.add_argument("--set", required=True)
    g.add_argument("--kind", required=True, choices=["S", "S2", "colour", "B2", "B3", "B4"])
    r = sub.add_parser("replay")
    r.add_argument("--set", required=True)
    r.add_argument("--systems", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--only", nargs="*")
    r.add_argument("--tag", default="")
    args = parser.parse_args(argv)
    commands = {"cache": cmd_cache, "augment": cmd_augment, "grid": cmd_grid, "replay": cmd_replay}
    commands[args.cmd](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
