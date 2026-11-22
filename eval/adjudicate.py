"""Blind check of `no_person` false alarms (eval/docs/PROTOCOL.md, Section 5.1, v1.4).

The truth started from drafts that miss some workers (crouching, cut by the frame edge). An
alert on such a worker would count as a false alarm. Before scoring, every `no_person` false
alarm of every run is pooled, alerts at the same place and sample are merged, the items are
shuffled (seed 0) and shown as crops without any system name. The reviewer decides for each
item whether a real person is there and, if so, their helmet, vest and judgeable states.

`pool` writes the items and review sheets. `apply` writes each confirmed person to
`labels/<clip>.adjudicated.yaml` as an `add_people` entry at the item's sample (one sample,
token `ADJ_<id>`), which `eval.annotate build` merges, and rebuilds the truth. One sample
makes an optional episode at most, so a checked alert becomes neutral (or compliant,
unjudgeable) instead of no_person; it never adds a required episode by itself.

    python -m eval.adjudicate pool --set dev --runs data/system_eval/runs/grid_dev --out DIR
    python -m eval.adjudicate pool --set dev --runs NEW_RUNS --out DIR --round 2
    python -m eval.adjudicate apply --items DIR/items.json DIR/items_2.json
        --decisions DIR/decisions.yaml DIR/decisions_2.yaml

A later round reviews only items no earlier round decided (same clip, sample and place), and
`apply` takes every round, so the side files always hold all rounds' additions.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1] if ROOT.parent.name == ".worktrees" else ROOT
DATA = REPO / "data" / "system_eval"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from edge_camera.schema import Box  # noqa: E402
from eval.matching import FALSE_ALARM, load_alerts, match_clip  # noqa: E402
from eval.truth import ClipTruth, build_episodes, load, same_place  # noqa: E402

STATES = {"wearing", "not_wearing", "cant_tell"}


def run_folders(roots: list[Path]) -> list[Path]:
    """Every run (a folder with meta.json) under the given folders, at any depth."""
    found = []
    for root in roots:
        found += sorted(p.parent for p in root.rglob("meta.json"))
    return found


def nearest_sample(truth: ClipTruth, t: float) -> float | None:
    shot = next((s for s in truth.shots.values() if s.start <= t <= s.end), None)
    if shot is None:
        return None
    times = [s.t for s in truth.samples if s.shot == shot.id]
    return min(times, key=lambda x: abs(x - t)) if times else None


def seen_before(item: dict, earlier: list[dict], min_iou: float) -> bool:
    """An item an earlier round already decided: same clip, sample and place."""
    return any(
        e["clip"] == item["clip"]
        and e["t"] == item["t"]
        and same_place(Box(*e["box"]), Box(*item["box"]), min_iou)
        for e in earlier
    )


def pool_items(
    folders: list[Path],
    truths: dict[str, ClipTruth],
    protocol: dict,
    cfg: dict,
    min_iou: float,
    earlier: list[dict] | None = None,
    first_id: int = 1,
) -> list[dict]:
    """Merged `no_person` false alarms over all runs: one item per clip, sample and place.
    Items an earlier round decided are left out; ids start at `first_id`."""
    radii = cfg["geometry"]["danger_radius_m"]
    spread = cfg["geometry"]["calibration_min_spread"]
    episodes = {c: build_episodes(t, protocol, radii, spread) for c, t in truths.items()}
    items: list[dict] = []
    for folder in folders:
        for clip, truth in truths.items():
            path = folder / f"{clip}.alerts.jsonl"
            if not path.exists():
                continue
            match = match_clip(load_alerts(path, folder.name), episodes[clip], truth, protocol)
            for o in match.outcomes:
                if o.outcome != FALSE_ALARM or o.cause != "no_person":
                    continue
                t = nearest_sample(truth, o.alert.confirmed)
                if t is None:
                    continue
                same = next(
                    (
                        i
                        for i in items
                        if i["clip"] == clip
                        and i["t"] == t
                        and same_place(Box(*i["box"]), o.alert.box, min_iou)
                    ),
                    None,
                )
                if same is None:
                    items.append(
                        {
                            "clip": clip,
                            "t": t,
                            "confirmed_s": o.alert.confirmed,
                            "box": o.alert.box.as_list(),
                            "types": [o.alert.type],
                            "alerts": 1,
                        }
                    )
                else:
                    same["alerts"] += 1
                    if o.alert.type not in same["types"]:
                        same["types"].append(o.alert.type)
    items = [i for i in items if not seen_before(i, earlier or [], min_iou)]
    random.Random(0).shuffle(items)
    for k, item in enumerate(items):
        item["id"] = f"{first_id + k:03d}"
    return items


def crop_sheet(items: list[dict], videos: dict[str, Path], out: Path, per_sheet: int = 12) -> None:
    """Crops with context, the alert box drawn, labelled only by item id and time."""
    out.mkdir(parents=True, exist_ok=True)
    tiles = []
    caps: dict[str, cv2.VideoCapture] = {}
    for item in items:
        cap = caps.setdefault(item["clip"], cv2.VideoCapture(str(videos[item["clip"]])))
        cap.set(cv2.CAP_PROP_POS_MSEC, item["confirmed_s"] * 1000)
        ok, frame = cap.read()
        tile = np.zeros((360, 480, 3), np.uint8)
        if ok:
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = item["box"]
            pw, ph = (x2 - x1) * 0.6, (y2 - y1) * 0.4
            cx1, cy1 = int(max(0, x1 - pw)), int(max(0, y1 - ph))
            cx2, cy2 = int(min(w, x2 + pw)), int(min(h, y2 + ph))
            view = frame.copy()
            cv2.rectangle(view, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 3)
            crop = view[cy1:cy2, cx1:cx2]
            scale = min(480 / crop.shape[1], 330 / crop.shape[0])
            crop = cv2.resize(crop, (int(crop.shape[1] * scale), int(crop.shape[0] * scale)))
            tile[30 : 30 + crop.shape[0], : crop.shape[1]] = crop
        label = f"#{item['id']}  t={item['confirmed_s']:.1f}s  {' '.join(item['types'])}"
        cv2.putText(tile, label, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        tiles.append(tile)
    for cap in caps.values():
        cap.release()
    for k in range(0, len(tiles), per_sheet):
        chunk = tiles[k : k + per_sheet]
        while len(chunk) % 3:
            chunk.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(chunk[i : i + 3]) for i in range(0, len(chunk), 3)]
        cv2.imwrite(
            str(out / f"sheet_{k // per_sheet:03d}.jpg"),
            np.vstack(rows),
            [cv2.IMWRITE_JPEG_QUALITY, 85],
        )


def additions(items: list[dict], decisions: dict) -> dict[str, dict[str, dict]]:
    """Per clip, the `add_people` entries for the items judged to show a real person."""
    by_id = {i["id"]: i for i in items}
    out: dict[str, dict[str, dict]] = {}
    for key, d in (decisions or {}).items():
        item_id = f"{int(key):03d}" if str(key).isdigit() else str(key)
        if item_id not in by_id:
            raise SystemExit(f"decision for unknown item {key}")
        if not d.get("person"):
            continue
        for name in ("helmet", "vest"):
            if d.get(name, "cant_tell") not in STATES:
                raise SystemExit(f"item {key}: {name} must be one of {sorted(STATES)}")
        item = by_id[item_id]
        out.setdefault(item["clip"], {})[f"ADJ_{item_id}"] = {
            "keyframes": {item["t"]: item["box"]},
            "helmet": d.get("helmet", "cant_tell"),
            "vest": d.get("vest", "cant_tell"),
            "judgeable": d.get("judgeable", "auto"),
            "adjudicated": True,
        }
    return out


def main(argv: list[str] | None = None) -> int:
    from eval.harness import CONFIG, load_config, load_protocol

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pool")
    p.add_argument("--set", required=True)
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--round", type=int, default=1, help="later rounds skip earlier rounds' items")
    a = sub.add_parser("apply")
    a.add_argument("--items", type=Path, nargs="+", required=True)
    a.add_argument("--decisions", type=Path, nargs="+", required=True)
    args = parser.parse_args(argv)
    clips = yaml.safe_load((ROOT / "eval/configs/clips.yaml").read_text(encoding="utf-8"))["clips"]
    if args.cmd == "pool":
        protocol = load_protocol()
        cfg = load_config(CONFIG)
        names = [c for c, v in clips.items() if v["set"] == args.set]
        truths = {
            c: load(DATA / "truth" / f"{c}.json")
            for c in names
            if (DATA / "truth" / f"{c}.json").exists()
        }
        folders = run_folders(args.runs)
        suffix = "" if args.round == 1 else f"_{args.round}"
        earlier = [
            i
            for r in range(1, args.round)
            for i in json.loads(
                (args.out / ("items.json" if r == 1 else f"items_{r}.json")).read_text(
                    encoding="utf-8"
                )
            )["items"]
        ]
        items = pool_items(
            folders,
            truths,
            protocol,
            cfg,
            protocol["matching"]["min_iou"],
            earlier,
            first_id=(args.round - 1) * 10000 + 1,
        )
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / f"items{suffix}.json").write_text(
            json.dumps({"set": args.set, "runs": len(folders), "items": items}, indent=1),
            encoding="utf-8",
        )
        videos = {c: REPO / clips[c]["video"] for c in truths}
        crop_sheet(items, videos, args.out / f"sheets{suffix}")
        print(f"{len(items)} new items from {len(folders)} runs -> {args.out}")
    else:
        from eval.annotate import build

        items = [
            i for path in args.items for i in json.loads(path.read_text(encoding="utf-8"))["items"]
        ]
        decisions = {}
        for path in args.decisions:
            decisions.update(yaml.safe_load(path.read_text(encoding="utf-8")) or {})
        adds_by_clip = additions(items, decisions)
        touched = {i["clip"] for i in items} | set(adds_by_clip)
        for clip in sorted(touched):
            labels_path = DATA / "labels" / f"{clip}.yaml"
            side = DATA / "labels" / f"{clip}.adjudicated.yaml"
            adds = adds_by_clip.get(clip, {})
            side.write_text(
                "# Blind check of no_person false alarms (protocol v1.4): people the drafts\n"
                "# missed, added at one sample each. Written by eval/adjudicate.py.\n"
                + yaml.safe_dump({"add_people": adds}, sort_keys=False),
                encoding="utf-8",
            )
            build(clip, DATA / "frames", labels_path, DATA / "truth", {})
            print(f"{clip}: {len(adds)} adjudicated people")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
