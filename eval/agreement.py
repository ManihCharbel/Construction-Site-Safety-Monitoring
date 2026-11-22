"""Second-labeller check (eval/docs/PROTOCOL.md, Section 4.6).

`export`: picks a random 20% of the test samples, stratified by clip (seed 0), copies the
frames and writes a Label Studio project (config and tasks) with no boxes drawn, so the second
labeller works blind.

`score`: reads the Label Studio JSON export and compares it with the main truth on the same
frames: person box F1 at IoU 0.5, and Cohen's kappa for helmet, vest and judgeable on matched
people.

    python -m eval.agreement export --set test --out data/system_eval/labelstudio_check
    python -m eval.agreement score --export export.json --out agreement.json
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1] if ROOT.parent.name == ".worktrees" else ROOT
DATA = REPO / "data" / "system_eval"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from edge_camera.schema import Box  # noqa: E402
from eval.stats import cohen_kappa  # noqa: E402
from eval.truth import load  # noqa: E402

LABEL_CONFIG = """<View>
  <Header value="Label every person and machine. Follow eval/docs/LABELLING_GUIDE.md."/>
  <Image name="image" value="$image" zoom="true" zoomControl="true"/>
  <RectangleLabels name="label" toName="image">
    <Label value="person" background="green"/>
    <Label value="excavator"/><Label value="wheel_loader"/><Label value="backhoe_loader"/>
    <Label value="dozer"/><Label value="compactor"/><Label value="grader"/>
    <Label value="dump_truck"/><Label value="mobile_crane"/><Label value="tower_crane"/>
    <Label value="truck"/><Label value="cement_truck"/><Label value="other_machine"/>
  </RectangleLabels>
  <View visibleWhen="region-selected" whenLabelValue="person">
    <Header value="Helmet"/>
    <Choices name="helmet" toName="image" perRegion="true" required="true">
      <Choice value="wearing"/><Choice value="not_wearing"/><Choice value="cant_tell"/>
    </Choices>
    <Header value="Vest"/>
    <Choices name="vest" toName="image" perRegion="true" required="true">
      <Choice value="wearing"/><Choice value="not_wearing"/><Choice value="cant_tell"/>
    </Choices>
    <Choices name="flags" toName="image" perRegion="true" choice="multiple">
      <Choice value="judgeable"/><Choice value="occluded"/><Choice value="operator"/>
    </Choices>
  </View>
</View>
"""


def cmd_export(args: argparse.Namespace) -> None:
    import yaml

    clips = yaml.safe_load((ROOT / "eval/configs/clips.yaml").read_text(encoding="utf-8"))["clips"]
    rng = random.Random(0)
    out = args.out
    (out / "images").mkdir(parents=True, exist_ok=True)
    tasks, picked = [], []
    for clip, info in clips.items():
        if info["set"] != args.set or not (DATA / "truth" / f"{clip}.json").exists():
            continue
        truth = load(DATA / "truth" / f"{clip}.json")
        samples = [s for s in truth.samples if truth.shots[s.shot].view in ("fixed", "slow_pan")]
        k = max(1, round(args.fraction * len(samples)))
        for s in rng.sample(samples, min(k, len(samples))):
            name = f"{clip}__{s.frame:07d}.jpg"
            shutil.copy(DATA / "frames" / clip / f"{s.frame:07d}.jpg", out / "images" / name)
            tasks.append(
                {
                    "data": {
                        "image": f"/data/local-files/?d=images/{name}",
                        "clip": clip,
                        "frame": s.frame,
                    }
                }
            )
            picked.append({"clip": clip, "frame": s.frame, "t": s.t})
    (out / "tasks.json").write_text(json.dumps(tasks, indent=1), encoding="utf-8")
    (out / "label_config.xml").write_text(LABEL_CONFIG, encoding="utf-8")
    (out / "picked.json").write_text(json.dumps(picked, indent=1), encoding="utf-8")
    print(f"{len(tasks)} tasks in {out}")


def _regions(task: dict) -> list[dict]:
    ann = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
    if not ann:
        return []
    by_id: dict[str, dict] = {}
    for r in ann[-1]["result"]:
        entry = by_id.setdefault(r["id"], {})
        v = r["value"]
        if r["type"] == "rectanglelabels":
            w, h = r["original_width"], r["original_height"]
            entry["label"] = v["rectanglelabels"][0]
            entry["box"] = [
                v["x"] * w / 100,
                v["y"] * h / 100,
                (v["x"] + v["width"]) * w / 100,
                (v["y"] + v["height"]) * h / 100,
            ]
        elif r["type"] == "choices":
            if r["from_name"] in ("helmet", "vest"):
                entry[r["from_name"]] = v["choices"][0]
            elif r["from_name"] == "flags":
                entry["flags"] = set(v["choices"])
    return [e for e in by_id.values() if "box" in e]


def cmd_score(args: argparse.Namespace) -> None:
    tasks = json.loads(args.export.read_text(encoding="utf-8"))
    tp = fp = fn = 0
    pairs = {"helmet": [], "vest": [], "judgeable": []}
    for task in tasks:
        clip, frame = task["data"]["clip"], task["data"]["frame"]
        truth = load(DATA / "truth" / f"{clip}.json")
        sample = next(s for s in truth.samples if s.frame == frame)
        mine = list(sample.people)
        theirs = [r for r in _regions(task) if r.get("label") == "person"]
        used = set()
        for r in theirs:
            box = Box(*r["box"])
            best = max(
                (i for i in range(len(mine)) if i not in used),
                key=lambda i: mine[i].box.iou(box),
                default=None,
            )
            if best is not None and mine[best].box.iou(box) >= 0.5:
                used.add(best)
                tp += 1
                p = mine[best]
                pairs["helmet"].append((p.helmet, r.get("helmet", "cant_tell")))
                pairs["vest"].append((p.vest, r.get("vest", "cant_tell")))
                pairs["judgeable"].append((p.judgeable, "judgeable" in r.get("flags", set())))
            else:
                fp += 1
        fn += len(mine) - len(used)
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    result = {
        "tasks": len(tasks),
        "person_box_f1": (2 * precision * recall / (precision + recall))
        if precision and recall
        else None,
        "person_box_precision_vs_main": precision,
        "person_box_recall_vs_main": recall,
        "kappa": {k: cohen_kappa(v) for k, v in pairs.items()},
        "matched_people": tp,
    }
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=1))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--set", default="test")
    e.add_argument("--fraction", type=float, default=0.2)
    e.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("--export", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    {"export": cmd_export, "score": cmd_score}[args.cmd](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
