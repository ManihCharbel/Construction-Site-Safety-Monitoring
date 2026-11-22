"""Officer test kit (eval/docs/PROTOCOL.md, Section 10 of the plan; human oversight).

`build`: takes the proposed system's alerts on the locked test set with their outcomes
(harness outcomes.jsonl), picks up to 20 (true and false mixed, seed 0), draws the three
evidence photos for each (first seen, middle, last, worker boxed in red, as the node does) and
writes one offline HTML page. A participant answers, per event, Confirm or False alarm and taps
the violating worker on the first photo. Answers stay in the page and are downloaded as JSON.
No CDN, no network.

`score`: compares answers with the truth: decision accuracy on true and false alerts, the share
of true alerts where the tap lands on the violating worker, and seconds per decision.

    python -m eval.officer_kit build --report reports/test --out data/system_eval/officer_kit
    python -m eval.officer_kit score --kit data/system_eval/officer_kit --answers a.json b.json
"""

from __future__ import annotations

import argparse
import base64
import json
import random
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1] if ROOT.parent.name == ".worktrees" else ROOT
DATA = REPO / "data" / "system_eval"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LABELS = {
    "no_helmet": "No helmet",
    "no_vest": "No vest",
    "in_restricted_zone": "In restricted zone",
    "in_machine_danger_zone": "In machine danger zone",
}


def _photo(video: Path, t: float, box: list[float], label: str) -> str:
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return ""
    x1, y1, x2, y2 = (int(v) for v in box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 4)
    cv2.putText(frame, label, (x1, max(30, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)
    scale = 960 / frame.shape[1]
    frame = cv2.resize(frame, (960, round(frame.shape[0] * scale)))
    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(jpg.tobytes()).decode()


def cmd_build(args: argparse.Namespace) -> None:
    import yaml

    clips = yaml.safe_load((ROOT / "eval/configs/clips.yaml").read_text(encoding="utf-8"))["clips"]
    rows = [
        json.loads(x)
        for x in (args.report / "outcomes.jsonl").read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    rows = [
        r for r in rows if r["system"] == args.system and r["outcome"] in ("hit", "false_alarm")
    ]
    rng = random.Random(0)
    hits = [r for r in rows if r["outcome"] == "hit"]
    fas = [r for r in rows if r["outcome"] == "false_alarm"]
    half = args.n // 2
    pick = rng.sample(hits, min(len(hits), max(half, args.n - len(fas)))) + rng.sample(
        fas, min(len(fas), max(half, args.n - len(hits)))
    )
    pick = pick[: args.n]
    rng.shuffle(pick)
    items, key = [], []
    for i, r in enumerate(pick):
        video = REPO / clips[r["clip"]]["video"]
        label = LABELS[r["type"]]
        t = r["confirmed_s"]
        photos = [_photo(video, tt, r["box"], label) for tt in (t - 1.0, t, t + 2.0)]
        items.append({"n": i + 1, "type": label, "photos": photos})
        key.append(
            {
                "n": i + 1,
                "clip": r["clip"],
                "outcome": r["outcome"],
                "box": r["box"],
                "episode": r["episode"],
                "confirmed_s": t,
            }
        )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "answer_key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    page = PAGE.replace("__ITEMS__", json.dumps(items))
    (args.out / "officer_test.html").write_text(page, encoding="utf-8")
    print(f"{len(items)} events in {args.out / 'officer_test.html'}")


def cmd_score(args: argparse.Namespace) -> None:
    from eval.oracles import people_at
    from eval.truth import load

    key = {
        k["n"]: k for k in json.loads((args.kit / "answer_key.json").read_text(encoding="utf-8"))
    }
    results = []
    for path in args.answers:
        answers = json.loads(Path(path).read_text(encoding="utf-8"))
        right = tapped = true_alerts = 0
        seconds = []
        for a in answers["answers"]:
            k = key[a["n"]]
            truth_true = k["outcome"] == "hit"
            right += (a["decision"] == "confirm") == truth_true
            seconds.append(a["seconds"])
            if truth_true:
                true_alerts += 1
            if truth_true and a.get("tap_relative"):
                truth = load(DATA / "truth" / f"{k['clip']}.json")
                token = k["episode"].split("/")[3]
                box = next(
                    (b for p, b in people_at(truth, k["confirmed_s"] - 1.0) if p.token == token),
                    None,
                )
                x = a["tap_relative"][0] * truth.size[0]
                y = a["tap_relative"][1] * truth.size[1]
                if box is not None and box.x1 <= x <= box.x2 and box.y1 <= y <= box.y2:
                    tapped += 1
        results.append(
            {
                "participant": answers.get("participant", Path(path).stem),
                "decision_accuracy": right / len(answers["answers"]),
                "worker_found_on_true_alerts": tapped / true_alerts if true_alerts else None,
                "median_seconds": sorted(seconds)[len(seconds) // 2] if seconds else None,
            }
        )
    print(json.dumps(results, indent=1))


PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Officer test</title>
<style>body{font:17px system-ui;max-width:980px;margin:16px auto;padding:0 12px}
img{width:100%;margin:4px 0;cursor:crosshair}button{font-size:18px;padding:10px 18px;margin:8px}
.dot{position:absolute;width:16px;height:16px;border:3px solid #0f0;border-radius:50%;
transform:translate(-50%,-50%);pointer-events:none}</style></head><body>
<h1>Safety alerts: officer test</h1>
<p>For each alert: look at the photos, tap the worker who breaks the rule on the first photo,
then press Confirm or False alarm. Answers stay on this device; download them at the end.</p>
<p>Participant code: <input id="who" placeholder="e.g. P1"></p>
<div id="item"></div>
<script>
const ITEMS = __ITEMS__;
let i = 0, tap = null, started = 0;
const answers = [];
function show() {
  const box = document.getElementById("item");
  if (i >= ITEMS.length) {
    box.innerHTML = "<h2>Done.</h2><button id=dl>Download answers</button>";
    document.getElementById("dl").onclick = () => {
      const who = document.getElementById("who").value;
      const blob = new Blob([JSON.stringify({participant: who, answers})],
                            {type: "application/json"});
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob); a.download = "officer_answers.json"; a.click();
    };
    return;
  }
  const it = ITEMS[i];
  tap = null; started = performance.now();
  box.innerHTML = `<h2>Alert ${it.n} of ${ITEMS.length}: ${it.type}</h2>
    <div style="position:relative" id="first">
      <img id="p0" src="data:image/jpeg;base64,${it.photos[0]}"></div>
    <img src="data:image/jpeg;base64,${it.photos[1]}">
    <img src="data:image/jpeg;base64,${it.photos[2]}">
    <div><button id="ok">Confirm</button><button id="no">False alarm</button></div>`;
  document.getElementById("p0").onclick = (ev) => {
    const img = ev.target, r = img.getBoundingClientRect();
    tap = [(ev.clientX - r.left) / r.width, (ev.clientY - r.top) / r.height];
    document.querySelectorAll(".dot").forEach(d => d.remove());
    const d = document.createElement("div"); d.className = "dot";
    d.style.left = (ev.clientX - r.left) + "px"; d.style.top = (ev.clientY - r.top) + "px";
    document.getElementById("first").appendChild(d);
  };
  const done = (decision) => {
    const seconds = (performance.now() - started) / 1000;
    answers.push({n: it.n, decision, tap_relative: tap, seconds});
    i += 1; show();
  };
  document.getElementById("ok").onclick = () => done("confirm");
  document.getElementById("no").onclick = () => done("false_alarm");
}
show();
</script></body></html>
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--report", type=Path, required=True)
    b.add_argument("--system", default="S")
    b.add_argument("--n", type=int, default=20)
    b.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("--kit", type=Path, required=True)
    s.add_argument("--answers", nargs="+", required=True)
    args = parser.parse_args(argv)
    {"build": cmd_build, "score": cmd_score}[args.cmd](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
