"""Run the demo API on ordinary and difficult inputs and record expected against observed.

    python -m scripts.reliability_check --photo <author photo> --video <video> \
        --out data/reliability.json

Needs the node's models (python -m scripts.fetch_release --only node) and FFmpeg for clips.
The photo is checked against `demo/samples/<photo stem>.expected.json`: the hand-drawn helmet and
vest labels of that public photo, each with the answer the system must give the worker it lies
on. Runs in-process (no server), with no hub, and processes videos as fast as the CPU allows.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi.testclient import TestClient

from demo.app import ROOT, create_app, ffmpeg_for_clips
from edge_camera.config import load_config

SAMPLES = ROOT / "demo" / "samples"
STATE = {"wear": "wearing", "no": "not_wearing"}


def expected_answers(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))["items"]


def check_items(answer: dict, items: list[dict]) -> list[str]:
    """Problems with a photo's answer: each labelled item must lie on a checked worker who has
    the expected state for that item."""
    problems = []
    for it in items:
        x1, y1, x2, y2 = it["box"]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        on = [
            w
            for w in answer["workers"]
            if w["checked"]
            and w["box"][0] <= cx <= w["box"][2]
            and w["box"][1] <= cy <= w["box"][3]
        ]
        got = [w[it["item"]] for w in on]
        if it["expected"] not in got:
            problems.append(f"{it['item']} at {it['box']}: expected {it['expected']}, got {got}")
    return problems


def wait(client: TestClient, key: str, timeout: float = 1800) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        status = client.get(f"/videos/{key}/status").json()
        if status["done"]:
            return status
        time.sleep(0.5)
    raise TimeoutError(f"video {key} not done after {timeout} s")


def alerts_of(status: dict) -> list[tuple[str, float, str]]:
    return [(a["type"], a["time"], a["kind"]) for a in status["alerts"]]


def png(image: np.ndarray) -> bytes:
    return cv2.imencode(".png", image)[1].tobytes()


def run(photo: Path, video: Path) -> list[dict[str, Any]]:
    from edge_camera.detector import ExportedDetector
    from edge_camera.pipeline import ModelJudge
    from edge_camera.ppe_model import PPEModel

    cfg = load_config(ROOT / "configs" / "default.yaml")
    ffmpeg_for_clips()
    detector = ExportedDetector(ROOT / cfg["detector"]["model"], cfg["detector"])
    judge = ModelJudge(
        PPEModel(ROOT / cfg["ppe"]["model"], threads=cfg["detector"]["threads"]), cfg
    )
    app = create_app(cfg, detector, judge, realtime=False)
    items = expected_answers(SAMPLES / f"{photo.stem}.expected.json")
    frame = cv2.imread(str(photo))
    rows: list[dict[str, Any]] = []

    def record(case: str, expected: str, observed: str, ok: bool) -> None:
        rows.append({"case": case, "expected": expected, "observed": observed, "pass": ok})
        print(f"{'PASS' if ok else 'FAIL'} {case}: {observed}", flush=True)

    with TestClient(app) as client:

        def detect(data: bytes, name: str = "photo.png"):
            return client.post("/detect", files={"file": (name, data)})

        first = detect(photo.read_bytes(), photo.name).json()
        problems = check_items(first, items)
        record(
            "Public photo, labelled answers",
            f"{len(items)} labelled items each answered as labelled",
            "all match" if not problems else "; ".join(problems),
            not problems,
        )
        again = detect(photo.read_bytes(), photo.name).json()
        same = again["workers"] == first["workers"]
        record("Same photo again", "identical answer", "identical" if same else "differs", same)

        empty = np.full((480, 640, 3), 128, np.uint8)
        r = detect(png(empty)).json()
        record(
            "Photo with no people (plain grey)",
            "200, no worker, no machine",
            f"{r['counts']['workers']} workers, {r['counts']['machines']} machines",
            r["counts"]["workers"] == 0 and r["counts"]["machines"] == 0,
        )

        def no_wrong_alarm(answer: dict, scale: float = 1.0) -> bool:
            """No item labelled worn lies on a worker called not wearing it."""
            worn = [
                {**it, "box": [v * scale for v in it["box"]]}
                for it in items
                if it["expected"] == "wearing"
            ]
            return not any(
                w[it["item"]] == "not_wearing"
                for it in worn
                for w in answer["workers"]
                if w["checked"]
                and w["box"][0] <= (it["box"][0] + it["box"][2]) / 2 <= w["box"][2]
                and w["box"][1] <= (it["box"][1] + it["box"][3]) / 2 <= w["box"][3]
            )

        dark = detect(png((frame * 0.15).astype(np.uint8))).json()
        record(
            "Same photo at 15% brightness",
            "no worn item called missing; unclear workers left can't tell or unchecked",
            f"{dark['counts']['checked']} of {dark['counts']['workers']} workers checked, "
            f"{dark['counts']['no_helmet']} no helmet, {dark['counts']['no_vest']} no vest, "
            f"{dark['counts']['cant_tell']} can't tell",
            no_wrong_alarm(dark),
        )
        h, w = frame.shape[:2]
        canvas = np.full((h * 4, w * 4, 3), 128, np.uint8)
        canvas[:h, :w] = frame
        canvas = cv2.resize(canvas, (w, h))
        small = detect(png(canvas)).json()
        reasons = sorted({x["not_checked_because"] for x in small["workers"] if not x["checked"]})
        record(
            "Same photo shrunk to a quarter (far workers)",
            "no worn item called missing; workers too small or hidden are not checked",
            f"{small['counts']['workers']} workers, {small['counts']['checked']} checked, "
            f"not checked because {reasons or 'n/a'}, "
            f"{small['counts']['no_helmet'] + small['counts']['no_vest']} called not wearing",
            no_wrong_alarm(small, 0.25),
        )
        corrupt = detect(b"\xff\xd8 not really a jpeg", "broken.jpg")
        record(
            "Corrupt photo",
            "400 with a message",
            f"{corrupt.status_code} {corrupt.json().get('detail')}",
            corrupt.status_code == 400,
        )
        text = client.post("/videos", files={"file": ("notes.mp4", b"just text")})
        record(
            "Text file named .mp4",
            "400 with a message",
            f"{text.status_code} {text.json().get('detail')}",
            text.status_code == 400,
        )

        runs = []
        for attempt in (1, 2):
            started = time.perf_counter()
            key = client.post("/videos", files={"file": (video.name, video.read_bytes())}).json()
            status = wait(client, key["id"])
            runs.append(alerts_of(status))
            record(
                f"Ordinary video, run {attempt}",
                "finishes without error; confirmed violations become alerts",
                f"{status['video_seconds']} s of video, {len(status['alerts'])} alerts "
                f"{[a[0] for a in runs[-1]]}, error {status['error']}, "
                f"{time.perf_counter() - started:.0f} s",
                status["error"] is None and status["done"],
            )
        record(
            "Same video twice",
            "the same alerts at the same times",
            "same" if runs[0] == runs[1] else f"run 1 {runs[0]}, run 2 {runs[1]}",
            runs[0] == runs[1],
        )
        key = client.post("/videos", files={"file": (video.name, video.read_bytes())}).json()["id"]
        while client.get(f"/videos/{key}/status").json()["frames"] < 10:
            time.sleep(0.2)
        client.post(f"/videos/{key}/stop")
        stopped = wait(client, key)
        record(
            "Video stopped after 10 checks",
            "stops cleanly; alerts confirmed so far are kept",
            f"stopped {stopped['stopped']}, {stopped['frames']} checks, "
            f"{len(stopped['alerts'])} alerts, error {stopped['error']}",
            stopped["stopped"] and stopped["error"] is None,
        )
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--photo", type=Path, required=True)
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    rows = run(args.photo, args.video)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"{sum(r['pass'] for r in rows)} of {len(rows)} cases as expected")


if __name__ == "__main__":
    main()
