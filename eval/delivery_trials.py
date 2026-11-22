"""Delivery fault trials (eval/docs/PROTOCOL.md, Section 12) on the laptop: the hub
(site_server, run by uvicorn in a subprocess) and the node's store-and-forward queue
(edge_camera/uploader.py).

Faults, `--trials` each:
- outage: the hub is down for `--down` seconds while an event is produced; the node retries
  every `delivery.retry_seconds`;
- kill: the node process is killed at a random moment during an upload and restarted;
- restart: the hub is killed during an upload and restarted 3 s later.

Reported per fault: events lost, events stored more than once, and the delay from the hub
being reachable to the event being stored.

    python -m eval.delivery_trials --out data/system_eval/delivery.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from edge_camera.config import load_config  # noqa: E402
from edge_camera.rules import EVIDENCE  # noqa: E402
from edge_camera.schema import Box, Event, EventType, Severity  # noqa: E402
from edge_camera.uploader import UploadQueue  # noqa: E402

DRAIN_ONCE = (
    "import sys; sys.path.insert(0, {root!r}); from pathlib import Path; "
    "from edge_camera.uploader import UploadQueue; "
    "print(UploadQueue(Path({queue!r}), {url!r}).drain())"
)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Hub:
    def __init__(self, data: Path, port: int) -> None:
        self.data, self.port, self.proc = data, port, None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> float:
        env = dict(os.environ, SITE_SAFETY_DATA=str(self.data), NTFY_URL="")
        self.proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "site_server.app:app",
                "--port",
                str(self.port),
                "--log-level",
                "warning",
            ],
            cwd=ROOT,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for _ in range(200):
            try:
                with socket.create_connection(("127.0.0.1", self.port), timeout=0.2):
                    return time.monotonic()
            except OSError:
                time.sleep(0.05)
        raise RuntimeError("hub did not start")

    def stop(self) -> None:
        if self.proc:
            self.proc.kill()
            self.proc.wait()
            self.proc = None

    def rows(self, event_id: str) -> int:
        db = self.data / "events.sqlite"
        if not db.exists():
            return 0
        with sqlite3.connect(db, timeout=30) as con:
            return con.execute("SELECT COUNT(*) FROM events WHERE id = ?", (event_id,)).fetchone()[
                0
            ]


def make_event(root: Path, n: int, photo_kb: int = 200) -> Path:
    t = datetime(2026, 1, 1, tzinfo=UTC) + timedelta(seconds=n)
    event = Event(
        event_id=f"trial-{n:04d}-{random.randrange(10**6):06d}",
        camera_id="trial",
        type=EventType.NO_HELMET,
        severity=Severity.URGENT,
        first_seen=t,
        confirmed_at=t,
        last_seen=t,
        box=Box(10, 10, 60, 160),
        evidence=EVIDENCE,
    )
    folder = root / event.event_id
    folder.mkdir(parents=True)
    side = int((photo_kb * 1024 / 3) ** 0.5)
    noise = np.random.default_rng(n).integers(0, 255, (side, side, 3), np.uint8)
    ok, jpeg = cv2.imencode(".jpg", noise, [cv2.IMWRITE_JPEG_QUALITY, 95])
    for name in (EVIDENCE.first_photo, EVIDENCE.clearest_photo, EVIDENCE.last_photo):
        (folder / name).write_bytes(jpeg.tobytes())
    (folder / EVIDENCE.clip).write_bytes(b"\x00\x00\x00\x18ftypmp42" + os.urandom(64 * 1024))
    (folder / "event.json").write_text(json.dumps(event.to_dict()), encoding="utf-8")
    return folder


def wait_stored(
    hub: Hub, queue: UploadQueue, event_id: str, retry: float, limit: float
) -> float | None:
    """Drain every `retry` seconds until the event is stored and its queue entry is gone."""
    start = time.monotonic()
    while time.monotonic() - start < limit:
        queue.drain()
        if hub.rows(event_id) and not any(queue.root.glob("*.json")):
            return time.monotonic() - start
        time.sleep(retry)
    return None


def trial_outage(work: Path, n: int, down: float, retry: float) -> dict:
    hub = Hub(work / "hub", free_port())
    queue = UploadQueue(work / "queue", hub.url)
    folder = make_event(work / "events", n)
    event_id = folder.name
    queue.enqueue(folder)
    stop = threading.Event()

    def node() -> None:
        while not stop.is_set():
            queue.drain()
            stop.wait(retry)

    thread = threading.Thread(target=node, daemon=True)
    thread.start()
    time.sleep(down)
    up = hub.start()
    delay = None
    while time.monotonic() - up < 120:
        if hub.rows(event_id) and not any(queue.root.glob("*.json")):
            delay = time.monotonic() - up
            break
        time.sleep(0.2)
    stop.set()
    thread.join()
    rows = hub.rows(event_id)
    hub.stop()
    return {"lost": rows == 0, "duplicated": rows > 1, "delay_s": delay}


def trial_kill(work: Path, n: int, retry: float) -> dict:
    hub = Hub(work / "hub", free_port())
    up = hub.start()
    queue = UploadQueue(work / "queue", hub.url)
    folder = make_event(work / "events", n, photo_kb=1500)
    event_id = folder.name
    queue.enqueue(folder)
    code = DRAIN_ONCE.format(root=str(ROOT), queue=str(queue.root), url=hub.url)
    proc = subprocess.Popen(
        [sys.executable, "-c", code], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    time.sleep(random.uniform(0.3, 1.2))  # interpreter start-up, then somewhere in the upload
    proc.kill()
    proc.wait()
    restarted = time.monotonic()
    took = wait_stored(hub, queue, event_id, retry, 120)
    rows = hub.rows(event_id)
    hub.stop()
    return {
        "lost": rows == 0,
        "duplicated": rows > 1,
        "delay_s": None if took is None else time.monotonic() - restarted - (0 if took else 0),
        "hub_up_s": restarted - up,
    }


def trial_restart(work: Path, n: int, retry: float) -> dict:
    hub = Hub(work / "hub", free_port())
    hub.start()
    queue = UploadQueue(work / "queue", hub.url)
    folder = make_event(work / "events", n, photo_kb=1500)
    event_id = folder.name
    queue.enqueue(folder)
    thread = threading.Thread(target=queue.drain, daemon=True)
    thread.start()
    time.sleep(random.uniform(0.0, 0.3))
    hub.stop()
    thread.join()
    time.sleep(3)
    up = hub.start()
    took = wait_stored(hub, queue, event_id, retry, 120)
    rows = hub.rows(event_id)
    hub.stop()
    return {
        "lost": rows == 0,
        "duplicated": rows > 1,
        "delay_s": None if took is None else time.monotonic() - up,
    }


def summarise(results: list[dict]) -> dict:
    delays = sorted(r["delay_s"] for r in results if r["delay_s"] is not None)
    return {
        "trials": len(results),
        "lost": sum(r["lost"] for r in results),
        "duplicated": sum(r["duplicated"] for r in results),
        "delay_median_s": delays[len(delays) // 2] if delays else None,
        "delay_max_s": delays[-1] if delays else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--down", type=float, default=120.0)
    parser.add_argument("--faults", nargs="+", default=["kill", "restart", "outage"])
    args = parser.parse_args(argv)
    random.seed(0)
    retry = load_config(ROOT / "configs" / "default.yaml")["delivery"]["retry_seconds"]
    report: dict = {
        "retry_seconds": retry,
        "down_seconds": args.down,
        "ntfy": "not tested: no Docker or ntfy server on this laptop",
    }
    for fault in args.faults:
        results = []
        for n in range(args.trials):
            work = Path(tempfile.mkdtemp(prefix=f"delivery_{fault}_"))
            try:
                if fault == "outage":
                    results.append(trial_outage(work, n, args.down, retry))
                elif fault == "kill":
                    results.append(trial_kill(work, n, retry))
                else:
                    results.append(trial_restart(work, n, retry))
            finally:
                shutil.rmtree(work, ignore_errors=True)
            print(fault, n, results[-1], flush=True)
        report[fault] = {"summary": summarise(results), "trials": results}
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {k: v["summary"] for k, v in report.items() if isinstance(v, dict) and "summary" in v},
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
