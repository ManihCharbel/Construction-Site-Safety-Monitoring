"""Periodic camera health report to the hub, so a silent camera shows as offline (D16)."""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

log = logging.getLogger(__name__)


def cpu_temperature() -> float | None:
    try:
        return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text().strip()) / 1000
    except (OSError, ValueError):
        return None


class Heartbeat:
    """Reports frames per second and CPU temperature; a failed report is simply skipped."""

    def __init__(
        self, hub_url: str, camera_id: str, source: str, interval: float, progress: dict
    ) -> None:
        self.url = f"{hub_url.rstrip('/')}/api/cameras/{quote(camera_id, safe='')}/heartbeat"
        self.source = source
        self.interval = interval
        self.progress = progress
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="heartbeat", daemon=True)

    def start(self) -> Heartbeat:
        self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    def report(self, fps: float | None) -> None:
        body = {"fps": fps, "temp_c": cpu_temperature(), "source": self.source}
        request = Request(
            self.url,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=5) as response:
            response.read()

    def _run(self) -> None:
        frames, at = self.progress.get("frames", 0), time.monotonic()
        while True:
            now, current = time.monotonic(), self.progress.get("frames", 0)
            fps = (current - frames) / (now - at) if now > at and current >= frames else None
            frames, at = current, now
            try:
                self.report(round(fps, 2) if fps is not None else None)
            except OSError:
                log.warning("hub unreachable; heartbeat skipped")
            if self._stop.wait(self.interval):
                return
