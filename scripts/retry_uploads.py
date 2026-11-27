"""Retry queued events after restart or a network interruption, without inference."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from edge_camera.config import load_config
from edge_camera.uploader import UploadQueue


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--hub-url", help="override the local hub address")
    parser.add_argument("--queue-dir", type=Path, help="override the persistent queue folder")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)["delivery"]
    if cfg["retry_seconds"] <= 0:
        raise ValueError("delivery.retry_seconds must be positive")
    queue = UploadQueue(args.queue_dir or Path(cfg["queue_dir"]), args.hub_url or cfg["hub_url"])
    while True:
        errors = queue.drain()
        for error in errors:
            logging.warning("upload pending: %s", error)
        pending = len(list(queue.root.glob("*.json")))
        if not args.watch:
            print(json.dumps({"pending_events": pending, "errors": errors}))
            return 1 if errors or pending else 0
        time.sleep(cfg["retry_seconds"])


if __name__ == "__main__":
    raise SystemExit(main())
