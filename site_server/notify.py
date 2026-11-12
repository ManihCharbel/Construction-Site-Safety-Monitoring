"""Self-hosted ntfy only; failed notifications remain in the SQLite outbox."""

from __future__ import annotations

import json
import logging
from urllib.request import Request, urlopen

from site_server.store import EventStore

log = logging.getLogger(__name__)


def publish_pending(store: EventStore, ntfy_url: str, topic: str, public_url: str) -> None:
    if not ntfy_url:
        return
    for event in store.pending_notifications():
        demo = event.camera_id.startswith("demo-")
        message = {
            "topic": topic,
            "title": ("DEMO ONLY: " if demo else f"{event.severity.value.upper()}: ")
            + event.type.value.replace("_", " "),
            "message": ("Stand-in event; PPE was not evaluated. " if demo else "")
            + f"Camera {event.camera_id}. Officer review required.",
            "priority": 1 if demo else (5 if event.severity.value == "urgent" else 3),
            "click": f"{public_url}/events/{event.event_id}/view",
            "attach": f"{public_url}/events/{event.event_id}/files/{event.evidence.first_photo}",
        }
        try:
            request = Request(
                ntfy_url.rstrip("/"),
                data=json.dumps(message).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(request, timeout=10) as response:
                response.read()
            store.notified(event.event_id)
        except OSError:
            log.exception("ntfy unavailable; event %s remains pending", event.event_id)
            break  # A network outage must not block shutdown for every queued event's timeout.
