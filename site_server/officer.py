"""Offline officer history and event review views."""

from datetime import UTC, date
from html import escape
from typing import Literal
from urllib.parse import urlencode

from edge_camera.schema import Event, EventType

ReviewDecision = Literal["confirmed", "false_alarm"]
HistoryStatus = Literal["", "new", "confirmed", "false_alarm"]
STATUS_LABELS = {"new": "Awaiting review", "confirmed": "Confirmed", "false_alarm": "False alarm"}
PAGE_SIZE = 50


def event_title(event: Event) -> str:
    title = event.type.value.replace("_", " ").title()
    return f"DEMO ONLY: {title}" if event.camera_id.startswith("demo-") else title


def review_form(event: Event, status: str) -> str:
    return f"""
        <p>Review status: {escape(STATUS_LABELS.get(status, status))}</p>
        <form method="post" action="/events/{escape(event.event_id)}/review">
          <button name="decision" value="confirmed">Confirm</button>
          <button name="decision" value="false_alarm">False alarm</button>
        </form>
    """


def history_page(
    rows: list[tuple[Event, str]],
    camera: str,
    event_type: EventType | None,
    day: date | None,
    status: str,
    page: int,
) -> str:
    def option(value: str, label: str, selected: str) -> str:
        return f'<option value="{value}"{" selected" if value == selected else ""}>{label}</option>'

    def link(number: int, label: str) -> str:
        query = urlencode(
            {
                "camera": camera,
                "type": event_type or "",
                "day": day or "",
                "status": status,
                "page": number,
            }
        )
        return f'<a href="/history?{escape(query)}">{label}</a>'

    types = "".join(
        option(kind.value, kind.value.replace("_", " ").title(), event_type or "")
        for kind in EventType
    )
    statuses = "".join(option(key, label, status) for key, label in STATUS_LABELS.items())
    items = []
    for event, state in rows[:PAGE_SIZE]:
        time = event.confirmed_at.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
        label = escape(STATUS_LABELS.get(state, state))
        items.append(
            f'<li><a href="/events/{escape(event.event_id)}/view">{event_title(event)}</a>'
            f"<br>{escape(event.camera_id)} · {time} · {label}</li>"
        )
    listing = "<ol>" + "".join(items) + "</ol>" if items else "<p>No matching events.</p>"
    previous = link(page - 1, "Previous page") if page > 1 else ""
    following = link(page + 1, "Next page") if len(rows) > PAGE_SIZE else ""
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Safety event history</title><style>
    body{{font:1rem system-ui;max-width:52rem;margin:1.25rem auto;padding:0 1rem}}
    form{{display:grid;grid-template-columns:repeat(auto-fit,minmax(10rem,1fr));gap:.75rem}}
    label{{display:grid;gap:.25rem}}input,select,button{{font:inherit;min-width:0;padding:.5rem}}
    li{{padding:.6rem 0}}nav a{{margin-right:1rem}}
    </style>
    <nav><a href="/dashboard">Safety dashboard</a></nav>
    <h1>Safety event history</h1>
    <form method="get" action="/history">
      <label>Camera<input name="camera" value="{escape(camera)}"></label>
      <label>Type<select name="type"><option value="">All types</option>{types}</select></label>
      <label>Day (UTC)<input type="date" name="day" value="{day or ""}"></label>
      <label>Status<select name="status"><option value="">All statuses</option>{statuses}</select>
      </label><button>Filter events</button>
    </form>{listing}<nav aria-label="History pages">{previous}{following}</nav></html>"""
