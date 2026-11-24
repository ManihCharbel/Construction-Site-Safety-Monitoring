"""Daily alert counts for the offline hub."""

from datetime import date, timedelta
from html import escape


def dashboard_page(rows: list[tuple[str, str, str, int]], day: date) -> str:
    today = day.isoformat()
    yesterday = (day - timedelta(days=1)).isoformat()
    current = 0
    previous = 0
    alerts = []
    demo = []
    for camera, kind, row_day, total in rows:
        is_demo = camera.startswith("demo-")
        if not is_demo:
            if row_day == today:
                current += total
            else:
                previous += total
        label = escape(kind.replace("_", " ").title())
        row = (
            f"<tr><td>{escape(row_day)}</td><td>{escape(camera)}</td>"
            f"<td>{label}</td><td>{total}</td></tr>"
        )
        (demo if is_demo else alerts).append(row)

    def table(body: list[str]) -> str:
        if not body:
            return "<p>No alerts in this period.</p>"
        return (
            '<table><thead><tr><th scope="col">Day (UTC)</th><th scope="col">Camera</th>'
            '<th scope="col">Type</th><th scope="col">Alerts</th></tr></thead>'
            f"<tbody>{''.join(body)}</tbody></table>"
        )

    trend = "Higher" if current > previous else "Lower" if current < previous else "Steady"
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Safety dashboard</title><style>
    body{{font:1rem system-ui;max-width:52rem;margin:1.25rem auto;padding:0 1rem}}
    table{{width:100%;border-collapse:collapse}} td,th{{text-align:left;padding:.5rem .25rem;
    border-bottom:1px solid #aaa;overflow-wrap:anywhere}}
    </style>
    <nav><a href="/history">Event history</a></nav>
    <h1>Safety dashboard</h1>
    <p>Node status unavailable</p>
    <h2>Alert trend</h2>
    <p>{trend}. {current} on {today} so far and {previous} on {yesterday}
    through the same UTC time.</p>
    <h2>Alerts by day, camera and type</h2>{table(alerts)}
    <h2>Demonstration alerts</h2>{table(demo)}</html>"""
