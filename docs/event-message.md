# Event message

The message a camera node sends to the hub for one confirmed violation. Node, hub and eval all read and write this format. The code that defines it is `Event` in `edge_camera/schema.py`; this page and that class must match, and a test checks that the example below parses.

Changing this format needs one PR that updates the node, the hub, the eval harness and this page together (AGENTS.md rule 8). Bump `schema_version` on any change that an old reader would get wrong.

## Example

```json
{
  "schema_version": 1,
  "event_id": "cam1-20261027-104209-001",
  "camera_id": "cam1",
  "type": "no_helmet",
  "severity": "urgent",
  "zone": null,
  "first_seen": "2026-10-27T10:42:07.200+00:00",
  "confirmed_at": "2026-10-27T10:42:09.000+00:00",
  "last_seen": "2026-10-27T10:42:31.400+00:00",
  "box": [412.0, 180.0, 488.0, 390.0],
  "evidence": {
    "first_photo": "first.jpg",
    "clearest_photo": "clearest.jpg",
    "last_photo": "last.jpg",
    "clip": "clip.mp4"
  }
}
```

The phone push for this event reads roughly: **URGENT: No helmet, cam1**, with `first.jpg` attached.

## Fields

All fields are required. Unknown fields are rejected, so a typo fails loudly instead of being dropped.

| Field | Type | Meaning |
|---|---|---|
| `schema_version` | integer | Format version. Currently `1` |
| `event_id` | string | Unique per event. Built by the node as `<camera_id>-<YYYYMMDD>-<HHMMSS>-<nnn>` from `confirmed_at` and a counter. Letters, digits, `_`, `-`, `.` only; used as the event's folder name on the hub |
| `camera_id` | string | Which camera. Lower-case letters, digits, `_` and `-`, at most 64 characters. Matches `configs/cameras/<camera_id>.yaml` |
| `type` | string | One of the four event types below |
| `severity` | string | `urgent` or `standard`, taken from `rules.severity` in `configs/default.yaml` |
| `zone` | string or null | Restricted zone name for `in_restricted_zone`; the machine label (for example `excavator`) for `in_machine_danger_zone`; `null` for PPE events outside any zone |
| `first_seen` | string | When the violation was first flagged in the vote window |
| `confirmed_at` | string | When the persistence vote confirmed it |
| `last_seen` | string | Time of the last-seen photo |
| `box` | 4 numbers | The worker's box at confirmation, in full-resolution pixels: `[x1, y1, x2, y2]` (left, top, right, bottom) |
| `evidence` | object | File names of the photos and clip (below) |

Times are ISO 8601 with milliseconds and a time zone offset. `first_seen <= confirmed_at <= last_seen`.

### Event types

| `type` | Officer sees | Default severity |
|---|---|---|
| `no_helmet` | No helmet | urgent |
| `no_vest` | No vest | standard |
| `in_machine_danger_zone` | Too close to an active machine | urgent |
| `in_restricted_zone` | In a restricted zone | standard |

These are the only violations the system reports (D1). The third severity tier in the architecture doc, trend, is computed by the hub dashboard from stored events. Nodes never send it.

### Evidence

| Field | Meaning |
|---|---|
| `first_photo` | Frame where the violation was first confirmed |
| `clearest_photo` | Frame where the worker was seen most clearly |
| `last_photo` | Last frame the violation was seen |
| `clip` | A few seconds before and after confirmation (`rules.clip_before_seconds`, `rules.clip_after_seconds`) |

Each photo has the worker boxed in red with a label such as "No helmet", and the outline of any danger zone drawn (doc 2.6).

Values are plain file names relative to the event's folder: no slashes and no `..`. The four names must be different.

## Delivery order

Photos come first and the clip follows once it is encoded (doc 2.7):

1. The node sends the message together with the three photos.
2. The hub stores the event, marks the clip as pending and publishes the ntfy push.
3. The node encodes the clip and uploads it under the same `event_id`.
4. If the link drops, everything waits in the node's upload queue and is sent on reconnect. The hub ignores a repeat of an `event_id` it already holds.

The exact endpoints are defined in S0-4b and S4-2.

## Owned by the hub, not in the message

- `status`: `new`, `confirmed` or `false_alarm`, set by the officer in the web app.
- When each file arrived.

## Never in the message

No worker ID, track ID, name, face crop or embedding (D5, D10, AGENTS.md rule 3). The officer identifies the worker from the photos.
