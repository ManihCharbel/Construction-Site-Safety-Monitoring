# Event message

<!-- reader-summary:start -->

## Summary

The exact format of the message a camera node sends to the hub for one confirmed violation, with an example, every field explained, the four event types and their severity, the evidence files, the order in which photos and clip are delivered, and what is deliberately never included (no worker ID, no face, no embedding). The node, the hub and the evaluation all read this format, so changing it needs one change that updates all three.

## Definitions

| Term | Meaning |
| --- | --- |
| Event | One confirmed violation, sent as a short message with three highlighted photos and a short video clip. |
| Camera node | A small computer attached to one camera. It runs the whole analysis by itself, with no cloud and no server. |
| Hub | A second small computer on the site's local Wi-Fi. It receives events from the camera nodes, stores them and serves a web page to the safety officer. |
| ntfy | A small notification server that runs on the hub and pushes alerts to a phone over local Wi-Fi. |
| Violation | A worker breaking a safety rule: no helmet, no vest, standing in a restricted zone, or too close to an active machine. These four are the only things the system reports. |
| Bounding box | The rectangle around an object, given by its left, top, right and bottom pixel positions. Also just called a box. |
| Persistence vote | A violation must appear in several of the last few checks (for example 4 of 5) at the same place before it counts, so one bad frame cannot raise an alert. |
| Rules engine | Turns confirmed violations into events: one alert per violation at a place, a cooldown (30 seconds) before the same one can alert again, a severity level and an escalation if it continues. |
| Restricted zone | An area of the ground, drawn as a polygon on the camera's view, where workers must not be. |
| Danger zone | A circle of set radius around a machine that is moving. A worker inside it is flagged. A parked machine raises nothing. |
| Store and forward | If the Wi-Fi drops, the node keeps its events in a local queue and sends them when the link returns, so none is lost or duplicated. |
| Tracker and worker ID | A tracker follows each person through the video and gives them an ID. The project deliberately has none, to protect privacy. |
| Safety officer | The person who receives alerts on a phone, looks at the photos and confirms a real violation or dismisses a false alarm. Nothing is punished automatically. |
| H.264 and FFmpeg | H.264 is the video format phones play. FFmpeg is the program that encodes it. The Pi 5 has no hardware encoder, so a clip is encoded in software only after a violation is confirmed. |

<!-- reader-summary:end -->

---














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
