"""SQLite metadata plus immutable evidence files; retries are idempotent."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime
from io import BytesIO
from pathlib import Path
from typing import BinaryIO

from edge_camera.schema import Event, EventType


class Conflict(ValueError):
    pass


FILE_CHUNK_BYTES = 64 * 1024


class EventStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS events (
                id TEXT PRIMARY KEY, payload TEXT NOT NULL,
                notified INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'new')""")
            db.execute("""CREATE TABLE IF NOT EXISTS cameras (
                id TEXT PRIMARY KEY, last_seen TEXT NOT NULL,
                fps REAL, temp_c REAL, source TEXT)""")

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.root / "events.sqlite", timeout=30)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def get(self, event_id: str) -> Event | None:
        with self.connect() as db:
            row = db.execute("SELECT payload FROM events WHERE id=?", (event_id,)).fetchone()
        return Event.from_dict(json.loads(row[0])) if row else None

    def review_status(self, event_id: str) -> str:
        with self.connect() as db:
            row = db.execute("SELECT status FROM events WHERE id=?", (event_id,)).fetchone()
        return row[0] if row else "new"

    def review(self, event_id: str, status: str) -> bool:
        with self.connect() as db:
            result = db.execute("UPDATE events SET status=? WHERE id=?", (status, event_id))
            return result.rowcount == 1

    def history(
        self,
        *,
        camera: str,
        event_type: EventType | None,
        day: date | None,
        status: str,
        limit: int,
        offset: int,
    ) -> list[tuple[Event, str]]:
        clauses = ["1=1"]
        values = []
        for condition, value in (
            ("json_extract(payload, '$.camera_id')=?", camera),
            ("json_extract(payload, '$.type')=?", event_type),
            ("status=?", status),
        ):
            if value:
                clauses.append(condition)
                values.append(value)
        timestamp = "julianday(json_extract(payload, '$.confirmed_at'))"
        if day is not None:
            clauses.append("date(json_extract(payload, '$.confirmed_at'))=?")
            values.append(day.isoformat())
        with self.connect() as db:
            rows = db.execute(
                f"SELECT payload,status FROM events WHERE {' AND '.join(clauses)} "
                f"ORDER BY {timestamp} DESC,id DESC LIMIT ? OFFSET ?",
                (*values, limit, offset),
            ).fetchall()
        return [(Event.from_dict(json.loads(row[0])), row[1]) for row in rows]

    def dashboard_counts(self, start: datetime, end: datetime) -> list[tuple[str, str, str, int]]:
        with self.connect() as db:
            rows = db.execute(
                """SELECT json_extract(payload, '$.camera_id') AS camera,
                          json_extract(payload, '$.type') AS kind,
                          date(json_extract(payload, '$.confirmed_at')) AS day,
                          count(*) AS total
                   FROM events
                   WHERE julianday(json_extract(payload, '$.confirmed_at')) >= julianday(?)
                     AND julianday(json_extract(payload, '$.confirmed_at')) < julianday(?)
                   GROUP BY day, camera, kind ORDER BY day DESC, camera, kind""",
                (start.isoformat(), end.isoformat()),
            ).fetchall()
        return [(row["camera"], row["kind"], row["day"], row["total"]) for row in rows]

    def save(self, event: Event, photos: dict[str, bytes]) -> bool:
        expected = {
            event.evidence.first_photo,
            event.evidence.clearest_photo,
            event.evidence.last_photo,
        }
        if set(photos) != expected:
            raise ValueError("store requires exactly the event's three declared photos")
        payload = json.dumps(event.to_dict(), sort_keys=True)
        folder = self.root / event.event_id
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            previous = db.execute(
                "SELECT payload FROM events WHERE id=?", (event.event_id,)
            ).fetchone()
            if previous and previous[0] != payload:
                raise Conflict("event ID already belongs to different metadata")
            folder.mkdir(exist_ok=True)
            for name, content in photos.items():
                self._file(folder / name, content)
            if previous:
                return False
            db.execute("INSERT INTO events(id,payload) VALUES (?,?)", (event.event_id, payload))
        return True

    @staticmethod
    def _file(path: Path, content: bytes) -> None:
        EventStore._file_stream(path, BytesIO(content))

    @staticmethod
    def _file_stream(path: Path, content: BinaryIO) -> None:
        if path.exists():
            with path.open("rb") as previous:
                while chunk := content.read(FILE_CHUNK_BYTES):
                    if previous.read(len(chunk)) != chunk:
                        raise Conflict("evidence name already has different content")
                if previous.read(1):
                    raise Conflict("evidence name already has different content")
            return
        descriptor, name = tempfile.mkstemp(prefix=".upload-", dir=path.parent)
        temporary = Path(name)
        try:
            with os.fdopen(descriptor, "wb") as out:
                while chunk := content.read(FILE_CHUNK_BYTES):
                    out.write(chunk)
                out.flush()
                os.fsync(out.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def save_clip(self, event: Event, content: bytes | BinaryIO) -> None:
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            stream = BytesIO(content) if isinstance(content, bytes) else content
            self._file_stream(self.root / event.event_id / event.evidence.clip, stream)

    def events_since(self, start: datetime) -> list[tuple[Event, str, bool]]:
        """Events confirmed at or after `start`, newest first, with review status and push state."""
        with self.connect() as db:
            rows = db.execute(
                """SELECT payload,status,notified FROM events
                   WHERE julianday(json_extract(payload, '$.confirmed_at')) >= julianday(?)
                   ORDER BY julianday(json_extract(payload, '$.confirmed_at')) DESC, id DESC""",
                (start.isoformat(),),
            ).fetchall()
        return [(Event.from_dict(json.loads(r[0])), r[1], bool(r[2])) for r in rows]

    def heartbeat(
        self, camera_id: str, seen: datetime, fps: float | None, temp_c: float | None, source: str
    ) -> None:
        with self.connect() as db:
            db.execute(
                """INSERT INTO cameras(id,last_seen,fps,temp_c,source) VALUES (?,?,?,?,?)
                   ON CONFLICT(id) DO UPDATE SET last_seen=excluded.last_seen,
                   fps=excluded.fps, temp_c=excluded.temp_c, source=excluded.source""",
                (camera_id, seen.isoformat(), fps, temp_c, source),
            )

    def cameras(self) -> list[dict]:
        with self.connect() as db:
            rows = db.execute("SELECT id,last_seen,fps,temp_c,source FROM cameras").fetchall()
        return [dict(row) for row in rows]

    def pending_notifications(self) -> list[Event]:
        with self.connect() as db:
            rows = db.execute("SELECT payload FROM events WHERE notified=0").fetchall()
        return [Event.from_dict(json.loads(row[0])) for row in rows]

    def notified(self, event_id: str) -> None:
        with self.connect() as db:
            db.execute("UPDATE events SET notified=1 WHERE id=?", (event_id,))
