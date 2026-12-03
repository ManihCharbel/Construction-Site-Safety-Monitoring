"""Offline hub foundation: event reception, delayed clips and an evidence page."""

from __future__ import annotations

import asyncio
import json
import math
import os
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime, timedelta
from html import escape
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi import Path as Path_
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from pydantic import BaseModel, Field

from edge_camera.schema import Event, EventType
from site_server.dashboard import dashboard_page
from site_server.notify import publish_pending
from site_server.officer import (
    PAGE_SIZE,
    HistoryStatus,
    ReviewDecision,
    event_title,
    history_page,
    review_form,
)
from site_server.store import Conflict, EventStore


class Heartbeat(BaseModel):
    fps: float | None = None
    temp_c: float | None = None
    source: str = Field("video", max_length=16)


def create_app(data_dir: Path | None = None, *, notifications: bool = True) -> FastAPI:
    root = data_dir or Path(
        os.environ.get("SITE_SAFETY_DATA", os.environ.get("HUB_DATA_DIR", "data/hub"))
    )
    max_bytes = int(os.environ.get("SITE_SAFETY_MAX_FILE_BYTES", str(32 * 1024 * 1024)))
    store: EventStore | None = None

    def get_store() -> EventStore:
        nonlocal store
        if store is None:
            store = EventStore(root)
        return store

    async def notify_loop() -> None:
        while True:
            await asyncio.to_thread(
                publish_pending,
                get_store(),
                os.environ.get("NTFY_URL", ""),
                os.environ.get("NTFY_TOPIC", "site-alerts"),
                os.environ.get(
                    "SITE_SAFETY_PUBLIC_URL",
                    os.environ.get("HUB_PUBLIC_URL", "http://hub.local:8000"),
                ).rstrip("/"),
            )
            await asyncio.sleep(10)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        get_store()
        task = asyncio.create_task(notify_loop()) if notifications else None
        yield
        if task:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    app = FastAPI(title="Site Safety Hub", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/", include_in_schema=False)
    def home() -> RedirectResponse:
        return RedirectResponse("/history")

    @app.get("/history", response_class=HTMLResponse)
    def history(
        camera: Annotated[str, Query(max_length=128)] = "",
        event_type: Annotated[EventType | Literal[""], Query(alias="type")] = "",
        day: date | Literal[""] = "",
        status: HistoryStatus = "",
        page: Annotated[int, Query(ge=1, le=1_000_000)] = 1,
    ) -> str:
        rows = get_store().history(
            camera=camera,
            event_type=event_type or None,
            day=day or None,
            status=status,
            limit=PAGE_SIZE + 1,
            offset=(page - 1) * PAGE_SIZE,
        )
        return history_page(rows, camera, event_type or None, day or None, status, page)

    @app.get("/dashboard", response_class=HTMLResponse)
    def dashboard() -> str:
        now = datetime.now(UTC)
        midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
        previous = timedelta(days=1)
        store = get_store()
        rows = store.dashboard_counts(midnight, now)
        rows += store.dashboard_counts(midnight - previous, now - previous)
        return dashboard_page(rows, now.date())

    @app.get("/site", include_in_schema=False)
    def site_dashboard() -> FileResponse:
        return FileResponse(Path(__file__).parent / "static" / "site_dashboard.html")

    offline_after = float(os.environ.get("SITE_SAFETY_CAMERA_OFFLINE_SECONDS", "90"))

    @app.post("/api/cameras/{camera_id}/heartbeat")
    def camera_heartbeat(
        camera_id: Annotated[str, Path_(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")],
        report: Heartbeat,
    ) -> dict[str, str]:
        fps = report.fps if report.fps is not None and math.isfinite(report.fps) else None
        temp = report.temp_c if report.temp_c is not None and math.isfinite(report.temp_c) else None
        get_store().heartbeat(camera_id, datetime.now(UTC), fps, temp, report.source)
        return {"status": "ok"}

    @app.get("/api/site")
    def site_data(days: Annotated[int, Query(ge=1, le=90)] = 7) -> dict:
        """Everything the dashboard shows: recent events with review state, and camera health."""
        now = datetime.now(UTC)
        midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
        store = get_store()
        events = []
        for event, status, notified in store.events_since(midnight - timedelta(days=days)):
            files = f"/events/{event.event_id}/files/"
            ev = event.evidence
            events.append(
                {
                    "id": event.event_id,
                    "camera": event.camera_id,
                    "type": event.type.value,
                    "severity": event.severity.value,
                    "zone": event.zone,
                    "first_seen": event.first_seen.isoformat(),
                    "confirmed_at": event.confirmed_at.isoformat(),
                    "last_seen": event.last_seen.isoformat(),
                    "status": status,
                    "notified": notified,
                    "photos": {
                        "first": files + ev.first_photo,
                        "clearest": files + ev.clearest_photo,
                        "last": files + ev.last_photo,
                    },
                    "clip": files + ev.clip,
                    "clip_ready": (root / event.event_id / ev.clip).is_file(),
                }
            )
        cameras = []
        for cam in store.cameras():
            seen = datetime.fromisoformat(cam["last_seen"])
            cameras.append({**cam, "online": (now - seen).total_seconds() <= offline_after})
        return {
            "now": now.isoformat(),
            "offline_after_seconds": offline_after,
            "ntfy_enabled": notifications and bool(os.environ.get("NTFY_URL")),
            "cameras": cameras,
            "events": events,
        }

    def require_event(event_id: str) -> Event:
        event = get_store().get(event_id)
        if event is None:
            raise HTTPException(404, "event not found")
        return event

    async def read_file(file: UploadFile) -> bytes:
        content = bytearray()
        try:
            while chunk := await file.read(min(max_bytes + 1, 1024 * 1024)):
                content.extend(chunk)
                if len(content) > max_bytes:
                    raise HTTPException(413, "evidence file too large")
        finally:
            await file.close()
        if not content:
            raise HTTPException(422, "empty evidence file")
        return bytes(content)

    async def validate_clip(event: Event, file: UploadFile) -> None:
        if file.filename != event.evidence.clip:
            raise HTTPException(422, "clip filename differs from event")
        size = file.size
        if size is None:
            size = await asyncio.to_thread(file.file.seek, 0, os.SEEK_END)
            await file.seek(0)
        if size > max_bytes:
            raise HTTPException(413, "evidence file too large")
        header = await file.read(12)
        if len(header) < 12 or header[4:8] != b"ftyp":
            raise HTTPException(422, "clip must be MP4")
        await file.seek(0)

    @app.post("/events")
    async def receive(
        event: Annotated[str, Form()],
        photos: Annotated[list[UploadFile] | None, File()] = None,
        first_photo: Annotated[UploadFile | None, File()] = None,
        clearest_photo: Annotated[UploadFile | None, File()] = None,
        last_photo: Annotated[UploadFile | None, File()] = None,
        clip: Annotated[UploadFile | None, File()] = None,
    ) -> dict:
        try:
            parsed = Event.from_dict(json.loads(event))
            if not all(math.isfinite(value) for value in parsed.box.as_list()):
                raise ValueError("event box coordinates must be finite")
        except (ValueError, TypeError, KeyError) as exc:
            raise HTTPException(422, str(exc)) from exc
        expected = {
            parsed.evidence.first_photo,
            parsed.evidence.clearest_photo,
            parsed.evidence.last_photo,
        }
        named = [first_photo, clearest_photo, last_photo]
        if photos is not None and any(p is not None for p in named):
            raise HTTPException(422, "use either named photo fields or repeated photos, not both")
        if photos is None:
            if any(p is None for p in named):
                raise HTTPException(422, "upload all three named photo fields")
            photos = named
        if len(photos) != 3 or {p.filename for p in photos} != expected:
            raise HTTPException(422, "upload exactly the three declared photos")
        contents = {}
        for photo in photos:
            content = await read_file(photo)
            if not content.startswith(b"\xff\xd8\xff"):
                raise HTTPException(422, "photos must be JPEG")
            contents[photo.filename] = content
        try:
            if clip is not None:
                await validate_clip(parsed, clip)
            store = get_store()
            created = await asyncio.to_thread(store.save, parsed, contents)
            if clip is not None:
                await asyncio.to_thread(store.save_clip, parsed, clip.file)
        except Conflict as exc:
            raise HTTPException(409, str(exc)) from exc
        finally:
            if clip is not None:
                await clip.close()
        return {
            "event_id": parsed.event_id,
            "created": created,
            "status": "created" if created else "duplicate",
        }

    @app.get("/events/{event_id}/metadata")
    def event_json(event_id: str) -> dict:
        event = require_event(event_id)
        return {
            "event": event.to_dict(),
            "clip_pending": not (root / event.event_id / event.evidence.clip).exists(),
        }

    @app.put("/events/{event_id}/clip")
    async def upload_clip(event_id: str, file: Annotated[UploadFile, File()]) -> dict:
        event = require_event(event_id)
        try:
            await validate_clip(event, file)
            await asyncio.to_thread(get_store().save_clip, event, file.file)
        except Conflict as exc:
            raise HTTPException(409, str(exc)) from exc
        finally:
            await file.close()
        return {"event_id": event_id, "clip_pending": False}

    @app.post("/events/{event_id}/clip")
    async def legacy_clip(event_id: str, clip: Annotated[UploadFile, File()]) -> dict:
        return await upload_clip(event_id, clip)

    @app.get("/events/{event_id}/files/{filename}")
    def evidence_file(event_id: str, filename: str) -> FileResponse:
        event = require_event(event_id)
        if filename not in event.evidence.as_dict().values():
            raise HTTPException(404, "evidence not declared")
        path = root / event.event_id / filename
        if not path.is_file():
            raise HTTPException(404, "evidence pending")
        media_type = "video/mp4" if filename == event.evidence.clip else "image/jpeg"
        return FileResponse(
            path, media_type=media_type, headers={"X-Content-Type-Options": "nosniff"}
        )

    @app.get("/events/{event_id}/view", response_class=HTMLResponse)
    def view(event_id: str) -> str:
        event = require_event(event_id)
        demo = event.camera_id.startswith("demo-")
        title = event_title(event)
        tier = "PPE not evaluated" if demo else event.severity.value.upper()
        prefix = f"/events/{escape(event.event_id)}/files/"
        photos = "".join(
            f'<img alt="{role}" src="{prefix}{escape(name)}">'
            for role, name in event.evidence.as_dict().items()
            if role != "clip"
        )
        clip = (
            (
                f'<video controls preload="metadata" src="{prefix}{escape(event.evidence.clip)}">'
                "</video>"
            )
            if (root / event.event_id / event.evidence.clip).is_file()
            else ("<p>Video pending. Reload after the upload arrives.</p>")
        )
        return f"""<!doctype html><html lang="en"><meta charset="utf-8">
        <meta name="viewport" content="width=device-width,initial-scale=1">
        <title>Safety event</title><style>
        body{{font:18px system-ui;max-width:900px;margin:20px auto;padding:0 16px}}
        img,video{{width:100%;height:auto;margin:8px 0}}
        button{{font:inherit;padding:.6rem;margin:0 .4rem .5rem 0}} </style>
        <nav><a href="/history">Event history</a></nav>
        <h1>{escape(title)}</h1>
        <p>{escape(tier)} · Camera {escape(event.camera_id)}</p>
        <p>{escape(event.confirmed_at.isoformat())} · Zone: {escape(event.zone or "—")}</p>
        {review_form(event, get_store().review_status(event_id))}{photos}{clip}</html>"""

    @app.post("/events/{event_id}/review")
    def review(
        event_id: str, decision: Annotated[ReviewDecision, Form()], request: Request
    ) -> RedirectResponse:
        origin = request.headers.get("origin")
        if request.headers.get("sec-fetch-site") == "cross-site" or (
            origin is not None and origin != f"{request.url.scheme}://{request.url.netloc}"
        ):
            raise HTTPException(403, "review must come from the officer app")
        require_event(event_id)
        get_store().review(event_id, decision)
        return RedirectResponse(f"/events/{event_id}/view", status_code=303)

    @app.get("/events/{event_id}", response_model=None)
    def compatible_event(event_id: str, request: Request) -> dict | HTMLResponse:
        # Existing phone links open this URL; programmatic clients retain JSON.
        if "text/html" in request.headers.get("accept", "").lower():
            return HTMLResponse(view(event_id))
        return event_json(event_id)

    return app


app = create_app()
