"""Try the system on any video: upload it in the browser and watch the node's pipeline find
people and machines, judge helmets and vests, and confirm violations, frame by frame.

The demo runs the same NodePipeline as the camera node, with the same settings
(configs/default.yaml), on the frames the node would sample (node.target_fps). Uploaded videos
stay on this machine and are deleted when the demo stops. Zones need a calibrated camera, so the
demo checks helmets, vests and machines only.

Each confirmed violation is also sent to the hub, the safety officer's app, as a real event
with three photos and a clip, the way the camera node sends it. One command serves both on one
address, the demo under /demo/ and the hub's own pages beside it, and opens the browser:

    python -m scripts.fetch_release --only node   # the models, once
    python -m demo                                # http://127.0.0.1:8000/site

A single photo can be checked too (POST /demo/detect): one check, with each worker's helmet and
vest, but never an alert. Every endpoint is listed at /docs.
"""

from __future__ import annotations

import argparse
import base64
import os
import shutil
import tempfile
import threading
import time
import webbrowser
from collections.abc import Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse, Response, StreamingResponse
from pydantic import BaseModel
from starlette.routing import Route

from edge_camera.config import load_config
from edge_camera.delivery import DeliveryWorker
from edge_camera.event_evidence import EventEvidence
from edge_camera.geometry import CameraGeometry, project
from edge_camera.pipeline import FrameResult, NodePipeline
from edge_camera.schema import PPEState
from edge_camera.uploader import UploadQueue

ROOT = Path(__file__).resolve().parents[1]
PAGE = Path(__file__).with_name("index.html")
BOUNDARY = "frame"
MAX_UPLOAD_BYTES = 512 * 1024 * 1024
MAX_PHOTO_BYTES = 20 * 1024 * 1024
KEEP_SESSIONS = 3
DISPLAY_WIDTH = 960
# the hub shows a camera named demo-* as a stand-in with PPE not evaluated; this one is evaluated
CAMERA_ID = "upload"

# BGR, from the reference palette's status colours
GREEN, RED, AMBER = (122, 175, 27), (72, 73, 227), (0, 161, 237)
GREY, BLUE, WHITE = (132, 137, 138), (214, 120, 42), (255, 255, 255)
ZONE = (61, 60, 220)  # restricted zones, the status palette's critical red
DANGER = (21, 179, 251)  # danger zones around moving machines, the status warning amber
MARK = {PPEState.WEARING: "ok", PPEState.NOT_WEARING: "NO", PPEState.CANT_TELL: "?"}


class Measurement(BaseModel):
    """Ground references: points clicked on the first picture and their positions in metres."""

    pixels: list[list[float]]
    ground_m: list[list[float]]


class StartRequest(BaseModel):
    """Restricted zones drawn on the first picture (name -> polygon in the video's pixels) and,
    optionally, a ground measurement that turns on danger zones around moving machines."""

    zones: dict[str, list[list[float]]] = {}
    measurement: Measurement | None = None


@dataclass
class Session:
    """One uploaded video. A worker thread processes it whether or not a browser is watching,
    so every confirmed event is written and sent even if the page is closed."""

    path: Path
    size: tuple[int, int] = (0, 0)
    zones: dict[str, list[list[float]]] = field(default_factory=dict)
    measurement: dict[str, list[list[float]]] | None = None
    first: bytes | None = None
    started: bool = False
    frames: int = 0
    video_seconds: float = 0.0
    fps: float = 0.0
    done: bool = False
    error: str | None = None
    alerts: list[dict[str, Any]] = field(default_factory=list)
    snapshots: list[bytes] = field(default_factory=list)
    latest: bytes | None = None
    changed: threading.Condition = field(default_factory=threading.Condition)
    stop: threading.Event = field(default_factory=threading.Event)

    def publish(self, image: bytes | None = None, done: bool = False) -> None:
        with self.changed:
            if image is not None:
                self.latest = image
            self.done = self.done or done
            self.changed.notify_all()

    def frames_for_viewer(self) -> Iterator[bytes]:
        """Every newest frame as one part of an MJPEG stream, until the video ends."""
        shown = None
        while True:
            with self.changed:
                self.changed.wait_for(
                    lambda seen=shown: self.latest is not seen or self.done, timeout=1
                )
                image, finished = self.latest, self.done
            if image is not None and image is not shown:
                shown = image
                yield f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\n\r\n".encode() + image + b"\r\n"
            if finished and image is shown:
                return


def person_colour(result) -> tuple[tuple[int, int, int], str]:
    """Colour and label of one person: red if anything is missing, amber if anything is
    unclear, green if both items are worn."""
    states = (result.helmet, result.vest)
    label = f"helmet {MARK[result.helmet]}  vest {MARK[result.vest]}"
    if PPEState.NOT_WEARING in states:
        return RED, label
    if PPEState.CANT_TELL in states:
        return AMBER, label
    return GREEN, label


def box_with_label(
    img: np.ndarray, box, colour, label: str, scale: float, thickness: int = 2, below: bool = False
) -> None:
    """Draw a box given in full-resolution pixels on an image `scale` times that size, with its
    label above the box, or under it for an alert so the worker's own label stays visible."""
    x1, y1, x2, y2 = (int(round(v * scale)) for v in box.as_list())
    cv2.rectangle(img, (x1, y1), (x2, y2), colour, thickness)
    (w, h), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    top = min(img.shape[0] - h - base - 4, y2) if below else max(0, y1 - h - base - 4)
    cv2.rectangle(img, (x1, top), (x1 + w + 6, top + h + base + 4), colour, -1)
    cv2.putText(
        img, label, (x1 + 3, top + h + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA
    )


def draw_zones(img: np.ndarray, zones: dict[str, list[list[float]]], scale: float) -> None:
    """Restricted zones as a see-through red area with a dashed-looking outline and their name."""
    if not zones:
        return
    overlay = img.copy()
    polygons = {
        name: np.array([[x * scale, y * scale] for x, y in pts], dtype=np.int32)
        for name, pts in zones.items()
    }
    for poly in polygons.values():
        cv2.fillPoly(overlay, [poly], ZONE)
    cv2.addWeighted(overlay, 0.22, img, 0.78, 0, dst=img)
    for name, poly in polygons.items():
        cv2.polylines(img, [poly], True, ZONE, 2, cv2.LINE_AA)
        x, y = poly.min(axis=0)
        label = f"RESTRICTED: {name}"
        (w, h), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (int(x), int(y)), (int(x) + w + 6, int(y) + h + base + 4), ZONE, -1)
        cv2.putText(
            img,
            label,
            (int(x) + 3, int(y) + h + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            WHITE,
            1,
            cv2.LINE_AA,
        )


def ground_circle(camera: CameraGeometry, centre, radius: float, steps: int = 72) -> np.ndarray:
    """A circle on the ground, in metres, as the polygon it makes in the picture's pixels; the
    points beyond the camera's horizon are left out."""
    inverse = np.linalg.inv(camera.calibration.matrix)
    outline = []
    for k in range(steps):
        a = 2 * np.pi * k / steps
        try:
            outline.append(
                project(inverse, (centre[0] + radius * np.cos(a), centre[1] + radius * np.sin(a)))
            )
        except ValueError:
            continue
    return np.array(outline, dtype=np.float64)


def draw_danger(
    img: np.ndarray, camera: CameraGeometry, active, radii: dict[str, float], scale: float
) -> None:
    """The danger zone of every moving machine: its radius in metres drawn on the ground."""
    overlay = img.copy()
    outlines = []
    for machine in active:
        if machine.label not in radii or (centre := camera.position(machine)) is None:
            continue
        outline = ground_circle(camera, centre, radii[machine.label])
        if len(outline) >= 3:
            polygon = np.round(outline * scale).astype(np.int32)
            outlines.append((machine, polygon))
            cv2.fillPoly(overlay, [polygon], DANGER)
    if not outlines:
        return
    cv2.addWeighted(overlay, 0.18, img, 0.82, 0, dst=img)
    for machine, polygon in outlines:
        cv2.polylines(img, [polygon], True, DANGER, 2, cv2.LINE_AA)
        x1, _, _, y2 = (int(round(v * scale)) for v in machine.box.as_list())
        label = f"MOVING: {radii[machine.label]:g} m danger zone"
        (w, h), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        # at the foot of the machine, where the circle is centred, clear of its name on top
        top = min(img.shape[0] - h - base - 4, max(0, y2 - h - base - 4))
        x1 = max(0, min(img.shape[1] - w - 6, x1))
        cv2.rectangle(img, (x1, top), (x1 + w + 6, top + h + base + 4), DANGER, -1)
        cv2.putText(
            img,
            label,
            (x1 + 3, top + h + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )


def draw(
    frame: np.ndarray,
    result: FrameResult,
    width: int = DISPLAY_WIDTH,
    zones: dict[str, list[list[float]]] | None = None,
    camera: CameraGeometry | None = None,
    radii: dict[str, float] | None = None,
) -> np.ndarray:
    """The frame, shrunk to at most `width` pixels across, with the restricted zones, the
    danger zones of moving machines (when the ground is measured), every detection the
    pipeline saw and what it decided about it."""
    scale = min(1.0, width / frame.shape[1])
    img = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame.copy()
    draw_zones(img, zones or {}, scale)
    if camera is not None and camera.calibration is not None and radii:
        draw_danger(img, camera, result.active, radii, scale)
    judged = {id(r.detection): r for r in result.ppe}
    for g in result.gate:
        r = judged.get(id(g.detection))
        if r is not None:
            colour, label = person_colour(r)
        else:
            colour, label = GREY, g.reason.value.replace("_", " ") if g.reason else "person"
        box_with_label(img, g.detection.box, colour, label, scale)
    for d in result.detections:
        if not d.is_person:
            box_with_label(img, d.box, BLUE, d.label.replace("_", " "), scale)
    for c in result.confirmations:
        label = f"ALERT {c.event_type.value.replace('_', ' ')}"
        box_with_label(img, c.box, RED, label, scale, thickness=4, below=True)
    return img


def jpeg(img: np.ndarray, width: int = DISPLAY_WIDTH) -> bytes:
    if img.shape[1] > width:
        img = cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])))
    ok, data = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return data.tobytes()


def snapshot(img: np.ndarray, box, scale: float) -> bytes:
    """The alert's area of the drawn image, with some context around it."""
    x1, y1, x2, y2 = (v * scale for v in box.as_list())
    pad = 0.5 * max(x2 - x1, y2 - y1)
    h, w = img.shape[:2]
    crop = img[
        max(0, int(y1 - pad)) : min(h, int(y2 + pad)), max(0, int(x1 - pad)) : min(w, int(x2 + pad))
    ]
    return jpeg(crop if crop.size else img, width=320)


def rounded(box) -> list[float]:
    return [round(v, 1) for v in box.as_list()]


def describe(result: FrameResult, frame: np.ndarray) -> dict[str, Any]:
    """One photo's answer: each person with the gate's and the PPE check's decision, each
    machine, and the counts."""
    judged = {id(r.detection): r for r in result.ppe}
    workers = []
    for g in result.gate:
        r = judged.get(id(g.detection))
        workers.append(
            {
                "box": rounded(g.detection.box),
                "confidence": round(g.detection.confidence, 3),
                "checked": r is not None,
                "not_checked_because": g.reason.value if g.reason else None,
                "helmet": r.helmet.value if r else None,
                "vest": r.vest.value if r else None,
            }
        )
    machines = [
        {"label": d.label, "box": rounded(d.box), "confidence": round(d.confidence, 3)}
        for d in result.detections
        if not d.is_person
    ]
    counts = {
        "workers": len(workers),
        "checked": sum(w["checked"] for w in workers),
        "no_helmet": sum(w["helmet"] == PPEState.NOT_WEARING for w in workers),
        "no_vest": sum(w["vest"] == PPEState.NOT_WEARING for w in workers),
        "cant_tell": sum(PPEState.CANT_TELL in (w["helmet"], w["vest"]) for w in workers),
        "machines": len(machines),
    }
    return {
        "width": frame.shape[1],
        "height": frame.shape[0],
        "counts": counts,
        "workers": workers,
        "machines": machines,
    }


class Demo:
    def __init__(
        self,
        cfg: dict[str, Any],
        detector,
        judge,
        workdir: Path,
        delivery: DeliveryWorker | None = None,
        realtime: bool = True,
    ) -> None:
        self.cfg, self.detector, self.judge, self.workdir = cfg, detector, judge, workdir
        self.delivery, self.realtime = delivery, realtime
        self.sessions: dict[str, Session] = {}
        # one detector and one PPE model are shared; one frame goes through them at a time
        self.lock = threading.Lock()

    def add(
        self,
        path: Path,
        first: np.ndarray | None = None,
        start: bool = True,
    ) -> str:
        """Add a new video and, unless `start` is false, start processing it; an earlier one
        still running is stopped, and its confirmed events are still written and sent. A video
        added without starting waits for `start`, so restricted zones can be drawn on it."""
        for running in self.sessions.values():
            running.stop.set()
        key = uuid4().hex[:12]
        session = Session(path)
        if first is not None:
            session.size = (first.shape[1], first.shape[0])
            session.first = jpeg(first)
        self.sessions[key] = session
        while len(self.sessions) > KEEP_SESSIONS:
            old = self.sessions.pop(next(iter(self.sessions)))
            old.path.unlink(missing_ok=True)
        if start:
            self.start(session)
        return key

    def detect(self, frame: np.ndarray, annotated: bool = False) -> dict[str, Any]:
        """One photo through the node's pipeline, as the first check of a new video."""
        pipeline = NodePipeline(
            self.cfg, self.detector, self.judge, None, CAMERA_ID, datetime.now(UTC)
        )
        started = time.perf_counter()
        with self.lock:
            result = pipeline.process(frame, 0.0, 0)
        answer = describe(result, frame)
        answer["seconds"] = round(time.perf_counter() - started, 3)
        vote = self.cfg["vote"]
        answer["note"] = (
            "A photo is one check and never raises an alert. An alert needs the same problem in "
            f"{vote['required_flags']} of the last {vote['window_checks']} checks of a video."
        )
        if annotated:
            image = base64.b64encode(jpeg(draw(frame, result))).decode()
            answer["image"] = f"data:image/jpeg;base64,{image}"
        return answer

    def start(
        self,
        session: Session,
        zones: dict[str, list[list[float]]] | None = None,
        measurement: dict[str, list[list[float]]] | None = None,
    ) -> None:
        """Begin processing; `zones` are restricted polygons in the video's own pixels and
        `measurement` ground references ({"pixels", "ground_m"}) that turn on danger zones."""
        if session.started:
            raise ValueError("this video has already started")
        if zones or measurement:
            self.camera(session, zones or {}, measurement)  # refuse bad input before running
        session.zones = zones or {}
        session.measurement = measurement
        session.started = True
        threading.Thread(target=self.run, args=(session,), daemon=True).start()

    def camera(
        self,
        session: Session,
        zones: dict[str, list[list[float]]],
        measurement: dict[str, list[list[float]]] | None = None,
    ) -> CameraGeometry:
        """Without a measurement the zones stay on the picture, so only restricted zones work;
        with one the ground is mapped in metres and danger zones work too. A measurement from
        an internet video is an estimate: nothing on that ground was measured."""
        cfg: dict[str, Any] = {"image_size": list(session.size), "restricted_zones": zones}
        if measurement:
            cfg["reference_pixels"] = measurement["pixels"]
            cfg["reference_ground_m"] = measurement["ground_m"]
        return CameraGeometry.from_config(
            cfg,
            measurement is None,
            min_spread=self.cfg["geometry"]["calibration_min_spread"],
        )

    def run(self, session: Session) -> None:
        start = datetime.now(UTC)
        camera = (
            self.camera(session, session.zones, session.measurement)
            if session.zones or session.measurement
            else None
        )
        radii = self.cfg["geometry"]["danger_radius_m"]
        pipeline = NodePipeline(self.cfg, self.detector, self.judge, camera, CAMERA_ID, start)
        evidence = EventEvidence(self.cfg, start, self.workdir / "events", self.delivery)
        capture = cv2.VideoCapture(str(session.path))
        source_fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, round(source_fps / self.cfg["node"]["target_fps"]))
        started, index = time.perf_counter(), 0
        try:
            while not session.stop.is_set():
                ok, frame = capture.read()
                if not ok:
                    break
                if index % step == 0:
                    t = index / source_fps
                    with self.lock:
                        result = pipeline.process(frame, t, index)
                    evidence.step(result, frame)
                    img = draw(frame, result, zones=session.zones, camera=camera, radii=radii)
                    for c, out in zip(result.confirmations, result.outputs, strict=True):
                        # a merge repeats an open event; only new events and escalations alert
                        if out.kind == "merge":
                            continue
                        session.alerts.append(
                            {
                                "time": round(t, 1),
                                "type": c.event_type.value,
                                "severity": out.event.severity.value,
                                "kind": out.kind,
                                "event_id": out.event.event_id,
                            }
                        )
                        session.snapshots.append(
                            snapshot(img, c.box, img.shape[1] / frame.shape[1])
                        )
                    session.frames += 1
                    session.video_seconds = t
                    session.fps = session.frames / max(time.perf_counter() - started, 1e-6)
                    session.publish(jpeg(img))
                    if self.realtime:  # never faster than the video itself
                        session.stop.wait(max(0.0, t - (time.perf_counter() - started)))
                index += 1
        except Exception as exc:  # shown on the page instead of a silent stop
            session.error = str(exc)
        finally:
            capture.release()
            try:
                evidence.close()  # writes and sends the events still collecting their clip
            except Exception as exc:
                session.error = session.error or f"evidence: {exc}"
            session.publish(done=True)


def create_app(
    cfg: dict[str, Any],
    detector,
    judge,
    workdir: Path | None = None,
    hub_url: str | None = None,
    realtime: bool = True,
    hub_link: str | None = None,
) -> FastAPI:
    """`hub_url` turns on delivery: each confirmed event goes to that hub through the node's
    own upload queue. `hub_link` is the hub's address as the browser sees it: the same as
    `hub_url` by default, "" when the demo is mounted inside the hub."""
    hub_link = hub_url if hub_link is None else hub_link
    owned = workdir is None
    workdir = workdir or Path(tempfile.mkdtemp(prefix="site-safety-demo-"))
    workdir.mkdir(parents=True, exist_ok=True)
    delivery = (
        DeliveryWorker(UploadQueue(workdir / "queue", hub_url), cfg["delivery"]["retry_seconds"])
        if hub_url
        else None
    )
    demo = Demo(cfg, detector, judge, workdir, delivery, realtime)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if delivery:
            delivery.start()
        yield
        if delivery:
            delivery.close()
        if owned:
            shutil.rmtree(workdir, ignore_errors=True)

    app = FastAPI(title="Site safety demo", lifespan=lifespan)

    def session(key: str) -> Session:
        if key not in demo.sessions:
            raise HTTPException(404, "unknown video")
        return demo.sessions[key]

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def page() -> str:
        return PAGE.read_text(encoding="utf-8")

    @app.get("/settings", include_in_schema=False)
    def settings() -> dict[str, str | None]:
        return {"hub": hub_link}

    @app.post("/detect")
    def detect(file: UploadFile, annotated: bool = False) -> dict[str, Any]:
        """Check one photo (JPEG or PNG, up to 20 MB). Returns every person and machine found
        and, for each worker who passes the quality gate, helmet and vest as `wearing`,
        `not_wearing` or `cant_tell`. A photo never raises an alert; send a video to /videos
        for alerts. `annotated=true` adds the photo with the boxes drawn, as a JPEG data URL."""
        data = file.file.read(MAX_PHOTO_BYTES + 1)
        if len(data) > MAX_PHOTO_BYTES:
            raise HTTPException(413, "photo larger than 20 MB")
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise HTTPException(400, "not a photo this machine can read")
        return demo.detect(frame, annotated)

    @app.post("/videos")
    def upload(file: UploadFile, wait: bool = False) -> dict[str, Any]:
        """Start checking a video (up to 512 MB) the way a camera node would. Returns its id;
        follow it with /videos/{id}/status and /videos/{id}/stream. Each confirmed violation
        becomes an alert with three photos and a clip. `wait=true` keeps the video paused on
        its first picture until /start, so restricted zones can be drawn on it first."""
        suffix = Path(file.filename or "video.mp4").suffix.lower() or ".mp4"
        path = workdir / f"{uuid4().hex}{suffix}"
        size = 0
        with open(path, "wb") as out:
            while chunk := file.file.read(1 << 20):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    out.close()
                    path.unlink(missing_ok=True)
                    raise HTTPException(413, "video larger than 512 MB")
                out.write(chunk)
        capture = cv2.VideoCapture(str(path))
        ok, first = capture.read()
        capture.release()
        if not ok:
            path.unlink(missing_ok=True)
            raise HTTPException(400, "not a video this machine can read")
        key = demo.add(path, first, start=not wait)
        width, height = demo.sessions[key].size
        return {"id": key, "width": width, "height": height}

    @app.get("/videos/{key}/first.jpg")
    def first_picture(key: str) -> Response:
        image = session(key).first
        if image is None:
            raise HTTPException(404, "no picture")
        return Response(image, media_type="image/jpeg")

    @app.post("/videos/{key}/start")
    def start(key: str, request: StartRequest | None = None) -> dict[str, Any]:
        """Start a video uploaded with wait=true, with restricted zones in its own pixels."""
        s = session(key)
        zones = request.zones if request else {}
        measurement = request.measurement.model_dump() if request and request.measurement else None
        try:
            demo.start(s, {name.strip(): pts for name, pts in zones.items()}, measurement)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"started": True, "zones": list(s.zones), "measured": measurement is not None}

    @app.get("/videos/{key}/stream")
    def stream(key: str) -> StreamingResponse:
        """The video with every detection drawn, as an MJPEG stream (open it in an <img>)."""
        return StreamingResponse(
            session(key).frames_for_viewer(),
            media_type=f"multipart/x-mixed-replace; boundary={BOUNDARY}",
        )

    @app.post("/videos/{key}/stop")
    def stop(key: str) -> dict[str, bool]:
        """Stop processing; violations already confirmed still get their photos and clip."""
        session(key).stop.set()
        return {"stopping": True}

    @app.get("/videos/{key}/status")
    def status(key: str) -> dict[str, Any]:
        """Progress and the alerts confirmed so far."""
        s = session(key)
        return {
            "frames": s.frames,
            "video_seconds": round(s.video_seconds, 1),
            "fps": round(s.fps, 1),
            "done": s.done,
            "stopped": s.stop.is_set(),
            "error": s.error,
            "alerts": s.alerts,
            "zones": list(s.zones),
            "measured": s.measurement is not None,
        }

    @app.get("/videos/{key}/alerts/{n}.jpg")
    def alert_image(key: str, n: int) -> Response:
        snapshots = session(key).snapshots
        if not 0 <= n < len(snapshots):
            raise HTTPException(404, "unknown alert")
        return Response(snapshots[n], media_type="image/jpeg")

    return app


def ffmpeg_for_clips() -> None:
    """Clips need FFmpeg with libx264. Without one on PATH, use the binary the imageio-ffmpeg
    package ships, so the demo works on a laptop with nothing else installed."""
    if os.environ.get("FFMPEG_BINARY") or shutil.which("ffmpeg"):
        return
    try:
        import imageio_ffmpeg
    except ImportError:
        print("No FFmpeg found: events reach the hub with photos but no clip.")
        return
    os.environ["FFMPEG_BINARY"] = imageio_ffmpeg.get_ffmpeg_exe()


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    from edge_camera.detector import ExportedDetector
    from edge_camera.pipeline import ModelJudge
    from edge_camera.ppe_model import PPEModel
    from site_server.app import create_app as create_hub

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--hub-data", type=Path, default=ROOT / "data" / "demo-hub")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    missing = [
        p for p in (cfg["detector"]["model"], cfg["ppe"]["model"]) if not (ROOT / p).exists()
    ]
    if missing:
        parser.exit(
            1, f"missing models {missing}; run: python -m scripts.fetch_release --only node\n"
        )
    ffmpeg_for_clips()
    detector = ExportedDetector(ROOT / cfg["detector"]["model"], cfg["detector"])
    judge = ModelJudge(
        PPEModel(ROOT / cfg["ppe"]["model"], threads=cfg["detector"]["threads"]), cfg
    )
    # the demo delivers to the hub over HTTP, like a node; the browser reaches both on one origin
    local = f"http://127.0.0.1:{args.port}"
    os.environ.setdefault("SITE_SAFETY_PUBLIC_URL", f"http://{args.host}:{args.port}")
    app = create_hub(args.hub_data, notifications=False)
    demo_app = create_app(cfg, detector, judge, hub_url=local, hub_link="")
    # included rather than mounted, so /docs lists the hub's and the demo's endpoints together
    # and the demo's lifespan runs with the hub's
    app.include_router(demo_app.router, prefix="/demo")
    # the address alone opens the officer dashboard; the hub's own pages stay where they are
    app.router.routes.insert(0, Route("/", lambda request: RedirectResponse("/site")))
    url = f"http://{args.host}:{args.port}"
    print(f"Officer dashboard: {url}/site   API: {url}/docs")
    if not args.no_browser:
        threading.Timer(2.0, webbrowser.open, (url,)).start()
    uvicorn.run(app, host=args.host, port=args.port)
