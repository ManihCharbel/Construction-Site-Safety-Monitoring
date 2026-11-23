"""Durable photos-first upload queue. Files stay on disk until acknowledged."""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

from edge_camera.schema import Event


def multipart(fields: dict[str, str], files: list[tuple[str, Path, str]]) -> tuple[bytes, str]:
    boundary = "site-safety-" + uuid4().hex
    parts = []
    for name, value in fields.items():
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'.encode()
            + value.encode()
            + b"\r\n"
        )
    for name, path, media in files:
        header = (
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; '
            f'filename="{path.name}"\r\nContent-Type: {media}\r\n\r\n'
        )
        parts.append(header.encode() + path.read_bytes() + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


class UploadQueue:
    def __init__(self, root: Path, hub_url: str) -> None:
        self.root, self.hub_url = root, hub_url.rstrip("/")
        root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _write(path: Path, data: dict) -> None:
        temporary = path.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8") as out:
            json.dump(data, out)
            out.flush()
            os.fsync(out.fileno())
        temporary.replace(path)

    def enqueue(self, folder: Path) -> None:
        event = Event.from_dict(json.loads((folder / "event.json").read_text(encoding="utf-8")))
        path = self.root / f"{event.event_id}.json"
        if path.exists():
            previous = json.loads(path.read_text(encoding="utf-8"))
            if Path(previous["folder"]).resolve() != folder.resolve():
                raise ValueError("event ID is already queued from another folder")
            return
        self._write(path, {"folder": str(folder.resolve()), "photos_sent": False})

    @contextmanager
    def _lock(self):
        # OS advisory locks are released on process death; a stale file is harmless.
        with (self.root / ".drain.lock").open("a+b") as handle:
            if os.name == "nt":
                import msvcrt

                if handle.tell() == 0:
                    handle.write(b"0")
                    handle.flush()
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                yield
            finally:
                if os.name == "nt":
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def drain(self) -> list[str]:
        """One retry pass, serialized across uploader processes."""
        try:
            with self._lock():
                return self._drain_locked()
        except OSError as exc:
            return [f"queue is busy or inaccessible: {exc}"]

    def _drain_locked(self) -> list[str]:
        errors = []
        for path in sorted(self.root.glob("*.json")):
            try:
                state = json.loads(path.read_text(encoding="utf-8"))
                folder = Path(state["folder"])
                event = Event.from_dict(
                    json.loads((folder / "event.json").read_text(encoding="utf-8"))
                )
                if not state["photos_sent"]:
                    # Keep the named fields used by the existing s0-4b hub branch.
                    files = [
                        (role, folder / name, "image/jpeg")
                        for role, name in event.evidence.as_dict().items()
                        if role != "clip"
                    ]
                    self._send("POST", "/events", {"event": json.dumps(event.to_dict())}, files)
                    state["photos_sent"] = True
                    self._write(path, state)
                clip = folder / event.evidence.clip
                if clip.is_file():
                    try:
                        self._send(
                            "POST",
                            f"/events/{event.event_id}/clip",
                            {},
                            [("clip", clip, "video/mp4")],
                        )
                    except HTTPError as exc:
                        if exc.code == 404:
                            state["photos_sent"] = False
                            self._write(path, state)
                        raise
                    path.unlink()
            except (OSError, ValueError, KeyError, TypeError) as exc:
                errors.append(f"{path.name}: {exc}")
        return errors

    def _send(self, method: str, endpoint: str, fields: dict, files: list) -> None:
        body, content_type = multipart(fields, files)
        request = Request(
            self.hub_url + endpoint,
            data=body,
            headers={"Content-Type": content_type},
            method=method,
        )
        with urlopen(request, timeout=10) as response:
            response.read()
