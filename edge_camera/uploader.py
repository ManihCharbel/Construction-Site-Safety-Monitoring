"""Durable photos-first upload queue. Files stay on disk until acknowledged."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

from edge_camera.schema import Event

UPLOAD_CHUNK_BYTES = 64 * 1024


def multipart_stream(
    fields: dict[str, str], files: list[tuple[str, Path, str]]
) -> tuple[Iterator[bytes], str, int]:
    boundary = "site-safety-" + uuid4().hex
    parts: list[bytes | Path] = []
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
        parts.extend((header.encode(), path, b"\r\n"))
    parts.append(f"--{boundary}--\r\n".encode())
    lengths = [len(p) if isinstance(p, bytes) else p.stat().st_size for p in parts]

    def chunks() -> Iterator[bytes]:
        for part, length in zip(parts, lengths, strict=True):
            if isinstance(part, bytes):
                yield part
                continue
            # Evidence files are published atomically and remain immutable during retries.
            with part.open("rb") as stream:
                while length:
                    chunk = stream.read(min(length, UPLOAD_CHUNK_BYTES))
                    if not chunk:
                        raise OSError(f"evidence file shortened while sending: {part.name}")
                    yield chunk
                    length -= len(chunk)

    return chunks(), f"multipart/form-data; boundary={boundary}", sum(lengths)


def multipart(fields: dict[str, str], files: list[tuple[str, Path, str]]) -> tuple[bytes, str]:
    body, content_type, _ = multipart_stream(fields, files)
    return b"".join(body), content_type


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
        body, content_type, length = multipart_stream(fields, files)
        request = Request(
            self.hub_url + endpoint,
            data=body,
            headers={"Content-Type": content_type, "Content-Length": str(length)},
            method=method,
        )
        with closing(body), urlopen(request, timeout=10) as response:
            response.read()
