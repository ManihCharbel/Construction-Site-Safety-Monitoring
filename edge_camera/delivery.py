"""Retry durable event uploads without blocking camera inference."""

import logging
from threading import Event, Thread

from edge_camera.uploader import UploadQueue

log = logging.getLogger(__name__)


class DeliveryWorker:
    def __init__(self, queue: UploadQueue, retry_seconds: float) -> None:
        self.queue = queue
        self.retry_seconds = retry_seconds
        self.stopping = Event()
        self.ready = Event()
        self.thread = Thread(target=self._run, name="event-delivery", daemon=True)

    def start(self) -> None:
        self.thread.start()
        self.wake()

    def wake(self) -> None:
        self.ready.set()

    def close(self) -> None:
        self.stopping.set()
        self.ready.set()
        self.thread.join()
        for error in self.queue.drain():
            log.warning("delivery pending at shutdown: %s", error)

    def _run(self) -> None:
        while not self.stopping.is_set():
            self.ready.clear()
            for error in self.queue.drain(stop=self.stopping.is_set):
                log.warning("delivery pending: %s", error)
            self.ready.wait(self.retry_seconds)
