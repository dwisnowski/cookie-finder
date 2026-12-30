"""Background JPEG save + push so the camera capture thread stays lean."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import numpy as np

from cookie_finder.notifications import motion_alerts, motion_notify, motion_snapshot_archive
from cookie_finder.notifications.motion_contours import (
    Box,
    boxes_from_contours,
    contours_from_boxes,
)


@dataclass
class _Job:
    frame: np.ndarray
    boxes: list[Box]
    save_local: bool
    notify: bool


_lock = threading.Lock()
_pending: _Job | None = None
_wake = threading.Event()
_started = False


def start() -> None:
    global _started
    with _lock:
        if _started:
            return
        _started = True
    threading.Thread(target=_loop, name="motion-worker", daemon=True).start()


def enqueue(
    frame: np.ndarray,
    contours: list,
    *,
    save_local: bool,
    notify: bool,
) -> None:
    if not save_local and not notify:
        return
    boxes = boxes_from_contours(contours)
    job = _Job(frame.copy(), boxes, save_local, notify)
    global _pending
    with _lock:
        if _pending is None:
            _pending = job
        else:
            prev = _pending
            _pending = _Job(
                job.frame,
                job.boxes,
                save_local=prev.save_local or job.save_local,
                notify=prev.notify or job.notify,
            )
    _wake.set()


def _loop() -> None:
    global _pending
    while True:
        _wake.wait(timeout=1.0)
        _wake.clear()
        while True:
            with _lock:
                job = _pending
                _pending = None
            if job is None:
                break
            try:
                contours = contours_from_boxes(job.boxes)
                saved = False
                if job.save_local:
                    saved = motion_snapshot_archive.write_local(job.frame, contours) is not None
                if job.notify:
                    motion_notify.send_notify(job.frame, contours)
                if saved:
                    motion_alerts.request_status_broadcast()
            except Exception as exc:
                print(f"[motion-worker] job failed: {exc}")
            time.sleep(0)