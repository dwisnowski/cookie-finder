"""Background JPEG save + push so the camera capture thread stays lean."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from cookie_finder.notifications import motion_alerts, motion_burst_recording, motion_notify, motion_snapshot_archive
from cookie_finder.notifications.motion_contours import (
    Box,
    boxes_from_contours,
    contours_from_boxes,
)

_BURST_QUEUE_MAX = 12


@dataclass
class _Job:
    frame: np.ndarray
    boxes: list[Box]
    save_local: bool
    notify: bool


@dataclass
class _BurstFrameJob:
    frame: np.ndarray
    boxes: list[Box]


_lock = threading.Lock()
_pending: _Job | None = None
_burst_queue: deque[_BurstFrameJob] = deque()
_burst_finalize_pending = False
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


def burst_queue_max() -> int:
    return _BURST_QUEUE_MAX


def burst_queue_depth() -> int:
    with _lock:
        return len(_burst_queue)


def enqueue_burst_frame(frame: np.ndarray, contours: list) -> None:
    if not motion_burst_recording.burst_enabled():
        return
    boxes = boxes_from_contours(contours)
    job = _BurstFrameJob(frame.copy(), boxes)
    with _lock:
        while len(_burst_queue) >= _BURST_QUEUE_MAX:
            _burst_queue.popleft()
        _burst_queue.append(job)
    _wake.set()


def enqueue_burst_finalize() -> None:
    if not motion_burst_recording.burst_enabled():
        return
    global _burst_finalize_pending
    with _lock:
        _burst_finalize_pending = True
    _wake.set()


def _process_burst_frame(job: _BurstFrameJob) -> bool:
    reserved = motion_burst_recording.reserve_frame_name()
    if reserved is None:
        return False
    path, _name = reserved
    contours = contours_from_boxes(job.boxes)
    jpeg = motion_burst_recording.encode_burst_frame(job.frame, contours)
    if not jpeg:
        return False
    return motion_burst_recording.write_staging_jpeg(path, jpeg)


def _process_burst_finalize() -> bool:
    burst_id = motion_burst_recording.finalize_session()
    if burst_id:
        motion_alerts.request_status_broadcast()
        return True
    return False


def _drain_burst_queue() -> bool:
    """Process burst jobs; returns True if any burst work ran."""
    global _burst_finalize_pending
    did_work = False
    while True:
        with _lock:
            frame_job = _burst_queue.popleft() if _burst_queue else None

        if frame_job is not None:
            try:
                if _process_burst_frame(frame_job):
                    did_work = True
            except Exception as exc:
                print(f"[motion-worker] burst frame failed: {exc}")
            time.sleep(0)
            continue

        with _lock:
            if not _burst_finalize_pending:
                break
            _burst_finalize_pending = False

        try:
            if _process_burst_finalize():
                did_work = True
        except Exception as exc:
            print(f"[motion-worker] burst finalize failed: {exc}")
        break

    return did_work


def _loop() -> None:
    global _pending
    while True:
        _wake.wait(timeout=1.0)
        _wake.clear()
        while True:
            try:
                _drain_burst_queue()
            except Exception as exc:
                print(f"[motion-worker] burst queue error: {exc}")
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