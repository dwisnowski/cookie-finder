"""Motion alert arming, detection loop hooks, and status API."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import numpy as np

from cookie_finder.camera.processor import ThermalProcessor
from cookie_finder.notifications import (
    motion_burst_recording,
    motion_notify,
    motion_snapshot_archive,
    motion_worker,
)

_ARMED_FILE = Path(
    os.environ.get(
        "COOKIE_FINDER_MOTION_ALERT_ARMED_FILE",
        "/var/lib/cookie-finder/motion-alerts-armed",
    )
)

_state_lock = threading.Lock()
_armed: bool | None = None
_last_qualifying_at = 0.0
_motion_active = False
_last_broadcast_active = False
_status_broadcast = None

_SYNC_ENV_KEYS = frozenset(
    {
        "COOKIE_FINDER_MOTION_ALERT_WEBHOOK",
        "COOKIE_FINDER_MOTION_ALERT_SECRET",
        "COOKIE_FINDER_PUBLIC_APP_URL",
        "COOKIE_FINDER_MOTION_SNAPSHOT_MAX_BYTES",
        "COOKIE_FINDER_MOTION_SNAPSHOT_DIR",
        "COOKIE_FINDER_MOTION_ALERT_COOLDOWN_SEC",
        "NTFY_TOPIC",
        "COOKIE_FINDER_MOTION_ALERT_NTFY_DIRECT",
        "COOKIE_FINDER_MOTION_ALERT_NTFY_ATTACH",
        "COOKIE_FINDER_MOTION_ALERT_NTFY_BASE",
        "COOKIE_FINDER_MOTION_ALERT_NTFY_TOKEN",
        "COOKIE_FINDER_MOTION_BURST_RECORDING",
        "COOKIE_FINDER_MOTION_BURST_FPS",
        "COOKIE_FINDER_MOTION_BURST_MAX_FRAMES",
    }
)


def set_status_broadcast_hook(callback) -> None:
    global _status_broadcast
    _status_broadcast = callback


def request_status_broadcast() -> None:
    if _status_broadcast:
        _status_broadcast()


def _load_optional_sync_env() -> None:
    """Load Mac-synced data/motion-sync.env keys missing from the process environment."""
    roots: list[Path] = []
    repo = os.environ.get("COOKIE_FINDER_REPO", "").strip()
    if repo:
        roots.append(Path(repo))
    roots.append(Path.cwd())
    seen: set[Path] = set()
    for root in roots:
        root = root.resolve()
        if root in seen:
            continue
        seen.add(root)
        path = root / "data" / "motion-sync.env"
        if not path.is_file():
            continue
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                key, _, val = line.partition("=")
                key = key.strip()
                if key not in _SYNC_ENV_KEYS or not val.strip():
                    continue
                if not os.environ.get(key, "").strip():
                    os.environ[key] = val.strip()
        except OSError:
            pass
        break


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes")


def idle_sec() -> float:
    return float(_env_int("COOKIE_FINDER_MOTION_IDLE_SEC", 2))


def detection_params() -> dict:
    return {
        "diff_threshold": _env_int("COOKIE_FINDER_MOTION_ALERT_DIFF_THRESHOLD", 20),
        "min_area": float(_env_int("COOKIE_FINDER_MOTION_ALERT_MIN_AREA", 25)),
        "max_area": float(_env_int("COOKIE_FINDER_MOTION_ALERT_MAX_AREA", 8000)),
        "max_blobs": _env_int("COOKIE_FINDER_MOTION_ALERT_MAX_BLOBS", 3),
    }


def is_configured() -> bool:
    return motion_notify.is_configured()


def _load_armed_default() -> bool:
    return _env_flag("COOKIE_FINDER_MOTION_ALERT_DEFAULT_ARMED", False)


def _read_armed_file() -> bool | None:
    try:
        if not _ARMED_FILE.is_file():
            return None
        text = _ARMED_FILE.read_text(encoding="utf-8").strip()
        if text in ("1", "true", "yes", "on"):
            return True
        if text in ("0", "false", "no", "off"):
            return False
    except OSError:
        return None
    return None


def _write_armed_file(value: bool) -> None:
    try:
        _ARMED_FILE.parent.mkdir(parents=True, exist_ok=True)
        _ARMED_FILE.write_text("1" if value else "0", encoding="utf-8")
        try:
            _ARMED_FILE.chmod(0o600)
        except OSError:
            pass
    except OSError:
        pass


def is_armed() -> bool:
    global _armed
    with _state_lock:
        if _armed is None:
            stored = _read_armed_file()
            _armed = stored if stored is not None else _load_armed_default()
        return bool(_armed) and is_configured()


def armed_toggle_state() -> bool:
    """UI armed switch (may be on while not configured — use is_armed for detection)."""
    global _armed
    with _state_lock:
        if _armed is None:
            stored = _read_armed_file()
            _armed = stored if stored is not None else _load_armed_default()
        return bool(_armed)


def set_armed(value: bool) -> None:
    global _armed, _last_qualifying_at, _motion_active
    with _state_lock:
        _armed = bool(value)
        _write_armed_file(_armed)
        if not _armed:
            _last_qualifying_at = 0.0
            _motion_active = False


def motion_active() -> bool:
    with _state_lock:
        return _motion_active


def _prepare_snapshot_dir() -> None:
    """Use repo data/motion-snapshots if /var/lib path is not writable (common before chown)."""
    path = motion_snapshot_archive.snapshot_dir()
    try:
        motion_snapshot_archive.ensure_dir()
        probe = path / ".write-probe"
        probe.write_bytes(b"x")
        probe.unlink(missing_ok=True)
    except OSError:
        fallback = (
            Path(os.environ.get("COOKIE_FINDER_REPO", "")).resolve()
            if os.environ.get("COOKIE_FINDER_REPO", "").strip()
            else Path.cwd()
        ) / "data" / "motion-snapshots"
        fallback.mkdir(parents=True, exist_ok=True)
        os.environ["COOKIE_FINDER_MOTION_SNAPSHOT_DIR"] = str(fallback)
        motion_snapshot_archive.ensure_dir()


def init() -> None:
    _load_optional_sync_env()
    _prepare_snapshot_dir()
    motion_worker.start()
    is_armed()


def _handle_motion_active_edge(was_active: bool, active: bool) -> None:
    if not motion_burst_recording.burst_enabled():
        return
    if active and not was_active:
        motion_burst_recording.start_session()
    elif was_active and not active:
        motion_worker.enqueue_burst_finalize()


def on_camera_frame(frame: np.ndarray, prev_frame: np.ndarray | None) -> None:
    """Run alert detection, local archive, and push notify."""
    global _last_qualifying_at, _motion_active, _last_broadcast_active

    if prev_frame is None:
        return

    if not is_armed():
        with _state_lock:
            was_active = _motion_active
            _last_qualifying_at = 0.0
            _motion_active = False
        _handle_motion_active_edge(was_active, False)
        if _last_broadcast_active:
            _last_broadcast_active = False
            if _status_broadcast:
                _status_broadcast()
        return

    params = detection_params()
    contours = ThermalProcessor.detect_alert_motion(frame, prev_frame, **params)
    qualifies = len(contours) >= 1
    now = time.monotonic()

    with _state_lock:
        if qualifies:
            _last_qualifying_at = now
        idle = idle_sec()
        was_active = _motion_active
        _motion_active = qualifies or (
            _last_qualifying_at > 0 and (now - _last_qualifying_at) <= idle
        )
        active = _motion_active

    _handle_motion_active_edge(was_active, active)

    if active != _last_broadcast_active:
        _last_broadcast_active = active
        if _status_broadcast:
            _status_broadcast()

    burst_on = motion_burst_recording.burst_enabled()
    save_local = False
    burst_frame = False
    if active:
        if burst_on:
            backlog_ok = motion_worker.burst_queue_depth() < motion_worker.burst_queue_max()
            burst_frame = (
                backlog_ok and motion_burst_recording.try_claim_frame_slot()
            )
        else:
            save_local = motion_snapshot_archive.try_claim_local_save_slot()

    do_notify = qualifies and motion_notify.notify_allowed_now()
    if burst_frame:
        motion_worker.enqueue_burst_frame(frame, contours)
    if save_local or do_notify:
        motion_worker.enqueue(frame, contours, save_local=save_local, notify=do_notify)


def status_dict() -> dict:
    storage = motion_snapshot_archive.storage_stats()
    storage["motion_active"] = motion_active()
    ntfy_topic = os.environ.get("NTFY_TOPIC", "").strip()
    return {
        "armed": armed_toggle_state(),
        "active": is_armed(),
        "configured": is_configured(),
        "cooldown_sec": motion_notify.push_cooldown_sec(),
        "click_url": motion_notify.click_url(),
        "last_notify_error": motion_notify.last_notify_error(),
        "last_snapshot_error": (
            motion_burst_recording.last_write_error()
            or motion_snapshot_archive.last_write_error()
        ),
        "ntfy_topic": ntfy_topic or None,
        "burst_recording": motion_burst_recording.status_dict(),
        "storage": storage,
    }