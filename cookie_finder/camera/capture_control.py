"""Persisted on/off for thermal camera capture (release UVC when disabled)."""

from __future__ import annotations

import os
import threading
from pathlib import Path

_state_lock = threading.Lock()
_disabled: bool | None = None
_policy_changed = threading.Event()

_DISABLED_FILE = Path(
    os.environ.get(
        "COOKIE_FINDER_CAMERA_DISABLED_FILE",
        "/var/lib/cookie-finder/camera-disabled",
    )
)


def policy_changed_event() -> threading.Event:
    """Signaled when capture enabled/disabled changes (wake capture thread)."""
    return _policy_changed


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _default_disabled() -> bool:
    return _env_flag("COOKIE_FINDER_CAMERA_DEFAULT_DISABLED", False)


def _read_disabled_file() -> bool | None:
    try:
        if not _DISABLED_FILE.is_file():
            return None
        text = _DISABLED_FILE.read_text(encoding="utf-8").strip()
        if text in ("1", "true", "yes", "on"):
            return True
        if text in ("0", "false", "no", "off"):
            return False
    except OSError:
        return None
    return None


def _write_disabled_file(value: bool) -> None:
    try:
        _DISABLED_FILE.parent.mkdir(parents=True, exist_ok=True)
        _DISABLED_FILE.write_text("1" if value else "0", encoding="utf-8")
        try:
            _DISABLED_FILE.chmod(0o600)
        except OSError:
            pass
    except OSError:
        pass


def is_capture_disabled() -> bool:
    global _disabled
    with _state_lock:
        if _disabled is None:
            stored = _read_disabled_file()
            _disabled = stored if stored is not None else _default_disabled()
        return bool(_disabled)


def set_capture_disabled(value: bool) -> None:
    global _disabled
    with _state_lock:
        next_val = bool(value)
        if _disabled is not None and next_val == _disabled:
            return
        _disabled = next_val
        _write_disabled_file(_disabled)
    _policy_changed.set()


def status_dict() -> dict:
    disabled = is_capture_disabled()
    return {
        "capture_disabled": disabled,
        "capture_enabled": not disabled,
    }