"""Persisted video / snapshot display rotation (degrees clockwise, 0–359)."""

from __future__ import annotations

import os
import threading
from pathlib import Path

_state_lock = threading.Lock()
_rotation_deg: int | None = None

_ROTATION_FILE = Path(
    os.environ.get(
        "COOKIE_FINDER_VIDEO_ROTATION_FILE",
        "/var/lib/cookie-finder/video-rotation-deg",
    )
)


def normalize_rotation_deg(deg: int | float) -> int:
    return int(deg) % 360


def _env_default_deg() -> int:
    raw = os.environ.get("COOKIE_FINDER_VIDEO_ROTATION_DEG", "").strip()
    if not raw:
        return 270
    try:
        return normalize_rotation_deg(int(raw))
    except ValueError:
        return 270


def _read_rotation_file() -> int | None:
    try:
        if not _ROTATION_FILE.is_file():
            return None
        text = _ROTATION_FILE.read_text(encoding="utf-8").strip()
        if not text:
            return None
        return normalize_rotation_deg(int(text))
    except (OSError, ValueError):
        return None


def _write_rotation_file(value: int) -> None:
    try:
        _ROTATION_FILE.parent.mkdir(parents=True, exist_ok=True)
        _ROTATION_FILE.write_text(str(value), encoding="utf-8")
        try:
            _ROTATION_FILE.chmod(0o600)
        except OSError:
            pass
    except OSError:
        pass


def rotation_deg() -> int:
    global _rotation_deg
    with _state_lock:
        if _rotation_deg is None:
            stored = _read_rotation_file()
            _rotation_deg = stored if stored is not None else _env_default_deg()
        return int(_rotation_deg)


def set_rotation_deg(deg: int | float) -> int:
    global _rotation_deg
    value = normalize_rotation_deg(deg)
    with _state_lock:
        if _rotation_deg == value:
            return value
        _rotation_deg = value
        _write_rotation_file(value)
    return value


def status_dict() -> dict:
    return {"rotation_deg": rotation_deg()}