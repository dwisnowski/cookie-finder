"""POST motion alert thumbnails to Cloudflare Worker → ntfy."""

from __future__ import annotations

import base64
import json
import os
import threading
import time
import urllib.error
import urllib.request

from cookie_finder.notifications.snapshot_jpeg import encode_jpeg_bytes

_lock = threading.Lock()
_last_push_at = 0.0
_last_notify_error: str | None = None

_PUSH_MAX_WIDTH = 480
_PUSH_QUALITY = 75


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


def push_cooldown_sec() -> float:
    return float(_env_int("COOKIE_FINDER_MOTION_ALERT_COOLDOWN_SEC", 30))


def use_palette() -> bool:
    return _env_flag("COOKIE_FINDER_MOTION_ALERT_SNAPSHOT_PALETTE", True)


def is_configured() -> bool:
    return bool(
        os.environ.get("COOKIE_FINDER_MOTION_ALERT_WEBHOOK", "").strip()
        and os.environ.get("COOKIE_FINDER_MOTION_ALERT_SECRET", "").strip()
    )


def public_app_url() -> str:
    base = os.environ.get("COOKIE_FINDER_PUBLIC_APP_URL", "https://cookie-finder.local").strip()
    return base.rstrip("/")


def click_url() -> str:
    return f"{public_app_url()}/?view=motion-snapshots"


def last_notify_error() -> str | None:
    return _last_notify_error


def maybe_notify(frame, contours) -> bool:
    """Send push if debounce elapsed. Returns True if HTTP send attempted and succeeded."""
    global _last_push_at, _last_notify_error
    if not is_configured() or not contours:
        return False

    webhook = os.environ.get("COOKIE_FINDER_MOTION_ALERT_WEBHOOK", "").strip()
    secret = os.environ.get("COOKIE_FINDER_MOTION_ALERT_SECRET", "").strip()
    now = time.monotonic()
    cooldown = push_cooldown_sec()

    with _lock:
        if now - _last_push_at < cooldown:
            return False

    jpeg = encode_jpeg_bytes(
        frame,
        contours,
        max_width=_PUSH_MAX_WIDTH,
        quality=_PUSH_QUALITY,
        use_palette=use_palette(),
    )
    if not jpeg:
        with _lock:
            _last_notify_error = "failed to encode thumbnail"
        return False

    payload = {
        "message": f"Movement detected ({len(contours)} region(s))",
        "blob_count": len(contours),
        "thumbnail_jpeg_base64": base64.standard_b64encode(jpeg).decode("ascii"),
        "filename": "cookie-finder-motion.jpg",
        "click_url": click_url(),
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        webhook,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {secret}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            if resp.status >= 400:
                raise urllib.error.HTTPError(
                    webhook, resp.status, resp.reason, resp.headers, None
                )
    except Exception as exc:
        with _lock:
            _last_notify_error = str(exc)
        return False

    with _lock:
        _last_push_at = now
        _last_notify_error = None
    return True