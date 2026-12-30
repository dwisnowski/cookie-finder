"""Motion alert push: direct to ntfy (preferred) or via Cloudflare Worker."""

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


def ntfy_topic() -> str:
    return (
        os.environ.get("COOKIE_FINDER_MOTION_ALERT_NTFY_TOPIC", "").strip()
        or os.environ.get("NTFY_TOPIC", "").strip()
    )


def ntfy_base() -> str:
    return (
        os.environ.get("COOKIE_FINDER_MOTION_ALERT_NTFY_BASE", "").strip()
        or os.environ.get("NTFY_BASE", "https://ntfy.sh")
    ).rstrip("/")


def use_ntfy_direct() -> bool:
    return bool(ntfy_topic()) and _env_flag(
        "COOKIE_FINDER_MOTION_ALERT_NTFY_DIRECT", True
    )


def is_configured() -> bool:
    if use_ntfy_direct():
        return True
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


def _http_error_message(exc: urllib.error.HTTPError) -> str:
    detail = ""
    try:
        detail = exc.read().decode("utf-8", errors="replace").strip()[:300]
    except OSError:
        pass
    msg = f"HTTP {exc.code}: {exc.reason}"
    if detail:
        msg = f"{msg} — {detail}"
    return msg


def _urlopen(req: urllib.request.Request) -> None:
    with urllib.request.urlopen(req, timeout=15) as resp:
        if resp.status >= 400:
            raise urllib.error.HTTPError(
                req.full_url, resp.status, resp.reason, resp.headers, None
            )


def _notify_ntfy_direct(message: str, click: str, jpeg: bytes | None) -> None:
    topic = ntfy_topic()
    url = f"{ntfy_base()}/{topic}"
    attach = jpeg if _env_flag("COOKIE_FINDER_MOTION_ALERT_NTFY_ATTACH") else None
    headers = {
        "Title": "Cookie Finder",
        "Message": message,
        "Tags": "mouse,warning",
        "Priority": "high",
        "User-Agent": "cookie-finder-motion/1",
    }
    if click:
        headers["Click"] = click
        headers["Actions"] = f"view, Open snapshots, {click}, clear=true"
    token = os.environ.get("COOKIE_FINDER_MOTION_ALERT_NTFY_TOKEN", "").strip() or os.environ.get(
        "NTFY_TOKEN", ""
    ).strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if attach:
        headers["Filename"] = "cookie-finder-motion.jpg"
        body = attach
    else:
        body = message.encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST", headers=headers)
    _urlopen(req)


def _notify_worker(webhook: str, secret: str, payload: dict) -> None:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        webhook,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {secret}",
            "User-Agent": "cookie-finder-motion/1",
        },
    )
    _urlopen(req)


def notify_allowed_now() -> bool:
    if not is_configured():
        return False
    now = time.monotonic()
    with _lock:
        return now - _last_push_at >= push_cooldown_sec()


def send_notify(frame, contours) -> bool:
    """Send push (background worker). Assumes cooldown already checked."""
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

    message = f"Movement detected ({len(contours)} region(s))"
    link = click_url()
    jpeg: bytes | None = None
    if not use_ntfy_direct() or _env_flag("COOKIE_FINDER_MOTION_ALERT_NTFY_ATTACH"):
        jpeg = encode_jpeg_bytes(
            frame,
            contours,
            max_width=_PUSH_MAX_WIDTH,
            quality=_PUSH_QUALITY,
            use_palette=use_palette(),
        )
        if not use_ntfy_direct() and not jpeg:
            with _lock:
                _last_notify_error = "failed to encode thumbnail"
            return False

    try:
        if use_ntfy_direct():
            _notify_ntfy_direct(message, link, jpeg)
        else:
            if not jpeg:
                with _lock:
                    _last_notify_error = "failed to encode thumbnail"
                return False
            payload = {
                "message": message,
                "blob_count": len(contours),
                "thumbnail_jpeg_base64": base64.standard_b64encode(jpeg).decode("ascii"),
                "filename": "cookie-finder-motion.jpg",
                "click_url": link,
            }
            _notify_worker(webhook, secret, payload)
    except urllib.error.HTTPError as exc:
        with _lock:
            _last_notify_error = _http_error_message(exc)
        return False
    except Exception as exc:
        with _lock:
            _last_notify_error = str(exc)
        return False

    with _lock:
        _last_push_at = now
        _last_notify_error = None
    return True