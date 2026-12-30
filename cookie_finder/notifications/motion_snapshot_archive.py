"""Local motion snapshot files with byte-quota retention."""

from __future__ import annotations

import os
import re
import shutil
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from cookie_finder.notifications.snapshot_jpeg import encode_jpeg_bytes

_SNAPSHOT_NAME_RE = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9]{3}\.jpg$")
_MAX_QUOTA_BYTES = 209715200  # 200 MiB hard cap
_DEFAULT_QUOTA = 20971520  # 20 MiB
_DEFAULT_DIR = "/var/lib/cookie-finder/motion-snapshots"

_lock = threading.Lock()
_last_local_save_at = 0.0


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


def snapshot_dir() -> Path:
    return Path(
        os.environ.get("COOKIE_FINDER_MOTION_SNAPSHOT_DIR", _DEFAULT_DIR)
    )


def quota_bytes() -> int:
    requested = _env_int("COOKIE_FINDER_MOTION_SNAPSHOT_MAX_BYTES", _DEFAULT_QUOTA)
    return min(max(0, requested), _MAX_QUOTA_BYTES)


def local_interval_sec() -> float:
    return float(_env_int("COOKIE_FINDER_MOTION_SNAPSHOT_INTERVAL_SEC", 5))


def local_max_width() -> int:
    return _env_int("COOKIE_FINDER_MOTION_SNAPSHOT_MAX_WIDTH", 640)


def local_jpeg_quality() -> int:
    return min(95, max(50, _env_int("COOKIE_FINDER_MOTION_SNAPSHOT_JPEG_QUALITY", 80)))


def use_palette() -> bool:
    return _env_flag("COOKIE_FINDER_MOTION_ALERT_SNAPSHOT_PALETTE", True)


def ensure_dir() -> None:
    path = snapshot_dir()
    path.mkdir(parents=True, exist_ok=True)
    try:
        path.chmod(0o700)
    except OSError:
        pass


def validate_snapshot_name(name: str) -> Path:
    if not _SNAPSHOT_NAME_RE.match(name):
        raise ValueError("invalid snapshot name")
    root = snapshot_dir().resolve()
    target = (root / name).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError("invalid snapshot path") from exc
    return target


def _list_jpg_paths() -> list[Path]:
    root = snapshot_dir()
    if not root.is_dir():
        return []
    files = [p for p in root.glob("*.jpg") if p.is_file()]
    files.sort(key=lambda p: (p.stat().st_mtime, p.name))
    return files


def _prune_to_quota() -> None:
    limit = quota_bytes()
    files = _list_jpg_paths()
    total = sum(p.stat().st_size for p in files)
    while files and total > limit:
        oldest = files.pop(0)
        try:
            total -= oldest.stat().st_size
            oldest.unlink(missing_ok=True)
        except OSError:
            pass


def _new_filename() -> str:
    now = datetime.now()
    return now.strftime("%Y%m%d-%H%M%S-") + f"{now.microsecond // 1000:03d}.jpg"


def maybe_save_local(frame, contours, motion_active: bool) -> str | None:
    """Save JPEG at most once per interval while motion is active. Returns filename if saved."""
    global _last_local_save_at
    if not motion_active:
        return None
    now = time.monotonic()
    interval = local_interval_sec()
    with _lock:
        if now - _last_local_save_at < interval:
            return None
        jpeg = encode_jpeg_bytes(
            frame,
            contours,
            max_width=local_max_width(),
            quality=local_jpeg_quality(),
            use_palette=use_palette(),
        )
        if not jpeg:
            return None
        ensure_dir()
        name = _new_filename()
        path = snapshot_dir() / name
        try:
            path.write_bytes(jpeg)
            _last_local_save_at = now
        except OSError:
            return None
        _prune_to_quota()
        return name


def list_snapshots() -> list[dict]:
    with _lock:
        items: list[dict] = []
        for path in reversed(_list_jpg_paths()):
            st = path.stat()
            mtime = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat()
            items.append(
                {
                    "name": path.name,
                    "size_bytes": st.st_size,
                    "mtime_iso": mtime,
                    "url": f"/motion-alerts/snapshots/{path.name}",
                }
            )
        return items


def delete_snapshot(name: str) -> bool:
    with _lock:
        try:
            path = validate_snapshot_name(name)
        except ValueError:
            raise
        if not path.is_file():
            return False
        path.unlink(missing_ok=True)
        return True


def clear_all_snapshots() -> int:
    with _lock:
        count = 0
        for path in _list_jpg_paths():
            try:
                path.unlink(missing_ok=True)
                count += 1
            except OSError:
                pass
        return count


def storage_stats() -> dict:
    with _lock:
        files = _list_jpg_paths()
        used = sum(p.stat().st_size for p in files)
        root = snapshot_dir()
        disk_path = root if root.exists() else root.parent
        try:
            usage = shutil.disk_usage(disk_path)
        except OSError:
            usage = None
        stats = {
            "snapshots_dir": str(root),
            "snapshots_bytes_used": used,
            "snapshots_bytes_quota": quota_bytes(),
            "snapshots_file_count": len(files),
            "disk_path": str(disk_path),
        }
        if usage:
            stats["disk_total_bytes"] = usage.total
            stats["disk_free_bytes"] = usage.free
            stats["disk_used_bytes"] = usage.used
        else:
            stats["disk_total_bytes"] = 0
            stats["disk_free_bytes"] = 0
            stats["disk_used_bytes"] = 0
        return stats