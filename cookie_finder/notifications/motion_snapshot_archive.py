"""Local motion snapshot files with byte-quota retention."""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from cookie_finder.notifications.snapshot_jpeg import encode_jpeg_bytes

_SNAPSHOT_NAME_RE = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9]{3}\.jpg$")
_BURST_ID_RE = re.compile(r"^[0-9]{8}-[0-9]{6}-burst$")
_MAX_QUOTA_BYTES = 209715200  # 200 MiB hard cap
_MIN_QUOTA_BYTES = 5 * 1024 * 1024  # 5 MiB UI floor
_DEFAULT_QUOTA = 20971520  # 20 MiB
_DEFAULT_DIR = "/var/lib/cookie-finder/motion-snapshots"
_QUOTA_FILE = Path(
    os.environ.get(
        "COOKIE_FINDER_MOTION_SNAPSHOT_QUOTA_FILE",
        "/var/lib/cookie-finder/motion-snapshot-quota-bytes",
    )
)

_lock = threading.Lock()
_quota_lock = threading.Lock()
_quota_cached: int | None = None
_last_local_save_at = 0.0
_writes_since_prune = 0
_last_write_error: str | None = None
_PRUNE_EVERY_N_WRITES = 5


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


def _clamp_quota_bytes(value: int) -> int:
    return min(max(0, int(value)), _MAX_QUOTA_BYTES)


def _env_default_quota() -> int:
    return _clamp_quota_bytes(
        _env_int("COOKIE_FINDER_MOTION_SNAPSHOT_MAX_BYTES", _DEFAULT_QUOTA)
    )


def _read_quota_file() -> int | None:
    try:
        if not _QUOTA_FILE.is_file():
            return None
        text = _QUOTA_FILE.read_text(encoding="utf-8").strip()
        if not text:
            return None
        return _clamp_quota_bytes(int(text))
    except (OSError, ValueError):
        return None


def _write_quota_file(value: int) -> None:
    try:
        _QUOTA_FILE.parent.mkdir(parents=True, exist_ok=True)
        _QUOTA_FILE.write_text(str(value), encoding="utf-8")
        try:
            _QUOTA_FILE.chmod(0o600)
        except OSError:
            pass
    except OSError:
        pass


def quota_bytes() -> int:
    global _quota_cached
    with _quota_lock:
        if _quota_cached is None:
            stored = _read_quota_file()
            _quota_cached = stored if stored is not None else _env_default_quota()
        return _quota_cached


def quota_max_bytes() -> int:
    return _MAX_QUOTA_BYTES


def quota_min_bytes() -> int:
    return _MIN_QUOTA_BYTES


def set_quota_bytes(value: int) -> int:
    """Persist rolling archive limit; prune oldest JPEGs if over quota."""
    global _quota_cached
    clamped = _clamp_quota_bytes(value)
    with _quota_lock:
        _quota_cached = clamped
        _write_quota_file(clamped)
    with _lock:
        _prune_to_quota()
    return clamped


def local_interval_sec() -> float:
    return float(_env_int("COOKIE_FINDER_MOTION_SNAPSHOT_INTERVAL_SEC", 5))


def local_max_width() -> int:
    return _env_int("COOKIE_FINDER_MOTION_SNAPSHOT_MAX_WIDTH", 480)


def local_jpeg_quality() -> int:
    return min(95, max(50, _env_int("COOKIE_FINDER_MOTION_SNAPSHOT_JPEG_QUALITY", 80)))


def use_palette() -> bool:
    return _env_flag("COOKIE_FINDER_MOTION_ALERT_SNAPSHOT_PALETTE", True)


def apply_service_ownership(path: Path) -> None:
    """When the web unit runs as root, keep snapshot paths usable by WEB_OWNER."""
    if os.geteuid() != 0:
        return
    own = _service_owner_uid_gid()
    if not own:
        return
    try:
        os.chown(path, own[0], own[1])
    except OSError:
        pass


def _service_owner_uid_gid() -> tuple[int, int] | None:
    name = os.environ.get("COOKIE_FINDER_USER", "cookie").strip() or "cookie"
    try:
        import pwd

        ent = pwd.getpwnam(name)
        return ent.pw_uid, ent.pw_gid
    except (ImportError, KeyError):
        return None


def ensure_dir() -> None:
    path = snapshot_dir()
    path.mkdir(parents=True, exist_ok=True)
    try:
        path.chmod(0o700)
    except OSError:
        pass
    if os.geteuid() == 0:
        own = _service_owner_uid_gid()
        if own:
            try:
                os.chown(path, own[0], own[1])
            except OSError:
                pass


def last_write_error() -> str | None:
    return _last_write_error


def is_burst_id(name: str) -> bool:
    return bool(_BURST_ID_RE.match(name))


def validate_snapshot_name(name: str) -> Path:
    if _SNAPSHOT_NAME_RE.match(name):
        root = snapshot_dir().resolve()
        target = (root / name).resolve()
        try:
            target.relative_to(root)
        except ValueError as exc:
            raise ValueError("invalid snapshot path") from exc
        return target
    if _BURST_ID_RE.match(name):
        root = snapshot_dir().resolve()
        target = (root / name).resolve()
        try:
            target.relative_to(root)
        except ValueError as exc:
            raise ValueError("invalid snapshot path") from exc
        return target
    raise ValueError("invalid snapshot name")


def _dir_size(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    if path.is_file():
        try:
            return path.stat().st_size
        except OSError:
            return 0
    for child in path.rglob("*"):
        if child.is_file():
            try:
                total += child.stat().st_size
            except OSError:
                pass
    return total


def _entry_mtime(path: Path, *, is_dir: bool) -> float:
    try:
        if is_dir:
            latest = path.stat().st_mtime
            for child in path.rglob("*"):
                if child.is_file():
                    latest = max(latest, child.stat().st_mtime)
            return latest
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _list_jpg_paths() -> list[Path]:
    root = snapshot_dir()
    if not root.is_dir():
        return []
    files = [p for p in root.glob("*.jpg") if p.is_file()]
    files.sort(key=lambda p: (p.stat().st_mtime, p.name))
    return files


def _list_burst_dirs() -> list[Path]:
    root = snapshot_dir()
    if not root.is_dir():
        return []
    dirs = [
        p
        for p in root.iterdir()
        if p.is_dir() and _BURST_ID_RE.match(p.name) and (p / "manifest.json").is_file()
    ]
    dirs.sort(key=lambda p: (_entry_mtime(p, is_dir=True), p.name))
    return dirs


def _archive_entries() -> list[tuple[str, Path, int, float]]:
    """(kind, path, size_bytes, mtime) sorted oldest first."""
    entries: list[tuple[str, Path, int, float]] = []
    for path in _list_jpg_paths():
        try:
            st = path.stat()
            entries.append(("image", path, st.st_size, st.st_mtime))
        except OSError:
            pass
    for path in _list_burst_dirs():
        size = _dir_size(path)
        mtime = _entry_mtime(path, is_dir=True)
        entries.append(("burst", path, size, mtime))
    entries.sort(key=lambda e: (e[3], e[1].name))
    return entries


def prune_archive_to_quota() -> None:
    limit = quota_bytes()
    entries = _archive_entries()
    total = sum(e[2] for e in entries)
    while entries and total > limit:
        _kind, path, size, _mtime = entries.pop(0)
        try:
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink(missing_ok=True)
            total -= size
        except OSError:
            pass


def _prune_to_quota() -> None:
    prune_archive_to_quota()


def _new_filename() -> str:
    now = datetime.now()
    return now.strftime("%Y%m%d-%H%M%S-") + f"{now.microsecond // 1000:03d}.jpg"


def try_claim_local_save_slot() -> bool:
    """True if a local snapshot may be scheduled (capture thread — no JPEG work)."""
    global _last_local_save_at
    now = time.monotonic()
    interval = local_interval_sec()
    with _lock:
        if now - _last_local_save_at < interval:
            return False
        _last_local_save_at = now
        return True


def write_local(frame, contours) -> str | None:
    """Encode and write snapshot (background worker only)."""
    global _writes_since_prune, _last_write_error
    ensure_dir()
    jpeg = encode_jpeg_bytes(
        frame,
        contours,
        max_width=local_max_width(),
        quality=local_jpeg_quality(),
        use_palette=use_palette(),
        rotate_output=False,
    )
    if not jpeg:
        _last_write_error = "failed to encode snapshot JPEG"
        return None
    name = _new_filename()
    path = snapshot_dir() / name
    try:
        path.write_bytes(jpeg)
        _last_write_error = None
    except OSError as exc:
        _last_write_error = str(exc)
        return None
    with _lock:
        _writes_since_prune += 1
        if _writes_since_prune >= _PRUNE_EVERY_N_WRITES:
            _writes_since_prune = 0
            _prune_to_quota()
    return name


def list_snapshots() -> list[dict]:
    with _lock:
        entries: list[tuple[float, dict]] = []
        for path in _list_jpg_paths():
            st = path.stat()
            mtime = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat()
            entries.append(
                (
                    st.st_mtime,
                    {
                        "kind": "image",
                        "name": path.name,
                        "size_bytes": st.st_size,
                        "mtime_iso": mtime,
                        "url": f"/motion-alerts/snapshots/{path.name}",
                    },
                )
            )
        for path in _list_burst_dirs():
            manifest_path = path / "manifest.json"
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                manifest = {}
            size = _dir_size(path)
            mtime_f = _entry_mtime(path, is_dir=True)
            mtime = datetime.fromtimestamp(mtime_f, tz=timezone.utc).isoformat()
            frame_count = int(manifest.get("frame_count") or 0)
            poster = manifest.get("poster_url") or manifest.get("frames", [{}])[0].get(
                "url"
            )
            movie_url = manifest.get("movie_url")
            entries.append(
                (
                    mtime_f,
                    {
                        "kind": "burst",
                        "name": path.name,
                        "size_bytes": size,
                        "mtime_iso": mtime,
                        "url": poster or f"/motion-alerts/bursts/{path.name}/manifest",
                        "poster_url": poster,
                        "movie_url": movie_url,
                        "frame_count": frame_count,
                        "manifest_url": f"/motion-alerts/bursts/{path.name}/manifest",
                    },
                )
            )
        entries.sort(key=lambda e: e[0], reverse=True)
        return [item for _mtime, item in entries]


def delete_snapshot(name: str) -> bool:
    with _lock:
        try:
            path = validate_snapshot_name(name)
        except ValueError:
            raise
        if path.is_dir():
            if not (path / "manifest.json").is_file():
                return False
            shutil.rmtree(path, ignore_errors=True)
            return True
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
        for path in _list_burst_dirs():
            try:
                shutil.rmtree(path, ignore_errors=True)
                count += 1
            except OSError:
                pass
        return count


def storage_stats() -> dict:
    with _lock:
        files = _list_jpg_paths()
        bursts = _list_burst_dirs()
        used = sum(p.stat().st_size for p in files)
        used += sum(_dir_size(p) for p in bursts)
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
            "snapshots_bytes_quota_min": quota_min_bytes(),
            "snapshots_bytes_quota_max": quota_max_bytes(),
            "snapshots_file_count": len(files) + len(bursts),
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