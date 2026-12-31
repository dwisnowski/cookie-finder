"""Experimental motion burst capture: high-rate frames while active, MP4 after motion ends."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from cookie_finder.notifications import motion_snapshot_archive
from cookie_finder.notifications.snapshot_jpeg import encode_jpeg_bytes

_BURST_ID_RE = re.compile(r"^[0-9]{8}-[0-9]{6}-burst$")
_FRAME_NAME_RE = re.compile(r"^frame_[0-9]{4}\.jpg$")
_BURST_FILE = Path(
    os.environ.get(
        "COOKIE_FINDER_MOTION_BURST_RECORDING_FILE",
        "/var/lib/cookie-finder/motion-burst-recording",
    )
)

_lock = threading.Lock()
_burst_cached: bool | None = None
_session_id: str | None = None
_staging_dir: Path | None = None
_frame_index = 0
_last_claim_at = 0.0
_at_max_frames = False
_last_write_error: str | None = None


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


def _read_burst_file() -> bool | None:
    try:
        if not _BURST_FILE.is_file():
            return None
        text = _BURST_FILE.read_text(encoding="utf-8").strip()
        if text in ("1", "true", "yes", "on"):
            return True
        if text in ("0", "false", "no", "off"):
            return False
    except OSError:
        return None
    return None


def _write_burst_file(value: bool) -> None:
    try:
        _BURST_FILE.parent.mkdir(parents=True, exist_ok=True)
        _BURST_FILE.write_text("1" if value else "0", encoding="utf-8")
        try:
            _BURST_FILE.chmod(0o600)
        except OSError:
            pass
    except OSError:
        pass


def burst_enabled() -> bool:
    global _burst_cached
    with _lock:
        if _burst_cached is None:
            stored = _read_burst_file()
            _burst_cached = (
                stored if stored is not None else _env_flag("COOKIE_FINDER_MOTION_BURST_RECORDING", False)
            )
        return bool(_burst_cached)


def set_burst_enabled(value: bool) -> bool:
    """Persist experimental burst mode (Settings toggle)."""
    global _burst_cached
    enabled = bool(value)
    with _lock:
        _burst_cached = enabled
        _write_burst_file(enabled)
    return enabled


def burst_fps() -> int:
    return max(1, min(15, _env_int("COOKIE_FINDER_MOTION_BURST_FPS", 9)))


def burst_max_frames() -> int:
    return max(2, min(240, _env_int("COOKIE_FINDER_MOTION_BURST_MAX_FRAMES", 90)))


def burst_max_width() -> int:
    w = _env_int("COOKIE_FINDER_MOTION_BURST_MAX_WIDTH", 0)
    return w if w > 0 else motion_snapshot_archive.local_max_width()


def burst_jpeg_quality() -> int:
    q = _env_int("COOKIE_FINDER_MOTION_BURST_JPEG_QUALITY", 0)
    if q > 0:
        return min(95, max(50, q))
    return motion_snapshot_archive.local_jpeg_quality()


def status_dict() -> dict:
    stored = _read_burst_file()
    return {
        "enabled": burst_enabled(),
        "fps": burst_fps(),
        "max_frames": burst_max_frames(),
        "source": "file" if stored is not None else "env",
    }


def last_write_error() -> str | None:
    return _last_write_error


def burst_id_pattern() -> re.Pattern[str]:
    return _BURST_ID_RE


def _staging_root() -> Path:
    return motion_snapshot_archive.snapshot_dir() / ".staging"


def _new_burst_id() -> str:
    now = datetime.now()
    return now.strftime("%Y%m%d-%H%M%S-burst")


def _prune_empty_staging_dirs() -> None:
    root = _staging_root()
    if not root.is_dir():
        return
    for path in root.iterdir():
        if not path.is_dir():
            continue
        if any(path.glob("frame_*.jpg")):
            continue
        shutil.rmtree(path, ignore_errors=True)


def start_session() -> None:
    """Begin a new burst session (capture thread — no heavy work)."""
    global _session_id, _staging_dir, _frame_index, _last_claim_at, _at_max_frames
    if not burst_enabled():
        return
    _prune_empty_staging_dirs()
    session_id = _new_burst_id()
    staging = _staging_root() / session_id
    motion_snapshot_archive.ensure_dir()
    try:
        staging.mkdir(parents=True, exist_ok=True)
        motion_snapshot_archive.apply_service_ownership(staging)
        motion_snapshot_archive.apply_service_ownership(_staging_root())
    except OSError as exc:
        global _last_write_error
        _last_write_error = str(exc)
        return
    with _lock:
        _session_id = session_id
        _staging_dir = staging
        _frame_index = 0
        _last_claim_at = 0.0
        _at_max_frames = False
        _last_write_error = None


def session_active() -> bool:
    with _lock:
        return _session_id is not None and _staging_dir is not None


def try_claim_frame_slot() -> bool:
    """True if a burst frame may be scheduled on the worker."""
    global _last_claim_at, _at_max_frames
    if not burst_enabled():
        return False
    now = time.monotonic()
    interval = 1.0 / float(burst_fps())
    with _lock:
        if _session_id is None or _staging_dir is None:
            return False
        if _at_max_frames or _frame_index >= burst_max_frames():
            _at_max_frames = True
            return False
        if _last_claim_at > 0 and now - _last_claim_at < interval:
            return False
        _last_claim_at = now
        return True


def reserve_frame_name() -> tuple[Path, str] | None:
    """Allocate next staging path (worker thread). Returns (path, frame_name)."""
    global _frame_index, _at_max_frames
    with _lock:
        if _staging_dir is None or _session_id is None:
            return None
        if _frame_index >= burst_max_frames():
            _at_max_frames = True
            return None
        _frame_index += 1
        name = f"frame_{_frame_index:04d}.jpg"
        return _staging_dir / name, name


def encode_burst_frame(frame, contours) -> bytes | None:
    return encode_jpeg_bytes(
        frame,
        contours,
        max_width=burst_max_width(),
        quality=burst_jpeg_quality(),
        use_palette=motion_snapshot_archive.use_palette(),
        rotate_output=False,
    )


def write_staging_jpeg(path: Path, jpeg: bytes) -> bool:
    global _last_write_error
    try:
        path.write_bytes(jpeg)
        _last_write_error = None
        return True
    except OSError as exc:
        _last_write_error = str(exc)
        return False


def _list_staging_frames(staging: Path) -> list[Path]:
    frames = sorted(staging.glob("frame_*.jpg"))
    return [p for p in frames if p.is_file() and _FRAME_NAME_RE.match(p.name)]


def _run_ffmpeg_mp4(frames_dir: Path, fps: int, output: Path) -> str | None:
    if shutil.which("ffmpeg") is None:
        return "ffmpeg not found"
    pattern = str(frames_dir / "frame_%04d.jpg")
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-framerate",
        str(fps),
        "-i",
        pattern,
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "28",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=120)
        return None
    except subprocess.TimeoutExpired:
        return "ffmpeg timed out"
    except subprocess.CalledProcessError as exc:
        err = (exc.stderr or b"").decode("utf-8", errors="replace").strip()
        return err[:200] if err else "ffmpeg failed"
    except OSError as exc:
        return str(exc)


def finalize_session() -> str | None:
    """Publish staging burst to archive (worker only). Returns burst id or None."""
    global _session_id, _staging_dir, _frame_index, _last_write_error, _at_max_frames
    with _lock:
        session_id = _session_id
        staging = _staging_dir
        _session_id = None
        _staging_dir = None
        _frame_index = 0
        _at_max_frames = False

    if session_id is None or staging is None or not staging.is_dir():
        return None

    frames = _list_staging_frames(staging)
    if not frames:
        shutil.rmtree(staging, ignore_errors=True)
        return None

    root = motion_snapshot_archive.snapshot_dir()
    published = root / session_id
    if published.exists():
        shutil.rmtree(staging, ignore_errors=True)
        _last_write_error = "burst id collision"
        return None

    try:
        published.mkdir(parents=True, exist_ok=False)
        frames_pub = published / "frames"
        frames_pub.mkdir(parents=True, exist_ok=True)
        for src in frames:
            shutil.move(str(src), str(frames_pub / src.name))
        shutil.rmtree(staging, ignore_errors=True)

        fps = burst_fps()
        movie_path = published / "playback.mp4"
        movie_error = _run_ffmpeg_mp4(frames_pub, fps, movie_path)
        if movie_error:
            movie_path.unlink(missing_ok=True)
        elif not movie_path.is_file():
            movie_error = "playback.mp4 missing after ffmpeg"

        frame_entries = []
        for p in sorted(frames_pub.glob("frame_*.jpg")):
            if not _FRAME_NAME_RE.match(p.name):
                continue
            frame_entries.append(
                {
                    "name": p.name,
                    "url": f"/motion-alerts/bursts/{session_id}/frames/{p.name}",
                }
            )

        movie_url = (
            f"/motion-alerts/bursts/{session_id}/playback.mp4"
            if movie_path.is_file()
            else None
        )
        poster = frame_entries[0]["url"] if frame_entries else None
        mtime = datetime.now(timezone.utc).isoformat()
        manifest = {
            "id": session_id,
            "fps": fps,
            "frame_count": len(frame_entries),
            "frames": frame_entries,
            "movie_url": movie_url,
            "movie_error": movie_error,
            "poster_url": poster,
            "mtime_iso": mtime,
        }
        (published / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        motion_snapshot_archive.apply_service_ownership(published)
        _last_write_error = movie_error
        motion_snapshot_archive.prune_archive_to_quota()
        return session_id
    except OSError as exc:
        _last_write_error = str(exc)
        shutil.rmtree(staging, ignore_errors=True)
        shutil.rmtree(published, ignore_errors=True)
        return None


def validate_burst_id(burst_id: str) -> Path:
    if not _BURST_ID_RE.match(burst_id):
        raise ValueError("invalid burst id")
    root = motion_snapshot_archive.snapshot_dir().resolve()
    target = (root / burst_id).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError("invalid burst path") from exc
    return target


def validate_burst_frame_name(name: str) -> None:
    if not _FRAME_NAME_RE.match(name):
        raise ValueError("invalid frame name")


def read_manifest(burst_id: str) -> dict | None:
    try:
        burst_dir = validate_burst_id(burst_id)
    except ValueError:
        return None
    path = burst_dir / "manifest.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def burst_playback_path(burst_id: str) -> Path:
    return validate_burst_id(burst_id) / "playback.mp4"


def burst_frame_path(burst_id: str, frame_name: str) -> Path:
    validate_burst_frame_name(frame_name)
    return validate_burst_id(burst_id) / "frames" / frame_name