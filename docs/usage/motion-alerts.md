# Motion alerts and snapshot archive

Detect small movement (e.g. a mouse in an empty thermal scene), save JPEGs on the Pi while motion continues, and send iPhone push notifications via [ntfy](https://ntfy.sh). By default the Pi posts **directly** to ntfy (text + tap-to-open link) using `NTFY_TOPIC` from `data/motion-sync.env`; the Cloudflare Worker is optional.

## Prerequisites

1. Web service running (`make on-the-pi-web-daemon`).
2. mDNS optional but recommended for tap-to-open links: `make on-the-pi-mdns` → `https://cookie-finder.local/`.
3. Deploy the Worker in [`cloudflare/motion-notify/`](../../cloudflare/motion-notify/README.md).
4. iPhone: install the ntfy app and subscribe to your private topic.

## Pi configuration

Create `/etc/cookie-finder/web.env` (loaded by `cookie-finder-web.service`):

```bash
COOKIE_FINDER_MOTION_ALERT_WEBHOOK=https://YOUR_WORKER.workers.dev/notify
COOKIE_FINDER_MOTION_ALERT_SECRET=your-long-random-secret

# Optional tuning (defaults shown)
COOKIE_FINDER_MOTION_ALERT_COOLDOWN_SEC=30
COOKIE_FINDER_MOTION_ALERT_DEFAULT_ARMED=0
COOKIE_FINDER_PUBLIC_APP_URL=https://cookie-finder.local
COOKIE_FINDER_MOTION_SNAPSHOT_MAX_BYTES=20971520
NTFY_TOPIC=your-private-topic   # direct push from Pi (recommended)
# COOKIE_FINDER_MOTION_ALERT_NTFY_DIRECT=1   # default on when NTFY_TOPIC set
# COOKIE_FINDER_MOTION_ALERT_NTFY_ATTACH=1     # JPEG in push (uses ntfy attachment quota)
```

With `make on-the-mac-pi-sync-motion-alerts`, the same keys live in `~/cookie-finder/data/motion-sync.env` and are loaded automatically if motion vars are missing from `web.env`.

Restart after changes:

```bash
sudo systemctl restart cookie-finder-web
```

## Web UI

- **Settings → Motion alerts:** arm/disarm, storage usage, Pi disk free space.
- **View motion snapshots:** gallery with delete per image and clear all.
- Header badge: **Alerts armed** / **Alerts off** / **Alerts setup**.

Push notifications include a link to `https://cookie-finder.local/?view=motion-snapshots` (LAN + mDNS required).

## Behavior

| Event | Action |
|--------|--------|
| Armed + motion detected | Save JPEG locally every **5s** while motion continues (2s idle ends session) |
| Armed + motion | iPhone push at most every **30s** with thumbnail |
| Archive size | Rolling quota default **20 MB**, max **200 MB** (`COOKIE_FINDER_MOTION_SNAPSHOT_MAX_BYTES`) |

### Experimental burst recording

Set `COOKIE_FINDER_MOTION_BURST_RECORDING=1` in `web.env` (replaces the 5s JPEG behavior while enabled):

| Event | Action |
|--------|--------|
| Motion session starts | Begin staging frames at **9 fps** default (configurable) on a background worker |
| Motion session ends (idle timeout) | Publish one burst folder: frame JPEGs, optional `playback.mp4` via **ffmpeg**, frame-step review in the gallery |
| Safety | `COOKIE_FINDER_MOTION_BURST_MAX_FRAMES` (default 90) caps load on the Pi |

Unset the flag (or remove the vars) to return to standard snapshot archiving.

Detection uses alert-specific frame differencing (not the **M** viewing mode). Tune via `COOKIE_FINDER_MOTION_ALERT_DIFF_THRESHOLD`, `MIN_AREA`, `MAX_AREA`, `MAX_BLOBS` in `web.env`.

Local snapshots are encoded on a **background thread** (default max width **480** px) so the live MJPEG feed stays smooth on the Pi. The stream holds the last good frame briefly if processing falls behind instead of flashing “Camera Disconnected”.

## Deploy Worker from dev machine

One-shot (deploy Worker, create local `data/motion-sync.env`, copy to Pi, load on web restart):

```bash
make on-the-mac-pi-sync-motion-alerts
```

If sudo on the Pi is available once, this also merges into `/etc/cookie-finder/web.env`. Otherwise the web app reads `~/cookie-finder/data/motion-sync.env` automatically when motion vars are not in `web.env`.

Worker only:

```bash
make deploy-motion-notify-worker
```

Or see `cloudflare/motion-notify/README.md`.