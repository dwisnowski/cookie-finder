#!/usr/bin/env bash
# Merge motion-alert env from ~/cookie-finder/data/motion-sync.env into /etc/cookie-finder/web.env
set -euo pipefail

if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
  echo "error: run as root (sudo $0)" >&2
  exit 1
fi

REPO="${COOKIE_FINDER_REPO:-/home/cookie/cookie-finder}"
SRC="$REPO/data/motion-sync.env"
if [[ ! -f "$SRC" ]]; then
  echo "error: missing $SRC — run make on-the-mac-pi-sync-motion-alerts on your Mac" >&2
  exit 1
fi

# shellcheck disable=SC1090
set -a
source "$SRC"
set +a

for key in COOKIE_FINDER_MOTION_ALERT_WEBHOOK COOKIE_FINDER_MOTION_ALERT_SECRET; do
  if [[ -z "${!key:-}" ]]; then
    echo "error: $key not set in $SRC" >&2
    exit 1
  fi
done

WEB_ENV=/etc/cookie-finder/web.env
install -d -m 755 /etc/cookie-finder
TMP="$(mktemp)"
if [[ -f "$WEB_ENV" ]]; then
  grep -v -E '^(COOKIE_FINDER_MOTION_ALERT_|COOKIE_FINDER_PUBLIC_APP_URL|COOKIE_FINDER_MOTION_SNAPSHOT_)' \
    "$WEB_ENV" > "$TMP" || true
else
  : > "$TMP"
fi

{
  printf 'COOKIE_FINDER_MOTION_ALERT_WEBHOOK=%s\n' "$COOKIE_FINDER_MOTION_ALERT_WEBHOOK"
  printf 'COOKIE_FINDER_MOTION_ALERT_SECRET=%s\n' "$COOKIE_FINDER_MOTION_ALERT_SECRET"
  printf 'COOKIE_FINDER_PUBLIC_APP_URL=%s\n' "${COOKIE_FINDER_PUBLIC_APP_URL:-https://cookie-finder.local}"
  printf 'COOKIE_FINDER_MOTION_SNAPSHOT_MAX_BYTES=%s\n' "${COOKIE_FINDER_MOTION_SNAPSHOT_MAX_BYTES:-20971520}"
} >> "$TMP"

install -m 600 "$TMP" "$WEB_ENV"
rm -f "$TMP"

if systemctl is-active --quiet cookie-finder-web.service 2>/dev/null; then
  systemctl restart cookie-finder-web.service
fi

echo "Motion alert env installed in $WEB_ENV (web service restarted if it was running)."