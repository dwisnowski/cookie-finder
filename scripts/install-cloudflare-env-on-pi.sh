#!/usr/bin/env bash
# Install Mac-synced Cloudflare named-tunnel creds (root-only paths).
# Reads: ~/cookie-finder/data/cloudflare-sync.env (TUNNEL_TOKEN, CLOUDFLARE_TUNNEL_URL)
set -euo pipefail

if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
  echo "error: run as root (sudo $0)" >&2
  exit 1
fi

REPO="${COOKIE_FINDER_REPO:-/home/cookie/cookie-finder}"
SRC="$REPO/data/cloudflare-sync.env"
if [[ ! -f "$SRC" ]]; then
  echo "error: missing $SRC — run make on-the-mac-pi-sync-cloudflare on your Mac" >&2
  exit 1
fi

# shellcheck disable=SC1090
set -a
source "$SRC"
set +a

if [[ -z "${TUNNEL_TOKEN:-}" ]]; then
  echo "error: TUNNEL_TOKEN not set in $SRC" >&2
  exit 1
fi

install -d -m 700 /etc/cloudflared
printf 'TUNNEL_TOKEN=%s\n' "$TUNNEL_TOKEN" > /etc/cloudflared/cookie-finder.env
chmod 600 /etc/cloudflared/cookie-finder.env

WEB_ENV=/etc/cookie-finder/web.env
install -d -m 755 /etc/cookie-finder
if [[ -f "$WEB_ENV" ]]; then
  grep -v '^CLOUDFLARE_TUNNEL_URL=' "$WEB_ENV" > "${WEB_ENV}.tmp" || true
else
  : > "${WEB_ENV}.tmp"
fi
if [[ -n "${CLOUDFLARE_TUNNEL_URL:-}" ]]; then
  printf 'CLOUDFLARE_TUNNEL_URL=%s\n' "$CLOUDFLARE_TUNNEL_URL" >> "${WEB_ENV}.tmp"
fi
install -m 600 "${WEB_ENV}.tmp" "$WEB_ENV"
rm -f "${WEB_ENV}.tmp"

OWNER="${COOKIE_FINDER_USER:-cookie}"
cd "$REPO"
sudo -u "$OWNER" env CLOUDFLARE_TUNNEL_TOKEN="$TUNNEL_TOKEN" \
  make --no-print-directory _apply-cloudflare-named-tunnel

# Token lives in EnvironmentFile; reload the connector after creds change.
if systemctl is-active --quiet cookie-finder-cloudflared.service 2>/dev/null; then
  systemctl restart cookie-finder-cloudflared.service
fi

if systemctl is-active --quiet cookie-finder-web.service 2>/dev/null; then
  systemctl restart cookie-finder-web.service
fi

echo "Installed named tunnel token + URL (web.env CLOUDFLARE_TUNNEL_URL for Connect UI)."