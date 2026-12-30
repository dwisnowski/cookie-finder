#!/usr/bin/env bash
# Install chrony, disable broken systemd-timesyncd loop, sync after network.
# Run on the Pi: sudo ./scripts/fix-pi-clock.sh
# Or: make on-the-pi-fix-clock  (invokes sudo from Makefile)
set -euo pipefail

if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
  echo "error: run as root (sudo $0)" >&2
  exit 1
fi

export DEBIAN_FRONTEND=noninteractive

# Wrong RTC/time breaks apt (Release files "not valid yet"). Set rough time before apt.
bootstrap_time_from_network() {
  local url date_hdr
  # NTP (no TLS) — works when the clock is far off.
  if command -v sntp >/dev/null 2>&1; then
    if sntp -S -t 10 time.cloudflare.com 2>/dev/null; then
      echo "==> Time stepped via sntp (time.cloudflare.com): $(date)"
      return 0
    fi
  fi
  if command -v ntpdate >/dev/null 2>&1; then
    if ntpdate -u -b time.cloudflare.com 2>/dev/null; then
      echo "==> Time stepped via ntpdate: $(date)"
      return 0
    fi
  fi
  if command -v chronyd >/dev/null 2>&1; then
    if chronyd -q "server time.cloudflare.com iburst" 2>/dev/null; then
      echo "==> Time stepped via chronyd -q: $(date)"
      return 0
    fi
  fi
  # HTTPS Date header — needs -k when certs look "not yet valid".
  command -v curl >/dev/null 2>&1 || return 1
  for url in https://cloudflare.com https://www.google.com; do
    date_hdr=$(
      curl -fsSI -k --max-time 15 "$url" 2>/dev/null \
        | awk -F': ' 'tolower($1)=="date"{print $2; exit}' \
        | tr -d '\r'
    )
    if [[ -n "$date_hdr" ]] && date -s "$date_hdr" >/dev/null 2>&1; then
      echo "==> Rough time set from HTTP Date ($url): $(date)"
      return 0
    fi
  done
  return 1
}

apt_update_ok() {
  apt-get update -qq 2>/dev/null
}

echo "==> Installing chrony (if needed)..."
if ! apt_update_ok; then
  echo "==> apt blocked by bad clock — syncing rough time over HTTPS first..."
  if ! bootstrap_time_from_network; then
    echo "error: could not set time from the network." >&2
    echo "       Set manually, then re-run:  sudo date -s 'YYYY-MM-DD HH:MM:SS'" >&2
    exit 1
  fi
fi
apt-get update -qq
apt-get install -y chrony fake-hwclock

echo "==> Stopping systemd-timesyncd (use chrony instead)..."
systemctl disable --now systemd-timesyncd 2>/dev/null || true
rm -f /var/lib/systemd/timesync/clock

CHRONY_DROPIN=/etc/chrony/chrony.conf.d/cookie-finder.conf
mkdir -p /etc/chrony/chrony.conf.d
cat >"$CHRONY_DROPIN" <<'EOF'
# Cookie Finder — Orange Pi Zero 2W (no reliable RTC)
# Large step on first sync after boot; then slew normally.
makestep 1.0 3
rtcsync

pool time.google.com iburst
pool time.cloudflare.com iburst
pool 0.debian.pool.ntp.org iburst
EOF

CHRONY_AFTER_NET=/etc/systemd/system/chrony.service.d/after-network.conf
mkdir -p /etc/systemd/system/chrony.service.d
cat >"$CHRONY_AFTER_NET" <<'EOF'
[Unit]
After=network-online.target
Wants=network-online.target
EOF

systemctl daemon-reload
systemctl enable --now chrony
systemctl restart chrony

echo "==> Waiting for chrony to sync (up to 45s)..."
for i in $(seq 1 15); do
  if chronyc tracking 2>/dev/null | grep -q 'Reference time'; then
    if timedatectl show -p NTPSynchronized --value 2>/dev/null | grep -q yes; then
      break
    fi
  fi
  chronyc burst 2>/dev/null || true
  sleep 3
done

if hwclock --show >/dev/null 2>&1; then
  echo "==> Copying system time to hardware clock (best-effort)..."
  hwclock --systohc 2>/dev/null || true
fi

if command -v fake-hwclock >/dev/null 2>&1; then
  fake-hwclock save 2>/dev/null || true
fi

echo ""
echo "==> Status"
timedatectl status
echo ""
chronyc tracking 2>/dev/null || true
chronyc sources 2>/dev/null || true
echo ""
echo "Done. Use clean shutdown (sudo shutdown -h now) so fake-hwclock saves time for next boot."