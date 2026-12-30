# Running the Application

## Modes

Cookie Finder has two runtime modes:

| Mode | Command | Description |
|------|---------|-------------|
| **Web server** (default) | `make run` | FastAPI + MJPEG stream, browser UI, WebSocket control |
| **Standalone GUI** | `make run-standalone` | OpenCV window, keyboard controls, requires a display |

---

## make run (Web Server)

```bash
make run
```

Starts the server on `http://0.0.0.0:80` and `https://0.0.0.0:443`. Open `http://<device-ip>/` (or `http://cookie-finder.local/` after `make mdns`) in any browser on the same network. Privileged ports need root or `CAP_NET_BIND_SERVICE` — prefer `make on-the-pi-web-daemon` on the Pi.

## Web Server as systemd Daemon (Orange Pi)

To install and start the web app on boot:

```bash
make on-the-pi-web-daemon
```

That installs `cookie-finder-web.service`, enables it on boot, and starts it on **HTTP :80** and **HTTPS :443** (self-signed cert under `/var/lib/cookie-finder/tls/`). Useful commands:

```bash
make on-the-pi-web-daemon-status
make on-the-pi-web-daemon-stop
make on-the-pi-web-daemon-restart    # after one-time sudoers setup below
make on-the-pi-web-url               # print IP(s) + URL (+ QR in terminal)
sudo journalctl -u cookie-finder-web -f
```

### Passwordless web restart (deploy from Mac)

systemd still runs as root, but you can allow the `cookie` user to **restart only** `cookie-finder-web.service` without typing a password (same idea as the Cloudflare tunnel sudoers):

```bash
# Once on the Pi (asks for sudo password this one time):
make on-the-pi-init-web-sudoers
```

`make on-the-pi-web-daemon` installs the same sudoers file automatically. After that:

```bash
make on-the-pi-web-daemon-restart
# From Mac after rsync:
ssh cookie 'cd ~/cookie-finder && make on-the-pi-web-daemon-restart'
```

Rules live in `/etc/sudoers.d/cookie-finder-web` (restart/start/stop/status, `daemon-reload`, and updating the unit file path only).

Override bind address/ports when installing:

```bash
make on-the-pi-web-daemon WEB_HOST=0.0.0.0 WEB_PORT=80 WEB_HTTPS_PORT=443
```

## mDNS (`cookie-finder.local`)

```bash
make on-the-pi-mdns
# alias: make mdns
```

Installs Avahi, sets the hostname to `cookie-finder`, and advertises HTTP/HTTPS so LAN clients can open `http://cookie-finder.local/`.

## Custom Host / Port

```bash
make run-web-custom
# Prompts for host and ports
```

Or directly via Python:

```bash
uv run main.py --web --host 0.0.0.0 --port 80 --https-port 443
# Dev without TLS / privileged ports:
uv run main.py --web --port 8000 --https-port 0
```

## Standalone GUI

```bash
make run-standalone
# or
uv run main.py
```

Requires a connected display. Press `q` to quit.

---

## CLI Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--web` | off | Start in web server mode |
| `--host` | `0.0.0.0` | Bind host (web mode only) |
| `--port` | `80` | HTTP bind port |
| `--https-port` | `443` | HTTPS bind port (`0` disables TLS) |
| `--ssl-certfile` | `/var/lib/cookie-finder/tls/cert.pem` | TLS certificate |
| `--ssl-keyfile` | `/var/lib/cookie-finder/tls/key.pem` | TLS private key |
| `--camera` | auto | Force a specific camera device ID |

---

## Camera Selection

On startup, the app auto-scans `/dev/video0`–`4` and picks the first working device.

To force a specific device:

```bash
uv run main.py --camera 1
```

To manually reconnect or cycle cameras at runtime:
- In standalone mode: press `r` to reconnect, `Tab` to cycle to the next device
- In web mode: use the `/reconnect` endpoint or the browser UI

---

## WiFi Access Point Mode

On the Orange Pi, run once (after `make install`):

```bash
make init-wifi
```

This installs AP tooling, passwordless sudo for `scripts/wifi-mode.sh` and `scripts/system-power.sh`, and the always-on **WiFi button + LED** systemd service (`cookie-finder-wifi`). The physical button works even when the web app is not running.

The home screen badge shows **Client · …** or **AP · cookie-finder**.

In **Settings → WiFi Mode**, toggle between client WiFi and the onboard hotspot. A confirmation dialog lists reconnect steps before the radio switches. One or two presses on the GPIO button do the same toggle. Triple-click shuts the board down (confirm from **Settings → Device Controls → Shut down**).

**Software updates:** after a one-time `make init-software-update`, **Settings → Software** can check GitHub `main` and **Update & restart** (fast-forward pull + `uv sync` + `cookie-finder-web` restart). See [Orange Pi setup §9](../setup/orange-pi.md#9-clone-and-install).

**Cloudflare Tunnel:** after `make init-cloudflare-tunnel`, **Settings → Cloudflare Tunnel** toggles the free quick tunnel (`*.trycloudflare.com`) on/off (disable stays off across reboot). Header badge shows CF status; Connect lists the live URL.

**Boot policy:** AP mode does **not** survive a full reboot (power cycle). After reboot, `cookie-finder-wifi` restores client (home/office) WiFi. A plain `systemctl restart` while already in AP leaves AP alone. If the radio looks like client but has no SSID, the button repairs client mode instead of entering AP.

- AP SSID: `cookie-finder`
- AP password: none (open SoftAP — WPA SoftAP is unreliable on this WiFi chip)
- AP URL: `http://192.168.12.1/` (captive portal redirects guests here)
- LED: solid = client, slow blink (~1 Hz) = AP, fast blink (~5 Hz) = switching, slow→fast→slow chirp = shutting down

Wiring details: [Hardware — Wiring](../hardware/wiring.md#wifi-mode-button--led). Networking prerequisites (NM-only Wi‑Fi, no netplan Wi‑Fi, optional fast-boot mask): [Orange Pi setup §4](../setup/orange-pi.md#4-configure-wifi-networkmanager-only).

---

## YOLO

YOLO is loaded lazily on first use. The `yolo` extra must be installed:

```bash
make install-yolo
```

Weights (`yolov8n.pt`) are **not** checked into the repo; Ultralytics downloads them on first activation if missing. Then press `y` in the UI or keyboard to activate.
