.PHONY: help on-the-mac-help on-the-pi-help

.DEFAULT_GOAL := help

# USB-TTL serial console (copy .serial.env.example to .serial.env)
-include .serial.env
export SERIAL_DEVICE SERIAL_BAUD SERIAL_USER SERIAL_PASSWORD SERIAL_REMOTE_DIR
SERIAL_DEVICE     ?= /dev/tty.usbserial-BG01PPKN
SERIAL_BAUD       ?= 115200
SERIAL_USER       ?= cookie
SERIAL_REMOTE_DIR ?= ~/cookie-finder

# Client WiFi profiles (copy .wifi.env.example to .wifi.env — never commit PSKs)
-include .wifi.env
export WIFI_HOME_SSID WIFI_HOME_PSK WIFI_HOME_PRIORITY
export WIFI_HOTSPOT_SSID WIFI_HOTSPOT_PSK WIFI_HOTSPOT_PRIORITY
WIFI_HOME_SSID       ?= HSH-5G
WIFI_HOME_PRIORITY   ?= 100
WIFI_HOTSPOT_SSID    ?= Ghostwire
WIFI_HOTSPOT_PRIORITY ?= 50

# Optional Cloudflare secrets (named tunnels only — quick tunnel needs none).
# Copy .env.example → .env if you use a Zero Trust token later.
-include .env
export CLOUDFLARE_TUNNEL_TOKEN CLOUDFLARE_TUNNEL_URL
CLOUDFLARE_TUNNEL_TOKEN ?=
CLOUDFLARE_TUNNEL_URL ?=

# --- Rust gimbal daemon (Orange Pi Zero 2W, aarch64) ---
export PATH := $(HOME)/.cargo/bin:$(PATH)
RUST_DIR     := cookie_finder_rust
RUST_BIN     := cookie-finder-ctl
RUST_TARGET  := aarch64-unknown-linux-gnu
RUST_CROSS   := $(RUST_DIR)/target/$(RUST_TARGET)/release/$(RUST_BIN)
RUST_NATIVE  := $(RUST_DIR)/target/release/$(RUST_BIN)
PI_HOST      ?= cookie@192.168.68.106
PI_SSH_HOST  ?= cookie
PI_DEST      ?= ~/cookie-finder/$(RUST_BIN)
RUST_SOCKET  ?= /tmp/cookie-finder.sock
SYSTEMD_UNIT_IN := systemd/cookie-finder.service.in
SYSTEMD_UNIT    := /etc/systemd/system/cookie-finder.service
WIFI_SYSTEMD_UNIT_IN := systemd/cookie-finder-wifi.service.in
WIFI_SYSTEMD_UNIT    := /etc/systemd/system/cookie-finder-wifi.service
WIFI_PYTHON     ?= $(CURDIR)/.venv/bin/python
WEB_SYSTEMD_UNIT_IN := systemd/cookie-finder-web.service.in
WEB_SYSTEMD_UNIT    := /etc/systemd/system/cookie-finder-web.service
WEB_UNIT_NAME       := cookie-finder-web.service
WEB_SUDOERS         := /etc/sudoers.d/cookie-finder-web
WEB_OWNER           := $(USER)
CLOCK_FIX_SCRIPT_SRC := $(CURDIR)/scripts/fix-pi-clock.sh
CLOCK_FIX_SCRIPT_REPO := $(HOME)/cookie-finder/scripts/fix-pi-clock.sh
CLOUDFLARE_INSTALL_SCRIPT_SRC := $(CURDIR)/scripts/install-cloudflare-env-on-pi.sh
CLOUDFLARE_INSTALL_SCRIPT_REPO := $(HOME)/cookie-finder/scripts/install-cloudflare-env-on-pi.sh
MOTION_SYNC_FILE := $(CURDIR)/data/motion-sync.env
MOTION_NOTIFY_WEBHOOK ?= https://cookie-finder-motion-notify.dwisnows.workers.dev/notify
MOTION_INSTALL_SCRIPT_SRC := $(CURDIR)/scripts/install-motion-env-on-pi.sh
MOTION_INSTALL_SCRIPT_REPO := $(HOME)/cookie-finder/scripts/install-motion-env-on-pi.sh
CLOUDFLARE_SYNC_FILE := data/cloudflare-sync.env
WEB_PYTHON      ?= $(CURDIR)/.venv/bin/python

# Mileseey / PixFra TNV30i CDC control (see docs/reference/mileseey-trecon-protocol.md)
MILESEEY_PORT  ?= /dev/ttyACM0
MILESEEY_VALUE ?=
MILESEEY_PY    := tools/probing_thermal_camera/mileseey_protocol.py
WEB_HOST        ?= 0.0.0.0
WEB_PORT        ?= 80
WEB_HTTPS_PORT  ?= 443
TLS_DIR         ?= /var/lib/cookie-finder/tls
MOTION_SNAPSHOT_DIR ?= /var/lib/cookie-finder/motion-snapshots
WEB_ENV_FILE    ?= /etc/cookie-finder/web.env
MDNS_HOSTNAME   ?= cookie-finder
AVAHI_SERVICE_IN := systemd/cookie-finder.avahi.service
AVAHI_SERVICE    := /etc/avahi/services/cookie-finder.service

SOFTWARE_UPDATE_SUDOERS := /etc/sudoers.d/cookie-finder-software-update
SOFTWARE_UPDATE_SCRIPT_SRC := $(CURDIR)/scripts/cookie-finder-software-update.sh
SOFTWARE_UPDATE_SCRIPT := /usr/local/lib/cookie-finder/cookie-finder-software-update.sh
SOFTWARE_UPDATE_UNIT_IN := $(CURDIR)/systemd/cookie-finder-software-update.service.in
SOFTWARE_UPDATE_UNIT := /etc/systemd/system/cookie-finder-software-update.service
SOFTWARE_UPDATE_OWNER := $(USER)
SOFTWARE_UPDATE_GROUP := $(shell id -gn)
SOFTWARE_UPDATE_HOME := $(HOME)
CLOUDFLARE_SUDOERS := /etc/sudoers.d/cookie-finder-cloudflare
CLOUDFLARE_UNIT := cookie-finder-cloudflared.service
CLOUDFLARE_UNIT_IN := $(CURDIR)/systemd/cookie-finder-cloudflared.service.in
CLOUDFLARE_NAMED_UNIT_IN := $(CURDIR)/systemd/cookie-finder-cloudflared-named.service.in
CLOUDFLARE_TOKEN_FILE := /etc/cloudflared/cookie-finder.env
CLOUDFLARE_UNIT_DST := /etc/systemd/system/$(CLOUDFLARE_UNIT)
CLOUDFLARE_LEGACY_UNIT := cloudflared.service
CLOUDFLARE_METRICS_PORT := 20241
CLOUDFLARE_OWNER := $(USER)
CLOUDFLARED_BIN := $(shell command -v cloudflared 2>/dev/null || echo /usr/bin/cloudflared)

help:
	@echo "Cookie Finder – Makefile Targets"
	@echo ""
	@echo "Run targets on the machine where they belong:"
	@echo "  make on-the-mac-help    MacBook (cross-compile, deploy, serial, dev tools)"
	@echo "  make on-the-pi-help     Orange Pi (run app, hardware tests, native build)"
	@echo ""
	@echo "Legacy names (install, run, rust-*, serial-*, etc.) still work as aliases."

# =============================================================================
# Internal recipes (do not call directly — use on-the-mac-* or on-the-pi-*)
# =============================================================================

.PHONY: _install _install-yolo _install-docs _docs _clean _init _init-wifi _init-software-update \
        _init-cloudflare-tunnel \
        _run-standalone _run-web _run-web-custom \
        _test-motors _test-motors-pan-cw _test-motors-pan-ccw _test-motors-tilt-cw \
        _test-motors-tilt-ccw _test-motors-home \
        _test-pan-step _test-all-gpio _keyboard-gimbal \
        _find-camera _list-devices _list-controls _get-control _set-control \
        _install-ffmpeg _install-libusb _list-cameras _list-camera-formats \
        _probe-install _probe-usb _probe-cdc _probe-serial _probe-commands _probe-resolution _probe-xu _probe \
        _mileseey-examples _mileseey-ffc _mileseey-palette _mileseey-ffc-mode \
        _mileseey-image-mode _mileseey-brightness _mileseey-contrast \
        _mileseey-gain-auto _mileseey-get-gain-auto _mileseey-temp \
        _mileseey-temp-gain-mode \
        _serial-help _serial-list _serial-connect _serial-run _serial-deploy _serial-deploy-rust \
        _rust-install-rustup _rust-install-cross-toolchain _rust-check

_install:
	uv sync

_install-yolo:
	uv sync --extra yolo

_install-docs:
	uv sync --extra docs

_docs: _install-docs
	@echo "Starting MkDocs dev server at http://127.0.0.1:8001..."
	uv run mkdocs serve --dev-addr 127.0.0.1:8001

_clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete

_init:
	@echo "Initializing system permissions for Bluetooth..."
	sudo usermod -aG bluetooth cookie
	@echo "Bluetooth group permissions added. Please log out and log back in for changes to take effect."

_init-wifi:
	@echo "Installing WiFi AP dependencies (hostapd, dnsmasq, iw)..."
	sudo apt-get update
	sudo apt-get install -y hostapd dnsmasq iw iwconfig wireless-tools network-manager || true
	@if ! command -v create_ap >/dev/null 2>&1; then \
		echo "Installing create_ap helper script..."; \
		sudo curl -fsSL https://raw.githubusercontent.com/oblique/create_ap/master/create_ap \
			-o /usr/local/bin/create_ap; \
		sudo chmod +x /usr/local/bin/create_ap; \
	fi
	@SCRIPT_PATH="$$(cd "$(CURDIR)" && pwd)/scripts/wifi-mode.sh"; \
	echo "Configuring passwordless sudo for $$SCRIPT_PATH..."; \
	echo "cookie ALL=(root) NOPASSWD: $$SCRIPT_PATH" | sudo tee /etc/sudoers.d/cookie-finder-wifi >/dev/null; \
	sudo chmod 440 /etc/sudoers.d/cookie-finder-wifi; \
	sudo visudo -cf /etc/sudoers.d/cookie-finder-wifi
	@POWER_SCRIPT="$$(cd "$(CURDIR)" && pwd)/scripts/system-power.sh"; \
	echo "Configuring passwordless sudo for $$POWER_SCRIPT..."; \
	echo "cookie ALL=(root) NOPASSWD: $$POWER_SCRIPT" | sudo tee /etc/sudoers.d/cookie-finder-poweroff >/dev/null; \
	sudo chmod 440 /etc/sudoers.d/cookie-finder-poweroff; \
	sudo visudo -cf /etc/sudoers.d/cookie-finder-poweroff
	@echo "Installing NetworkManager captive-DNS drop-in (AP SoftAP only)..."
	@sudo mkdir -p /etc/NetworkManager/dnsmasq-shared.d
	@printf '%s\n' \
		'# Cookie Finder captive portal — sinkhole all DNS to SoftAP gateway.' \
		'# Only used by NetworkManager "shared" (AP) connections.' \
		'address=/#/192.168.12.1' \
		| sudo tee /etc/NetworkManager/dnsmasq-shared.d/cookie-finder-captive.conf >/dev/null
	@if [ -x "$(WIFI_PYTHON)" ]; then \
		$(MAKE) on-the-pi-wifi-gpio-daemon-install; \
		sudo systemctl restart cookie-finder-wifi.service; \
	else \
		echo "Note: .venv not found yet — after 'make install', run:"; \
		echo "  make on-the-pi-wifi-gpio-daemon"; \
	fi
	@echo "WiFi AP setup complete. SSID will be cookie-finder (open network, no password)."
	@echo "Captive portal: guests are redirected to http://192.168.12.1/ (web app)."
	@echo "Toggle AP/client via Settings or a single GPIO button press (LED on pin 29)."
	@echo "Triple-click the button, or Settings → Shut down, to power off."
	@echo "Button service: sudo systemctl status cookie-finder-wifi"

# Install cloudflared + Cookie Finder tunnel systemd service.
# With CLOUDFLARE_TUNNEL_TOKEN in .env: named tunnel (fixed hostname from the dashboard).
# Without it: *quick* tunnel (free *.trycloudflare.com hostname — no account or domain).
_init-cloudflare-tunnel:
	@test "$$(id -u)" != 0 || { \
		echo "error: do not run this target as root / with sudo."; \
		echo "       Run it as your normal user (cookie) — Make calls sudo itself."; \
		exit 1; \
	}
	@test "$$(uname -s)" = Linux || { echo "init-cloudflare-tunnel is for Linux (Orange Pi)"; exit 1; }
	@test -f "$(CLOUDFLARE_UNIT_IN)" || { echo "missing $(CLOUDFLARE_UNIT_IN)"; exit 1; }
	@echo "Adding Cloudflare apt repository + installing cloudflared..."
	sudo mkdir -p --mode=0755 /usr/share/keyrings
	curl -fsSL https://pkg.cloudflare.com/cloudflare-main.gpg | sudo tee /usr/share/keyrings/cloudflare-main.gpg >/dev/null
	echo 'deb [signed-by=/usr/share/keyrings/cloudflare-main.gpg] https://pkg.cloudflare.com/cloudflared any main' | sudo tee /etc/apt/sources.list.d/cloudflared.list >/dev/null
	sudo apt-get update
	sudo apt-get install -y cloudflared
	@if systemctl cat $(CLOUDFLARE_LEGACY_UNIT) >/dev/null 2>&1; then \
		echo "Removing named-tunnel $(CLOUDFLARE_LEGACY_UNIT) (quick tunnel replaces it)..."; \
		sudo systemctl disable --now $(CLOUDFLARE_LEGACY_UNIT) >/dev/null 2>&1 || true; \
		sudo cloudflared service uninstall >/dev/null 2>&1 || true; \
	fi
	@CLOUDFLARED_BIN=$$(command -v cloudflared || echo /usr/bin/cloudflared); \
	if [ -n "$(CLOUDFLARE_TUNNEL_TOKEN)" ]; then \
		echo "Installing named-tunnel unit $(CLOUDFLARE_UNIT) (token → $(CLOUDFLARE_TOKEN_FILE))..."; \
		sudo install -d -m 700 /etc/cloudflared; \
		printf 'TUNNEL_TOKEN=%s\n' "$(CLOUDFLARE_TUNNEL_TOKEN)" | sudo tee $(CLOUDFLARE_TOKEN_FILE) >/dev/null; \
		sudo chmod 600 $(CLOUDFLARE_TOKEN_FILE); \
		UNIT_IN=$(CLOUDFLARE_NAMED_UNIT_IN); \
	else \
		echo "Installing quick-tunnel unit $(CLOUDFLARE_UNIT)..."; \
		UNIT_IN=$(CLOUDFLARE_UNIT_IN); \
	fi; \
	sed \
		-e 's|@REPO_ROOT@|$(CURDIR)|g' \
		-e "s|@CLOUDFLARED@|$$CLOUDFLARED_BIN|g" \
		-e 's|@METRICS_PORT@|$(CLOUDFLARE_METRICS_PORT)|g' \
		-e 's|@WEB_PORT@|$(WEB_PORT)|g' \
		-e 's|@TOKEN_FILE@|$(CLOUDFLARE_TOKEN_FILE)|g' \
		$$UNIT_IN | sudo tee $(CLOUDFLARE_UNIT_DST) >/dev/null
	sudo systemctl daemon-reload
	sudo systemctl enable --now $(CLOUDFLARE_UNIT)
	@SYSTEMCTL_BIN=$$(command -v systemctl); \
	echo "Configuring passwordless sudo for $(CLOUDFLARE_OWNER) → quick tunnel start/stop..."; \
	printf '%s\n' \
		"$(CLOUDFLARE_OWNER) ALL=(root) NOPASSWD: $$SYSTEMCTL_BIN enable --now $(CLOUDFLARE_UNIT)" \
		"$(CLOUDFLARE_OWNER) ALL=(root) NOPASSWD: $$SYSTEMCTL_BIN disable --now $(CLOUDFLARE_UNIT)" \
		"$(CLOUDFLARE_OWNER) ALL=(root) NOPASSWD: $$SYSTEMCTL_BIN start $(CLOUDFLARE_UNIT)" \
		"$(CLOUDFLARE_OWNER) ALL=(root) NOPASSWD: $$SYSTEMCTL_BIN stop $(CLOUDFLARE_UNIT)" \
		"$(CLOUDFLARE_OWNER) ALL=(root) NOPASSWD: $$SYSTEMCTL_BIN enable $(CLOUDFLARE_UNIT)" \
		"$(CLOUDFLARE_OWNER) ALL=(root) NOPASSWD: $$SYSTEMCTL_BIN disable $(CLOUDFLARE_UNIT)" \
		"$(CLOUDFLARE_OWNER) ALL=(root) NOPASSWD: $$SYSTEMCTL_BIN is-enabled $(CLOUDFLARE_UNIT)" \
		| sudo tee "$(CLOUDFLARE_SUDOERS)" >/dev/null; \
	sudo chmod 440 "$(CLOUDFLARE_SUDOERS)"; \
	sudo visudo -cf "$(CLOUDFLARE_SUDOERS)"
	@if [ -n "$(CLOUDFLARE_TUNNEL_TOKEN)" ]; then \
		echo "Cloudflare named tunnel installed ($(or $(CLOUDFLARE_TUNNEL_URL),hostname set in dashboard))."; \
	else \
		echo "Cloudflare quick tunnel installed (free *.trycloudflare.com — no domain)."; \
	fi
	@echo "Status:  make on-the-pi-cloudflare-tunnel-status"
	@echo "Start:   make on-the-pi-cloudflare-tunnel-start"
	@echo "Stop:    make on-the-pi-cloudflare-tunnel-stop"
	@echo "Logs:    sudo journalctl -u $(CLOUDFLARE_UNIT) -f"
	@echo "URL:     curl -s http://127.0.0.1:$(CLOUDFLARE_METRICS_PORT)/quicktunnel"
	@echo "Pi must be in WiFi client mode with internet (home WiFi or phone hotspot)."
	@echo "Settings → Cloudflare Tunnel toggle can start/stop the daemon (uses sudoers above)."
	@echo "Connect panel shows the trycloudflare URL while the tunnel is running."
	@sleep 2; curl -fsS http://127.0.0.1:$(CLOUDFLARE_METRICS_PORT)/quicktunnel 2>/dev/null || true; echo

# Switch an already-installed cloudflared to the named-tunnel unit (token file must exist).
_apply-cloudflare-named-tunnel:
	@test "$$(uname -s)" = Linux || { echo "_apply-cloudflare-named-tunnel is for Linux (Orange Pi)"; exit 1; }
	@test -n "$(CLOUDFLARE_TUNNEL_TOKEN)" || { echo "error: CLOUDFLARE_TUNNEL_TOKEN not set"; exit 1; }
	@test -f "$(CLOUDFLARE_NAMED_UNIT_IN)" || { echo "missing $(CLOUDFLARE_NAMED_UNIT_IN)"; exit 1; }
	@CLOUDFLARED_BIN=$$(command -v cloudflared 2>/dev/null || echo /usr/bin/cloudflared); \
	if ! $$CLOUDFLARED_BIN --version >/dev/null 2>&1; then \
		echo "error: cloudflared not installed — run make on-the-pi-init-cloudflare-tunnel first"; \
		exit 1; \
	fi; \
	sed \
		-e 's|@REPO_ROOT@|$(CURDIR)|g' \
		-e "s|@CLOUDFLARED@|$$CLOUDFLARED_BIN|g" \
		-e 's|@METRICS_PORT@|$(CLOUDFLARE_METRICS_PORT)|g' \
		-e 's|@WEB_PORT@|$(WEB_PORT)|g' \
		-e 's|@TOKEN_FILE@|$(CLOUDFLARE_TOKEN_FILE)|g' \
		$(CLOUDFLARE_NAMED_UNIT_IN) | sudo tee $(CLOUDFLARE_UNIT_DST) >/dev/null; \
	sudo systemctl daemon-reload; \
	sudo systemctl enable --now $(CLOUDFLARE_UNIT)

on-the-pi-cloudflare-tunnel-start:
	@command -v systemctl >/dev/null || { echo "error: systemctl not found"; exit 1; }
	@if ! systemctl cat $(CLOUDFLARE_UNIT) >/dev/null 2>&1; then \
		echo "error: $(CLOUDFLARE_UNIT) is not installed."; \
		echo "Run: make on-the-pi-init-cloudflare-tunnel"; \
		exit 1; \
	fi
	@if systemctl is-active --quiet $(CLOUDFLARE_LEGACY_UNIT) 2>/dev/null; then \
		echo "Stopping legacy named tunnel $(CLOUDFLARE_LEGACY_UNIT)..."; \
		sudo systemctl disable --now $(CLOUDFLARE_LEGACY_UNIT) >/dev/null 2>&1 || true; \
	fi
	sudo systemctl enable --now $(CLOUDFLARE_UNIT)
	@echo "Started $(CLOUDFLARE_UNIT)"
	@sudo systemctl --no-pager --full status $(CLOUDFLARE_UNIT) | head -n 12 || true
	@echo "Waiting for trycloudflare hostname..."
	@for i in 1 2 3 4 5 6 7 8 9 10; do \
		out=$$(curl -fsS http://127.0.0.1:$(CLOUDFLARE_METRICS_PORT)/quicktunnel 2>/dev/null || true); \
		echo "$$out" | grep -q '"hostname":"[^"]' && { echo "$$out"; break; }; \
		sleep 1; \
	done

on-the-pi-cloudflare-tunnel-stop:
	@command -v systemctl >/dev/null || { echo "error: systemctl not found"; exit 1; }
	sudo systemctl disable --now $(CLOUDFLARE_UNIT)
	@echo "Stopped and disabled $(CLOUDFLARE_UNIT) (stays off across reboot)"

on-the-pi-cloudflare-tunnel-status:
	@command -v systemctl >/dev/null || { echo "error: systemctl not found"; exit 1; }
	@if ! systemctl cat $(CLOUDFLARE_UNIT) >/dev/null 2>&1; then \
		echo "$(CLOUDFLARE_UNIT) is not installed."; \
		echo "Install with: make on-the-pi-init-cloudflare-tunnel"; \
		exit 1; \
	fi
	@sudo systemctl --no-pager --full status $(CLOUDFLARE_UNIT)
	@echo ""
	@echo "Quick tunnel URL:"
	@curl -fsS http://127.0.0.1:$(CLOUDFLARE_METRICS_PORT)/quicktunnel 2>/dev/null || echo "(metrics not ready)"
	@echo
# Oneshot unit + narrow sudoers so the web UI can pull origin/main and restart.
_init-software-update:
	@test "$$(id -u)" != 0 || { \
		echo "error: do not run this target as root / with sudo."; \
		echo "       Run it as your normal user (cookie) — Make calls sudo itself."; \
		exit 1; \
	}
	@test "$$(uname -s)" = Linux || { echo "init-software-update is for Linux (Orange Pi)"; exit 1; }
	@test -f "$(SOFTWARE_UPDATE_SCRIPT_SRC)" || { echo "missing $(SOFTWARE_UPDATE_SCRIPT_SRC)"; exit 1; }
	@test -f "$(SOFTWARE_UPDATE_UNIT_IN)" || { echo "missing $(SOFTWARE_UPDATE_UNIT_IN)"; exit 1; }
	@test -d "$(CURDIR)/.git" || { echo "error: $(CURDIR) is not a git checkout"; exit 1; }
	@command -v systemctl >/dev/null || { echo "error: systemctl not found"; exit 1; }
	@echo "Installing software-update helper → $(SOFTWARE_UPDATE_SCRIPT)"
	sudo install -d -m 755 /usr/local/lib/cookie-finder
	sudo install -m 755 "$(SOFTWARE_UPDATE_SCRIPT_SRC)" "$(SOFTWARE_UPDATE_SCRIPT)"
	@echo "Installing $(SOFTWARE_UPDATE_UNIT) (User=$(SOFTWARE_UPDATE_OWNER))..."
	@sed \
		-e 's|@REPO_ROOT@|$(CURDIR)|g' \
		-e 's|@REPO_OWNER@|$(SOFTWARE_UPDATE_OWNER)|g' \
		-e 's|@REPO_GROUP@|$(SOFTWARE_UPDATE_GROUP)|g' \
		-e 's|@REPO_HOME@|$(SOFTWARE_UPDATE_HOME)|g' \
		-e 's|@SCRIPT@|$(SOFTWARE_UPDATE_SCRIPT)|g' \
		"$(SOFTWARE_UPDATE_UNIT_IN)" | sudo tee "$(SOFTWARE_UPDATE_UNIT)" >/dev/null
	sudo systemctl daemon-reload
	@SYSTEMCTL_BIN=$$(command -v systemctl); \
	TEE_BIN=$$(command -v tee); \
	echo "Configuring passwordless sudo for $(SOFTWARE_UPDATE_OWNER) → software-update + web restart..."; \
	printf '%s\n' \
		"$(SOFTWARE_UPDATE_OWNER) ALL=(root) NOPASSWD: $$SYSTEMCTL_BIN start $(notdir $(SOFTWARE_UPDATE_UNIT))" \
		"$(SOFTWARE_UPDATE_OWNER) ALL=(root) NOPASSWD: $$SYSTEMCTL_BIN start --no-block $(notdir $(SOFTWARE_UPDATE_UNIT))" \
		"$(SOFTWARE_UPDATE_OWNER) ALL=(root) NOPASSWD: $$SYSTEMCTL_BIN reset-failed $(notdir $(SOFTWARE_UPDATE_UNIT))" \
		"$(SOFTWARE_UPDATE_OWNER) ALL=(root) NOPASSWD: $$SYSTEMCTL_BIN cat $(notdir $(SOFTWARE_UPDATE_UNIT))" \
		"$(SOFTWARE_UPDATE_OWNER) ALL=(root) NOPASSWD: $$SYSTEMCTL_BIN daemon-reload" \
		"$(SOFTWARE_UPDATE_OWNER) ALL=(root) NOPASSWD: $$SYSTEMCTL_BIN restart cookie-finder-web.service" \
		"$(SOFTWARE_UPDATE_OWNER) ALL=(root) NOPASSWD: $$TEE_BIN $(WEB_SYSTEMD_UNIT)" \
		| sudo tee "$(SOFTWARE_UPDATE_SUDOERS)" >/dev/null
	sudo chmod 440 "$(SOFTWARE_UPDATE_SUDOERS)"
	sudo visudo -cf "$(SOFTWARE_UPDATE_SUDOERS)"
	@echo "Done. Settings → Software can now update from GitHub main."

_run-standalone:
	@echo "Starting Thermal Camera Viewer (Standalone GUI mode)..."
	uv run main.py

_run-web:
	@echo "Starting Thermal Camera Viewer (WebServer mode on http://0.0.0.0:$(WEB_PORT) + https://0.0.0.0:$(WEB_HTTPS_PORT))..."
	uv run main.py --web --host $(WEB_HOST) --port $(WEB_PORT) --https-port $(WEB_HTTPS_PORT)

_run-web-custom:
	@read -p "Enter HTTP port (default $(WEB_PORT)): " port; \
	read -p "Enter HTTPS port (default $(WEB_HTTPS_PORT), 0=off): " https_port; \
	read -p "Enter host (default 0.0.0.0): " host; \
	port=$${port:-$(WEB_PORT)}; \
	https_port=$${https_port:-$(WEB_HTTPS_PORT)}; \
	host=$${host:-0.0.0.0}; \
	echo "Starting Thermal Camera Viewer (WebServer mode on http://$$host:$$port https://$$host:$$https_port)..."; \
	uv run main.py --web --port $$port --https-port $$https_port --host $$host

_test-motors:
	@echo "Motor control test via Rust daemon (start with: make on-the-pi-rust-daemon):"
	@echo "  make on-the-pi-test-motors auto           # Automated test sequence"
	@echo "  make on-the-pi-test-motors-pan-cw         # Pan clockwise 50 steps"
	@echo "  make on-the-pi-test-motors-pan-ccw        # Pan counter-clockwise 50 steps"
	@echo "  make on-the-pi-test-motors-tilt-cw        # Tilt clockwise 50 steps"
	@echo "  make on-the-pi-test-motors-tilt-ccw       # Tilt counter-clockwise 50 steps"
	@echo "  make on-the-pi-test-motors-home           # Home both motors"
	@uv run tools/test_motors.py auto

_test-motors-pan-cw:
	@uv run tools/test_motors.py pan-cw

_test-motors-pan-ccw:
	@uv run tools/test_motors.py pan-ccw

_test-motors-tilt-cw:
	@uv run tools/test_motors.py tilt-cw

_test-motors-tilt-ccw:
	@uv run tools/test_motors.py tilt-ccw

_test-motors-home:
	@uv run tools/test_motors.py home

_keyboard-gimbal:
	@echo "Keyboard gimbal: arrows pan/tilt, 1-9 speed, M drive mode, P/T [ ] wiring, W save, q quit..."
	@uv run tools/keyboard_gimbal.py

_test-pan-step:
	@echo "Freeing GPIO pins..."
	@bash -c '\
		for g in 258 268 271 272; do \
			echo $$g > /sys/class/gpio/unexport 2>/dev/null || true; \
		done; \
		echo "Stepping pan motor (custom pin set)..."; \
		for i in $$(seq 1 20); do \
			sudo gpioset gpiochip1 258=1 268=0 271=0 272=0; sleep 0.1; \
			sudo gpioset gpiochip1 258=0 268=1 271=0 272=0; sleep 0.1; \
			sudo gpioset gpiochip1 258=0 268=0 271=1 272=0; sleep 0.1; \
			sudo gpioset gpiochip1 258=0 268=0 271=0 272=1; sleep 0.1; \
		done; \
		echo "Done."; \
	'

_test-all-gpio:
	@echo "Scanning and blinking all available GPIO pins..."
	@bash -c '\
	for chip in /dev/gpiochip*; do \
		chipname=$$(basename $$chip); \
		echo "---- Testing $$chipname ----"; \
		lines=$$(gpioinfo $$chipname | grep "line" | wc -l); \
		for ((i=0; i<lines; i++)); do \
			sudo gpioset $$chipname $$i=1 2>/dev/null && \
			sleep 0.05 && \
			sudo gpioset $$chipname $$i=0 2>/dev/null && \
			echo "  Toggled $$chipname line $$i"; \
		done; \
	done; \
	echo "Done scanning all GPIO."; \
	'

_find-camera:
	@echo "Detecting available camera devices..."
	@echo "Checking /dev/video devices:"
	@ls -la /dev/video* 2>/dev/null || echo "No /dev/video devices found"
	@echo ""
	@echo "Camera details:"
	@v4l2-ctl --list-devices 2>/dev/null || echo "v4l2-ctl not available"
	@echo ""
	@uv run tools/find_camera.py

_list-devices:
	uv run tools/uvc_controls.py list-devices

_list-controls:
	uv run tools/uvc_controls.py list-controls

_get-control:
	@read -p "Enter control name: " control; \
	uv run tools/uvc_controls.py get $$control

_set-control:
	@read -p "Enter control name: " control; \
	read -p "Enter value: " value; \
	uv run tools/uvc_controls.py set $$control $$value

_install-ffmpeg:
	brew install ffmpeg

_install-libusb:
	brew install libusb

_list-cameras:
	ffmpeg -f avfoundation -list_devices true -i ""

_list-camera-formats:
	ffmpeg -f avfoundation -video_size 512x390 -framerate 50 -i "0" -vframes 1 thermal_capture.tiff

_probe-install:
	brew install libusb

_probe-usb: _probe-install
	uv run tools/probing_thermal_camera/probe_usb.py

_probe-cdc:
	uv run tools/probing_thermal_camera/probe_cdc.py

_probe-serial:
	uv run tools/probing_thermal_camera/probe_serial.py

_probe-commands:
	uv run tools/probing_thermal_camera/probe_commands.py

_probe-resolution:
	uv run tools/probing_thermal_camera/probe_resolution.py

_probe-xu:
	uv run tools/probing_thermal_camera/probe_uvc_xu.py

_probe: _probe-usb _probe-cdc _probe-serial _probe-commands _probe-resolution _probe-xu

_mileseey-examples:
	uv run $(MILESEEY_PY) --examples

_mileseey-ffc:
	uv run $(MILESEEY_PY) --port $(MILESEEY_PORT) --cmd ffc

_mileseey-palette:
	@test -n "$(MILESEEY_VALUE)" || { \
		echo "usage: make on-the-pi-mileseey-palette MILESEEY_VALUE=<name|id>"; \
		echo "  names: white_hot black_hot iron_red sepia green_hot alarm"; \
		exit 1; \
	}
	uv run $(MILESEEY_PY) --port $(MILESEEY_PORT) --cmd palette --value "$(MILESEEY_VALUE)"

_mileseey-ffc-mode:
	@test -n "$(MILESEEY_VALUE)" || { \
		echo "usage: make on-the-pi-mileseey-ffc-mode MILESEEY_VALUE=auto|manual"; \
		exit 1; \
	}
	uv run $(MILESEEY_PY) --port $(MILESEEY_PORT) --cmd ffc_mode --value "$(MILESEEY_VALUE)"

_mileseey-image-mode:
	@test -n "$(MILESEEY_VALUE)" || { \
		echo "usage: make on-the-pi-mileseey-image-mode MILESEEY_VALUE=<name|id>"; \
		echo "  names: plain jungle rain_fog sketch"; \
		exit 1; \
	}
	uv run $(MILESEEY_PY) --port $(MILESEEY_PORT) --cmd image_mode --value "$(MILESEEY_VALUE)"

_mileseey-brightness:
	uv run $(MILESEEY_PY) --port $(MILESEEY_PORT) --cmd brightness --value "$(or $(MILESEEY_VALUE),50)"

_mileseey-contrast:
	uv run $(MILESEEY_PY) --port $(MILESEEY_PORT) --cmd contrast --value "$(or $(MILESEEY_VALUE),50)"

_mileseey-gain-auto:
	@test -n "$(MILESEEY_VALUE)" || { \
		echo "usage: make on-the-pi-mileseey-gain-auto MILESEEY_VALUE=<0-255>"; \
		echo "  closest to AGC lock; try 0 and 1 first"; \
		exit 1; \
	}
	uv run $(MILESEEY_PY) --port $(MILESEEY_PORT) --cmd gain_auto --value "$(MILESEEY_VALUE)"

_mileseey-get-gain-auto:
	uv run $(MILESEEY_PY) --port $(MILESEEY_PORT) --cmd get_gain_auto

_mileseey-temp:
	@test -n "$(MILESEEY_VALUE)" || { \
		echo "usage: make on-the-pi-mileseey-temp MILESEEY_VALUE=<query>"; \
		echo "  queries: thermo_temp base_gray radiometry_options radiometry_set_msg"; \
		echo "           gray_diff_table compensation_data tec_high current_tec_coef distance_b"; \
		exit 1; \
	}
	uv run $(MILESEEY_PY) --port $(MILESEEY_PORT) --cmd temp --value "$(MILESEEY_VALUE)"

_mileseey-temp-gain-mode:
	uv run $(MILESEEY_PY) --port $(MILESEEY_PORT) --cmd temp_gain_mode

_serial-help:
	@echo "Serial targets (USB-TTL UART when WiFi is down):"
	@echo "  make on-the-mac-serial-list                         list /dev/tty.usbserial* devices"
	@echo "  make on-the-mac-serial-connect                      screen session (SERIAL_DEVICE=$(SERIAL_DEVICE))"
	@echo "  make on-the-mac-serial-run SERIAL_CMD='git status'  run one remote command"
	@echo "  make on-the-mac-serial-deploy                       tarball + base64 sync + uv sync on Pi"
	@echo "  make on-the-mac-serial-deploy-rust                  cross-compile and copy Rust binary"
	@echo ""
	@echo "Configure in .serial.env (see .serial.env.example):"
	@echo "  SERIAL_DEVICE=$(SERIAL_DEVICE)"
	@echo "  SERIAL_BAUD=$(SERIAL_BAUD)"
	@echo "  SERIAL_USER=$(SERIAL_USER)"
	@echo "  SERIAL_PASSWORD=<set in .serial.env>"
	@echo "  SERIAL_REMOTE_DIR=$(SERIAL_REMOTE_DIR)"

_serial-list:
	@ls /dev/tty.usbserial* /dev/cu.usbserial* 2>/dev/null || echo "No USB serial devices found"

_serial-connect:
	@command -v screen >/dev/null || (echo "Install screen: brew install screen" && exit 1)
	@test -e $(SERIAL_DEVICE) || (echo "Serial device not found: $(SERIAL_DEVICE)" && $(MAKE) on-the-mac-serial-list && exit 1)
	@echo "Opening serial console: $(SERIAL_DEVICE) @ $(SERIAL_BAUD) (detach: Ctrl-A then D)"
	@TERM=xterm-256color screen $(SERIAL_DEVICE) $(SERIAL_BAUD)

_serial-run:
	@test -n "$(SERIAL_CMD)" || (echo "Usage: make on-the-mac-serial-run SERIAL_CMD='your command'" && exit 1)
	uv run tools/pi_serial.py run $(SERIAL_CMD)

_serial-deploy:
	uv run tools/pi_serial.py deploy

_serial-deploy-rust: on-the-mac-rust-build
	uv run tools/pi_serial.py deploy-file $(RUST_CROSS) $(PI_DEST)

_rust-install-rustup:
	@if command -v cargo >/dev/null; then \
		echo "cargo already installed: $$(cargo --version)"; \
	else \
		echo "Installing Rust via rustup..."; \
		curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y; \
		echo ""; \
		echo "Rust installed. cargo is at ~/.cargo/bin (Makefile targets pick this up automatically)."; \
	fi

_rust-check:
	cd $(RUST_DIR) && cargo check

# cross on macOS needs a Linux host toolchain for metadata before it runs Docker.
# crates.io cross 0.2.5 omits --force-non-host; install it explicitly as a fallback.
_rust-install-cross-toolchain:
	@rustup toolchain list | grep -q 'stable-x86_64-unknown-linux-gnu' || \
		rustup toolchain install stable-x86_64-unknown-linux-gnu --force-non-host --profile minimal

# =============================================================================
# On the Mac (run from your MacBook)
# =============================================================================

.PHONY: on-the-mac-install on-the-mac-install-yolo on-the-mac-install-docs on-the-mac-docs \
        on-the-mac-install-ffmpeg on-the-mac-install-libusb on-the-mac-clean \
        on-the-mac-list-cameras on-the-mac-list-camera-formats \
        on-the-mac-probe on-the-mac-probe-install on-the-mac-probe-usb on-the-mac-probe-cdc \
        on-the-mac-probe-serial on-the-mac-probe-commands on-the-mac-probe-resolution on-the-mac-probe-xu \
        on-the-mac-serial-help on-the-mac-serial-list on-the-mac-serial-connect \
        on-the-mac-serial-run on-the-mac-serial-deploy on-the-mac-serial-deploy-rust \
        on-the-mac-tool-setup on-the-mac-tool-setup-rust \
        on-the-mac-rust-check on-the-mac-rust-build on-the-mac-rust-deploy \
        on-the-mac-rust-deploy-cookie on-the-mac-rust-build-remote \
        on-the-mac-rust-deploy-remote on-the-mac-rust-deploy-cookie-remote \
        on-the-mac-rust-daemon on-the-mac-rust-run on-the-mac-rust-home on-the-mac-run-with-rust \
        on-the-mac-pi-sync on-the-mac-pi-web-restart

on-the-mac-help:
	@echo "On-the-Mac targets (run from MacBook):"
	@echo ""
	@echo "Installation:"
	@echo "  make on-the-mac-install            uv sync — core dependencies"
	@echo "  make on-the-mac-install-yolo       uv sync with YOLO/PyTorch extras"
	@echo "  make on-the-mac-install-docs       uv sync with MkDocs extras"
	@echo "  make on-the-mac-install-ffmpeg     brew install ffmpeg"
	@echo "  make on-the-mac-install-libusb     brew install libusb"
	@echo ""
	@echo "Documentation:"
	@echo "  make on-the-mac-docs               MkDocs dev server (http://127.0.0.1:8001)"
	@echo ""
	@echo "Camera (macOS / avfoundation):"
	@echo "  make on-the-mac-list-cameras       List cameras via ffmpeg"
	@echo "  make on-the-mac-list-camera-formats  Capture sample thermal TIFF"
	@echo ""
	@echo "Camera probing (debug, USB camera on Mac):"
	@echo "  make on-the-mac-probe              Run all probe scripts"
	@echo "  make on-the-mac-probe-install      brew install libusb"
	@echo "  make on-the-mac-probe-usb          Probe USB descriptors"
	@echo "  make on-the-mac-probe-cdc          Probe CDC interface"
	@echo "  make on-the-mac-probe-serial       Probe serial interface"
	@echo "  make on-the-mac-probe-commands     Probe text-style serial commands (NUC/palette)"
	@echo "  make on-the-mac-probe-resolution   Probe supported resolutions"
	@echo "  make on-the-mac-probe-xu           Probe UVC extension units"
	@echo ""
	@echo "Serial console (USB-TTL UART, no WiFi):"
	@echo "  make on-the-mac-serial-help        List serial targets and config"
	@echo "  make on-the-mac-serial-list        List /dev/tty.usbserial* devices"
	@echo "  make on-the-mac-serial-connect     Open interactive screen session"
	@echo "  make on-the-mac-serial-run         Run one command on Pi (SERIAL_CMD=...)"
	@echo "  make on-the-mac-serial-deploy      Sync project to Pi over serial"
	@echo "  make on-the-mac-serial-deploy-rust Cross-compile and deploy Rust binary"
	@echo ""
	@echo "Rust gimbal daemon:"
	@echo "  make on-the-mac-tool-setup                 Install Rust/cargo + cross (Docker required)"
	@echo "  make on-the-mac-tool-setup-rust            Install Rust/cargo only"
	@echo "  make on-the-mac-rust-check                 Typecheck without building"
	@echo "  make on-the-mac-rust-build                 Cross-compile for Pi (needs cross + Docker)"
	@echo "  make on-the-mac-rust-deploy                Build + scp to Pi (PI_HOST=$(PI_HOST))"
	@echo "  make on-the-mac-rust-deploy-cookie         <-- Normal Deployment -- Build + scp via SSH config (PI_SSH_HOST=$(PI_SSH_HOST))"
	@echo "  make on-the-mac-rust-build-remote          Build on Pi via SSH (PI_HOST=$(PI_HOST))"
	@echo "  make on-the-mac-rust-deploy-remote         Build on Pi via SSH + install binary"
	@echo "  make on-the-mac-rust-deploy-cookie-remote  Build on Pi via SSH config host"
	@echo "  make on-the-mac-rust-daemon                Deploy + start foreground daemon on Pi (via SSH)"
	@echo "  make on-the-mac-rust-run                   Deploy + run one-shot command on Pi"
	@echo "  make on-the-mac-rust-home                  Send home command to daemon on Pi"
	@echo "  make on-the-mac-run-with-rust              Deploy + daemon + web server on Pi"
	@echo "  make on-the-mac-pi-sync                    rsync to Pi (excludes .env secrets)"
	@echo "  make on-the-mac-pi-sync-cloudflare         Push .env tunnel token → Pi (/etc/cloudflared)"
	@echo "  make on-the-mac-pi-sync-motion-alerts      Deploy motion Worker + Pi web.env"
	@echo "  make on-the-mac-pi-web-restart             sync + restart web service on Pi"
	@echo "  (Pi systemd daemon: make on-the-pi-rust-daemon — not the rust-daemon alias)"
	@echo ""
	@echo "Maintenance:"
	@echo "  make on-the-mac-clean              Remove Python cache files"

on-the-mac-install: _install
on-the-mac-install-yolo: _install-yolo
on-the-mac-install-docs: _install-docs
on-the-mac-docs: _docs
on-the-mac-clean: _clean
on-the-mac-install-ffmpeg: _install-ffmpeg
on-the-mac-install-libusb: _install-libusb
on-the-mac-list-cameras: _list-cameras
on-the-mac-list-camera-formats: _list-camera-formats
on-the-mac-probe: _probe
on-the-mac-probe-install: _probe-install
on-the-mac-probe-usb: _probe-usb
on-the-mac-probe-cdc: _probe-cdc
on-the-mac-probe-serial: _probe-serial
on-the-mac-probe-commands: _probe-commands
on-the-mac-probe-resolution: _probe-resolution
on-the-mac-probe-xu: _probe-xu
on-the-mac-serial-help: _serial-help
on-the-mac-serial-list: _serial-list
on-the-mac-serial-connect: _serial-connect
on-the-mac-serial-run: _serial-run
on-the-mac-serial-deploy: _serial-deploy
on-the-mac-serial-deploy-rust: _serial-deploy-rust

on-the-mac-tool-setup: on-the-mac-tool-setup-rust _rust-install-cross-toolchain
	@if command -v docker >/dev/null && docker info >/dev/null 2>&1; then \
		echo "Docker OK: $$(docker --version)"; \
	else \
		echo "ERROR: Docker Desktop must be installed and running for on-the-mac-rust-build."; \
		exit 1; \
	fi
	@if command -v cross >/dev/null; then \
		echo "cross already installed: $$(cross --version)"; \
	else \
		echo "Installing cross from cross-rs main (crates.io 0.2.5 breaks on macOS)..."; \
		cargo install cross --git https://github.com/cross-rs/cross; \
	fi

on-the-mac-tool-setup-rust: _rust-install-rustup

on-the-mac-rust-check: _rust-check

on-the-mac-rust-build:
	cd $(RUST_DIR) && cross build --release --target $(RUST_TARGET)

on-the-mac-rust-deploy: on-the-mac-rust-build
	scp $(RUST_CROSS) $(PI_HOST):$(PI_DEST)

on-the-mac-rust-deploy-cookie: on-the-mac-rust-build
	scp $(RUST_CROSS) $(PI_SSH_HOST):$(PI_DEST)

on-the-mac-rust-build-remote:
	ssh $(PI_HOST) "cd ~/cookie-finder/$(RUST_DIR) && cargo build --release"

on-the-mac-rust-deploy-remote:
	ssh $(PI_HOST) "cd ~/cookie-finder/$(RUST_DIR) && cargo build --release && install -m 755 target/release/$(RUST_BIN) $(PI_DEST)"

on-the-mac-rust-deploy-cookie-remote:
	ssh $(PI_SSH_HOST) "cd ~/cookie-finder/$(RUST_DIR) && cargo build --release && install -m 755 target/release/$(RUST_BIN) $(PI_DEST)"

on-the-mac-rust-daemon: on-the-mac-rust-deploy
	ssh -t $(PI_HOST) "sudo $(PI_DEST) daemon --socket $(RUST_SOCKET)"

on-the-mac-rust-run: on-the-mac-rust-deploy
	ssh -t $(PI_HOST) "sudo $(PI_DEST) run"

on-the-mac-rust-home:
	ssh -t $(PI_HOST) "sudo $(PI_DEST) home --socket $(RUST_SOCKET)"

on-the-mac-run-with-rust: on-the-mac-rust-deploy
	ssh -t $(PI_HOST) "sudo $(PI_DEST) daemon --socket $(RUST_SOCKET) & sleep 1; cd ~/cookie-finder && uv run main.py --web"

# Sync repo to Pi (never copies .env / .wifi.env / .serial.env).
PI_RSYNC_EXCLUDES := --exclude .git --exclude .venv --exclude __pycache__ \
	--exclude cookie_finder_rust/target --exclude .serial.env --exclude .wifi.env \
	--exclude .env --exclude .DS_Store --exclude thermal_capture.tiff
on-the-mac-pi-sync:
	rsync -avz $(PI_RSYNC_EXCLUDES) $(CURDIR)/ cookie:~/cookie-finder/

# Rsync is separate; this restarts the Pi web unit (needs on-the-pi-init-web-sudoers on the Pi).
on-the-mac-pi-web-restart: on-the-mac-pi-sync
	ssh cookie 'cd ~/cookie-finder && make on-the-pi-web-daemon-restart'

# Push Mac .env Cloudflare token + URL to Pi paths (/etc/cloudflared, web.env) — never rsyncs .env into the repo tree.
on-the-mac-pi-sync-cloudflare:
	@test -f .env || { echo "error: missing .env (copy .env.example)"; exit 1; }
	@test -n "$(CLOUDFLARE_TUNNEL_TOKEN)" || { echo "error: set CLOUDFLARE_TUNNEL_TOKEN in .env"; exit 1; }
	@mkdir -p data
	@umask 077; printf 'TUNNEL_TOKEN=%s\nCLOUDFLARE_TUNNEL_URL=%s\n' \
		"$(CLOUDFLARE_TUNNEL_TOKEN)" "$(CLOUDFLARE_TUNNEL_URL)" > $(CLOUDFLARE_SYNC_FILE)
	@chmod 600 $(CLOUDFLARE_SYNC_FILE)
	@ssh $(PI_SSH_HOST) 'mkdir -p ~/cookie-finder/data'
	scp $(CLOUDFLARE_INSTALL_SCRIPT_SRC) $(PI_SSH_HOST):~/cookie-finder/scripts/install-cloudflare-env-on-pi.sh
	scp $(CLOUDFLARE_NAMED_UNIT_IN) $(PI_SSH_HOST):~/cookie-finder/systemd/cookie-finder-cloudflared-named.service.in
	rsync -avz $(PI_RSYNC_EXCLUDES) $(CURDIR)/Makefile $(PI_SSH_HOST):~/cookie-finder/
	scp $(CLOUDFLARE_SYNC_FILE) $(PI_SSH_HOST):~/cookie-finder/data/cloudflare-sync.env
	@ssh $(PI_SSH_HOST) 'chmod 600 ~/cookie-finder/data/cloudflare-sync.env && chmod +x ~/cookie-finder/scripts/install-cloudflare-env-on-pi.sh'
	@ssh $(PI_SSH_HOST) 'cd ~/cookie-finder && make on-the-pi-install-cloudflare-env'

on-the-pi-install-cloudflare-env:
	@test -f "$(CLOUDFLARE_INSTALL_SCRIPT_SRC)" || { echo "missing $(CLOUDFLARE_INSTALL_SCRIPT_SRC)"; exit 1; }
	@sudo -n /bin/bash "$(CLOUDFLARE_INSTALL_SCRIPT_REPO)" 2>/dev/null || { \
		echo ""; \
		echo "sudo password required once (or run make on-the-pi-init-web-sudoers for passwordless installs)."; \
		echo "  sudo /bin/bash $(CLOUDFLARE_INSTALL_SCRIPT_REPO)"; \
		echo ""; \
		sudo /bin/bash "$(CLOUDFLARE_INSTALL_SCRIPT_REPO)"; \
	}

.PHONY: on-the-mac-pi-sync-motion-alerts on-the-pi-install-motion-env
on-the-mac-pi-sync-motion-alerts: deploy-motion-notify-worker
	@mkdir -p data
	@if [ ! -f "$(MOTION_SYNC_FILE)" ]; then \
		SECRET=$$(openssl rand -hex 32); \
		TOPIC="cookie-finder-motion-$$(openssl rand -hex 6)"; \
		umask 077; printf '%s\n' \
			"COOKIE_FINDER_MOTION_ALERT_WEBHOOK=$(MOTION_NOTIFY_WEBHOOK)" \
			"COOKIE_FINDER_MOTION_ALERT_SECRET=$$SECRET" \
			"COOKIE_FINDER_PUBLIC_APP_URL=https://cookie-finder.local" \
			"NTFY_TOPIC=$$TOPIC" \
			> "$(MOTION_SYNC_FILE)"; \
		printf '%s' "$$SECRET" | (cd $(CURDIR)/cloudflare/motion-notify && npx wrangler secret put PI_WEBHOOK_SECRET); \
		printf '%s' "$$TOPIC" | (cd $(CURDIR)/cloudflare/motion-notify && npx wrangler secret put NTFY_TOPIC); \
		echo "Created $(MOTION_SYNC_FILE) (local only — gitignored)"; \
		echo "Subscribe in ntfy app to topic: $$TOPIC"; \
	else \
		echo "Using existing $(MOTION_SYNC_FILE) (delete to regenerate secrets)"; \
	fi
	@ssh $(PI_SSH_HOST) 'mkdir -p ~/cookie-finder/data'
	scp $(MOTION_INSTALL_SCRIPT_SRC) $(PI_SSH_HOST):~/cookie-finder/scripts/install-motion-env-on-pi.sh
	scp $(MOTION_SYNC_FILE) $(PI_SSH_HOST):~/cookie-finder/data/motion-sync.env
	@ssh $(PI_SSH_HOST) 'chmod 600 ~/cookie-finder/data/motion-sync.env && chmod +x ~/cookie-finder/scripts/install-motion-env-on-pi.sh'
	rsync -avz $(PI_RSYNC_EXCLUDES) $(CURDIR)/Makefile $(PI_SSH_HOST):~/cookie-finder/
	@ssh $(PI_SSH_HOST) 'cd ~/cookie-finder && make on-the-pi-install-motion-env'

on-the-pi-install-motion-env:
	@test -f "$(MOTION_INSTALL_SCRIPT_SRC)" || { echo "missing $(MOTION_INSTALL_SCRIPT_SRC)"; exit 1; }
	@sudo -n /bin/bash "$(MOTION_INSTALL_SCRIPT_REPO)" 2>/dev/null || { \
		echo ""; \
		echo "sudo password required once (or run make on-the-pi-init-web-sudoers for passwordless installs)."; \
		echo "  sudo /bin/bash $(MOTION_INSTALL_SCRIPT_REPO)"; \
		echo ""; \
		sudo /bin/bash "$(MOTION_INSTALL_SCRIPT_REPO)"; \
	}

# =============================================================================
# On the Pi (run on Orange Pi)
# =============================================================================

.PHONY: on-the-pi-install on-the-pi-install-yolo on-the-pi-init on-the-pi-clean \
        on-the-pi-run on-the-pi-run-standalone on-the-pi-run-web on-the-pi-run-web-custom \
        on-the-pi-test-motors on-the-pi-test-motors-pan-cw on-the-pi-test-motors-pan-ccw \
        on-the-pi-test-motors-tilt-cw on-the-pi-test-motors-tilt-ccw on-the-pi-test-motors-home \
        on-the-pi-test-pan-step on-the-pi-test-all-gpio \
        on-the-pi-find-camera on-the-pi-list-devices on-the-pi-list-controls \
        on-the-pi-get-control on-the-pi-set-control \
        on-the-pi-mileseey-examples on-the-pi-mileseey-ffc on-the-pi-mileseey-palette \
        on-the-pi-mileseey-ffc-mode on-the-pi-mileseey-image-mode \
        on-the-pi-mileseey-brightness on-the-pi-mileseey-contrast \
        on-the-pi-mileseey-gain-auto on-the-pi-mileseey-get-gain-auto \
        on-the-pi-mileseey-temp on-the-pi-mileseey-temp-gain-mode \
        on-the-pi-tool-setup on-the-pi-tool-setup-rust \
        on-the-pi-rust-check on-the-pi-rust-build \
        on-the-pi-rust-daemon-install on-the-pi-rust-daemon \
        on-the-pi-rust-daemon-stop on-the-pi-rust-daemon-status \
        on-the-pi-rust-keyboard on-the-pi-init-wifi on-the-pi-init-software-update \
        on-the-pi-init-cloudflare-tunnel \
        on-the-pi-cloudflare-tunnel-start on-the-pi-cloudflare-tunnel-stop \
        on-the-pi-cloudflare-tunnel-status \
        on-the-pi-wifi-gpio-daemon-install on-the-pi-wifi-gpio-daemon \
        on-the-pi-wifi-gpio-daemon-stop on-the-pi-wifi-gpio-daemon-status \
        on-the-pi-web-daemon-install on-the-pi-web-daemon on-the-pi-init-web-sudoers \
        on-the-pi-fix-clock \
        on-the-pi-web-daemon-restart on-the-pi-web-daemon-stop on-the-pi-web-daemon-status \
        on-the-pi-web-url on-the-pi-mdns \
        on-the-pi-wifi-configure-clients on-the-pi-wifi-fix \
        on-the-pi-armbian-home-screen on-the-pi-wifi-status

on-the-pi-help:
	@echo "On-the-Pi targets (run on Orange Pi only):"
	@echo ""
	@echo "Installation:"
	@echo "  make on-the-pi-install             uv sync — core dependencies"
	@echo "  make on-the-pi-install-yolo        uv sync with YOLO/PyTorch extras"
	@echo "  make on-the-pi-init                  Bluetooth group permissions"
	@echo "  make on-the-pi-tool-setup            apt build deps + Rust/cargo (rustup)"
	@echo "  make on-the-pi-tool-setup-rust       Rust/cargo only (skip apt packages)"
	@echo "  make on-the-pi-init-wifi              Install WiFi AP deps + captive DNS + button/LED service"
	@echo "  make on-the-pi-init-software-update   Allow Settings gear to pull GitHub main + restart"
	@echo "  make on-the-pi-init-cloudflare-tunnel Install quick tunnel (free trycloudflare.com)"
	@echo "  make on-the-pi-cloudflare-tunnel-start Start cookie-finder-cloudflared service"
	@echo "  make on-the-pi-cloudflare-tunnel-stop  Stop cookie-finder-cloudflared service"
	@echo "  make on-the-pi-cloudflare-tunnel-status Show quick tunnel status + URL"
	@echo "  make on-the-pi-wifi-gpio-daemon       Install/start WiFi button+LED service"
	@echo "  make on-the-pi-wifi-gpio-daemon-status  Show WiFi button+LED service status"
	@echo "  make on-the-pi-wifi-gpio-daemon-stop  Stop WiFi button+LED service"
	@echo "  make on-the-pi-wifi-status            Show WiFi mode + IP addresses"
	@echo "  make on-the-pi-wifi-configure-clients Save NM client profiles from .wifi.env"
	@echo "  make on-the-pi-wifi-fix              Recover wedged client WiFi (NM + wpa fallback)"
	@echo "  make on-the-pi-mdns                   Set hostname + Avahi for cookie-finder.local"
	@echo ""
	@echo "Running the application:"
	@echo "  make on-the-pi-run                   Start web server (foreground)"
	@echo "  make on-the-pi-run-standalone        Start standalone GUI mode"
	@echo "  make on-the-pi-run-web               Start web server (http://:80 + https://:443)"
	@echo "  make on-the-pi-run-web-custom        Prompt for host + ports"
	@echo "  make on-the-pi-web-daemon            Install/start web server systemd service"
	@echo "  make on-the-pi-init-web-sudoers      Passwordless sudo for web restart (one-time)"
	@echo "  make on-the-pi-fix-clock            chrony clock fix (passwordless after init-web-sudoers)"
	@echo "  make on-the-pi-web-daemon-restart    Restart web service (no password after init)"
	@echo "  make on-the-pi-web-daemon-status     Show web server service status"
	@echo "  make on-the-pi-web-daemon-stop       Stop web server service"
	@echo "  make on-the-pi-web-url               Print device IP(s) + web URL/port"
	@echo ""
	@echo "Camera:"
	@echo "  make on-the-pi-find-camera           Detect available camera devices"
	@echo "  make on-the-pi-list-devices          List UVC device controls"
	@echo "  make on-the-pi-list-controls         List camera control names"
	@echo "  make on-the-pi-get-control           Get camera control value (interactive)"
	@echo "  make on-the-pi-set-control           Set camera control value (interactive)"
	@echo ""
	@echo "Mileseey / PixFra CDC controls (port MILESEEY_PORT=$(MILESEEY_PORT)):"
	@echo "  make on-the-pi-mileseey-examples     Print example CDC frames"
	@echo "  make on-the-pi-mileseey-ffc          Trigger FFC / shutter"
	@echo "  make on-the-pi-mileseey-palette MILESEEY_VALUE=iron_red"
	@echo "  make on-the-pi-mileseey-ffc-mode MILESEEY_VALUE=auto|manual"
	@echo "  make on-the-pi-mileseey-image-mode MILESEEY_VALUE=jungle"
	@echo "  make on-the-pi-mileseey-brightness MILESEEY_VALUE=50"
	@echo "  make on-the-pi-mileseey-contrast MILESEEY_VALUE=50"
	@echo "  make on-the-pi-mileseey-gain-auto MILESEEY_VALUE=0   # AGC-ish; try 0/1"
	@echo "  make on-the-pi-mileseey-get-gain-auto"
	@echo "  make on-the-pi-mileseey-temp MILESEEY_VALUE=thermo_temp"
	@echo "  make on-the-pi-mileseey-temp-gain-mode"
	@echo ""
	@echo "Hardware tests:"
	@echo "  make on-the-pi-test-motors           Motor control test via Rust daemon"
	@echo "  make on-the-pi-test-motors-pan-cw    Pan clockwise 50 steps"
	@echo "  make on-the-pi-test-motors-pan-ccw   Pan counter-clockwise 50 steps"
	@echo "  make on-the-pi-test-motors-tilt-cw   Tilt clockwise 50 steps"
	@echo "  make on-the-pi-test-motors-tilt-ccw  Tilt counter-clockwise 50 steps"
	@echo "  make on-the-pi-test-motors-home      Home both motors"
	@echo "  make on-the-pi-test-pan-step         Manual pan motor stepping"
	@echo "  make on-the-pi-test-all-gpio         Scan and test all GPIO pins"
	@echo ""
	@echo "Rust gimbal daemon:"
	@echo "  make on-the-pi-rust-check            Typecheck without building"
	@echo "  make on-the-pi-rust-build            Native release build"
	@echo "  make on-the-pi-rust-daemon-install   Install systemd unit (cookie-finder.service)"
	@echo "  make on-the-pi-rust-daemon           Install unit (if needed) and start via systemd"
	@echo "  make on-the-pi-rust-daemon-stop      Stop systemd service"
	@echo "  make on-the-pi-rust-daemon-status    Show systemd status"
	@echo "  make on-the-pi-rust-keyboard         Keyboard pan/tilt + drive mode (M) + wiring ([ ] / W)"
	@echo ""
	@echo "Maintenance:"
	@echo "  make on-the-pi-armbian-home-screen   Print Armbian MOTD / home screen"
	@echo "  make on-the-pi-clean                 Remove Python cache files"

on-the-pi-install: _install
on-the-pi-install-yolo: _install-yolo
on-the-pi-init: _init
on-the-pi-init-wifi: _init-wifi
on-the-pi-init-software-update: _init-software-update
on-the-pi-init-cloudflare-tunnel: _init-cloudflare-tunnel

deploy-motion-notify-worker:
	cd $(CURDIR)/cloudflare/motion-notify && npx wrangler deploy

on-the-pi-clean: _clean
on-the-pi-armbian-home-screen:
	@sudo run-parts /etc/update-motd.d/
on-the-pi-wifi-status:
	@"$(CURDIR)/scripts/wifi-mode.sh" status
	@echo "---"
	@ip -4 -br addr show 2>/dev/null || hostname -I

# Save preferred client WiFi profiles for NetworkManager restore.
# Credentials come from .wifi.env (see .wifi.env.example) — never hardcode PSKs.
# Does not require both SSIDs to be in range — association is attempted after save.
on-the-pi-wifi-configure-clients:
	@command -v nmcli >/dev/null 2>&1 || { echo "nmcli not found (install network-manager)"; exit 1; }
	@if [ -z "$(WIFI_HOME_PSK)" ] || [ -z "$(WIFI_HOTSPOT_PSK)" ]; then \
		echo "error: WiFi PSKs not set."; \
		echo "Copy .wifi.env.example to .wifi.env and set WIFI_HOME_PSK / WIFI_HOTSPOT_PSK."; \
		exit 1; \
	fi
	@echo "Saving WiFi client profiles ($$WIFI_HOME_SSID pri $$WIFI_HOME_PRIORITY, $$WIFI_HOTSPOT_SSID pri $$WIFI_HOTSPOT_PRIORITY)..."
	@nmcli connection delete id "$(WIFI_HOME_SSID)" >/dev/null 2>&1 || true
	@nmcli connection add type wifi con-name "$(WIFI_HOME_SSID)" ifname "*" ssid "$(WIFI_HOME_SSID)" \
		wifi-sec.key-mgmt wpa-psk wifi-sec.psk "$(WIFI_HOME_PSK)" \
		connection.autoconnect yes connection.autoconnect-priority $(WIFI_HOME_PRIORITY)
	@nmcli connection delete id "$(WIFI_HOTSPOT_SSID)" >/dev/null 2>&1 || true
	@nmcli connection add type wifi con-name "$(WIFI_HOTSPOT_SSID)" ifname "*" \
		ssid "$(WIFI_HOTSPOT_SSID)" \
		wifi-sec.key-mgmt wpa-psk wifi-sec.psk "$(WIFI_HOTSPOT_PSK)" \
		connection.autoconnect yes connection.autoconnect-priority $(WIFI_HOTSPOT_PRIORITY)
	@echo "Bringing up preferred network ($(WIFI_HOME_SSID), else $(WIFI_HOTSPOT_SSID))..."
	@nmcli -w 15 connection up "$(WIFI_HOME_SSID)" \
		|| nmcli -w 15 connection up "$(WIFI_HOTSPOT_SSID)" \
		|| echo "Profiles saved; neither network associated yet (out of range?)."
	@echo "---"
	@nmcli -t -f NAME,TYPE,AUTOCONNECT,AUTOCONNECT-PRIORITY connection show
	@$(MAKE) on-the-pi-wifi-status

# Recover wedged client WiFi after SoftAP / NM "unavailable" on UWE5622.
# Stops cookie-finder-wifi briefly so it cannot race the recovery.
# Requires saved NM profiles (make on-the-pi-wifi-configure-clients).
on-the-pi-wifi-fix:
	@echo "Recovering client WiFi (clears AP leftovers; NM then wpa_supplicant)..."
	@-sudo systemctl stop cookie-finder-wifi.service 2>/dev/null || true
	@sudo "$(CURDIR)/scripts/wifi-mode.sh" fix
	@-sudo systemctl start cookie-finder-wifi.service 2>/dev/null || true
	@$(MAKE) on-the-pi-wifi-status

on-the-pi-run: on-the-pi-run-web

on-the-pi-run-standalone: _run-standalone
on-the-pi-run-web: _run-web
on-the-pi-run-web-custom: _run-web-custom
on-the-pi-test-motors: _test-motors
on-the-pi-test-motors-pan-cw: _test-motors-pan-cw
on-the-pi-test-motors-pan-ccw: _test-motors-pan-ccw
on-the-pi-test-motors-tilt-cw: _test-motors-tilt-cw
on-the-pi-test-motors-tilt-ccw: _test-motors-tilt-ccw
on-the-pi-test-motors-home: _test-motors-home
on-the-pi-test-pan-step: _test-pan-step
on-the-pi-test-all-gpio: _test-all-gpio
on-the-pi-find-camera: _find-camera
on-the-pi-list-devices: _list-devices
on-the-pi-list-controls: _list-controls
on-the-pi-get-control: _get-control
on-the-pi-set-control: _set-control
on-the-pi-mileseey-examples: _mileseey-examples
on-the-pi-mileseey-ffc: _mileseey-ffc
on-the-pi-mileseey-palette: _mileseey-palette
on-the-pi-mileseey-ffc-mode: _mileseey-ffc-mode
on-the-pi-mileseey-image-mode: _mileseey-image-mode
on-the-pi-mileseey-brightness: _mileseey-brightness
on-the-pi-mileseey-contrast: _mileseey-contrast
on-the-pi-mileseey-gain-auto: _mileseey-gain-auto
on-the-pi-mileseey-get-gain-auto: _mileseey-get-gain-auto
on-the-pi-mileseey-temp: _mileseey-temp
on-the-pi-mileseey-temp-gain-mode: _mileseey-temp-gain-mode

on-the-pi-tool-setup: on-the-pi-tool-setup-rust
	@echo "Installing native build dependencies (build-essential, curl, pkg-config)..."
	@sudo apt update
	@sudo apt install -y build-essential curl pkg-config

on-the-pi-tool-setup-rust: _rust-install-rustup

on-the-pi-rust-check: _rust-check

on-the-pi-rust-build:
	cd $(RUST_DIR) && cargo build --release

# Install/refresh the systemd unit. Paths are baked from CURDIR (never ~ under sudo make).
on-the-pi-rust-daemon-install:
	@test -x "$(CURDIR)/$(RUST_BIN)" || { \
		echo "error: missing executable $(CURDIR)/$(RUST_BIN)"; \
		echo "hint: run 'make on-the-pi-rust-build' (or deploy a binary to that path)"; \
		exit 1; \
	}
	@sed \
		-e 's|@REPO_ROOT@|$(CURDIR)|g' \
		-e 's|@RUST_BIN@|$(RUST_BIN)|g' \
		-e 's|@RUST_SOCKET@|$(RUST_SOCKET)|g' \
		$(SYSTEMD_UNIT_IN) | sudo tee $(SYSTEMD_UNIT) >/dev/null
	@sudo systemctl daemon-reload
	@sudo systemctl enable cookie-finder.service
	@echo "Installed $(SYSTEMD_UNIT)"
	@echo "  binary: $(CURDIR)/$(RUST_BIN)"
	@echo "  socket: $(RUST_SOCKET)"

# Stop any leftover nohup/manual daemon so GPIO pins are free, then start via systemd.
on-the-pi-rust-daemon: on-the-pi-rust-daemon-install
	@echo "Stopping any non-systemd cookie-finder-ctl daemon..."
	@-sudo pkill -x $(RUST_BIN) 2>/dev/null || true
	@sleep 0.5
	@sudo systemctl restart cookie-finder.service
	@sudo systemctl --no-pager --full status cookie-finder.service || true
	@echo ""
	@echo "Daemon managed by systemd (socket $(RUST_SOCKET))"
	@echo "Check status:  sudo systemctl status cookie-finder"
	@echo "Stop:          make on-the-pi-rust-daemon-stop"
	@echo "Restart:       sudo systemctl restart cookie-finder"
	@echo "Disable boot:  sudo systemctl disable cookie-finder"
	@echo "Follow logs:   sudo journalctl -u cookie-finder -f"

on-the-pi-rust-daemon-stop:
	@sudo systemctl stop cookie-finder.service
	@echo "Stopped cookie-finder.service"

on-the-pi-rust-daemon-status:
	@sudo systemctl --no-pager --full status cookie-finder.service

on-the-pi-rust-keyboard: _keyboard-gimbal

# Web server daemon (systemd) — listens on HTTP :80 and HTTPS :443
on-the-pi-web-daemon-install:
	@test -x "$(WEB_PYTHON)" || { \
		echo "error: missing $(WEB_PYTHON)"; \
		echo "hint: run 'make on-the-pi-install' first (creates .venv)"; \
		exit 1; \
	}
	@command -v qrencode >/dev/null 2>&1 || sudo apt-get install -y qrencode || true
	@command -v openssl >/dev/null 2>&1 || sudo apt-get install -y openssl || true
	@echo "Ensuring TLS certs in $(TLS_DIR)..."
	@sudo mkdir -p "$(TLS_DIR)" "$(MOTION_SNAPSHOT_DIR)"
	@sudo chmod 700 "$(MOTION_SNAPSHOT_DIR)" 2>/dev/null || true
	@sudo chown "$(WEB_OWNER):$(WEB_OWNER)" "$(MOTION_SNAPSHOT_DIR)" 2>/dev/null || true
	@if [ ! -f "$(WEB_ENV_FILE)" ]; then \
		echo "Optional motion-alert config: sudo install -m 600 /dev/null $(WEB_ENV_FILE)"; \
		echo "  See docs/usage/motion-alerts.md and .env.example"; \
	fi
	@if [ ! -f "$(TLS_DIR)/cert.pem" ] || [ ! -f "$(TLS_DIR)/key.pem" ]; then \
		printf '%s\n' \
			'[req]' 'default_bits = 2048' 'prompt = no' 'default_md = sha256' \
			'distinguished_name = dn' 'x509_extensions = v3_req' \
			'[dn]' 'CN = cookie-finder.local' \
			'[v3_req]' 'subjectAltName = @alt_names' \
			'basicConstraints = CA:FALSE' \
			'keyUsage = digitalSignature, keyEncipherment' \
			'extendedKeyUsage = serverAuth' \
			'[alt_names]' \
			'DNS.1 = cookie-finder.local' 'DNS.2 = localhost' \
			'IP.1 = 192.168.12.1' 'IP.2 = 127.0.0.1' \
			| sudo tee "$(TLS_DIR)/openssl-san.cnf" >/dev/null; \
		sudo openssl req -x509 -nodes -newkey rsa:2048 \
			-keyout "$(TLS_DIR)/key.pem" -out "$(TLS_DIR)/cert.pem" \
			-days 3650 -config "$(TLS_DIR)/openssl-san.cnf"; \
		echo "Generated $(TLS_DIR)/cert.pem"; \
	else \
		echo "Using existing $(TLS_DIR)/cert.pem"; \
	fi
	@sed \
		-e 's|@REPO_ROOT@|$(CURDIR)|g' \
		-e 's|@PYTHON@|$(WEB_PYTHON)|g' \
		-e 's|@WEB_HOST@|$(WEB_HOST)|g' \
		-e 's|@WEB_PORT@|$(WEB_PORT)|g' \
		-e 's|@WEB_HTTPS_PORT@|$(WEB_HTTPS_PORT)|g' \
		-e 's|@TLS_DIR@|$(TLS_DIR)|g' \
		-e 's|@WEB_OWNER@|$(WEB_OWNER)|g' \
		$(WEB_SYSTEMD_UNIT_IN) | sudo tee $(WEB_SYSTEMD_UNIT) >/dev/null
	@sudo systemctl daemon-reload
	@sudo systemctl enable cookie-finder-web.service
	@$(MAKE) --no-print-directory _install-web-sudoers
	@echo "Installed $(WEB_SYSTEMD_UNIT)"
	@echo "  python: $(WEB_PYTHON)"
	@echo "  listen: http://$(WEB_HOST):$(WEB_PORT)  https://$(WEB_HOST):$(WEB_HTTPS_PORT)"
	@echo "  restart without password: make on-the-pi-web-daemon-restart"

# Narrow sudoers so deploys / scripts can restart the web unit without a password.
_install-web-sudoers:
	@test "$$(id -u)" != 0 || { \
		echo "error: run as $(WEB_OWNER), not root (make invokes sudo)."; \
		exit 1; \
	}
	@command -v systemctl >/dev/null || { echo "error: systemctl not found"; exit 1; }
	@SYSTEMCTL_BIN=$$(command -v systemctl); \
	TEE_BIN=$$(command -v tee); \
	echo "Configuring passwordless sudo for $(WEB_OWNER) → $(WEB_UNIT_NAME)…"; \
	printf '%s\n' \
		"$(WEB_OWNER) ALL=(root) NOPASSWD: $$SYSTEMCTL_BIN restart $(WEB_UNIT_NAME)" \
		"$(WEB_OWNER) ALL=(root) NOPASSWD: $$SYSTEMCTL_BIN start $(WEB_UNIT_NAME)" \
		"$(WEB_OWNER) ALL=(root) NOPASSWD: $$SYSTEMCTL_BIN stop $(WEB_UNIT_NAME)" \
		"$(WEB_OWNER) ALL=(root) NOPASSWD: $$SYSTEMCTL_BIN status $(WEB_UNIT_NAME)" \
		"$(WEB_OWNER) ALL=(root) NOPASSWD: $$SYSTEMCTL_BIN daemon-reload" \
		"$(WEB_OWNER) ALL=(root) NOPASSWD: $$SYSTEMCTL_BIN enable $(WEB_UNIT_NAME)" \
		"$(WEB_OWNER) ALL=(root) NOPASSWD: $$TEE_BIN $(WEB_SYSTEMD_UNIT)" \
		"$(WEB_OWNER) ALL=(root) NOPASSWD: /bin/bash $(CLOCK_FIX_SCRIPT_REPO)" \
		"$(WEB_OWNER) ALL=(root) NOPASSWD: /bin/bash $(CLOUDFLARE_INSTALL_SCRIPT_REPO)" \
		"$(WEB_OWNER) ALL=(root) NOPASSWD: /bin/bash $(MOTION_INSTALL_SCRIPT_REPO)" \
		| sudo tee "$(WEB_SUDOERS)" >/dev/null; \
	sudo chmod 440 "$(WEB_SUDOERS)"; \
	sudo visudo -cf "$(WEB_SUDOERS)"

on-the-pi-init-web-sudoers: _install-web-sudoers
	@echo "Done. $(WEB_OWNER) can run: sudo systemctl restart $(WEB_UNIT_NAME) (no password)"

# chrony + fake-hwclock; persist time across reboots (Orange Pi RTC often wrong).
# Passwordless after: make on-the-pi-init-web-sudoers (includes bash rule for this script).
on-the-pi-fix-clock:
	@test -f "$(CLOCK_FIX_SCRIPT_SRC)" || { echo "missing $(CLOCK_FIX_SCRIPT_SRC)"; exit 1; }
	@sudo -n /bin/bash "$(CLOCK_FIX_SCRIPT_REPO)" 2>/dev/null || sudo /bin/bash "$(CLOCK_FIX_SCRIPT_REPO)"

on-the-pi-web-daemon-restart:
	@sudo systemctl restart $(WEB_UNIT_NAME)
	@echo "Restarted $(WEB_UNIT_NAME)"

on-the-pi-web-daemon: on-the-pi-web-daemon-install
	@echo "Stopping any foreground web server on ports $(WEB_PORT)/$(WEB_HTTPS_PORT)..."
	@-sudo fuser -k $(WEB_PORT)/tcp 2>/dev/null || true
	@-sudo fuser -k $(WEB_HTTPS_PORT)/tcp 2>/dev/null || true
	@sleep 0.5
	@sudo systemctl restart $(WEB_UNIT_NAME)
	@sleep 1
	@sudo systemctl --no-pager --full status cookie-finder-web.service || true
	@echo ""
	@echo "Web server managed by systemd (http://$(WEB_HOST):$(WEB_PORT) + https://$(WEB_HOST):$(WEB_HTTPS_PORT))"
	@echo "Check status:  make on-the-pi-web-daemon-status"
	@echo "Stop:          make on-the-pi-web-daemon-stop"
	@echo "Follow logs:   sudo journalctl -u cookie-finder-web -f"

on-the-pi-web-daemon-stop:
	@sudo systemctl stop $(WEB_UNIT_NAME)
	@echo "Stopped $(WEB_UNIT_NAME)"

on-the-pi-web-daemon-status:
	@sudo systemctl --no-pager --full status $(WEB_UNIT_NAME) || true
	@echo ""
	@echo "Web server managed by systemd"
	@echo "Check status:  make on-the-pi-web-daemon-status"
	@echo "Stop:          make on-the-pi-web-daemon-stop"
	@echo "Follow logs:   sudo journalctl -u cookie-finder-web -f"
	@echo "Recent logs:   sudo journalctl -u cookie-finder-web -n 30 --no-pager"

# Print reachable IPv4 addresses and the web app URL/port (Pi only).
# Also prints a terminal QR code when qrencode is installed.
on-the-pi-web-url:
	@port="$(WEB_PORT)"; \
	https_port="$(WEB_HTTPS_PORT)"; \
	if [ -f "$(WEB_SYSTEMD_UNIT)" ]; then \
		unit_port=$$(sed -n 's/.*--port[[:space:]]\+\([0-9][0-9]*\).*/\1/p' "$(WEB_SYSTEMD_UNIT)" | head -1); \
		unit_https=$$(sed -n 's/.*--https-port[[:space:]]\+\([0-9][0-9]*\).*/\1/p' "$(WEB_SYSTEMD_UNIT)" | head -1); \
		[ -n "$$unit_port" ] && port="$$unit_port"; \
		[ -n "$$unit_https" ] && https_port="$$unit_https"; \
	fi; \
	echo "port: $$port"; \
	echo "https_port: $$https_port"; \
	echo "mdns: http://$(MDNS_HOSTNAME).local/"; \
	echo "ips:"; \
	ips=$$(ip -4 -o addr show scope global 2>/dev/null | awk '{print $$2, $$4}' | sed 's|/.*||'); \
	if [ -z "$$ips" ]; then \
		echo "  (none — no global IPv4 yet)"; \
		exit 0; \
	fi; \
	primary=""; \
	echo "$$ips" | while read -r iface addr; do \
		[ -z "$$addr" ] && continue; \
		echo "  $$iface  $$addr"; \
		if [ "$$port" = "80" ]; then \
			echo "  url: http://$$addr/"; \
		else \
			echo "  url: http://$$addr:$$port"; \
		fi; \
		if [ -n "$$https_port" ] && [ "$$https_port" != "0" ]; then \
			if [ "$$https_port" = "443" ]; then \
				echo "  url: https://$$addr/"; \
			else \
				echo "  url: https://$$addr:$$https_port"; \
			fi; \
		fi; \
	done; \
	primary=$$(echo "$$ips" | awk -v p="$$port" ' \
		$$1 ~ /^wlan/ { \
			if (p == "80") print "http://" $$2 "/"; \
			else print "http://" $$2 ":" p; \
			found=1; exit \
		} \
		!found && NF { \
			if (p == "80") first="http://" $$2 "/"; \
			else first="http://" $$2 ":" p \
		} \
		END { if (!found && first) print first }'); \
	if [ -n "$$primary" ]; then \
		echo "primary: $$primary"; \
		if command -v qrencode >/dev/null 2>&1; then \
			echo ""; \
			qrencode -t ANSIUTF8 "$$primary"; \
		else \
			echo "qr: install with: sudo apt-get install -y qrencode"; \
		fi; \
	fi; \
	if systemctl is-active --quiet cookie-finder-web.service 2>/dev/null; then \
		echo "service: cookie-finder-web (active)"; \
	else \
		echo "service: cookie-finder-web (not active — start with: make on-the-pi-web-daemon)"; \
	fi

# Hostname + Avahi so LAN clients can use http://cookie-finder.local/
on-the-pi-mdns:
	@echo "Installing Avahi (mDNS) for $(MDNS_HOSTNAME).local..."
	sudo apt-get update
	sudo apt-get install -y avahi-daemon libnss-mdns
	@echo "Setting hostname to $(MDNS_HOSTNAME)..."
	@sudo hostnamectl set-hostname "$(MDNS_HOSTNAME)"
	@if [ -f /etc/hosts ]; then \
		if grep -qE '[[:space:]]$(MDNS_HOSTNAME)([[:space:]]|$$)' /etc/hosts; then \
			echo "/etc/hosts already mentions $(MDNS_HOSTNAME)"; \
		else \
			if grep -qE '^127\.0\.1\.1[[:space:]]' /etc/hosts; then \
				sudo sed -i 's/^127\.0\.1\.1.*/127.0.1.1\t$(MDNS_HOSTNAME)/' /etc/hosts; \
			elif grep -qE '^127\.0\.0\.1[[:space:]]' /etc/hosts; then \
				sudo sed -i 's/^127\.0\.0\.1.*/127.0.0.1\tlocalhost $(MDNS_HOSTNAME)/' /etc/hosts; \
			else \
				echo "127.0.0.1 localhost $(MDNS_HOSTNAME)" | sudo tee -a /etc/hosts >/dev/null; \
			fi; \
			echo "Updated /etc/hosts for $(MDNS_HOSTNAME)"; \
		fi; \
	fi
	@sudo mkdir -p /etc/avahi/services
	@sudo cp "$(AVAHI_SERVICE_IN)" "$(AVAHI_SERVICE)"
	@sudo systemctl enable avahi-daemon.service
	@sudo systemctl restart avahi-daemon.service
	@sleep 1
	@sudo systemctl --no-pager --full status avahi-daemon.service || true
	@echo ""
	@echo "mDNS ready: http://$(MDNS_HOSTNAME).local/  (HTTPS: https://$(MDNS_HOSTNAME).local/)"
	@echo "Clients on the same LAN (and most SoftAP guests) can resolve this name via Avahi."
	@echo "AP hotspot tip: phones may still use the captive portal at http://192.168.12.1/"

# WiFi button + LED daemon (independent of web app)
on-the-pi-wifi-gpio-daemon-install:
	@test -x "$(WIFI_PYTHON)" || { \
		echo "error: missing $(WIFI_PYTHON)"; \
		echo "hint: run 'make on-the-pi-install' first (creates .venv)"; \
		exit 1; \
	}
	@sed \
		-e 's|@REPO_ROOT@|$(CURDIR)|g' \
		-e 's|@PYTHON@|$(WIFI_PYTHON)|g' \
		$(WIFI_SYSTEMD_UNIT_IN) | sudo tee $(WIFI_SYSTEMD_UNIT) >/dev/null
	@sudo systemctl daemon-reload
	@sudo systemctl enable cookie-finder-wifi.service
	@echo "Installed $(WIFI_SYSTEMD_UNIT)"
	@echo "  python: $(WIFI_PYTHON)"
	@echo "  module: cookie_finder.wifi.gpio_daemon"

on-the-pi-wifi-gpio-daemon: on-the-pi-wifi-gpio-daemon-install
	@sudo systemctl restart cookie-finder-wifi.service
	@sleep 1
	@sudo systemctl --no-pager --full status cookie-finder-wifi.service || true
	@echo ""
	@echo "WiFi button+LED managed by systemd"
	@echo "Check status:  make on-the-pi-wifi-gpio-daemon-status"
	@echo "Stop:          make on-the-pi-wifi-gpio-daemon-stop"
	@echo "Follow logs:   sudo journalctl -u cookie-finder-wifi -f"

on-the-pi-wifi-gpio-daemon-stop:
	@sudo systemctl stop cookie-finder-wifi.service
	@echo "Stopped cookie-finder-wifi.service"

on-the-pi-wifi-gpio-daemon-status:
	@sudo systemctl --no-pager --full status cookie-finder-wifi.service || true
	@echo ""
	@echo "WiFi button+LED managed by systemd"
	@echo "Check status:  make on-the-pi-wifi-gpio-daemon-status"
	@echo "Stop:          make on-the-pi-wifi-gpio-daemon-stop"
	@echo "Follow logs:   sudo journalctl -u cookie-finder-wifi -f"
	@echo "Recent logs:   sudo journalctl -u cookie-finder-wifi -n 30 --no-pager"

# =============================================================================
# Backward-compatible aliases (prefer on-the-mac-* / on-the-pi-*)
# =============================================================================

.PHONY: install install-yolo install-docs docs clean init init-wifi init-software-update \
        init-cloudflare-tunnel \
        cloudflare-tunnel-start cloudflare-tunnel-stop cloudflare-tunnel-status \
        run run-standalone run-web run-web-custom \
        test-motors test-motors-pan-cw test-motors-pan-ccw test-motors-tilt-cw \
        test-motors-tilt-ccw test-motors-home \
        test-pan-step test-all-gpio \
        find-camera list-devices list-controls get-control set-control \
        install-ffmpeg install-libusb list-cameras list-camera-formats \
        probe probe-install probe-usb probe-cdc probe-serial probe-commands probe-resolution probe-xu \
        serial-help serial-list serial-connect serial-run serial-deploy serial-deploy-rust \
        rust-help rust-check rust-build-mac rust-build-pi rust-build-pi-remote \
        rust-deploy rust-deploy-cookie rust-deploy-remote rust-deploy-cookie-remote \
        rust-daemon rust-run run-with-rust rust-home rust-keyboard \
        wifi-gpio-daemon wifi-gpio-daemon-install wifi-gpio-daemon-stop wifi-gpio-daemon-status \
        wifi-configure-clients wifi-fix \
        web-daemon web-daemon-install web-daemon-stop web-daemon-status \
        web-url wifi-status mdns mdns-install

# Installation
install: on-the-pi-install
install-yolo: on-the-pi-install-yolo
install-docs: on-the-mac-install-docs
install-ffmpeg: on-the-mac-install-ffmpeg
install-libusb: on-the-mac-install-libusb
init: on-the-pi-init
init-wifi: on-the-pi-init-wifi
init-software-update: on-the-pi-init-software-update
init-cloudflare-tunnel: on-the-pi-init-cloudflare-tunnel
cloudflare-tunnel-start: on-the-pi-cloudflare-tunnel-start
cloudflare-tunnel-stop: on-the-pi-cloudflare-tunnel-stop
cloudflare-tunnel-status: on-the-pi-cloudflare-tunnel-status
docs: on-the-mac-docs
clean: on-the-pi-clean

# Run
run: on-the-pi-run
run-standalone: on-the-pi-run-standalone
run-web: on-the-pi-run-web
run-web-custom: on-the-pi-run-web-custom

# Hardware tests
test-motors: on-the-pi-test-motors
test-motors-pan-cw: on-the-pi-test-motors-pan-cw
test-motors-pan-ccw: on-the-pi-test-motors-pan-ccw
test-motors-tilt-cw: on-the-pi-test-motors-tilt-cw
test-motors-tilt-ccw: on-the-pi-test-motors-tilt-ccw
test-motors-home: on-the-pi-test-motors-home
test-pan-step: on-the-pi-test-pan-step
test-all-gpio: on-the-pi-test-all-gpio

# Camera (Pi)
find-camera: on-the-pi-find-camera
list-devices: on-the-pi-list-devices
list-controls: on-the-pi-list-controls
get-control: on-the-pi-get-control
set-control: on-the-pi-set-control
mileseey-examples: on-the-pi-mileseey-examples
mileseey-ffc: on-the-pi-mileseey-ffc
mileseey-palette: on-the-pi-mileseey-palette
mileseey-ffc-mode: on-the-pi-mileseey-ffc-mode
mileseey-image-mode: on-the-pi-mileseey-image-mode
mileseey-brightness: on-the-pi-mileseey-brightness
mileseey-contrast: on-the-pi-mileseey-contrast
mileseey-gain-auto: on-the-pi-mileseey-gain-auto
mileseey-get-gain-auto: on-the-pi-mileseey-get-gain-auto
mileseey-temp: on-the-pi-mileseey-temp
mileseey-temp-gain-mode: on-the-pi-mileseey-temp-gain-mode

# Camera (Mac)
list-cameras: on-the-mac-list-cameras
list-camera-formats: on-the-mac-list-camera-formats

# Probing (Mac)
probe: on-the-mac-probe
probe-install: on-the-mac-probe-install
probe-usb: on-the-mac-probe-usb
probe-cdc: on-the-mac-probe-cdc
probe-serial: on-the-mac-probe-serial
probe-commands: on-the-mac-probe-commands
probe-resolution: on-the-mac-probe-resolution
probe-xu: on-the-mac-probe-xu

# Serial (Mac)
serial-help: on-the-mac-serial-help
serial-list: on-the-mac-serial-list
serial-connect: on-the-mac-serial-connect
serial-run: on-the-mac-serial-run
serial-deploy: on-the-mac-serial-deploy
serial-deploy-rust: on-the-mac-serial-deploy-rust

# Rust
rust-help: on-the-mac-help on-the-pi-help
rust-check: on-the-mac-rust-check
rust-build-mac: on-the-mac-rust-build
rust-build-pi: on-the-pi-rust-build
rust-build-pi-remote: on-the-mac-rust-build-remote
rust-deploy: on-the-mac-rust-deploy
rust-deploy-cookie: on-the-mac-rust-deploy-cookie
rust-deploy-remote: on-the-mac-rust-deploy-remote
rust-deploy-cookie-remote: on-the-mac-rust-deploy-cookie-remote
# Legacy alias: Mac SSH deploy + foreground daemon (NOT Pi systemd).
# Prefer: make on-the-mac-rust-daemon  or  make on-the-pi-rust-daemon
rust-daemon: on-the-mac-rust-daemon
rust-run: on-the-mac-rust-run
rust-home: on-the-mac-rust-home
run-with-rust: on-the-mac-run-with-rust
rust-keyboard: on-the-pi-rust-keyboard

# WiFi button + LED
wifi-gpio-daemon: on-the-pi-wifi-gpio-daemon
wifi-gpio-daemon-install: on-the-pi-wifi-gpio-daemon-install
wifi-gpio-daemon-stop: on-the-pi-wifi-gpio-daemon-stop
wifi-gpio-daemon-status: on-the-pi-wifi-gpio-daemon-status
wifi-status: on-the-pi-wifi-status
wifi-configure-clients: on-the-pi-wifi-configure-clients
wifi-fix: on-the-pi-wifi-fix

# Web server daemon
web-daemon: on-the-pi-web-daemon
web-daemon-install: on-the-pi-web-daemon-install
web-daemon-stop: on-the-pi-web-daemon-stop
web-daemon-status: on-the-pi-web-daemon-status
web-url: on-the-pi-web-url

# mDNS (cookie-finder.local)
mdns: on-the-pi-mdns
mdns-install: on-the-pi-mdns
