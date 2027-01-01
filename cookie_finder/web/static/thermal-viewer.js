const buttons = {
    'h': 'heat_seeker_mode',
    'c': 'heat_cluster_mode',
    'm': 'motion_mode',
    'p': 'palette_mode',
    't': 'threshold_mode',
    'y': 'yolo_mode',
    'f': 'optical_flow_mode',
    'i': 'isotherm_mode',
    'd': 'denoise_mode',
    'o': 'normalize_mode',
    'e': 'enhance_mode',
    'u': 'upscale_mode',
    's': 'stabilize_mode',
    'x': 'stabilize_super',
    'w': 'show_text'
};

const sliders = {
    'threshold_value': 'slider_threshold_value',
    'stabilize_strength': 'slider_stabilize_strength',
    'isotherm_min': 'slider_isotherm_min',
    'isotherm_max': 'slider_isotherm_max'
};

const palettes = [
    'Ironbow',
    'Rainbow',
    'Lava',
    'Ocean',
    'Magma',
    'WhiteHot',
    'BlackHot'
];

const PALETTE_PREVIEW_COLORS = ['#3d1f6e', '#2e6bff', '#ff4500', '#1a8f7a', '#8b1e3f', '#f5f5f5', '#111111'];

let ws = null;
let wsEverConnected = false;
let measuredStreamHz = null;
const streamFrameTimes = [];

function showToast(message, { variant = 'info', duration = 4200 } = {}) {
    const host = document.getElementById('toastHost');
    if (!host || !message) return;
    const el = document.createElement('div');
    el.className = 'toast' + (variant === 'error' ? ' toast-error' : variant === 'success' ? ' toast-success' : '');
    el.textContent = message;
    host.appendChild(el);
    setTimeout(() => {
        el.remove();
    }, duration);
}

let genericConfirmResolve = null;

function showConfirm(message, { title = 'Confirm', confirmLabel = 'Confirm', cancelLabel = 'Cancel' } = {}) {
    return new Promise((resolve) => {
        const overlay = document.getElementById('genericConfirmOverlay');
        const titleEl = document.getElementById('genericConfirmTitle');
        const summaryEl = document.getElementById('genericConfirmSummary');
        const confirmBtn = document.getElementById('btn_generic_confirm');
        const cancelBtn = document.getElementById('btn_generic_cancel');
        const closeBtn = document.getElementById('closeGenericConfirmBtn');
        if (!overlay || !summaryEl || !confirmBtn || !cancelBtn) {
            resolve(window.confirm(message));
            return;
        }
        if (genericConfirmResolve) {
            genericConfirmResolve(false);
        }
        genericConfirmResolve = resolve;
        if (titleEl) titleEl.textContent = title;
        summaryEl.textContent = message;
        confirmBtn.textContent = confirmLabel;
        cancelBtn.textContent = cancelLabel;
        overlay.classList.add('active');

        function finish(value) {
            overlay.classList.remove('active');
            genericConfirmResolve = null;
            resolve(value);
        }

        confirmBtn.onclick = () => finish(true);
        cancelBtn.onclick = () => finish(false);
        if (closeBtn) closeBtn.onclick = () => finish(false);
    });
}

function isBlockingOverlayOpen() {
    if (document.querySelector('.modal-overlay.active')) return true;
    const sw = document.getElementById('softwareUpdateOverlay');
    return !!(sw && !sw.hidden);
}

function shouldIgnoreKeyboardShortcut(e) {
    if (isBlockingOverlayOpen()) return true;
    const tag = (e.target && e.target.tagName) || '';
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || tag === 'BUTTON') {
        if (e.target.closest('.modal-overlay.active, .snapshots-drawer:not([hidden])')) {
            /* allow shortcuts when not in text field */
        }
    }
    if (e.target && (e.target.isContentEditable || e.target.closest('input, textarea, select'))) {
        return true;
    }
    return false;
}

function updateVideoStreamOverlay({ captureDisabled, connected, wsOpen } = {}) {
    const overlay = document.getElementById('videoStateOverlay');
    const textEl = document.getElementById('videoStateText');
    const reconnectBtn = document.getElementById('btn_video_reconnect');
    if (!overlay || !textEl) return;

    let message = '';
    let show = false;
    if (!wsOpen) {
        message = 'Reconnecting to Cookie Finder…';
        show = true;
    } else if (captureDisabled) {
        message = 'Camera capture is off. Enable it in Settings → Camera.';
        show = true;
    } else if (connected === false) {
        message = 'Camera disconnected.';
        show = true;
    }

    overlay.hidden = !show;
    textEl.textContent = message;
    if (reconnectBtn) {
        reconnectBtn.hidden = captureDisabled || !wsOpen;
    }
}

function initPaletteSwatches() {
    const grid = document.getElementById('paletteSwatchGrid');
    if (!grid || grid.dataset.wired) return;
    grid.dataset.wired = '1';
    palettes.forEach((name, idx) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'palette-swatch-btn';
        btn.textContent = name.replace('Hot', ' Hot');
        btn.style.background = `linear-gradient(135deg, ${PALETTE_PREVIEW_COLORS[idx % PALETTE_PREVIEW_COLORS.length]}, #222)`;
        btn.setAttribute('aria-label', `Palette ${name}`);
        btn.addEventListener('click', () => {
            if (!ws || ws.readyState !== WebSocket.OPEN) return;
            ws.send(JSON.stringify({
                action: 'set_param',
                param: 'palette_idx',
                value: idx,
            }));
        });
        grid.appendChild(btn);
    });
}

function syncPaletteSwatchActive() {
    document.querySelectorAll('.palette-swatch-btn').forEach((btn, idx) => {
        btn.classList.toggle('active', idx === currentPaletteIdx);
    });
}

function initSettingsTabs() {
    const tabs = document.querySelectorAll('.settings-tab[data-settings-tab]');
    if (!tabs.length || document.body.dataset.settingsTabsWired) return;
    document.body.dataset.settingsTabsWired = '1';
    tabs.forEach((tab) => {
        tab.addEventListener('click', () => {
            const id = tab.getAttribute('data-settings-tab');
            tabs.forEach((t) => {
                const on = t === tab;
                t.classList.toggle('settings-tab-active', on);
                t.setAttribute('aria-selected', on ? 'true' : 'false');
            });
            document.querySelectorAll('.settings-tab-panel').forEach((panel) => {
                const match = panel.getAttribute('data-settings-tab') === id;
                panel.classList.toggle('settings-tab-panel-active', match);
            });
        });
    });
}

function updateSystemBadge() {
    const dot = document.getElementById('badge_system_dot');
    if (!dot) return;
    let ok = true;
    if (!rustStatus.running) ok = false;
    if (cloudflareStatus.running && cloudflareStatus.connected === false) ok = false;
    const gp = connectedGamepads && connectedGamepads.length > 0;
    const piPad = bluetoothConnectedDevices && bluetoothConnectedDevices.length > 0;
    dot.classList.toggle('active', ok || gp || piPad);
    dot.classList.toggle('ws-disconnected', ws && ws.readyState !== WebSocket.OPEN);
}

function bindParamSlider(id, param, { scale = 1, round = true } = {}) {
    const el = document.getElementById(id);
    if (!el) return;
    const send = () => {
        if (!ws || ws.readyState !== WebSocket.OPEN) return;
        let value = parseFloat(el.value);
        if (scale !== 1) value = value / scale;
        if (round && param !== 'stabilize_strength' && param !== 'stabilize_smooth') {
            value = parseInt(el.value, 10);
        }
        ws.send(JSON.stringify({ action: 'set_param', param, value }));
    };
    el.addEventListener('input', send);
    el.addEventListener('change', send);
}
let state = {};
let availableCameras = [];
let currentCamera = null;
let currentPaletteIdx = 0;

// Pan/Tilt tracking
const PAN_MAX = 150;
const TILT_MAX = 60;
const PAN_DISPLAY_MAX = 50;
const TILT_DISPLAY_MAX = 50;
const PAN_STEP = 5;
const TILT_STEP = 5;
const MOTOR_SPEED_MIN_HZ = 10;
const MOTOR_SPEED_MAX_HZ = 250;
const MOTOR_SPEED_DEFAULT_HZ = 100;
const VIDEO_ROTATION_STORAGE_KEY = 'cookieFinder.videoRotationDeg';
const PANTILT_ZERO_STORAGE_KEY = 'cookieFinder.panTiltZero';
const GAMEPAD_DEADZONE = 0.15;
const GAMEPAD_SENSITIVITY = 100;

let currentPan = 0;
let currentTilt = 0;
/** Absolute angles treated as relative 0,0 (graph center / HOME target). */
let homePan = 0;
let homeTilt = 0;
let motorActive = {};
let activeGamepadIndex = -1;
let connectedGamepads = [];
let lastGamepadPoll = Date.now();

let gamepadPanAxis = 0;
let gamepadTiltAxis = 1;
let gamepadInvertPan = false;
let gamepadInvertTilt = false;
/** Invert for on-screen / keyboard motor controls only (not gamepad). */
let uiInvertPan = false;
let uiInvertTilt = false;
const AXIS_NAMES = ['Left X', 'Left Y', 'Right X', 'Right Y'];
const UI_INVERT_STORAGE_KEY = 'cookieFinder.uiMotorInvert';
const ACCENT_THEME_STORAGE_KEY = 'cookieFinder.accentTheme';
const ACCENT_THEMES = ['amber', 'ember', 'magma', 'gold', 'cyan', 'teal', 'signal', 'violet'];
const ACCENT_THEME_DEFAULT = 'amber';
const PANEL_MOTOR_VISIBLE_KEY = 'cookieFinder.panelMotorVisible';
const PANEL_CONTROLS_VISIBLE_KEY = 'cookieFinder.panelControlsVisible';
const PANEL_SNAPSHOTS_VISIBLE_KEY = 'cookieFinder.panelSnapshotsVisible';
const VIDEO_TOUCH_PAD_ENABLED_KEY = 'cookieFinder.videoTouchPadEnabled';
const VIDEO_TOUCH_ZONE_COMMANDS = ['motor_up', 'motor_down', 'motor_left', 'motor_right'];
const LAYOUT_COL_MOTOR = '280px';
const LAYOUT_COL_SIDE = '320px';

function getStoredAccentTheme() {
    try {
        const raw = localStorage.getItem(ACCENT_THEME_STORAGE_KEY);
        if (raw && ACCENT_THEMES.includes(raw)) return raw;
    } catch (e) {
        /* ignore */
    }
    return ACCENT_THEME_DEFAULT;
}

function applyAccentTheme(themeId, { persist = true } = {}) {
    const id = ACCENT_THEMES.includes(themeId) ? themeId : ACCENT_THEME_DEFAULT;
    document.documentElement.setAttribute('data-accent', id);
    if (persist) {
        try {
            localStorage.setItem(ACCENT_THEME_STORAGE_KEY, id);
        } catch (e) {
            /* ignore */
        }
    }
    syncAccentSwatches(id);
    return id;
}

function syncAccentSwatches(activeId) {
    const id = activeId || getStoredAccentTheme();
    document.querySelectorAll('.accent-swatch').forEach((btn) => {
        const selected = btn.dataset.accent === id;
        btn.classList.toggle('active', selected);
        btn.setAttribute('aria-checked', selected ? 'true' : 'false');
        btn.setAttribute('role', 'radio');
    });
}

function isPanelMotorVisible() {
    return !document.documentElement.classList.contains('panel-motor-hidden');
}

function isPanelControlsVisible() {
    return !document.documentElement.classList.contains('panel-controls-hidden');
}

function isPanelSnapshotsVisible() {
    return !document.documentElement.classList.contains('panel-snapshots-hidden');
}

function syncMainLayoutGrid() {
    const container = document.querySelector('.container');
    if (!container) return;
    const wide = window.matchMedia('(min-width: 1201px)').matches;
    const mid = window.matchMedia('(min-width: 769px) and (max-width: 1200px)').matches;
    const cols = [];
    if (wide) {
        if (isPanelMotorVisible()) cols.push(LAYOUT_COL_MOTOR);
        cols.push('minmax(0, 1fr)');
        if (isPanelControlsVisible()) cols.push(LAYOUT_COL_SIDE);
    } else if (mid) {
        cols.push('minmax(0, 1fr)');
        if (isPanelControlsVisible()) cols.push(LAYOUT_COL_SIDE);
    } else {
        container.style.gridTemplateColumns = '';
        return;
    }
    container.style.gridTemplateColumns = cols.length ? cols.join(' ') : 'minmax(0, 1fr)';
}

function setPanelMotorVisible(visible, { persist = true } = {}) {
    document.documentElement.classList.toggle('panel-motor-hidden', !visible);
    document.documentElement.classList.toggle('panel-motor-expanded', visible);
    if (persist) {
        try {
            localStorage.setItem(PANEL_MOTOR_VISIBLE_KEY, visible ? 'true' : 'false');
        } catch (e) {
            /* ignore */
        }
    }
    syncPanelToggleButtons();
    syncMainLayoutGrid();
}

function setPanelControlsVisible(visible, { persist = true } = {}) {
    document.documentElement.classList.toggle('panel-controls-hidden', !visible);
    if (persist) {
        try {
            localStorage.setItem(PANEL_CONTROLS_VISIBLE_KEY, visible ? 'true' : 'false');
        } catch (e) {
            /* ignore */
        }
    }
    syncPanelToggleButtons();
    syncMainLayoutGrid();
}

function setPanelSnapshotsVisible(visible, { persist = true } = {}) {
    document.documentElement.classList.toggle('panel-snapshots-hidden', !visible);
    if (persist) {
        try {
            localStorage.setItem(PANEL_SNAPSHOTS_VISIBLE_KEY, visible ? 'true' : 'false');
        } catch (e) {
            /* ignore */
        }
    }
    syncPanelToggleButtons();
    syncMainLayoutGrid();
    syncMotionSnapshotsPolling();
    if (visible) refreshMotionSnapshotsGallery();
}

function syncPanelToggleButtons() {
    const motorBtn = document.getElementById('btn_toggle_motor');
    const controlsBtn = document.getElementById('btn_toggle_controls');
    const snapshotsBtn = document.getElementById('btn_toggle_snapshots');
    const motorVis = isPanelMotorVisible();
    const controlsVis = isPanelControlsVisible();
    const snapshotsVis = isPanelSnapshotsVisible();
    if (motorBtn) {
        motorBtn.setAttribute('aria-pressed', motorVis ? 'true' : 'false');
        motorBtn.title = motorVis ? 'Hide motor panel' : 'Show motor panel';
        motorBtn.classList.toggle('header-help-active', motorVis);
    }
    if (controlsBtn) {
        controlsBtn.setAttribute('aria-pressed', controlsVis ? 'true' : 'false');
        controlsBtn.title = controlsVis ? 'Hide detection controls' : 'Show detection controls';
        controlsBtn.classList.toggle('header-help-active', controlsVis);
    }
    if (snapshotsBtn) {
        snapshotsBtn.setAttribute('aria-pressed', snapshotsVis ? 'true' : 'false');
        snapshotsBtn.title = snapshotsVis ? 'Hide motion snapshots' : 'Show motion snapshots';
        snapshotsBtn.classList.toggle('header-help-active', snapshotsVis);
    }
}

function initPanelVisibilityControls() {
    syncPanelToggleButtons();
    syncMainLayoutGrid();
    window.addEventListener('resize', syncMainLayoutGrid);
    const motorBtn = document.getElementById('btn_toggle_motor');
    const controlsBtn = document.getElementById('btn_toggle_controls');
    const snapshotsBtn = document.getElementById('btn_toggle_snapshots');
    if (motorBtn) {
        motorBtn.addEventListener('click', () => {
            setPanelMotorVisible(!isPanelMotorVisible());
        });
    }
    if (controlsBtn) {
        controlsBtn.addEventListener('click', () => {
            setPanelControlsVisible(!isPanelControlsVisible());
        });
    }
    if (snapshotsBtn) {
        snapshotsBtn.addEventListener('click', () => {
            setPanelSnapshotsVisible(!isPanelSnapshotsVisible());
        });
    }
    const hideMotorPanelBtn = document.getElementById('btn_hide_panel_motor');
    if (hideMotorPanelBtn) {
        hideMotorPanelBtn.addEventListener('click', () => {
            setPanelMotorVisible(false);
        });
    }
    const hideSnapshotsPanelBtn = document.getElementById('btn_hide_panel_snapshots');
    if (hideSnapshotsPanelBtn) {
        hideSnapshotsPanelBtn.addEventListener('click', () => {
            setPanelSnapshotsVisible(false);
        });
    }
}

(function applyInitialMotorPanelExpandedClass() {
    try {
        if (localStorage.getItem(PANEL_MOTOR_VISIBLE_KEY) !== 'false') {
            document.documentElement.classList.add('panel-motor-expanded');
        }
    } catch (e) {
        /* ignore */
    }
})();

function initAccentThemeControls() {
    applyAccentTheme(getStoredAccentTheme(), { persist: false });
    const grid = document.getElementById('accentSwatchGrid');
    if (!grid) return;
    grid.addEventListener('click', (e) => {
        const btn = e.target.closest('.accent-swatch');
        if (!btn || !grid.contains(btn)) return;
        applyAccentTheme(btn.dataset.accent);
    });
}

initAccentThemeControls();
initPanelVisibilityControls();

let currentPreset = 'normal';
const gamepadPresets = {
    'normal': {
        panAxis: 0,
        tiltAxis: 1,
        invertPan: false,
        invertTilt: false,
        label: 'Normal'
    },
    'vertical': {
        panAxis: 1,
        tiltAxis: 0,
        invertPan: true,
        invertTilt: false,
        label: 'Vertical'
    }
};

let wifiStatus = {
    supported: false,
    mode: 'unknown',
    ssid: null,
    ap_ssid: 'cookie-finder',
    ap_passphrase: null,
    open_network: true,
    ap_url: 'http://192.168.12.1/',
    switching: false,
    powering_off: false,
};
let wifiTargetMode = null;
let paletteAutoEnabled = false;

let rustStatus = {
    running: false,
    socket: '/tmp/cookie-finder.sock',
    service_active: null,
};
let cloudflareStatus = {
    running: false,
    installed: false,
    unit: 'cookie-finder-cloudflared.service',
    unit_exists: null,
    binary: false,
    controllable: false,
    control_error: '',
    setup_command: 'make on-the-pi-init-cloudflare-tunnel',
    url: null,
    mode: 'quick',
};
let cloudflareToggleBusy = false;
let cameraCaptureDisabled = false;
let cameraCaptureToggleBusy = false;

let motionAlertsStatus = {
    armed: false,
    active: false,
    configured: false,
    cooldown_sec: 30,
    click_url: '',
    last_notify_error: null,
    storage: {},
};
let motionAlertsToggleBusy = false;
let motionBurstToggleBusy = false;
let motionSnapshotsList = [];
let motionLightboxName = null;
let motionBurstReviewId = null;
let motionBurstManifest = null;
let motionBurstFrameIndex = 0;
let motionBurstPlayTimer = null;
let motionBurstViewMode = 'frames';
let motionSnapshotsPollTimer = null;
let motionSnapshotsLastKnownCount = -1;

const MOTION_SNAPSHOT_GALLERY_TARGETS = [
    { gridId: 'motionSnapshotsGrid', emptyId: 'motionSnapshotsEmpty' },
    { gridId: 'motionSnapshotsPanelGrid', emptyId: 'motionSnapshotsPanelEmpty' },
];

let bluetoothConnectedDevices = [];

function isMobilePortrait() {
    return window.matchMedia('(max-width: 768px) and (orientation: portrait)').matches;
}

function maybeAutoEnablePalette() {
    if (paletteAutoEnabled || !isMobilePortrait()) return;
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    if (state.palette_mode) {
        paletteAutoEnabled = true;
        return;
    }
    ws.send(JSON.stringify({ action: 'toggle_mode', mode: 'palette_mode' }));
    paletteAutoEnabled = true;
}

function clamp(value, min, max) {
    return Math.max(min, Math.min(max, value));
}

function sliderToHz(value) {
    const t = parseInt(value, 10) / 100;
    return Math.round(MOTOR_SPEED_MIN_HZ + t * (MOTOR_SPEED_MAX_HZ - MOTOR_SPEED_MIN_HZ));
}

function hzToSlider(hz) {
    const t = (hz - MOTOR_SPEED_MIN_HZ) / (MOTOR_SPEED_MAX_HZ - MOTOR_SPEED_MIN_HZ);
    return Math.round(clamp(t, 0, 1) * 100);
}

function getMotorSpeeds() {
    const panSlider = document.getElementById('slider_pan_speed')
        || document.getElementById('slider_pan_speed_modal');
    const tiltSlider = document.getElementById('slider_tilt_speed')
        || document.getElementById('slider_tilt_speed_modal');
    return {
        pan_hz: sliderToHz(panSlider ? panSlider.value : hzToSlider(MOTOR_SPEED_DEFAULT_HZ)),
        tilt_hz: sliderToHz(tiltSlider ? tiltSlider.value : hzToSlider(MOTOR_SPEED_DEFAULT_HZ)),
    };
}

function updateMotorSpeedLabels() {
    const speeds = getMotorSpeeds();
    document.querySelectorAll('.val-pan-speed-label').forEach(el => {
        el.textContent = speeds.pan_hz + ' Hz';
    });
    document.querySelectorAll('.val-tilt-speed-label').forEach(el => {
        el.textContent = speeds.tilt_hz + ' Hz';
    });
}

function syncMotorSpeedSliders(changedSlider, pairedId) {
    const paired = document.getElementById(pairedId);
    if (paired && paired.value !== changedSlider.value) {
        paired.value = changedSlider.value;
    }
}

function normalizeRotationDeg(deg) {
    return ((Math.round(Number(deg)) % 360) + 360) % 360;
}

function loadSavedVideoRotation() {
    try {
        const raw = localStorage.getItem(VIDEO_ROTATION_STORAGE_KEY);
        if (raw == null || raw === '') return 270;
        return normalizeRotationDeg(raw);
    } catch (_) {
        return 270;
    }
}

let videoRotationServerSyncTimer = null;

function syncVideoRotationControls(degrees) {
    document.querySelectorAll('.video-rotation-slider').forEach((el) => {
        if (Number(el.value) !== degrees) {
            el.value = String(degrees);
        }
    });
    ['val_video_rotation', 'val_settings_video_rotation'].forEach((id) => {
        const el = document.getElementById(id);
        if (el) el.textContent = degrees + '°';
    });
}

function scheduleVideoRotationServerSync(degrees) {
    if (videoRotationServerSyncTimer) clearTimeout(videoRotationServerSyncTimer);
    videoRotationServerSyncTimer = setTimeout(() => {
        videoRotationServerSyncTimer = null;
        fetch('/camera/video-rotation', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ rotation_deg: degrees }),
        }).catch((e) => console.error('Video rotation save failed:', e));
    }, 300);
}

function saveVideoRotation(deg) {
    try {
        localStorage.setItem(VIDEO_ROTATION_STORAGE_KEY, String(normalizeRotationDeg(deg)));
    } catch (_) {
        /* ignore quota / private mode */
    }
}

function applyVideoRotation(deg) {
    const degrees = normalizeRotationDeg(deg);
    syncVideoRotationControls(degrees);
    const img = document.getElementById('videoStream');
    const frame = document.getElementById('videoStreamFrame');
    if (!img || !frame) return;

    // Layout size before transform (transform does not affect flow).
    const layoutW = img.clientWidth || frame.clientWidth;
    const naturalW = img.naturalWidth || layoutW;
    const naturalH = img.naturalHeight || layoutW;
    const layoutH = layoutW > 0 && naturalW > 0
        ? layoutW * (naturalH / naturalW)
        : img.clientHeight || layoutW;

    const rad = (degrees * Math.PI) / 180;
    const boundW = Math.abs(layoutW * Math.cos(rad)) + Math.abs(layoutH * Math.sin(rad));
    const boundH = Math.abs(layoutW * Math.sin(rad)) + Math.abs(layoutH * Math.cos(rad));
    const scale = boundW > 0 ? Math.min(1, frame.clientWidth / boundW) : 1;

    img.style.transform = `rotate(${degrees}deg) scale(${scale})`;
    frame.style.height = Math.max(1, boundH * scale) + 'px';
    applyAllSnapshotGalleryRotations();
}

function getVideoRotationDeg() {
    const slider = document.querySelector('.video-rotation-slider');
    return slider ? normalizeRotationDeg(slider.value) : loadSavedVideoRotation();
}

function layoutMotionLightboxImage() {
    let img = document.getElementById('motionLightboxImg');
    let stage = document.getElementById('motionLightboxStage');
    if (
        motionBurstReviewOverlay
        && motionBurstReviewOverlay.classList.contains('active')
        && motionBurstViewMode === 'frames'
    ) {
        img = document.getElementById('motionBurstReviewImg');
        stage = document.getElementById('motionBurstReviewStage');
    }
    if (!img || !stage || !img.naturalWidth) return;

    const deg = getVideoRotationDeg();
    const stageW = stage.clientWidth || 1;
    const maxStageH = Math.min(window.innerHeight * 0.62, 720);

    let layoutW = Math.min(stageW, img.naturalWidth);
    const layoutH = layoutW * (img.naturalHeight / img.naturalWidth);
    const rad = (deg * Math.PI) / 180;
    const boundW = Math.abs(layoutW * Math.cos(rad)) + Math.abs(layoutH * Math.sin(rad));
    const boundH = Math.abs(layoutW * Math.sin(rad)) + Math.abs(layoutH * Math.cos(rad));
    const scale = Math.min(1, stageW / boundW, maxStageH / boundH);

    img.style.width = `${layoutW}px`;
    img.style.maxWidth = '100%';
    img.style.height = 'auto';
    img.style.transformOrigin = 'center center';
    img.style.transform =
        deg || scale < 1 ? `rotate(${deg}deg) scale(${scale})` : 'none';
    stage.style.height = `${Math.max(1, Math.ceil(boundH * scale))}px`;
}

function applySnapshotImageRotation(img) {
    if (!img) return;
    const deg = getVideoRotationDeg();
    img.style.transformOrigin = 'center center';
    if (img.id === 'motionLightboxImg' || img.id === 'motionBurstReviewImg') {
        layoutMotionLightboxImage();
        return;
    }
    img.style.width = '';
    img.style.transform = deg ? `rotate(${deg}deg)` : '';
}

function applyAllSnapshotGalleryRotations() {
    document.querySelectorAll('.motion-snapshot-tile img').forEach(applySnapshotImageRotation);
    if (motionSnapshotLightbox && motionSnapshotLightbox.classList.contains('active')) {
        layoutMotionLightboxImage();
    }
}

function setVideoRotation(deg, { persist = true, syncServer = true } = {}) {
    const degrees = normalizeRotationDeg(deg);
    applyVideoRotation(degrees);
    if (persist) saveVideoRotation(degrees);
    if (syncServer) scheduleVideoRotationServerSync(degrees);
}

function nudgeVideoRotation(delta) {
    const slider = document.querySelector('.video-rotation-slider');
    const current = slider ? Number(slider.value) : loadSavedVideoRotation();
    setVideoRotation(current + delta);
}

async function initVideoRotationFromServer() {
    try {
        const resp = await fetch('/camera/video-rotation');
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const data = await resp.json();
        setVideoRotation(data.rotation_deg ?? 270, { persist: true, syncServer: false });
    } catch (_) {
        setVideoRotation(loadSavedVideoRotation(), { persist: false, syncServer: false });
    }
}

function sendMotorSpeed() {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    const speeds = getMotorSpeeds();
    ws.send(JSON.stringify({
        action: 'set_motor_speed',
        pan_hz: speeds.pan_hz,
        tilt_hz: speeds.tilt_hz,
    }));
}

function updateCameraSelector(data) {
    if (!data) return;
    availableCameras = data.available;
    currentCamera = data.current;

    const selector = document.getElementById('cameraSelector');
    if (selector) {
        selector.innerHTML = '';

        if (availableCameras.length === 0) {
            selector.innerHTML = '<p style="font-size: 11px; color: #aaa;">No cameras available</p>';
        } else {
            availableCameras.forEach(cameraId => {
                const btn = document.createElement('button');
                btn.className = 'btn';
                btn.style.width = '100%';
                btn.style.marginBottom = '5px';
                btn.textContent = `/dev/video${cameraId}`;

                if (cameraId === currentCamera) {
                    btn.classList.add('active');
                }

                btn.addEventListener('click', () => {
                    switchCamera(cameraId);
                });

                selector.appendChild(btn);
            });
        }
    }

    const currentCameraIdEl = document.getElementById('currentCameraId');
    if (currentCameraIdEl) {
        currentCameraIdEl.textContent = currentCamera !== null ? currentCamera : '--';
    }
}

function loadPanTiltZero() {
    try {
        const raw = localStorage.getItem(PANTILT_ZERO_STORAGE_KEY);
        if (!raw) return { pan: 0, tilt: 0 };
        const parsed = JSON.parse(raw);
        return {
            pan: clamp(Number(parsed.pan) || 0, 0, PAN_MAX),
            tilt: clamp(Number(parsed.tilt) || 0, 0, TILT_MAX),
        };
    } catch (_) {
        return { pan: 0, tilt: 0 };
    }
}

function savePanTiltZero(pan, tilt) {
    try {
        localStorage.setItem(PANTILT_ZERO_STORAGE_KEY, JSON.stringify({ pan, tilt }));
    } catch (_) {
        /* ignore quota / private mode */
    }
}

function getRelativePanTilt() {
    return {
        pan: currentPan - homePan,
        tilt: currentTilt - homeTilt,
    };
}

function updatePanTiltIndicator() {
    const svgRadius = 75;
    const { pan: relPan, tilt: relTilt } = getRelativePanTilt();
    const panScale = PAN_DISPLAY_MAX || 1;
    const tiltScale = TILT_DISPLAY_MAX || 1;
    const x = 100 + clamp(relPan / panScale, -1, 1) * svgRadius;
    const y = 100 - clamp(relTilt / tiltScale, -1, 1) * svgRadius;

    const marker = document.getElementById('positionMarker');
    if (marker) {
        marker.setAttribute('cx', x);
        marker.setAttribute('cy', y);
        const lineH = document.getElementById('markerLineH');
        const lineV = document.getElementById('markerLineV');
        if (lineH) {
            lineH.setAttribute('x2', x);
            lineH.setAttribute('y2', y);
        }
        if (lineV) {
            lineV.setAttribute('x2', x);
            lineV.setAttribute('y2', y);
        }
    }

    document.querySelectorAll('.pan-angle-value').forEach(el => {
        el.textContent = relPan.toFixed(2) + '°';
    });
    document.querySelectorAll('.tilt-angle-value').forEach(el => {
        el.textContent = relTilt.toFixed(2) + '°';
    });

    const panPct = clamp((relPan + PAN_DISPLAY_MAX) / (2 * PAN_DISPLAY_MAX), 0, 1);
    const tiltPct = clamp((relTilt + TILT_DISPLAY_MAX) / (2 * TILT_DISPLAY_MAX), 0, 1);

    const panThumb = document.getElementById('panSliderThumb');
    if (panThumb) {
        panThumb.style.left = (panPct * 100) + '%';
    }
    const tiltThumb = document.getElementById('tiltSliderThumb');
    if (tiltThumb) {
        tiltThumb.style.bottom = (tiltPct * 100) + '%';
    }
}

function zeroPanTiltOrigin() {
    homePan = clamp(currentPan, 0, PAN_MAX);
    homeTilt = clamp(currentTilt, 0, TILT_MAX);
    savePanTiltZero(homePan, homeTilt);
    updatePanTiltIndicator();
}

function goPanTiltHome() {
    currentPan = homePan;
    currentTilt = homeTilt;
    updatePanTiltIndicator();

    if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({
            action: 'motor_command',
            command: 'motor_home',
            pan: homePan,
            tilt: homeTilt,
        }));
    }
}

function updateGamepadStatus() {
    const gamepads = navigator.getGamepads?.() || [];
    connectedGamepads = Array.from(gamepads).filter(gp => gp !== null);

    const countDisplay = document.getElementById('gamepadDeviceCount');
    if (countDisplay) {
        countDisplay.textContent = connectedGamepads.length + ' device' + (connectedGamepads.length !== 1 ? 's' : '');
    }

    const indicator = document.getElementById('gamepadIndicator');
    const statusText = document.getElementById('gamepadStatusText');
    const nameDisplay = document.getElementById('gamepadNameDisplay');

    if (activeGamepadIndex >= 0 && activeGamepadIndex < connectedGamepads.length) {
        const activeGpad = connectedGamepads[activeGamepadIndex];
        if (indicator) indicator.classList.add('connected');
        if (statusText) statusText.textContent = '✓ Connected';
        if (nameDisplay) nameDisplay.textContent = activeGpad.id;
    } else if (connectedGamepads.length > 0) {
        activeGamepadIndex = 0;
        const activeGpad = connectedGamepads[0];
        if (indicator) indicator.classList.add('connected');
        if (statusText) statusText.textContent = '✓ Connected';
        if (nameDisplay) nameDisplay.textContent = activeGpad.id;
    } else {
        activeGamepadIndex = -1;
        if (indicator) indicator.classList.remove('connected');
        if (statusText) statusText.textContent = '✗ Disconnected';
        if (nameDisplay) nameDisplay.textContent = '—';
    }

    const padDisplay = document.getElementById('gamepadPressDisplay');
    if (padDisplay) {
        padDisplay.hidden = connectedGamepads.length === 0
            && !(bluetoothConnectedDevices && bluetoothConnectedDevices.length);
    }

    updateStatusBadges();
}

function cycleGamepad() {
    if (connectedGamepads.length === 0) return;
    activeGamepadIndex = (activeGamepadIndex + 1) % connectedGamepads.length;
    updateGamepadStatus();
}

function pollGamepadInput() {
    if (activeGamepadIndex < 0 || activeGamepadIndex >= connectedGamepads.length) return;

    const gamepad = connectedGamepads[activeGamepadIndex];

    let panInput = gamepad.axes[gamepadPanAxis] || 0;
    let tiltInput = gamepad.axes[gamepadTiltAxis] || 0;

    if (gamepadInvertPan) panInput *= -1;
    if (gamepadInvertTilt) tiltInput *= -1;

    tiltInput *= -1;

    panInput = Math.abs(panInput) > GAMEPAD_DEADZONE ? panInput : 0;
    tiltInput = Math.abs(tiltInput) > GAMEPAD_DEADZONE ? tiltInput : 0;

    const timeDelta = (Date.now() - lastGamepadPoll) / 1000;
    lastGamepadPoll = Date.now();

    if (Math.abs(panInput) > 0.01 || Math.abs(tiltInput) > 0.01) {
        const panChange = panInput * GAMEPAD_SENSITIVITY * timeDelta;
        const tiltChange = tiltInput * GAMEPAD_SENSITIVITY * timeDelta;

        currentPan = clamp(currentPan + panChange, 0, PAN_MAX);
        currentTilt = clamp(currentTilt + tiltChange, 0, TILT_MAX);

        updatePanTiltIndicator();

        if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({
                action: 'motor_command',
                command: 'gamepad_input',
                pan: Math.round(currentPan),
                tilt: Math.round(currentTilt)
            }));
        }
    }

    updateGamepadButtonDisplay(gamepad);
}

function updateGamepadButtonDisplay(gamepad) {
    for (let i = 0; i < 4; i++) {
        const button = gamepad.buttons[i];
        document.querySelectorAll(`.gamepad-button-display[data-gamepad-index="${i}"]`).forEach(buttonElement => {
            if (button && button.pressed) {
                buttonElement.classList.add('pressed');
            } else {
                buttonElement.classList.remove('pressed');
            }
        });
    }
}

function applyPreset(presetName) {
    if (!gamepadPresets[presetName]) return;

    const preset = gamepadPresets[presetName];
    currentPreset = presetName;
    gamepadPanAxis = preset.panAxis;
    gamepadTiltAxis = preset.tiltAxis;
    gamepadInvertPan = preset.invertPan;
    gamepadInvertTilt = preset.invertTilt;

    updateGamepadAxisDisplay();
}

function updateGamepadAxisDisplay() {
    for (let axisType of ['pan', 'tilt']) {
        const selectedAxis = axisType === 'pan' ? gamepadPanAxis : gamepadTiltAxis;
        for (let i = 0; i < 4; i++) {
            const btn = document.getElementById('btn_' + axisType + '_axis_' + i);
            if (i === selectedAxis) {
                btn.classList.add('active');
            } else {
                btn.classList.remove('active');
            }
        }
    }

    const invertPanBtn = document.getElementById('btn_invert_pan');
    const invertTiltBtn = document.getElementById('btn_invert_tilt');

    if (gamepadInvertPan) {
        invertPanBtn.classList.add('active');
        invertPanBtn.textContent = 'Invert Pan: ON';
    } else {
        invertPanBtn.classList.remove('active');
        invertPanBtn.textContent = 'Invert Pan: OFF';
    }

    if (gamepadInvertTilt) {
        invertTiltBtn.classList.add('active');
        invertTiltBtn.textContent = 'Invert Tilt: ON';
    } else {
        invertTiltBtn.classList.remove('active');
        invertTiltBtn.textContent = 'Invert Tilt: OFF';
    }

    const normalBtn = document.getElementById('btn_preset_normal');
    const verticalBtn = document.getElementById('btn_preset_vertical');

    if (currentPreset === 'normal') {
        normalBtn.classList.add('active');
        verticalBtn.classList.remove('active');
    } else if (currentPreset === 'vertical') {
        verticalBtn.classList.add('active');
        normalBtn.classList.remove('active');
    } else {
        normalBtn.classList.remove('active');
        verticalBtn.classList.remove('active');
    }

    const presetDisplay = document.getElementById('currentPresetDisplay');
    let presetLabel = 'Custom';
    for (let key in gamepadPresets) {
        if (currentPreset === key) {
            presetLabel = gamepadPresets[key].label;
            break;
        }
    }
    presetDisplay.textContent = 'Current: ' + presetLabel;
}

function updateMotorAngle(command) {
    const increment = PAN_STEP;

    switch (command) {
        case 'motor_left':
            currentPan = clamp(currentPan - increment, 0, PAN_MAX);
            break;
        case 'motor_right':
            currentPan = clamp(currentPan + increment, 0, PAN_MAX);
            break;
        case 'motor_up':
            currentTilt = clamp(currentTilt + increment, 0, TILT_MAX);
            break;
        case 'motor_down':
            currentTilt = clamp(currentTilt - increment, 0, TILT_MAX);
            break;
        case 'motor_home':
            currentPan = homePan;
            currentTilt = homeTilt;
            break;
    }

    updatePanTiltIndicator();
}

function connectWebSocket() {
    const protocol = window.location.protocol === 'https:' ? 'wss' : 'ws';
    ws = new WebSocket(protocol + '://' + window.location.host + '/control');

    ws.onopen = () => {
        document.getElementById('statusText').innerHTML = 'Connected';
        if (wsEverConnected) {
            showToast('Control link restored', { variant: 'success' });
        }
        wsEverConnected = true;
        updateVideoStreamOverlay({ wsOpen: true, captureDisabled: cameraCaptureDisabled, connected: currentCamera !== null });
        sendMotorSpeed();
    };

    ws.onmessage = (event) => {
        const msg = JSON.parse(event.data);
        if (msg.type === 'state') {
            state = msg.data;
            updateUI();
        } else if (msg.type === 'gimbal_position') {
            // Handle gimbal position updates from server (from BT device or web control)
            const pos = msg.data;
            currentPan = clamp(Number(pos.pan) || 0, 0, PAN_MAX);
            currentTilt = clamp(Number(pos.tilt) || 0, 0, TILT_MAX);
            updatePanTiltIndicator();
        } else if (msg.type === 'camera_status') {
            updateCameraStatus(msg.data);
        } else if (msg.type === 'available_cameras') {
            updateCameraSelector(msg.data);
        } else if (msg.type === 'bluetooth_connected') {
            applyBluetoothConnected(msg.data);
        } else if (msg.type === 'bluetooth') {
            // Handle Bluetooth status updates from controller
            const btUpdate = msg.data;
            if (btUpdate.status === 'scan_started') {
                bluetoothScanning = true;
                bluetoothDevices = [];
                updateBluetoothUI();
            } else if (btUpdate.status === 'scan_update') {
                bluetoothDevices = btUpdate.data.devices || [];
                updateBluetoothUI();
            } else if (btUpdate.status === 'scan_complete') {
                bluetoothScanning = false;
                bluetoothDevices = btUpdate.data.devices || [];
                updateBluetoothUI();
            } else if (btUpdate.status === 'device_connected' || btUpdate.status === 'device_disconnected' || btUpdate.status === 'device_removed') {
                if (btUpdate.data && btUpdate.data.devices) {
                    bluetoothDevices = btUpdate.data.devices;
                }
                updateBluetoothUI();
            }
        } else if (msg.type === 'bluetooth_state') {
            // Initial Bluetooth state on connection
            bluetoothDevices = msg.data.devices || [];
            bluetoothScanning = msg.data.scanning || false;
            updateBluetoothUI();
        } else if (msg.type === 'bluetooth_scan_started') {
            bluetoothScanning = true;
            updateBluetoothUI();
        } else if (msg.type === 'bluetooth_pair_result') {
            bluetoothPairingDevices.delete(msg.address);
            updateBluetoothUI();
            const statusDisplay = document.getElementById('btStatusDisplay');
            if (statusDisplay) {
                if (msg.success) {
                    statusDisplay.textContent = msg.message || `Paired ${msg.address}`;
                    statusDisplay.style.color = '';
                } else {
                    statusDisplay.textContent = msg.message || `Pair failed: ${msg.address}`;
                    statusDisplay.style.color = '#ff4444';
                    setTimeout(() => {
                        statusDisplay.style.color = '';
                        if (!bluetoothScanning) statusDisplay.textContent = 'Ready to scan';
                    }, 6000);
                }
            }
        } else if (msg.type === 'bluetooth_connect_result') {
            console.log('[BT] Connect result incoming:', msg);
            bluetoothConnectingDevices.delete(msg.address);
            updateBluetoothUI();
            const statusDisplay = document.getElementById('btStatusDisplay');
            if (!msg.success) {
                if (statusDisplay) {
                    statusDisplay.textContent = msg.message || `Connection failed to ${msg.address}`;
                    statusDisplay.style.color = '#ff4444';
                    setTimeout(() => {
                        statusDisplay.style.color = '';
                        if (!bluetoothScanning) statusDisplay.textContent = 'Ready to scan';
                    }, 6000);
                }
            } else if (statusDisplay) {
                statusDisplay.textContent = msg.message || 'Connected';
                statusDisplay.style.color = '';
            }
        } else if (msg.type === 'bluetooth_remove_result') {
            updateBluetoothUI();
            const statusDisplay = document.getElementById('btStatusDisplay');
            if (statusDisplay) {
                statusDisplay.textContent = msg.message || (msg.success ? 'Removed' : 'Remove failed');
                statusDisplay.style.color = msg.success ? '' : '#ff4444';
                setTimeout(() => {
                    statusDisplay.style.color = '';
                    if (!bluetoothScanning) statusDisplay.textContent = 'Ready to scan';
                }, 4000);
            }
        } else if (msg.type === 'bluetooth_scan_stopped') {
            bluetoothScanning = false;
            updateBluetoothUI();
        } else if (msg.type === 'bluetooth_disconnect_result') {
            updateBluetoothUI();
            if (!msg.success) {
                const statusDisplay = document.getElementById('btStatusDisplay');
                if (statusDisplay) {
                    statusDisplay.textContent = msg.message || 'Disconnect failed';
                    statusDisplay.style.color = '#ff4444';
                }
            }
        } else if (msg.type === 'wifi_status') {
            applyWifiStatus(msg.data);
        } else if (msg.type === 'cloudflare_status') {
            applyCloudflareStatus(msg.data);
        } else if (msg.type === 'motion_alerts_status') {
            applyMotionAlertsStatus(msg.data);
        }
    };

    ws.onerror = () => {
        document.getElementById('statusText').innerHTML = 'Connection error';
        updateVideoStreamOverlay({ wsOpen: false });
    };

    ws.onclose = () => {
        updateVideoStreamOverlay({ wsOpen: false });
        updateSystemBadge();
        setTimeout(connectWebSocket, 2000);
    };
}

function updateUI() {
    for (const [key, mode] of Object.entries(buttons)) {
        const btn = document.getElementById('btn_' + key);
        if (!btn) continue;
        btn.classList.toggle('active', !!state[mode]);
    }

    if (state.threshold_value !== undefined) {
        document.getElementById('slider_threshold_value').value = state.threshold_value;
        document.getElementById('val_threshold').textContent = state.threshold_value;
    }
    if (state.stabilize_strength !== undefined) {
        document.getElementById('slider_stabilize_strength').value = state.stabilize_strength * 100;
        document.getElementById('stab_strength').textContent = state.stabilize_strength.toFixed(1);
    }
    if (state.stabilize_smooth !== undefined) {
        const smoothEl = document.getElementById('slider_stabilize_smooth');
        const smoothLabel = document.getElementById('stab_smooth');
        if (smoothEl) smoothEl.value = Math.round(state.stabilize_smooth * 100);
        if (smoothLabel) smoothLabel.textContent = state.stabilize_smooth.toFixed(2);
    }
    if (state.isotherm_min !== undefined) {
        document.getElementById('slider_isotherm_min').value = state.isotherm_min;
        document.getElementById('val_isotherm_min').textContent = state.isotherm_min;
    }
    if (state.isotherm_max !== undefined) {
        document.getElementById('slider_isotherm_max').value = state.isotherm_max;
        document.getElementById('val_isotherm_max').textContent = state.isotherm_max;
    }
    if (state.heat_seeker_max_boxes !== undefined) {
        const el = document.getElementById('slider_heat_seeker_max_boxes');
        const lab = document.getElementById('val_heat_seeker_boxes');
        if (el) el.value = state.heat_seeker_max_boxes;
        if (lab) lab.textContent = state.heat_seeker_max_boxes;
    }
    if (state.heat_seeker_min_brightness !== undefined) {
        const el = document.getElementById('slider_heat_seeker_min_brightness');
        const lab = document.getElementById('val_heat_seeker_brightness');
        if (el) el.value = state.heat_seeker_min_brightness;
        if (lab) lab.textContent = state.heat_seeker_min_brightness;
    }
    if (state.optical_flow_threshold !== undefined) {
        const el = document.getElementById('slider_optical_flow_threshold');
        const lab = document.getElementById('val_optical_flow_threshold');
        if (el) el.value = state.optical_flow_threshold;
        if (lab) lab.textContent = state.optical_flow_threshold;
    }

    if (state.palette_idx !== undefined) {
        currentPaletteIdx = state.palette_idx;
        const paletteName = palettes[currentPaletteIdx] || 'Unknown';
        document.getElementById('currentPaletteName').textContent = paletteName;
        syncPaletteSwatchActive();
    }

    const modeHs = document.getElementById('modeParamsHeatSeeker');
    if (modeHs) modeHs.hidden = !state.heat_seeker_mode;

    const buttons_list = document.querySelectorAll('#cameraSelector button');
    buttons_list.forEach(btn => {
        const btnId = parseInt(btn.textContent.match(/\d+/)[0]);
        if (btnId === currentCamera) {
            btn.classList.add('active');
        } else {
            btn.classList.remove('active');
        }
    });

    let statusLines = [];
    if (state.palette_name) statusLines.push('Palette: ' + state.palette_name);
    statusLines.push('Connected');
    document.getElementById('statusText').innerHTML = statusLines.join('<br>');

    // Update palette panel visibility
    updatePalettePanelVisibility();
    // Update parameters panel visibility
    updateParametersPanelVisibility();
    // Update status badges
    updateStatusBadges();
    maybeAutoEnablePalette();
}

function updatePalettePanelVisibility() {
    const palettePanel = document.getElementById('palettePanel');
    if (!palettePanel) return;
    palettePanel.classList.toggle('active', !!state.palette_mode);
}

function updateParametersPanelVisibility() {
    const parametersPanel = document.getElementById('parametersPanel');
    const showThreshold = !!state.threshold_mode;
    const showIsotherm = !!state.isotherm_mode;
    const showFlow = !!state.optical_flow_mode;
    const any = showThreshold || showIsotherm || showFlow;
    if (parametersPanel) {
        parametersPanel.classList.toggle('active', any);
    }
    const gT = document.getElementById('paramGroupThreshold');
    const gI = document.getElementById('paramGroupIsotherm');
    const gF = document.getElementById('paramGroupFlow');
    if (gT) gT.classList.toggle('active', showThreshold);
    if (gI) gI.classList.toggle('active', showIsotherm);
    if (gF) gF.classList.toggle('active', showFlow);
}

function updateStatusBadges() {
    // Rust gimbal daemon badge
    updateRustBadge();

    // Update gamepad badge (browser Gamepad API and/or Pi BlueZ pad)
    const gamepadBadge = document.getElementById('badge_gamepad');
    const gamepadDot = document.getElementById('badge_gamepad_dot');
    const gamepadText = document.getElementById('badge_gamepad_text');
    const piPad = bluetoothConnectedDevices && bluetoothConnectedDevices.length > 0
        ? (bluetoothConnectedDevices.find(d => d.is_active) || bluetoothConnectedDevices[0])
        : null;
    if (connectedGamepads && connectedGamepads.length > 0) {
        gamepadDot.classList.add('active');
        gamepadText.textContent = '';
        if (gamepadBadge) {
            const name = connectedGamepads[activeGamepadIndex]?.id || 'Browser gamepad';
            gamepadBadge.title = `Gamepad: ${name} — click for tips`;
        }
    } else if (piPad) {
        gamepadDot.classList.add('active');
        gamepadText.textContent = '';
        if (gamepadBadge) {
            gamepadBadge.title = `Gamepad: ${piPad.name || 'Bluetooth'} — click for tips`;
        }
    } else {
        gamepadDot.classList.remove('active');
        gamepadText.textContent = '';
        if (gamepadBadge) gamepadBadge.title = 'Gamepad — click for tips';
    }

    // Update camera badge
    const cameraDot = document.getElementById('badge_camera_dot');
    const cameraText = document.getElementById('badge_camera_text');
    const cameraBadge = document.getElementById('badge_camera');
    if (cameraCaptureDisabled) {
        cameraDot.classList.remove('active');
        cameraText.textContent = 'Off';
        if (cameraBadge) cameraBadge.title = 'Camera off (capture disabled) — click for tips';
    } else if (currentCamera !== null && currentCamera !== undefined) {
        cameraDot.classList.add('active');
        cameraText.textContent = String(currentCamera);
        if (cameraBadge) {
            cameraBadge.title = `Camera /dev/video${currentCamera} — click for tips`;
        }
    } else {
        cameraDot.classList.remove('active');
        cameraText.textContent = '—';
        if (cameraBadge) cameraBadge.title = 'Camera — click for tips';
    }

    updateWifiBadge();
    updateMotionAlertsBadge();

    const fpsDot = document.getElementById('badge_fps_dot');
    const fpsText = document.getElementById('badge_fps_text');
    if (fpsDot && fpsText) {
        fpsDot.classList.add('active');
        const label = measuredStreamHz ? `${measuredStreamHz} Hz` : '~50 Hz';
        fpsText.textContent = label;
    }
    updateSystemBadge();
}

function updateRustBadge() {
    const badge = document.getElementById('badge_rust');
    const dot = document.getElementById('badge_rust_dot');
    const text = document.getElementById('badge_rust_text');
    if (!badge || !dot || !text) return;

    badge.classList.remove('badge-rust-down');
    if (rustStatus.running) {
        dot.classList.add('active');
        text.textContent = '';
        badge.title = 'Rust gimbal daemon running — click for tips';
    } else {
        badge.classList.add('badge-rust-down');
        dot.classList.remove('active');
        text.textContent = 'Down';
        badge.title = 'Rust gimbal daemon down — click for tips';
    }
}

function applyRustStatus(data) {
    rustStatus = Object.assign({}, rustStatus, data || {});
    updateRustBadge();
}

function refreshRustStatus() {
    fetch('/gimbal/status')
        .then(r => r.json())
        .then(applyRustStatus)
        .catch(() => applyRustStatus({ running: false, service_active: null }));
}

function updateCloudflareBadge() {
    const badge = document.getElementById('badge_cloudflare');
    const dot = document.getElementById('badge_cloudflare_dot');
    const text = document.getElementById('badge_cloudflare_text');
    if (!badge || !dot || !text) return;

    badge.classList.remove('badge-cloudflare-ok', 'badge-cloudflare-down');
    const connected = cloudflareStatus.connected !== false && !!cloudflareStatus.running
        ? (cloudflareStatus.connected ?? true)
        : !!cloudflareStatus.connected;
    if (cloudflareStatus.running && connected) {
        badge.classList.add('badge-cloudflare-ok');
        dot.classList.add('active');
        text.textContent = '';
        badge.title = cloudflareStatus.url
            ? `Cloudflare Tunnel: ${cloudflareStatus.url} — click for tips`
            : 'Cloudflare Tunnel starting — click for tips';
        return;
    }
    if (cloudflareStatus.running && !connected) {
        badge.classList.add('badge-cloudflare-down');
        dot.classList.remove('active');
        text.textContent = '…';
        badge.title = cloudflareStatus.url
            ? `Tunnel service on but not connected to Cloudflare — check token (make on-the-mac-pi-sync-cloudflare)`
            : 'Tunnel service on but not connected to Cloudflare';
        return;
    }

    badge.classList.add('badge-cloudflare-down');
    dot.classList.remove('active');
    text.textContent = cloudflareStatus.installed ? 'Down' : 'Off';
    badge.title = cloudflareStatus.installed
        ? 'Cloudflare Tunnel down — click for tips'
        : 'Cloudflare Tunnel not installed — click for tips';
}

function updateCloudflareToggle() {
    const toggle = document.getElementById('toggle_cloudflare_tunnel');
    const label = document.getElementById('cloudflareToggleLabel');
    const hint = document.getElementById('cloudflareToggleHint');
    if (!toggle) return;

    const installed = !!cloudflareStatus.unit_exists || !!cloudflareStatus.installed;
    const controllable = !!cloudflareStatus.controllable && installed;
    toggle.checked = !!cloudflareStatus.running;
    toggle.disabled = cloudflareToggleBusy || !controllable;

    if (label) {
        if (cloudflareToggleBusy) {
            label.textContent = cloudflareStatus.running ? 'Stopping…' : 'Starting…';
        } else if (cloudflareStatus.running) {
            label.textContent = 'Tunnel on';
        } else if (installed) {
            label.textContent = 'Tunnel off';
        } else {
            label.textContent = 'Tunnel not installed';
        }
    }

    if (hint) {
        if (!installed) {
            hint.textContent = `Not installed. Run: ${cloudflareStatus.setup_command || 'make on-the-pi-init-cloudflare-tunnel'}`;
        } else if (!cloudflareStatus.controllable) {
            hint.textContent = cloudflareStatus.control_error
                || `Web control needs sudoers. Re-run: ${cloudflareStatus.setup_command || 'make on-the-pi-init-cloudflare-tunnel'}`;
        } else if (cloudflareStatus.running) {
            const connected = cloudflareStatus.connected !== false
                ? (cloudflareStatus.connected ?? true)
                : !!cloudflareStatus.connected;
            if (!connected) {
                hint.textContent = cloudflareStatus.mode === 'named'
                    ? 'Service on — not connected (revoked tunnel token?). Re-sync: make on-the-mac-pi-sync-cloudflare'
                    : 'Service on — waiting for Cloudflare connection…';
            } else if (cloudflareStatus.url) {
                hint.textContent = `On — ${cloudflareStatus.url}`;
            } else if (cloudflareStatus.mode === 'named') {
                hint.textContent = 'On — named tunnel (hostname in Cloudflare dashboard)';
            } else {
                hint.textContent = 'On — waiting for trycloudflare.com hostname…';
            }
        } else {
            hint.textContent = cloudflareStatus.mode === 'named'
                ? 'Off — stays off across reboot. Named hostname from CLOUDFLARE_TUNNEL_URL when on.'
                : 'Off — stays off across reboot. Free trycloudflare.com URL when on (needs client WiFi + internet).';
        }
    }
}

function applyCloudflareStatus(data) {
    cloudflareStatus = Object.assign({}, cloudflareStatus, data || {});
    updateCloudflareBadge();
    updateCloudflareToggle();
}

function refreshCloudflareStatus() {
    fetch('/cloudflare/status')
        .then((r) => r.json())
        .then(applyCloudflareStatus)
        .catch(() => applyCloudflareStatus({
            running: false,
            installed: false,
            unit_exists: null,
            binary: false,
            controllable: false,
        }));
}

function formatBytes(n) {
    const num = Number(n);
    if (!Number.isFinite(num) || num < 0) return '—';
    if (num < 1024) return `${num} B`;
    if (num < 1024 * 1024) return `${(num / 1024).toFixed(1)} KB`;
    if (num < 1024 * 1024 * 1024) return `${(num / (1024 * 1024)).toFixed(1)} MB`;
    return `${(num / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

function updateMotionAlertsBadge() {
    const badge = document.getElementById('badge_motion_alerts');
    const dot = document.getElementById('badge_motion_alerts_dot');
    const text = document.getElementById('badge_motion_alerts_text');
    if (!badge || !dot || !text) return;

    badge.classList.remove('badge-motion-armed', 'badge-motion-off', 'badge-motion-setup');
    if (!motionAlertsStatus.configured) {
        badge.classList.add('badge-motion-setup');
        dot.classList.remove('active');
        text.textContent = 'Setup';
        return;
    }
    if (motionAlertsStatus.armed) {
        badge.classList.add('badge-motion-armed');
        dot.classList.add('active');
        text.textContent = 'Armed';
    } else {
        badge.classList.add('badge-motion-off');
        dot.classList.remove('active');
        text.textContent = 'Off';
    }
}

function updateMotionAlertsToggle() {
    const toggle = document.getElementById('toggle_motion_alerts');
    const label = document.getElementById('motionAlertsToggleLabel');
    const hint = document.getElementById('motionAlertsToggleHint');
    if (!toggle) return;

    toggle.checked = !!motionAlertsStatus.armed;
    toggle.disabled = motionAlertsToggleBusy || !motionAlertsStatus.configured;

    if (label) {
        if (motionAlertsToggleBusy) {
            label.textContent = motionAlertsStatus.armed ? 'Disarming…' : 'Arming…';
        } else if (!motionAlertsStatus.configured) {
            label.textContent = 'Not configured';
        } else if (motionAlertsStatus.armed) {
            label.textContent = 'Armed';
        } else {
            label.textContent = 'Disarmed';
        }
    }
    if (hint) {
        if (!motionAlertsStatus.configured) {
            hint.textContent = 'On the Pi: make on-the-mac-pi-sync-motion-alerts (Mac) or set webhook + secret in /etc/cookie-finder/web.env, then restart the web service.';
        } else if (motionAlertsStatus.last_notify_error) {
            hint.textContent = `Last notify error: ${motionAlertsStatus.last_notify_error}`;
        } else if (motionAlertsStatus.last_snapshot_error) {
            hint.textContent = `Last snapshot error: ${motionAlertsStatus.last_snapshot_error}`;
        } else {
            const topic = motionAlertsStatus.ntfy_topic
                ? ` Subscribe in ntfy to topic “${motionAlertsStatus.ntfy_topic}”.`
                : '';
            const burst = motionAlertsStatus.burst_recording;
            const burstLine = burst && burst.enabled
                ? ` Experimental burst recording: ${burst.fps || 9} fps while motion lasts, then one replay clip.`
                : '';
            hint.textContent = `Push debounce: ${motionAlertsStatus.cooldown_sec || 30}s.${burstLine}${topic} Tap notification → ${motionAlertsStatus.click_url || 'gallery'}.`;
        }
    }
    updateMotionAlertsStorageLines();
    updateMotionSnapshotQuotaUI();
    updateMotionBurstToggle();
}

function updateMotionBurstToggle() {
    const toggle = document.getElementById('toggle_motion_burst_recording');
    const label = document.getElementById('motionBurstToggleLabel');
    const hint = document.getElementById('motionBurstToggleHint');
    const burst = motionAlertsStatus.burst_recording || {};
    if (!toggle) return;

    toggle.checked = !!burst.enabled;
    toggle.disabled = motionBurstToggleBusy;

    if (label) {
        if (motionBurstToggleBusy) {
            label.textContent = burst.enabled ? 'Turning off…' : 'Turning on…';
        } else if (burst.enabled) {
            label.textContent = 'Experimental burst clips (on)';
        } else {
            label.textContent = 'Experimental burst clips (off)';
        }
    }
    if (hint && !motionBurstToggleBusy) {
        const fps = burst.fps || 9;
        if (burst.enabled) {
            hint.textContent = `On: captures about ${fps} frames per second during motion, then one gallery clip for frame-by-frame review.`;
        } else {
            hint.textContent = 'Off: one JPEG every 5s while motion continues. Turn on to use burst clips instead.';
        }
    }
}

async function setMotionBurstRecording(wantOn) {
    if (motionBurstToggleBusy) return;
    motionBurstToggleBusy = true;
    updateMotionBurstToggle();
    try {
        const resp = await fetch('/motion-alerts/burst-recording', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ enabled: !!wantOn }),
        });
        const data = await resp.json().catch(() => ({}));
        if (!resp.ok) {
            throw new Error(data.detail || data.message || `HTTP ${resp.status}`);
        }
        applyMotionAlertsStatus(data);
    } catch (e) {
        showToast(e.message || String(e), { variant: 'error' });
        refreshMotionAlertsStatus();
    } finally {
        motionBurstToggleBusy = false;
        updateMotionBurstToggle();
        updateMotionSnapshotHintsText();
    }
}

let motionSnapshotQuotaBusy = false;

const MOTION_QUOTA_MB_STEP = 5;

function quotaBytesToSliderMb(bytes) {
    const mb = Number(bytes) / (1024 * 1024);
    const stepped = Math.round(mb / MOTION_QUOTA_MB_STEP) * MOTION_QUOTA_MB_STEP;
    return Math.min(200, Math.max(5, stepped));
}

function updateMotionSnapshotQuotaUI() {
    const slider = document.getElementById('slider_motion_snapshot_quota');
    const label = document.getElementById('val_motion_snapshot_quota_mb');
    const storage = motionAlertsStatus.storage || {};
    const quota = storage.snapshots_bytes_quota ?? 0;
    const maxMb = quotaBytesToSliderMb(
        storage.snapshots_bytes_quota_max ?? 200 * 1024 * 1024,
    );
    const minMb = quotaBytesToSliderMb(
        storage.snapshots_bytes_quota_min ?? 5 * 1024 * 1024,
    );
    if (slider) {
        if (Number(slider.min) !== minMb) slider.min = String(minMb);
        if (Number(slider.max) !== maxMb) slider.max = String(maxMb);
        slider.disabled = motionSnapshotQuotaBusy;
        if (!motionSnapshotQuotaBusy) {
            const mb = quotaBytesToSliderMb(quota || 20 * 1024 * 1024);
            if (Number(slider.value) !== mb) slider.value = String(mb);
        }
    }
    if (label && !motionSnapshotQuotaBusy) {
        const mb = slider ? Number(slider.value) : quotaBytesToSliderMb(quota);
        label.textContent = String(mb);
    }
}

async function setMotionSnapshotQuotaMb(mb) {
    if (motionSnapshotQuotaBusy) return;
    motionSnapshotQuotaBusy = true;
    updateMotionSnapshotQuotaUI();
    const maxBytes = Math.round(Number(mb)) * 1024 * 1024;
    try {
        const resp = await fetch('/motion-alerts/snapshot-quota', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ max_bytes: maxBytes }),
        });
        const data = await resp.json().catch(() => ({}));
        if (!resp.ok) {
            throw new Error(data.detail || data.message || `HTTP ${resp.status}`);
        }
        applyMotionAlertsStatus(data);
    } catch (e) {
        showToast(e.message || String(e), { variant: 'error' });
        refreshMotionAlertsStatus();
    } finally {
        motionSnapshotQuotaBusy = false;
        updateMotionSnapshotQuotaUI();
    }
}

function updateMotionAlertsStorageLines() {
    const line = document.getElementById('motionAlertsStorageLine');
    const disk = document.getElementById('motionAlertsDiskLine');
    const storage = motionAlertsStatus.storage || {};
    if (line) {
        const used = storage.snapshots_bytes_used ?? 0;
        const quota = storage.snapshots_bytes_quota ?? 0;
        const count = storage.snapshots_file_count ?? 0;
        line.textContent = `Local snapshots: ${formatBytes(used)} / ${formatBytes(quota)} · ${count} file(s)`;
    }
    if (disk) {
        const free = storage.disk_free_bytes ?? 0;
        const total = storage.disk_total_bytes ?? 0;
        disk.textContent = `Pi storage: ${formatBytes(free)} free · ${formatBytes(total)} total`;
    }
}

function updateVideoMotionOutline() {
    const frame = document.getElementById('videoStreamFrame');
    if (!frame) return;
    const storage = motionAlertsStatus.storage || {};
    const recording = !!motionAlertsStatus.armed && !!storage.motion_active;
    frame.classList.toggle('motion-recording', recording);
    const recLabel = document.getElementById('videoRecordingLabel');
    if (recLabel) recLabel.hidden = !recording;
}

function applyMotionAlertsStatus(data) {
    const prevCount = motionSnapshotsLastKnownCount;
    motionAlertsStatus = Object.assign({}, motionAlertsStatus, data || {});
    if (data && data.storage) {
        motionAlertsStatus.storage = Object.assign({}, data.storage);
    }
    const storage = motionAlertsStatus.storage || {};
    const count = storage.snapshots_file_count ?? 0;
    if (prevCount >= 0 && count > prevCount) {
        refreshMotionSnapshotsGallery();
    }
    motionSnapshotsLastKnownCount = count;
    updateMotionAlertsBadge();
    updateMotionAlertsToggle();
    updateMotionSnapshotQuotaUI();
    updateMotionSnapshotHintsText();
    updateVideoMotionOutline();
}

function refreshMotionAlertsStatus() {
    fetch('/motion-alerts/status')
        .then((r) => r.json())
        .then(applyMotionAlertsStatus)
        .catch(() => applyMotionAlertsStatus({ configured: false, armed: false }));
}

async function setMotionAlertsArmed(wantOn) {
    if (motionAlertsToggleBusy || !motionAlertsStatus.configured) return;
    motionAlertsToggleBusy = true;
    updateMotionAlertsToggle();
    try {
        const resp = await fetch('/motion-alerts/armed', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ armed: !!wantOn }),
        });
        const data = await resp.json().catch(() => ({}));
        if (!resp.ok) {
            throw new Error(data.detail || data.message || `HTTP ${resp.status}`);
        }
        applyMotionAlertsStatus(data);
    } catch (e) {
        showToast(e.message || String(e), { variant: 'error' });
        refreshMotionAlertsStatus();
    } finally {
        motionAlertsToggleBusy = false;
        updateMotionAlertsToggle();
    }
}

const motionSnapshotsOverlay = document.getElementById('motionSnapshotsOverlay');
const motionSnapshotLightbox = document.getElementById('motionSnapshotLightbox');

function motionSnapshotsPollingNeeded() {
    const modalOpen = motionSnapshotsOverlay && motionSnapshotsOverlay.classList.contains('active');
    return modalOpen || isPanelSnapshotsVisible();
}

function syncMotionSnapshotsPolling() {
    if (motionSnapshotsPollingNeeded()) {
        if (!motionSnapshotsPollTimer) {
            refreshMotionSnapshotsGallery();
            motionSnapshotsPollTimer = setInterval(refreshMotionSnapshotsGallery, 3000);
        }
    } else if (motionSnapshotsPollTimer) {
        clearInterval(motionSnapshotsPollTimer);
        motionSnapshotsPollTimer = null;
    }
}

function openMotionSnapshotsModal() {
    if (motionSnapshotsOverlay) motionSnapshotsOverlay.classList.add('active');
    syncMotionSnapshotsPolling();
}

function closeMotionSnapshotsModal() {
    if (motionSnapshotsOverlay) motionSnapshotsOverlay.classList.remove('active');
    syncMotionSnapshotsPolling();
    closeMotionLightbox();
    closeMotionBurstReview();
}

function motionBurstRecordingEnabled() {
    const burst = motionAlertsStatus.burst_recording;
    return !!(burst && burst.enabled);
}

function updateMotionSnapshotHintsText() {
    const burstOn = motionBurstRecordingEnabled();
    const line = burstOn
        ? 'Experimental burst: saves frames while motion continues, then one review clip per session.'
        : 'Archived while motion alerts are armed and movement is detected.';
    const hint = document.getElementById('motionSnapshotsHint');
    const panelHint = document.getElementById('motionSnapshotsPanelHint');
    if (hint) hint.textContent = line;
    if (panelHint) panelHint.textContent = line;
}

function renderMotionSnapshotsGallery(grid, empty, list) {
    if (!grid) return;
    grid.innerHTML = '';
    if (empty) empty.hidden = list.length > 0;
    list.forEach((item) => {
        const tile = document.createElement('div');
        tile.className = 'motion-snapshot-tile';
        const img = document.createElement('img');
        const isBurst = item.kind === 'burst';
        img.src = isBurst ? (item.poster_url || item.url) : item.url;
        img.alt = item.name || 'snapshot';
        img.loading = 'lazy';
        const del = document.createElement('button');
        del.type = 'button';
        del.className = 'motion-snapshot-delete';
        del.setAttribute('aria-label', isBurst ? 'Delete burst' : 'Delete snapshot');
        del.textContent = '×';
        del.addEventListener('click', (e) => {
            e.stopPropagation();
            deleteMotionSnapshot(item.name);
        });
        tile.addEventListener('click', () => {
            if (isBurst) openMotionBurstReview(item);
            else openMotionLightbox(item);
        });
        tile.appendChild(img);
        if (isBurst && item.frame_count) {
            const badge = document.createElement('span');
            badge.className = 'motion-snapshot-burst-badge';
            badge.textContent = `${item.frame_count}f`;
            tile.appendChild(badge);
        }
        tile.appendChild(del);
        applySnapshotImageRotation(img);
        grid.appendChild(tile);
    });
}

async function refreshMotionSnapshotsGallery() {
    const hasTarget = MOTION_SNAPSHOT_GALLERY_TARGETS.some(
        (t) => document.getElementById(t.gridId),
    );
    if (!hasTarget) return;
    try {
        const resp = await fetch('/motion-alerts/snapshots');
        const list = await resp.json();
        motionSnapshotsList = Array.isArray(list) ? list : [];
    } catch {
        motionSnapshotsList = [];
    }
    MOTION_SNAPSHOT_GALLERY_TARGETS.forEach((t) => {
        renderMotionSnapshotsGallery(
            document.getElementById(t.gridId),
            document.getElementById(t.emptyId),
            motionSnapshotsList,
        );
    });
    refreshMotionAlertsStatus();
}

async function deleteMotionSnapshot(name) {
    if (!name) return;
    const ok = await showConfirm(`Delete snapshot ${name}?`, { title: 'Delete snapshot', confirmLabel: 'Delete' });
    if (!ok) return;
    try {
        const resp = await fetch(`/motion-alerts/snapshots/${encodeURIComponent(name)}`, {
            method: 'DELETE',
        });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        if (motionLightboxName === name) closeMotionLightbox();
        if (motionBurstReviewId === name) closeMotionBurstReview();
        await refreshMotionSnapshotsGallery();
    } catch (e) {
        showToast(e.message || String(e), { variant: 'error' });
    }
}

async function clearAllMotionSnapshots() {
    const n = motionSnapshotsList.length;
    if (!n) return;
    const okAll = await showConfirm(`Delete all ${n} motion snapshots? This cannot be undone.`, { title: 'Clear snapshots', confirmLabel: 'Delete all' });
    if (!okAll) return;
    try {
        const resp = await fetch('/motion-alerts/snapshots', { method: 'DELETE' });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        closeMotionLightbox();
        closeMotionBurstReview();
        await refreshMotionSnapshotsGallery();
    } catch (e) {
        showToast(e.message || String(e), { variant: 'error' });
    }
}

function openMotionLightbox(item) {
    motionLightboxName = item.name;
    const img = document.getElementById('motionLightboxImg');
    const meta = document.getElementById('motionLightboxMeta');
    if (img) {
        img.onload = () => layoutMotionLightboxImage();
        img.src = item.url;
        if (img.complete && img.naturalWidth) layoutMotionLightboxImage();
    }
    if (meta) {
        meta.textContent = `${item.name} · ${formatBytes(item.size_bytes)} · ${item.mtime_iso || ''}`;
    }
    if (motionSnapshotLightbox) motionSnapshotLightbox.classList.add('active');
}

function closeMotionLightbox() {
    motionLightboxName = null;
    if (motionSnapshotLightbox) motionSnapshotLightbox.classList.remove('active');
}

const motionBurstReviewOverlay = document.getElementById('motionBurstReviewOverlay');

function stopMotionBurstPlayback() {
    if (motionBurstPlayTimer) {
        clearInterval(motionBurstPlayTimer);
        motionBurstPlayTimer = null;
    }
    const playBtn = document.getElementById('btn_burst_frame_play');
    if (playBtn) playBtn.textContent = 'Play';
}

function updateMotionBurstReviewUI() {
    const frames = (motionBurstManifest && motionBurstManifest.frames) || [];
    const total = frames.length;
    const img = document.getElementById('motionBurstReviewImg');
    const video = document.getElementById('motionBurstReviewVideo');
    const meta = document.getElementById('motionBurstReviewMeta');
    const prevBtn = document.getElementById('btn_burst_frame_prev');
    const nextBtn = document.getElementById('btn_burst_frame_next');
    const playBtn = document.getElementById('btn_burst_frame_play');
    const movieBtn = document.getElementById('btn_burst_show_video');

    const frameMode = motionBurstViewMode === 'frames';
    if (img) img.hidden = !frameMode;
    if (video) video.hidden = frameMode;

    if (frameMode && img && total > 0) {
        const idx = Math.max(0, Math.min(motionBurstFrameIndex, total - 1));
        motionBurstFrameIndex = idx;
        const frame = frames[idx];
        img.onload = () => layoutMotionLightboxImage();
        img.src = frame.url;
        if (img.complete && img.naturalWidth) layoutMotionLightboxImage();
        applySnapshotImageRotation(img);
        if (frames[idx + 1]) {
            const preload = new Image();
            preload.src = frames[idx + 1].url;
        }
    }
    if (meta) {
        const label = motionBurstReviewId || '';
        if (frameMode && total) {
            meta.textContent = `Burst · frame ${motionBurstFrameIndex + 1} / ${total} · ${label}`;
        } else if (motionBurstViewMode === 'movie') {
            meta.textContent = `Burst movie · ${label}`;
        } else {
            meta.textContent = label;
        }
    }
    if (prevBtn) prevBtn.disabled = frameMode && motionBurstFrameIndex <= 0;
    if (nextBtn) nextBtn.disabled = frameMode && motionBurstFrameIndex >= total - 1;
    if (playBtn) playBtn.disabled = !frameMode || total < 2;
    if (movieBtn) {
        const hasMovie = !!(motionBurstManifest && motionBurstManifest.movie_url);
        movieBtn.disabled = !hasMovie;
        movieBtn.textContent = frameMode ? 'Movie' : 'Frames';
    }
}

async function openMotionBurstReview(item) {
    if (!item || !item.name) return;
    closeMotionLightbox();
    motionBurstReviewId = item.name;
    motionBurstFrameIndex = 0;
    motionBurstViewMode = 'frames';
    stopMotionBurstPlayback();
    const manifestUrl = item.manifest_url || `/motion-alerts/bursts/${encodeURIComponent(item.name)}/manifest`;
    try {
        const resp = await fetch(manifestUrl);
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        motionBurstManifest = await resp.json();
    } catch (e) {
        showToast(e.message || String(e), { variant: 'error' });
        motionBurstManifest = null;
        motionBurstReviewId = null;
        return;
    }
    const video = document.getElementById('motionBurstReviewVideo');
    if (video) {
        video.pause();
        video.removeAttribute('src');
        video.load();
    }
    if (motionBurstReviewOverlay) {
        motionBurstReviewOverlay.hidden = false;
        motionBurstReviewOverlay.classList.add('active');
    }
    updateMotionBurstReviewUI();
}

function closeMotionBurstReview() {
    stopMotionBurstPlayback();
    motionBurstReviewId = null;
    motionBurstManifest = null;
    motionBurstFrameIndex = 0;
    motionBurstViewMode = 'frames';
    const video = document.getElementById('motionBurstReviewVideo');
    if (video) {
        video.pause();
        video.removeAttribute('src');
        video.load();
    }
    if (motionBurstReviewOverlay) {
        motionBurstReviewOverlay.classList.remove('active');
        motionBurstReviewOverlay.hidden = true;
    }
}

function stepMotionBurstFrame(delta) {
    if (motionBurstViewMode !== 'frames' || !motionBurstManifest) return;
    const total = (motionBurstManifest.frames || []).length;
    if (!total) return;
    motionBurstFrameIndex = Math.max(0, Math.min(motionBurstFrameIndex + delta, total - 1));
    updateMotionBurstReviewUI();
}

function toggleMotionBurstPlayback() {
    if (motionBurstViewMode !== 'frames' || !motionBurstManifest) return;
    const playBtn = document.getElementById('btn_burst_frame_play');
    const fps = Number(motionBurstManifest.fps) || 9;
    if (motionBurstPlayTimer) {
        stopMotionBurstPlayback();
        return;
    }
    if (playBtn) playBtn.textContent = 'Pause';
    motionBurstPlayTimer = setInterval(() => {
        const total = (motionBurstManifest.frames || []).length;
        if (motionBurstFrameIndex >= total - 1) {
            stopMotionBurstPlayback();
            return;
        }
        motionBurstFrameIndex += 1;
        updateMotionBurstReviewUI();
    }, Math.max(100, Math.round(1000 / fps)));
}

function toggleMotionBurstMovieView() {
    if (!motionBurstManifest) return;
    const video = document.getElementById('motionBurstReviewVideo');
    if (motionBurstViewMode === 'frames') {
        if (!motionBurstManifest.movie_url || !video) return;
        stopMotionBurstPlayback();
        motionBurstViewMode = 'movie';
        video.src = motionBurstManifest.movie_url;
        video.hidden = false;
        const img = document.getElementById('motionBurstReviewImg');
        if (img) img.hidden = true;
    } else {
        motionBurstViewMode = 'frames';
        if (video) {
            video.pause();
            video.hidden = true;
        }
        const img = document.getElementById('motionBurstReviewImg');
        if (img) img.hidden = false;
    }
    updateMotionBurstReviewUI();
}

async function setCloudflareTunnelEnabled(wantOn) {
    const toggle = document.getElementById('toggle_cloudflare_tunnel');
    if (cloudflareToggleBusy) return;
    cloudflareToggleBusy = true;
    updateCloudflareToggle();
    try {
        const resp = await fetch(wantOn ? '/cloudflare/start' : '/cloudflare/stop', {
            method: 'POST',
        });
        const data = await resp.json().catch(() => ({}));
        if (!resp.ok) {
            const detail = data.detail || data.message || `HTTP ${resp.status}`;
            throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail));
        }
        if (data.cloudflare) {
            applyCloudflareStatus(data.cloudflare);
        } else {
            await refreshCloudflareStatus();
        }
    } catch (e) {
        console.error('Cloudflare toggle failed:', e);
        if (toggle) toggle.checked = !!cloudflareStatus.running;
        showToast(e.message || String(e), { variant: 'error' });
        refreshCloudflareStatus();
    } finally {
        cloudflareToggleBusy = false;
        updateCloudflareToggle();
    }
}


function switchCamera(newCameraId) {
    fetch(`/switch-camera/${newCameraId}`, { method: 'POST' })
        .then(r => r.json())
        .then(data => {
            currentCamera = newCameraId;
            updateCameraSelector({
                available: availableCameras,
                current: newCameraId,
            });
            setTimeout(updateUI, 100);
        })
        .catch(e => console.error('Switch error:', e));
}

// Button handlers
for (const [key, mode] of Object.entries(buttons)) {
    const modeBtn = document.getElementById('btn_' + key);
    if (!modeBtn) continue;
    modeBtn.addEventListener('click', () => {
        if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({
                action: 'toggle_mode',
                mode: mode
            }));
        }
    });
}

// Slider handlers
document.getElementById('slider_threshold_value').addEventListener('change', (e) => {
    if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({
            action: 'set_param',
            param: 'threshold_value',
            value: parseInt(e.target.value)
        }));
    }
});

document.getElementById('slider_stabilize_strength').addEventListener('change', (e) => {
    if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({
            action: 'set_param',
            param: 'stabilize_strength',
            value: parseFloat(e.target.value) / 100
        }));
    }
});

document.getElementById('slider_isotherm_min').addEventListener('change', (e) => {
    if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({
            action: 'set_param',
            param: 'isotherm_min',
            value: parseInt(e.target.value)
        }));
    }
});

document.getElementById('slider_isotherm_max').addEventListener('change', (e) => {
    if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({
            action: 'set_param',
            param: 'isotherm_max',
            value: parseInt(e.target.value)
        }));
    }
});

const sliderStabSmooth = document.getElementById('slider_stabilize_smooth');
if (sliderStabSmooth) {
    sliderStabSmooth.addEventListener('input', (e) => {
        const lab = document.getElementById('stab_smooth');
        const v = parseInt(e.target.value, 10) / 100;
        if (lab) lab.textContent = v.toFixed(2);
        if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({
                action: 'set_param',
                param: 'stabilize_smooth',
                value: v,
            }));
        }
    });
}

bindParamSlider('slider_heat_seeker_max_boxes', 'heat_seeker_max_boxes', { round: true });
bindParamSlider('slider_heat_seeker_min_brightness', 'heat_seeker_min_brightness', { round: true });
bindParamSlider('slider_optical_flow_threshold', 'optical_flow_threshold', { round: true });

// Palette cycling
document.getElementById('btn_palette_prev').addEventListener('click', () => {
    const newIdx = (currentPaletteIdx - 1 + palettes.length) % palettes.length;
    if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({
            action: 'set_param',
            param: 'palette_idx',
            value: newIdx
        }));
    }
});

document.getElementById('btn_palette_next').addEventListener('click', () => {
    const newIdx = (currentPaletteIdx + 1) % palettes.length;
    if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({
            action: 'set_param',
            param: 'palette_idx',
            value: newIdx
        }));
    }
});

const sliderPanSpeed = document.getElementById('slider_pan_speed');
const sliderTiltSpeed = document.getElementById('slider_tilt_speed');
const sliderPanSpeedModal = document.getElementById('slider_pan_speed_modal');
const sliderTiltSpeedModal = document.getElementById('slider_tilt_speed_modal');

function bindMotorSpeedSlider(slider, pairedId) {
    if (!slider) return;
    slider.addEventListener('input', () => {
        syncMotorSpeedSliders(slider, pairedId);
        updateMotorSpeedLabels();
        sendMotorSpeed();
    });
}

bindMotorSpeedSlider(sliderPanSpeed, 'slider_pan_speed_modal');
bindMotorSpeedSlider(sliderPanSpeedModal, 'slider_pan_speed');
bindMotorSpeedSlider(sliderTiltSpeed, 'slider_tilt_speed_modal');
bindMotorSpeedSlider(sliderTiltSpeedModal, 'slider_tilt_speed');
updateMotorSpeedLabels();

document.querySelectorAll('.video-rotation-slider').forEach((slider) => {
    slider.addEventListener('input', (e) => {
        setVideoRotation(e.target.value);
    });
});

function wireVideoRotationButton(id, handler) {
    const btn = document.getElementById(id);
    if (btn) btn.addEventListener('click', handler);
}
wireVideoRotationButton('btn_rotate_ccw', () => nudgeVideoRotation(-90));
wireVideoRotationButton('btn_rotate_cw', () => nudgeVideoRotation(90));
wireVideoRotationButton('btn_rotate_180', () => nudgeVideoRotation(180));
wireVideoRotationButton('btn_rotate_reset', () => setVideoRotation(0));
wireVideoRotationButton('btn_settings_rotate_ccw', () => nudgeVideoRotation(-90));
wireVideoRotationButton('btn_settings_rotate_cw', () => nudgeVideoRotation(90));
wireVideoRotationButton('btn_settings_rotate_180', () => nudgeVideoRotation(180));
wireVideoRotationButton('btn_settings_rotate_reset', () => setVideoRotation(0));

const videoStreamEl = document.getElementById('videoStream');
if (videoStreamEl) {
    const refreshRotationLayout = () => {
        const slider = document.querySelector('.video-rotation-slider');
        const deg = slider ? Number(slider.value) : loadSavedVideoRotation();
        applyVideoRotation(deg);
    };
    videoStreamEl.addEventListener('load', () => {
        refreshRotationLayout();
        const now = performance.now();
        streamFrameTimes.push(now);
        if (streamFrameTimes.length > 12) streamFrameTimes.shift();
        if (streamFrameTimes.length >= 4) {
            const span = streamFrameTimes[streamFrameTimes.length - 1] - streamFrameTimes[0];
            if (span > 0) {
                measuredStreamHz = Math.round(((streamFrameTimes.length - 1) / span) * 1000);
                updateStatusBadges();
            }
        }
        if (!cameraCaptureDisabled && currentCamera !== null) {
            updateVideoStreamOverlay({ wsOpen: ws && ws.readyState === WebSocket.OPEN, captureDisabled: false, connected: true });
        }
    });
    window.addEventListener('resize', refreshRotationLayout);
}

const btnVideoReconnect = document.getElementById('btn_video_reconnect');
if (btnVideoReconnect) {
    btnVideoReconnect.addEventListener('click', () => {
        fetch('/reconnect', { method: 'POST' })
            .then(() => showToast('Camera reconnect requested', { variant: 'success' }))
            .catch((e) => showToast(e.message || 'Reconnect failed', { variant: 'error' }));
    });
}
initVideoRotationFromServer();

// Motor control
/** Maps logical UI command → resolved command currently running (handles invert mid-press). */
const uiMotorActiveResolved = {};

function resolveUiMotorCommand(command) {
    if ((command === 'motor_left' || command === 'motor_right') && uiInvertPan) {
        return command === 'motor_left' ? 'motor_right' : 'motor_left';
    }
    if ((command === 'motor_up' || command === 'motor_down') && uiInvertTilt) {
        return command === 'motor_up' ? 'motor_down' : 'motor_up';
    }
    return command;
}

function startMotorCommand(command) {
    const resolved = resolveUiMotorCommand(command);
    uiMotorActiveResolved[command] = resolved;
    motorActive[resolved] = true;

    if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({
            action: 'motor_command',
            command: resolved,
            state: 'start'
        }));
    }
}

function stopMotorCommand(command) {
    const resolved = uiMotorActiveResolved[command] || resolveUiMotorCommand(command);
    delete uiMotorActiveResolved[command];
    motorActive[resolved] = false;

    if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({
            action: 'motor_command',
            command: resolved,
            state: 'stop'
        }));
    }
}

function loadUiMotorInvert() {
    try {
        const raw = localStorage.getItem(UI_INVERT_STORAGE_KEY);
        if (!raw) return;
        const saved = JSON.parse(raw);
        uiInvertPan = !!saved.pan;
        uiInvertTilt = !!saved.tilt;
    } catch (_) {
        /* ignore corrupt storage */
    }
}

function saveUiMotorInvert() {
    try {
        localStorage.setItem(UI_INVERT_STORAGE_KEY, JSON.stringify({
            pan: uiInvertPan,
            tilt: uiInvertTilt
        }));
    } catch (_) {
        /* ignore quota / private mode */
    }
}

function syncUiMotorInvertToggles() {
    const panIds = ['toggle_invert_pan', 'toggle_invert_pan_modal'];
    const tiltIds = ['toggle_invert_tilt', 'toggle_invert_tilt_modal'];
    panIds.forEach(id => {
        const el = document.getElementById(id);
        if (el) el.checked = uiInvertPan;
    });
    tiltIds.forEach(id => {
        const el = document.getElementById(id);
        if (el) el.checked = uiInvertTilt;
    });
}

function bindUiMotorInvertToggles() {
    loadUiMotorInvert();
    syncUiMotorInvertToggles();

    const bindPair = (primaryId, modalId, setter) => {
        const primary = document.getElementById(primaryId);
        const modal = document.getElementById(modalId);
        const onChange = (source) => {
            setter(!!source.checked);
            syncUiMotorInvertToggles();
            saveUiMotorInvert();
        };
        if (primary) primary.addEventListener('change', () => onChange(primary));
        if (modal) modal.addEventListener('change', () => onChange(modal));
    };

    bindPair('toggle_invert_pan', 'toggle_invert_pan_modal', (v) => { uiInvertPan = v; });
    bindPair('toggle_invert_tilt', 'toggle_invert_tilt_modal', (v) => { uiInvertTilt = v; });
}

function loadVideoTouchPadEnabled() {
    try {
        const raw = localStorage.getItem(VIDEO_TOUCH_PAD_ENABLED_KEY);
        if (raw === 'false') return false;
        if (raw === 'true') return true;
    } catch (_) {
        /* ignore */
    }
    return true;
}

function saveVideoTouchPadEnabled(enabled) {
    try {
        localStorage.setItem(VIDEO_TOUCH_PAD_ENABLED_KEY, enabled ? 'true' : 'false');
    } catch (_) {
        /* ignore */
    }
}

function stopVideoTouchZoneMotors() {
    VIDEO_TOUCH_ZONE_COMMANDS.forEach((command) => stopMotorCommand(command));
}

function syncVideoTouchPadToggles(enabled = loadVideoTouchPadEnabled()) {
    ['toggle_video_touch', 'toggle_video_touch_modal'].forEach((id) => {
        const el = document.getElementById(id);
        if (el) el.checked = enabled;
    });
}

function setVideoTouchPadEnabled(enabled, { persist = true } = {}) {
    const on = !!enabled;
    document.documentElement.classList.toggle('video-touch-pad-disabled', !on);
    if (!on) {
        stopVideoTouchZoneMotors();
    }
    syncVideoTouchPadToggles(on);
    if (persist) {
        saveVideoTouchPadEnabled(on);
    }
}

function initVideoTouchPadControls() {
    setVideoTouchPadEnabled(loadVideoTouchPadEnabled(), { persist: false });

    const bindPair = (primaryId, modalId) => {
        const primary = document.getElementById(primaryId);
        const modal = document.getElementById(modalId);
        const onChange = (source) => {
            setVideoTouchPadEnabled(!!source.checked);
        };
        if (primary) primary.addEventListener('change', () => onChange(primary));
        if (modal) modal.addEventListener('change', () => onChange(modal));
    };

    bindPair('toggle_video_touch', 'toggle_video_touch_modal');
}

function bindMotorControl(el, command) {
    if (!el) return;

    const start = () => startMotorCommand(command);
    const stop = () => stopMotorCommand(command);

    el.addEventListener('mousedown', start);
    el.addEventListener('mouseup', stop);
    el.addEventListener('mouseleave', stop);
    el.addEventListener('touchstart', (e) => {
        e.preventDefault();
        start();
    });
    el.addEventListener('touchend', (e) => {
        e.preventDefault();
        stop();
    });
    el.addEventListener('touchcancel', (e) => {
        e.preventDefault();
        stop();
    });
}

const motorCommands = {
    'btn_motor_up': 'motor_up',
    'btn_motor_down': 'motor_down',
    'btn_motor_left': 'motor_left',
    'btn_motor_right': 'motor_right',
};

for (const [btnId, command] of Object.entries(motorCommands)) {
    bindMotorControl(document.getElementById(btnId), command);
}

document.querySelectorAll('.touch-zone[data-motor]').forEach(el => {
    bindMotorControl(el, el.dataset.motor);
});

document.querySelectorAll('.touch-zone-home[data-action="motor_home"]').forEach(el => {
    const goHome = (e) => {
        e.preventDefault();
        goPanTiltHome();
    };
    el.addEventListener('click', goHome);
});

function bindZeroHomeButtons(zeroId, homeId) {
    const zeroBtn = document.getElementById(zeroId);
    if (zeroBtn) {
        zeroBtn.addEventListener('click', (e) => {
            e.preventDefault();
            zeroPanTiltOrigin();
        });
    }
    const homeBtn = document.getElementById(homeId);
    if (homeBtn) {
        homeBtn.addEventListener('click', (e) => {
            e.preventDefault();
            goPanTiltHome();
        });
    }
}

bindZeroHomeButtons('btn_motor_zero', 'btn_motor_home');
bindZeroHomeButtons('btn_motor_zero_modal', 'btn_motor_home_modal');
bindUiMotorInvertToggles();
initVideoTouchPadControls();

// Keyboard shortcuts
const keyPressState = {};

document.addEventListener('keydown', (e) => {
    if (shouldIgnoreKeyboardShortcut(e)) return;
    const key = e.key.toLowerCase();

    if ((key === '=' || key === '+') && ws && ws.readyState === WebSocket.OPEN) {
        const cur = state.threshold_value !== undefined ? state.threshold_value : 127;
        ws.send(JSON.stringify({ action: 'set_param', param: 'threshold_value', value: Math.min(255, cur + 5) }));
        e.preventDefault();
        return;
    }
    if (key === '-' && ws && ws.readyState === WebSocket.OPEN) {
        const cur = state.threshold_value !== undefined ? state.threshold_value : 127;
        ws.send(JSON.stringify({ action: 'set_param', param: 'threshold_value', value: Math.max(0, cur - 5) }));
        e.preventDefault();
        return;
    }

    if (buttons[key] && ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({
            action: 'toggle_mode',
            mode: buttons[key]
        }));
    }

    if (key === '[' && ws && ws.readyState === WebSocket.OPEN) {
        const newIdx = (currentPaletteIdx - 1 + palettes.length) % palettes.length;
        ws.send(JSON.stringify({
            action: 'set_param',
            param: 'palette_idx',
            value: newIdx
        }));
        e.preventDefault();
    }
    if (key === ']' && ws && ws.readyState === WebSocket.OPEN) {
        const newIdx = (currentPaletteIdx + 1) % palettes.length;
        ws.send(JSON.stringify({
            action: 'set_param',
            param: 'palette_idx',
            value: newIdx
        }));
        e.preventDefault();
    }

    if ((key === 'arrowup' || key === 'arrowdown' || key === 'arrowleft' || key === 'arrowright') && ws && ws.readyState === WebSocket.OPEN) {
        const motorMap = {
            'arrowup': 'motor_up',
            'arrowdown': 'motor_down',
            'arrowleft': 'motor_left',
            'arrowright': 'motor_right'
        };

        if (!keyPressState[key]) {
            keyPressState[key] = true;
            startMotorCommand(motorMap[key]);
        }
        e.preventDefault();
    }
});

document.addEventListener('keyup', (e) => {
    const key = e.key.toLowerCase();

    if ((key === 'arrowup' || key === 'arrowdown' || key === 'arrowleft' || key === 'arrowright') && ws && ws.readyState === WebSocket.OPEN) {
        const motorMap = {
            'arrowup': 'motor_up',
            'arrowdown': 'motor_down',
            'arrowleft': 'motor_left',
            'arrowright': 'motor_right'
        };

        keyPressState[key] = false;
        stopMotorCommand(motorMap[key]);
        e.preventDefault();
    }

    if ((key === '?' || e.key === '?') || (e.shiftKey && key === '/')) {
        const isOpen = helpOverlay.classList.contains('active');
        if (isOpen) {
            closeHelp();
        } else {
            openHelp();
        }
        e.preventDefault();
    }
});

function updateCameraStatus(data) {
    if (!data) return;
    if (typeof data.capture_disabled === 'boolean') {
        cameraCaptureDisabled = data.capture_disabled;
    }
    if (typeof data.connected === 'boolean' && data.camera_id !== undefined) {
        currentCamera = data.connected ? data.camera_id : currentCamera;
    }
    updateCameraCaptureSettingsUI();
    updateStatusBadges();
    updateVideoStreamOverlay({
        wsOpen: ws && ws.readyState === WebSocket.OPEN,
        captureDisabled: cameraCaptureDisabled,
        connected: data.connected,
    });
}

function updateCameraCaptureSettingsUI() {
    const toggle = document.getElementById('toggle_camera_capture');
    const label = document.getElementById('cameraCaptureToggleLabel');
    const hint = document.getElementById('cameraCaptureToggleHint');
    const reconnectBtn = document.getElementById('btn_reconnect_settings');
    if (!toggle) return;

    const enabled = !cameraCaptureDisabled;
    toggle.checked = enabled;
    toggle.disabled = cameraCaptureToggleBusy;

    if (label) {
        if (cameraCaptureToggleBusy) {
            label.textContent = enabled ? 'Turning off…' : 'Turning on…';
        } else if (cameraCaptureDisabled) {
            label.textContent = 'Camera capture off';
        } else {
            label.textContent = 'Camera capture on';
        }
    }
    if (hint) {
        if (cameraCaptureDisabled) {
            hint.textContent =
                'UVC device is released. Enable capture to stream video and run motion alerts.';
        } else {
            hint.textContent =
                'When off, motion alerts cannot see new frames until capture is enabled again.';
        }
    }
    if (reconnectBtn) {
        reconnectBtn.disabled = cameraCaptureDisabled || cameraCaptureToggleBusy;
    }
}

function setCameraCaptureEnabled(enabled) {
    if (cameraCaptureToggleBusy) return;
    cameraCaptureToggleBusy = true;
    updateCameraCaptureSettingsUI();
    fetch('/camera/capture-disabled', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ disabled: !enabled }),
    })
        .then((r) => {
            if (!r.ok) throw new Error(`HTTP ${r.status}`);
            return r.json();
        })
        .then((data) => updateCameraStatus(data))
        .catch((e) => {
            console.error('Camera capture toggle error:', e);
            updateCameraCaptureSettingsUI();
        })
        .finally(() => {
            cameraCaptureToggleBusy = false;
            updateCameraCaptureSettingsUI();
        });
}

// Settings modal
const settingsOverlay = document.getElementById('settingsOverlay');
const settingsBtn = document.getElementById('btn_settings');
const closeSettingsBtn = document.getElementById('closeSettingsBtn');

function applyWifiStatus(data) {
    wifiStatus = Object.assign({}, wifiStatus, data || {});
    updateWifiBadge();
    updateWifiSettingsUI();
}

function updateWifiBadge() {
    const badge = document.getElementById('badge_wifi');
    const dot = document.getElementById('badge_wifi_dot');
    const text = document.getElementById('badge_wifi_text');
    if (!badge || !dot || !text) return;

    badge.classList.remove('badge-wifi-ap', 'badge-wifi-client', 'badge-wifi-unknown');
    if (wifiStatus.powering_off) {
        badge.classList.add('badge-wifi-unknown');
        dot.classList.remove('active');
        text.textContent = '…';
        badge.title = 'WiFi shutting down — click for tips';
        return;
    }
    if (wifiStatus.switching) {
        badge.classList.add('badge-wifi-unknown');
        dot.classList.remove('active');
        text.textContent = '…';
        badge.title = 'WiFi switching — click for tips';
        return;
    }

    if (wifiStatus.mode === 'ap') {
        badge.classList.add('badge-wifi-ap');
        dot.classList.add('active');
        text.textContent = 'AP';
        badge.title = `WiFi AP · ${wifiStatus.ap_ssid || 'cookie-finder'} — click for tips`;
        return;
    }

    if (wifiStatus.mode === 'client') {
        badge.classList.add('badge-wifi-client');
        dot.classList.add('active');
        text.textContent = wifiStatus.ssid ? wifiStatus.ssid : 'Client';
        badge.title = wifiStatus.ssid
            ? `WiFi client · ${wifiStatus.ssid} — click for tips`
            : 'WiFi client — click for tips';
        return;
    }

    badge.classList.add('badge-wifi-unknown');
    dot.classList.remove('active');
    text.textContent = wifiStatus.supported === false ? 'N/A' : '—';
    badge.title = 'WiFi mode — click for tips';
}

function updateWifiSettingsUI() {
    const summary = document.getElementById('wifiModeSummary');
    const toggleBtn = document.getElementById('btn_wifi_toggle');
    const hint = document.getElementById('wifiModeHint');
    if (!summary || !toggleBtn) return;

    if (wifiStatus.supported === false) {
        summary.textContent = wifiStatus.reason || 'WiFi AP mode is not available on this device.';
        toggleBtn.disabled = true;
        toggleBtn.textContent = 'AP Mode Unavailable';
        if (hint) hint.textContent = 'Requires Orange Pi Linux with sudo access for scripts/wifi-mode.sh.';
        return;
    }

    if (wifiStatus.powering_off) {
        summary.textContent = 'The Orange Pi is shutting down. Watch the WiFi LED (slow → fast → slow).';
        toggleBtn.disabled = true;
        toggleBtn.textContent = 'Shutting down…';
        const shutdownBtn = document.getElementById('btn_poweroff_settings');
        if (shutdownBtn) shutdownBtn.disabled = true;
        return;
    }

    if (wifiStatus.switching) {
        const pending = wifiStatus.pending_mode || 'new';
        summary.textContent = `Switching to ${pending} mode… You may lose this connection shortly.`;
        toggleBtn.disabled = true;
        toggleBtn.textContent = 'Switching…';
        return;
    }

    if (wifiStatus.mode === 'ap') {
        summary.textContent = `Currently hosting access point “${wifiStatus.ap_ssid || 'cookie-finder'}” (${wifiStatus.ap_gateway || '192.168.12.1'}).`;
        toggleBtn.disabled = false;
        toggleBtn.textContent = 'Switch to Client Mode';
        if (hint) {
            hint.innerHTML = `Open network (no password) · <strong>${wifiStatus.ap_url || 'http://192.168.12.1/'}</strong>`;
        }
        return;
    }

    if (wifiStatus.mode === 'client') {
        const ssid = wifiStatus.ssid ? `“${wifiStatus.ssid}”` : 'a saved WiFi network';
        summary.textContent = `Currently connected as a WiFi client to ${ssid}.`;
        toggleBtn.disabled = false;
        toggleBtn.textContent = 'Switch to AP Mode (cookie-finder)';
        if (hint) {
            hint.innerHTML = `AP network name: <strong>${wifiStatus.ap_ssid || 'cookie-finder'}</strong>`;
        }
        return;
    }

    summary.textContent = 'WiFi mode could not be determined.';
    toggleBtn.disabled = false;
    toggleBtn.textContent = 'Try Switch to AP Mode';
}

function refreshWifiStatus() {
    fetch('/wifi/status')
        .then((r) => r.json())
        .then((data) => applyWifiStatus(data))
        .catch((e) => console.error('WiFi status error:', e));
}

function openWifiConfirm(targetMode, instructions) {
    wifiTargetMode = targetMode;
    const overlay = document.getElementById('wifiConfirmOverlay');
    const title = document.getElementById('wifiConfirmTitle');
    const summary = document.getElementById('wifiConfirmSummary');
    const steps = document.getElementById('wifiConfirmSteps');
    const creds = document.getElementById('wifiConfirmCreds');
    const confirmBtn = document.getElementById('btn_wifi_confirm');
    if (!overlay || !title || !summary || !steps || !confirmBtn) return;

    title.textContent = instructions.title || 'Switch WiFi Mode?';
    summary.textContent = instructions.summary || '';
    steps.innerHTML = '';
    (instructions.steps || []).forEach((step) => {
        const li = document.createElement('li');
        li.textContent = step;
        steps.appendChild(li);
    });

    if (creds) {
        if (targetMode === 'ap') {
            creds.hidden = false;
            const passRow = instructions.open_network || !instructions.passphrase
                ? `<div><span>Security</span><strong>Open (no password)</strong></div>`
                : `<div><span>Password</span><strong>${instructions.passphrase}</strong></div>`;
            creds.innerHTML = `
                <div><span>Network</span><strong>${instructions.ssid || 'cookie-finder'}</strong></div>
                ${passRow}
                <div><span>URL</span><strong>${instructions.url || 'http://192.168.12.1/'}</strong></div>
            `;
        } else {
            creds.hidden = true;
            creds.innerHTML = '';
        }
    }

    confirmBtn.disabled = false;
    confirmBtn.textContent = targetMode === 'ap' ? 'Switch to AP Mode' : 'Switch to Client Mode';
    overlay.classList.add('active');
}

function closeWifiConfirm() {
    const overlay = document.getElementById('wifiConfirmOverlay');
    if (overlay) overlay.classList.remove('active');
    wifiTargetMode = null;
}

function requestWifiModeSwitch() {
    if (!wifiStatus.supported) return;
    const target = wifiStatus.mode === 'ap' ? 'client' : 'ap';
    fetch(`/wifi/instructions/${target}`)
        .then((r) => r.json())
        .then((instructions) => {
            if (instructions.error) {
                showToast(instructions.error, { variant: 'error' });
                return;
            }
            openWifiConfirm(target, instructions);
        })
        .catch((e) => {
            console.error('WiFi instructions error:', e);
            showToast('Could not load WiFi switch instructions.', { variant: 'error' });
        });
}

function confirmWifiModeSwitch() {
    if (!wifiTargetMode) return;
    const confirmBtn = document.getElementById('btn_wifi_confirm');
    const cancelBtn = document.getElementById('btn_wifi_cancel');
    if (confirmBtn) {
        confirmBtn.disabled = true;
        confirmBtn.textContent = 'Switching…';
    }
    if (cancelBtn) cancelBtn.disabled = true;

    fetch(`/wifi/mode/${wifiTargetMode}`, { method: 'POST' })
        .then((r) => r.json())
        .then((data) => {
            if (data.wifi) applyWifiStatus(data.wifi);
            if (data.status === 'error' || data.status === 'busy') {
                showToast(data.message || 'WiFi switch failed', { variant: 'error' });
                if (confirmBtn) {
                    confirmBtn.disabled = false;
                    confirmBtn.textContent = 'Switch Mode';
                }
                if (cancelBtn) cancelBtn.disabled = false;
                return;
            }

            const summary = document.getElementById('wifiConfirmSummary');
            if (summary) {
                summary.textContent = (data.message || 'Switch started.') +
                    ' Keep these instructions handy — this page will disconnect when the radio changes.';
            }
            if (confirmBtn) confirmBtn.textContent = 'Switch started';
            if (cancelBtn) {
                cancelBtn.disabled = false;
                cancelBtn.textContent = 'Close';
            }
        })
        .catch((e) => {
            console.error('WiFi switch error:', e);
            // Likely disconnected mid-switch; leave instructions visible
            const summary = document.getElementById('wifiConfirmSummary');
            if (summary) {
                summary.textContent = 'Connection lost while switching. Follow the steps above to reconnect.';
            }
            if (cancelBtn) {
                cancelBtn.disabled = false;
                cancelBtn.textContent = 'Close';
            }
        });
}

function openSettings() {
    settingsOverlay.classList.add('active');
    initSettingsTabs();
    syncAccentSwatches();
    refreshWifiStatus();
    refreshSoftwareStatus();
    updateCameraCaptureSettingsUI();
}

function closeSettings() {
    settingsOverlay.classList.remove('active');
}

if (settingsBtn) settingsBtn.addEventListener('click', openSettings);
if (closeSettingsBtn) closeSettingsBtn.addEventListener('click', closeSettings);

const headerOverflowBtn = document.getElementById('btn_header_overflow');
const headerOverflowMenu = document.getElementById('headerOverflowMenu');
if (headerOverflowBtn && headerOverflowMenu) {
    headerOverflowBtn.addEventListener('click', () => {
        const open = headerOverflowMenu.hidden;
        headerOverflowMenu.hidden = !open;
        headerOverflowBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
    });
    document.addEventListener('click', (e) => {
        if (headerOverflowMenu.hidden) return;
        if (!headerOverflowMenu.contains(e.target) && e.target !== headerOverflowBtn) {
            headerOverflowMenu.hidden = true;
            headerOverflowBtn.setAttribute('aria-expanded', 'false');
        }
    });
}

if (settingsOverlay) {
    settingsOverlay.addEventListener('click', (e) => {
        if (e.target === settingsOverlay) {
            closeSettings();
        }
    });
}

// Connect / QR modal
const connectOverlay = document.getElementById('connectOverlay');
const connectBtn = document.getElementById('btn_connect');
const closeConnectBtn = document.getElementById('closeConnectBtn');

function renderConnectQr(url) {
    const holder = document.getElementById('connectQr');
    if (!holder) return;
    holder.innerHTML = '';
    if (!url || typeof qrcode !== 'function') {
        holder.textContent = 'QR unavailable';
        return;
    }
    try {
        const qr = qrcode(0, 'M');
        qr.addData(url);
        qr.make();
        holder.innerHTML = qr.createSvgTag(4, 0);
        holder.setAttribute('title', url);
    } catch (err) {
        console.error('QR render error:', err);
        holder.textContent = 'QR unavailable';
    }
}

function applyConnectInfo(data) {
    const ipEl = document.getElementById('connectIp');
    const mdnsEl = document.getElementById('connectMdns');
    const cfEl = document.getElementById('connectCloudflare');
    const hintEl = document.getElementById('connectHint');
    const url = (data && data.url) || window.location.origin + '/';
    const ip = data && data.ip;
    const mdnsUrl = (data && data.mdns_url) || 'http://cookie-finder.local/';
    const cfUrl = data && data.cloudflare_url;
    const cfRunning = !!(data && data.cloudflare_running);

    if (ipEl) {
        if (ip) {
            const ipUrl = `http://${ip}/`;
            ipEl.textContent = ipUrl;
            if (ipEl.tagName === 'A') ipEl.href = ipUrl;
        } else {
            ipEl.textContent = 'Not available';
            if (ipEl.tagName === 'A') ipEl.removeAttribute('href');
        }
    }
    if (mdnsEl) {
        mdnsEl.textContent = mdnsUrl;
        if (mdnsEl.tagName === 'A') mdnsEl.href = mdnsUrl;
    }
    if (cfEl) {
        if (cfUrl) {
            cfEl.textContent = cfUrl;
            if (cfEl.tagName === 'A') cfEl.href = cfUrl;
        } else if (cfRunning) {
            cfEl.textContent = 'Waiting for trycloudflare.com…';
            if (cfEl.tagName === 'A') cfEl.removeAttribute('href');
        } else {
            cfEl.textContent = 'Not running';
            if (cfEl.tagName === 'A') cfEl.removeAttribute('href');
        }
    }
    if (hintEl) {
        if (data && data.wifi_mode === 'ap') {
            hintEl.textContent = 'Access-point mode — connect to the cookie-finder WiFi, then scan.';
        } else if (data && data.addresses && data.addresses.length > 1) {
            const extras = data.addresses
                .filter((a) => a.ip !== ip)
                .map((a) => `${a.interface}: ${a.ip}`)
                .join(' · ');
            hintEl.textContent = extras ? `Also: ${extras}` : '';
        } else {
            hintEl.textContent = '';
        }
    }
    renderConnectQr(url);
}

function fetchConnectInfo() {
    return fetch('/network/info').then((r) => r.json());
}

function openConnect() {
    if (!connectOverlay) return;
    connectOverlay.classList.add('active');
    const ipEl = document.getElementById('connectIp');
    if (ipEl) ipEl.textContent = 'Loading…';
    fetchConnectInfo()
        .then((data) => {
            applyConnectInfo(data);
            // Quick tunnel hostname can lag a few seconds after start — poll briefly.
            if (data && data.cloudflare_running && !data.cloudflare_url) {
                let tries = 0;
                const poll = () => {
                    if (!connectOverlay || !connectOverlay.classList.contains('active')) return;
                    tries += 1;
                    fetchConnectInfo()
                        .then((next) => {
                            applyConnectInfo(next);
                            if (next.cloudflare_url || tries >= 12) return;
                            setTimeout(poll, 1000);
                        })
                        .catch(() => {});
                };
                setTimeout(poll, 1000);
            }
        })
        .catch((e) => {
            console.error('Network info error:', e);
            applyConnectInfo({
                url: window.location.origin + '/',
                ip: null,
                mdns_url: 'http://cookie-finder.local/',
                cloudflare_running: false,
                cloudflare_url: null,
            });
        });
}

function closeConnect() {
    if (connectOverlay) connectOverlay.classList.remove('active');
}

if (connectBtn) connectBtn.addEventListener('click', openConnect);
if (closeConnectBtn) closeConnectBtn.addEventListener('click', closeConnect);
if (connectOverlay) {
    connectOverlay.addEventListener('click', (e) => {
        if (e.target === connectOverlay) closeConnect();
    });
}

const btnSettingsOverflow = document.getElementById('btn_settings_overflow');
if (btnSettingsOverflow) btnSettingsOverflow.addEventListener('click', openSettings);
const btnConnectOverflow = document.getElementById('btn_connect_overflow');
if (btnConnectOverflow && connectBtn) btnConnectOverflow.addEventListener('click', () => connectBtn.click());
const btnHelpOverflow = document.getElementById('btn_help_overflow');
const helpBtnMain = document.getElementById('btn_help');
if (btnHelpOverflow && helpBtnMain) btnHelpOverflow.addEventListener('click', () => helpBtnMain.click());

// Motor control modal
const motorOverlay = document.getElementById('motorOverlay');
const motorBtn = document.getElementById('btn_motor');
const closeMotorBtn = document.getElementById('closeMotorBtn');

function openMotor() {
    if (motorOverlay) motorOverlay.classList.add('active');
}

function closeMotor() {
    if (motorOverlay) motorOverlay.classList.remove('active');
}

if (motorBtn) motorBtn.addEventListener('click', openMotor);
if (closeMotorBtn) closeMotorBtn.addEventListener('click', closeMotor);
if (motorOverlay) {
    motorOverlay.addEventListener('click', (e) => {
        if (e.target === motorOverlay) {
            closeMotor();
        }
    });
}

const wifiToggleBtn = document.getElementById('btn_wifi_toggle');
if (wifiToggleBtn) {
    wifiToggleBtn.addEventListener('click', requestWifiModeSwitch);
}

const cloudflareToggle = document.getElementById('toggle_cloudflare_tunnel');
if (cloudflareToggle) {
    cloudflareToggle.addEventListener('change', () => {
        setCloudflareTunnelEnabled(!!cloudflareToggle.checked);
    });
}

const cameraCaptureToggle = document.getElementById('toggle_camera_capture');
if (cameraCaptureToggle) {
    cameraCaptureToggle.addEventListener('change', () => {
        setCameraCaptureEnabled(!!cameraCaptureToggle.checked);
    });
}

const motionAlertsToggle = document.getElementById('toggle_motion_alerts');
if (motionAlertsToggle) {
    motionAlertsToggle.addEventListener('change', () => {
        setMotionAlertsArmed(!!motionAlertsToggle.checked);
    });
}
const motionBurstToggle = document.getElementById('toggle_motion_burst_recording');
if (motionBurstToggle) {
    motionBurstToggle.addEventListener('change', () => {
        setMotionBurstRecording(!!motionBurstToggle.checked);
    });
}

const sliderMotionSnapshotQuota = document.getElementById('slider_motion_snapshot_quota');
if (sliderMotionSnapshotQuota) {
    sliderMotionSnapshotQuota.addEventListener('input', (e) => {
        const label = document.getElementById('val_motion_snapshot_quota_mb');
        if (label) label.textContent = String(e.target.value);
    });
    sliderMotionSnapshotQuota.addEventListener('change', (e) => {
        setMotionSnapshotQuotaMb(Number(e.target.value));
    });
}
const btnViewMotionSnapshots = document.getElementById('btn_view_motion_snapshots');
if (btnViewMotionSnapshots) {
    btnViewMotionSnapshots.addEventListener('click', openMotionSnapshotsModal);
}
const closeMotionSnapshotsBtn = document.getElementById('closeMotionSnapshotsBtn');
if (closeMotionSnapshotsBtn) {
    closeMotionSnapshotsBtn.addEventListener('click', closeMotionSnapshotsModal);
}
if (motionSnapshotsOverlay) {
    motionSnapshotsOverlay.addEventListener('click', (e) => {
        if (e.target === motionSnapshotsOverlay) closeMotionSnapshotsModal();
    });
}
const btnMotionSnapshotsRefresh = document.getElementById('btn_motion_snapshots_refresh');
if (btnMotionSnapshotsRefresh) {
    btnMotionSnapshotsRefresh.addEventListener('click', refreshMotionSnapshotsGallery);
}
const btnMotionSnapshotsClear = document.getElementById('btn_motion_snapshots_clear');
if (btnMotionSnapshotsClear) {
    btnMotionSnapshotsClear.addEventListener('click', clearAllMotionSnapshots);
}
const btnMotionSnapshotsPanelRefresh = document.getElementById('btn_motion_snapshots_panel_refresh');
if (btnMotionSnapshotsPanelRefresh) {
    btnMotionSnapshotsPanelRefresh.addEventListener('click', refreshMotionSnapshotsGallery);
}
const btnMotionSnapshotsPanelClear = document.getElementById('btn_motion_snapshots_panel_clear');
if (btnMotionSnapshotsPanelClear) {
    btnMotionSnapshotsPanelClear.addEventListener('click', clearAllMotionSnapshots);
}
const closeMotionLightboxBtn = document.getElementById('closeMotionLightboxBtn');
if (closeMotionLightboxBtn) closeMotionLightboxBtn.addEventListener('click', closeMotionLightbox);
if (motionSnapshotLightbox) {
    motionSnapshotLightbox.addEventListener('click', (e) => {
        if (e.target === motionSnapshotLightbox) closeMotionLightbox();
    });
}
window.addEventListener('resize', () => {
    if (motionSnapshotLightbox && motionSnapshotLightbox.classList.contains('active')) {
        layoutMotionLightboxImage();
    }
    if (motionBurstReviewOverlay && motionBurstReviewOverlay.classList.contains('active')) {
        layoutMotionLightboxImage();
    }
});
const closeMotionBurstReviewBtn = document.getElementById('closeMotionBurstReviewBtn');
if (closeMotionBurstReviewBtn) {
    closeMotionBurstReviewBtn.addEventListener('click', closeMotionBurstReview);
}
if (motionBurstReviewOverlay) {
    motionBurstReviewOverlay.addEventListener('click', (e) => {
        if (e.target === motionBurstReviewOverlay) closeMotionBurstReview();
    });
}
const btnBurstFramePrev = document.getElementById('btn_burst_frame_prev');
if (btnBurstFramePrev) {
    btnBurstFramePrev.addEventListener('click', () => stepMotionBurstFrame(-1));
}
const btnBurstFrameNext = document.getElementById('btn_burst_frame_next');
if (btnBurstFrameNext) {
    btnBurstFrameNext.addEventListener('click', () => stepMotionBurstFrame(1));
}
const btnBurstFramePlay = document.getElementById('btn_burst_frame_play');
if (btnBurstFramePlay) {
    btnBurstFramePlay.addEventListener('click', toggleMotionBurstPlayback);
}
const btnBurstShowVideo = document.getElementById('btn_burst_show_video');
if (btnBurstShowVideo) {
    btnBurstShowVideo.addEventListener('click', toggleMotionBurstMovieView);
}
const btnMotionBurstDelete = document.getElementById('btn_motion_burst_delete');
if (btnMotionBurstDelete) {
    btnMotionBurstDelete.addEventListener('click', () => {
        if (motionBurstReviewId) deleteMotionSnapshot(motionBurstReviewId);
    });
}
const btnMotionLightboxDelete = document.getElementById('btn_motion_lightbox_delete');
if (btnMotionLightboxDelete) {
    btnMotionLightboxDelete.addEventListener('click', () => {
        if (motionLightboxName) deleteMotionSnapshot(motionLightboxName);
    });
}

const wifiConfirmOverlay = document.getElementById('wifiConfirmOverlay');
const closeWifiConfirmBtn = document.getElementById('closeWifiConfirmBtn');
const wifiCancelBtn = document.getElementById('btn_wifi_cancel');
const wifiConfirmBtn = document.getElementById('btn_wifi_confirm');
if (closeWifiConfirmBtn) closeWifiConfirmBtn.addEventListener('click', closeWifiConfirm);
if (wifiCancelBtn) wifiCancelBtn.addEventListener('click', closeWifiConfirm);
if (wifiConfirmBtn) wifiConfirmBtn.addEventListener('click', confirmWifiModeSwitch);
if (wifiConfirmOverlay) {
    wifiConfirmOverlay.addEventListener('click', (e) => {
        if (e.target === wifiConfirmOverlay) closeWifiConfirm();
    });
}

refreshWifiStatus();
setInterval(refreshWifiStatus, 5000);

refreshRustStatus();
setInterval(refreshRustStatus, 5000);

refreshCloudflareStatus();
setInterval(refreshCloudflareStatus, 5000);

refreshMotionAlertsStatus();
setInterval(refreshMotionAlertsStatus, 5000);

try {
    const motionViewParam = new URLSearchParams(window.location.search).get('view');
    if (motionViewParam === 'motion-snapshots') {
        setPanelSnapshotsVisible(true);
        openMotionSnapshotsModal();
    }
} catch (_) {
    /* ignore */
}

syncMotionSnapshotsPolling();

// Help modal
const helpOverlay = document.getElementById('helpOverlay');
const helpBtn = document.getElementById('btn_help');
const closeHelpBtn = document.getElementById('closeHelpBtn');

function openHelp() {
    helpOverlay.classList.add('active');
}

function closeHelp() {
    helpOverlay.classList.remove('active');
}

helpBtn.addEventListener('click', openHelp);
closeHelpBtn.addEventListener('click', closeHelp);

helpOverlay.addEventListener('click', (e) => {
    if (e.target === helpOverlay) {
        closeHelp();
    }
});

// Badge troubleshooting tips
const badgeTipsOverlay = document.getElementById('badgeTipsOverlay');
const closeBadgeTipsBtn = document.getElementById('closeBadgeTipsBtn');
const badgeTipsTitle = document.getElementById('badgeTipsTitle');
const badgeTipsSummary = document.getElementById('badgeTipsSummary');
const badgeTipsBody = document.getElementById('badgeTipsBody');
const badgeTipsFooter = document.getElementById('badgeTipsFooter');

function tipList(items) {
    return `<ul class="badge-tips-list">${items.map(item => `<li>${item}</li>`).join('')}</ul>`;
}

function openInfoTips({ title, summary, body, footer }) {
    if (!badgeTipsOverlay) return;
    if (badgeTipsTitle) badgeTipsTitle.textContent = title;
    if (badgeTipsSummary) badgeTipsSummary.innerHTML = summary;
    if (badgeTipsBody) badgeTipsBody.innerHTML = body;
    if (badgeTipsFooter) {
        badgeTipsFooter.textContent = footer
            || 'Tip: click any header badge for context-specific help.';
    }
    badgeTipsOverlay.classList.add('active');
}

function buildShortcutTipContent(kind) {
    const tips = {
        heat_seeker: {
            title: 'Heat Seeker (H)',
            summary: 'Highlights the top-N brightest pixel clusters with green bounding boxes — ideal for people, engines, and other point heat sources.',
            body: tipList([
                'Only one exclusive detection mode is active at a time; press <strong>H</strong> again (or the UI button) to turn it off.',
                'Adjust max box count and min brightness from the controls panel while this mode is on.',
                'Stacks with enhancements like Denoise, Normalize, Enhance, Stabilize, and Upscale.',
            ]),
        },
        heat_cluster: {
            title: 'Heat Cluster (C)',
            summary: 'Finds the largest connected heat regions and labels them by area with yellow bounding boxes.',
            body: tipList([
                'Uses morphological close operations to group nearby hot pixels into solid regions.',
                'Best when you care about large thermal objects rather than the single hottest spot.',
                'Exclusive mode — toggling another detection mode replaces this one.',
            ]),
        },
        motion: {
            title: 'Motion Detection (M)',
            summary: 'Frame-differencing motion detector that draws blue boxes around pixels that changed between consecutive frames.',
            body: tipList([
                'Useful for security / surveillance style alerts on moving heat.',
                'Static hot objects fade out once they stop changing between frames.',
                'Exclusive mode; combine with enhancements for cleaner motion masks.',
            ]),
        },
        palette: {
            title: 'Palette / Thermal Colors (P)',
            summary: 'Applies a false-color thermal map to the grayscale camera feed so temperature differences are easier to read.',
            body: tipList([
                'Available maps include Ironbow, Rainbow, Lava, Ocean, Magma, WhiteHot, and BlackHot.',
                'Use <strong>[</strong> / <strong>]</strong> (or the palette controls) to step through maps while palette mode is active.',
                'Exclusive mode — turn on when you want colorized thermal instead of raw grayscale overlays alone.',
            ]),
        },
        threshold: {
            title: 'Threshold Mode (T)',
            summary: 'Creates a binary mask of pixels brighter than a chosen threshold so you can isolate a temperature band.',
            body: tipList([
                'Default threshold is 127 (0–255 brightness). Raise or lower it from the UI / <code>=</code> and <code>-</code> keys in standalone mode.',
                'Handy for ignoring cooler background and focusing on “hot enough” regions.',
                'Exclusive detection mode.',
            ]),
        },
        yolo: {
            title: 'YOLO AI Detection (Y)',
            summary: 'Runs YOLOv8n object detection (people, animals, common objects) on the thermal stream and draws persistent bounding boxes.',
            body: tipList([
                'Loaded lazily on first use — requires the YOLO extra: <code>make on-the-pi-install-yolo</code>.',
                'Runs on CPU at <code>imgsz=320</code> for Orange Pi performance.',
                'Boxes persist across frames for smoother feedback; exclusive mode.',
            ]),
        },
        optical_flow: {
            title: 'Optical Flow (F)',
            summary: 'Visualizes heat movement and velocity with Farneback dense optical flow.',
            body: tipList([
                'Output is an HSV map: hue = direction, saturation/value = magnitude of change.',
                'Shows how thermal patterns move between frames, not just where heat is brightest.',
                'Exclusive mode; pairs well with Denoise if the flow looks noisy.',
            ]),
        },
        isotherm: {
            title: 'Isotherm Mode (I)',
            summary: 'Highlights pixels inside a chosen brightness range (red or black) while leaving everything else grayscale.',
            body: tipList([
                'Use the isotherm min/max controls in the parameters panel to target a specific heat band.',
                'Perfect for locking onto one signature (e.g. cookie / person temperature) amid clutter.',
                'Exclusive mode; toggle mask color in standalone with <strong>B</strong>.',
            ]),
        },
        denoise: {
            title: 'Denoise (D)',
            summary: 'Temporal frame averaging that smooths sensor noise while keeping heat structure.',
            body: tipList([
                'Weighted blend (<code>alpha ≈ 0.2</code>) — light CPU cost, no spatial blur kernel.',
                'Enhancement toggle: stacks with any exclusive mode and with other enhancements.',
                'Turn on when the feed looks grainy or optical flow / detection is jittery.',
            ]),
        },
        normalize: {
            title: 'Normalize (O)',
            summary: 'Stretches the frame’s brightness to the full 0–255 range to maximize contrast.',
            body: tipList([
                'Best when the scene occupies a narrow temperature band and looks washed-out or flat.',
                'Enhancement toggle — works alongside Heat Seeker, Palette, etc.',
                'Can amplify noise; combine with Denoise if needed.',
            ]),
        },
        enhance: {
            title: 'Enhance (E)',
            summary: 'CLAHE (Contrast Limited Adaptive Histogram Equalization) to pull out local thermal texture.',
            body: tipList([
                'Uses <code>clipLimit=2.0</code> and an 8×8 tile grid.',
                'Reveals subtle edges and surface detail without globally blowing out bright regions.',
                'Enhancement toggle; stacks with exclusive modes.',
            ]),
        },
        upscale: {
            title: 'Upscale (U)',
            summary: '2× Lanczos upscale (e.g. 512×390 → 1024×780) for a sharper on-screen look.',
            body: tipList([
                'Cosmetic only — no new thermal information is invented.',
                'Uses more bandwidth/CPU on the stream path; disable if the Pi or WiFi is struggling.',
                'Enhancement toggle; independent of detection modes.',
            ]),
        },
        stabilize: {
            title: 'Stabilize (S)',
            summary: 'ORB feature tracking + RANSAC to align frames and reduce handheld / mount shake.',
            body: tipList([
                'Locks onto high-contrast corners (often edges of hot objects) as anchors.',
                'Handles rotation better than phase-correlation Super Stabilize; good for low-contrast thermal scenes.',
                'Enhancement toggle; strength / smoothing are adjustable in standalone mode.',
            ]),
        },
        super_stabilize: {
            title: 'Super Stabilize (X)',
            summary: 'Phase-correlation (FFT) translation alignment for pixel-tight shake reduction.',
            body: tipList([
                'Usually faster than ORB Stabilize, but less robust if large objects move through the frame.',
                'Prefer when shake is mostly translational (bumping the mount) and the background is stable.',
                'Enhancement toggle; can be combined carefully with Stabilize depending on processor rules.',
            ]),
        },
        show_text: {
            title: 'Show Text Overlay (W)',
            summary: 'Toggles on-screen text status (mode names, parameters, connection hints) drawn over the video.',
            body: tipList([
                'Useful while debugging; turn off for a cleaner live view.',
                'Display toggle — does not change detection mathematics.',
                'Also available from the UI controls where shown.',
            ]),
        },
        palette_prev: {
            title: 'Previous Palette ([)',
            summary: 'Steps backward through the thermal color maps used by Palette mode.',
            body: tipList([
                'Maps: Ironbow, Rainbow, Lava, Ocean, Magma, WhiteHot, BlackHot.',
                'Works best while Palette mode (<strong>P</strong>) is enabled so you see the map immediately.',
                'Same control exists in the palette UI on the page.',
            ]),
        },
        palette_next: {
            title: 'Next Palette (])',
            summary: 'Steps forward through the thermal color maps used by Palette mode.',
            body: tipList([
                'Maps: Ironbow, Rainbow, Lava, Ocean, Magma, WhiteHot, BlackHot.',
                'Enable Palette mode (<strong>P</strong>) to preview the selected map on the live feed.',
                'Same control exists in the palette UI on the page.',
            ]),
        },
        motor_up: {
            title: 'Tilt Up (↑)',
            summary: 'Commands the gimbal tilt motor upward (toward the positive tilt stop, up to the configured max).',
            body: tipList([
                'Requires the Rust daemon: <code>make on-the-pi-rust-daemon</code>.',
                'Hold the key / UI control for continuous motion; release to stop.',
                'Crosshair on the pan/tilt graph updates as position feedback arrives from the daemon.',
            ]),
        },
        motor_down: {
            title: 'Tilt Down (↓)',
            summary: 'Commands the gimbal tilt motor downward toward the lower tilt limit.',
            body: tipList([
                'Requires the Rust daemon: <code>make on-the-pi-rust-daemon</code>.',
                'Limit switches stop travel at the hardware ends of travel.',
                'Use ZERO / HOME to manage a soft origin independent of absolute limits.',
            ]),
        },
        motor_left: {
            title: 'Pan Left (←)',
            summary: 'Commands the pan motor left (counter-clockwise / negative pan depending on wiring).',
            body: tipList([
                'Requires the Rust daemon: <code>make on-the-pi-rust-daemon</code>.',
                'Soft max pan is typically ±150° from the calibrated range shown in the UI.',
                'Browser gamepad and Pi Bluetooth pads can drive the same axes when configured.',
            ]),
        },
        motor_right: {
            title: 'Pan Right (→)',
            summary: 'Commands the pan motor right within the configured pan range.',
            body: tipList([
                'Requires the Rust daemon: <code>make on-the-pi-rust-daemon</code>.',
                'Hold for continuous stepping; motor speed is set from the motor controls panel.',
                'If nothing moves, check the Rust header badge and start the daemon.',
            ]),
        },
        motor_zero: {
            title: 'ZERO',
            summary: 'Saves the current pan/tilt angles as the soft origin (0°, 0°) for the on-screen crosshair graph.',
            body: tipList([
                'Does not physically home the motors — it only redefines the UI coordinate center.',
                'Use after aiming at a reference target so relative moves are easier to read.',
                'HOME returns to this saved origin.',
            ]),
        },
        motor_home: {
            title: 'HOME',
            summary: 'Moves the gimbal back to the ZERO origin you saved (soft home), not necessarily the hardware limit-switch home.',
            body: tipList([
                'Requires a reachable Rust daemon and a previously set ZERO point for meaningful motion.',
                'Hardware limit-switch homing is available via motor test / daemon <code>home</code> commands.',
                'Watch the crosshair recenter as position updates stream in.',
            ]),
        },
    };

    return tips[kind] || {
        title: 'Shortcut',
        summary: 'No description is available for this control yet.',
        body: '',
    };
}

function buildBadgeTipContent(kind) {
    if (kind === 'rust') {
        if (rustStatus.running) {
            const svc = rustStatus.service_active === true
                ? 'systemd unit <code>cookie-finder.service</code> is active.'
                : rustStatus.service_active === false
                    ? 'Socket is up, but systemd reports <code>cookie-finder.service</code> inactive (may be a foreground daemon).'
                    : 'Socket is reachable.';
            return {
                title: 'Rust gimbal daemon',
                summary: `Daemon is reachable on <code>${rustStatus.socket || '/tmp/cookie-finder.sock'}</code>. ${svc}`,
                body: tipList([
                    'Motors and Pi Bluetooth gamepad input are handled by this daemon.',
                    'Check status: <code>make on-the-pi-rust-daemon-status</code>',
                    'Stop: <code>make on-the-pi-rust-daemon-stop</code>',
                    'Keyboard wiring / drive mode: <code>make on-the-pi-rust-keyboard</code>',
                ]),
            };
        }
        return {
            title: 'Rust gimbal daemon',
            summary: 'The Rust service is not reachable. Pan/tilt motors and Pi gamepad input will not work until it is running.',
            body: tipList([
                'On the Pi, start it with: <code>make on-the-pi-rust-daemon</code>',
                'Confirm: <code>make on-the-pi-rust-daemon-status</code>',
                'If the binary is missing, build first: <code>make on-the-pi-rust-build</code>',
                'Socket path defaults to <code>/tmp/cookie-finder.sock</code> (override with <code>COOKIE_FINDER_SOCKET</code>).',
                'From a Mac you can deploy + start over SSH: <code>make on-the-mac-rust-daemon</code>',
            ]),
        };
    }

    if (kind === 'cloudflare') {
        if (cloudflareStatus.running) {
            const liveUrl = cloudflareStatus.url
                ? ` Live URL: <code>${cloudflareStatus.url}</code>.`
                : ' Waiting for trycloudflare.com hostname…';
            return {
                title: 'Cloudflare quick tunnel',
                summary: `Free <code>*.trycloudflare.com</code> tunnel is running (<code>${cloudflareStatus.unit || 'cookie-finder-cloudflared.service'}</code>).${liveUrl}`,
                body: tipList([
                    'Open the URL from <strong>Connect</strong>, or turn off from <strong>Settings → Cloudflare Tunnel</strong>',
                    'Status: <code>make on-the-pi-cloudflare-tunnel-status</code>',
                    'Logs: <code>sudo journalctl -u cookie-finder-cloudflared -f</code>',
                    'Hostname changes each time the tunnel restarts (temporary Cloudflare offering).',
                    'Pi must stay on client WiFi with internet — SoftAP has no upstream path.',
                ]),
            };
        }
        if (cloudflareStatus.installed) {
            return {
                title: 'Cloudflare quick tunnel',
                summary: 'Quick tunnel is installed but not running. Remote / Tesla access needs it started.',
                body: tipList([
                    'Turn on from <strong>Settings → Cloudflare Tunnel</strong>, or <code>make on-the-pi-cloudflare-tunnel-start</code>',
                    'Confirm: <code>make on-the-pi-cloudflare-tunnel-status</code>',
                    'If start fails: <code>make on-the-pi-init-cloudflare-tunnel</code>',
                    'Needs client WiFi with internet (not SoftAP). No domain or Cloudflare account required.',
                ]),
            };
        }
        return {
            title: 'Cloudflare quick tunnel',
            summary: 'Quick tunnel is not installed. Optional — free remote HTTPS via trycloudflare.com (no domain).',
            body: tipList([
                'Install + enable: <code>make on-the-pi-init-cloudflare-tunnel</code>',
                'Alias: <code>make init-cloudflare-tunnel</code>',
                'No Cloudflare account or custom domain required.',
                'Status afterward: <code>make on-the-pi-cloudflare-tunnel-status</code>',
            ]),
        };
    }

    if (kind === 'camera') {
        const connected = currentCamera !== null && currentCamera !== undefined;
        return {
            title: 'Thermal camera',
            summary: cameraCaptureDisabled
                ? 'Capture is disabled in Settings — the UVC device is released.'
                : connected
                ? `Streaming from <code>/dev/video${currentCamera}</code>.`
                : 'No camera device is currently connected.',
            body: tipList([
                cameraCaptureDisabled
                    ? 'Turn capture back on under Settings → Thermal camera to stream and run motion alerts.'
                    : connected
                    ? 'If the image freezes, unplug/replug USB or use Reconnect in the UI.'
                    : 'Plug in the UVC thermal camera, then wait a few seconds for auto-detect.',
                'List devices on the Pi: <code>make on-the-pi-find-camera</code>',
                'UVC controls: <code>make on-the-pi-list-devices</code>',
                'Switch cameras from the sidebar selector when multiple <code>/dev/video*</code> nodes work.',
            ]),
        };
    }

    if (kind === 'wifi') {
        if (wifiStatus.mode === 'ap') {
            return {
                title: 'WiFi — Access Point',
                summary: `Hosting open network <strong>${wifiStatus.ap_ssid || 'cookie-finder'}</strong>. Open <code>${wifiStatus.ap_url || 'http://192.168.12.1/'}</code>.`,
                body: tipList([
                    'Join the AP from your phone/laptop, then use the captive portal URL.',
                    'Toggle back to client mode in Settings (or the GPIO WiFi button).',
                    'Status: <code>make on-the-pi-wifi-status</code>',
                    'If WiFi wedges after AP mode: <code>make on-the-pi-wifi-fix</code>',
                ]),
            };
        }
        if (wifiStatus.mode === 'client') {
            return {
                title: 'WiFi — Client',
                summary: wifiStatus.ssid
                    ? `Joined network <strong>${wifiStatus.ssid}</strong>.`
                    : 'In client mode (SSID unknown).',
                body: tipList([
                    'Use Settings to switch into AP mode for setup without a home network.',
                    'Save preferred SSIDs: <code>make on-the-pi-wifi-configure-clients</code> (needs <code>.wifi.env</code>).',
                    'Status: <code>make on-the-pi-wifi-status</code>',
                    'If <code>wlan0</code> is unavailable: <code>make on-the-pi-wifi-fix</code>',
                    'mDNS name: <code>make on-the-pi-mdns</code> → <code>http://cookie-finder.local/</code>',
                ]),
            };
        }
        return {
            title: 'WiFi',
            summary: wifiStatus.supported === false
                ? (wifiStatus.reason || 'WiFi AP mode is not available on this host.')
                : 'WiFi mode is unknown or still initializing.',
            body: tipList([
                'On the Pi: <code>make on-the-pi-wifi-status</code>',
                'One-time AP setup: <code>make on-the-pi-init-wifi</code>',
                'Recover wedged client WiFi: <code>make on-the-pi-wifi-fix</code>',
            ]),
        };
    }

    if (kind === 'gamepad') {
        const browserPad = connectedGamepads && connectedGamepads.length > 0;
        const piPads = bluetoothConnectedDevices && bluetoothConnectedDevices.length > 0;
        return {
            title: 'Gamepad',
            summary: browserPad
                ? 'A browser Gamepad API controller is connected to this device.'
                : piPads
                    ? 'A BlueZ gamepad is paired/connected on the Pi.'
                    : 'No gamepad is active yet.',
            body: tipList([
                '<strong>Pi Bluetooth pad:</strong> use the Controls panel → Scan → Pair → Connect / Set Active. Input is read by the Rust daemon.',
                'Rust daemon must be running for Pi pad → motors: <code>make on-the-pi-rust-daemon</code>',
                '<strong>Browser pad:</strong> pair/plug into the laptop/phone viewing this page; axes map in Settings.',
                'These two paths are independent — a pad on your laptop will not appear in the Pi Bluetooth list.',
            ]),
        };
    }

    if (kind === 'motion_alerts') {
        const armed = motionAlertsStatus.armed;
        const configured = motionAlertsStatus.configured;
        return {
            title: 'Motion alerts',
            summary: !configured
                ? 'Push + local snapshots are not configured on the Pi yet.'
                : armed
                    ? 'Alerts are <strong>armed</strong> — small movement triggers saves and iPhone push (30s debounce).'
                    : 'Alerts are <strong>disarmed</strong>.',
            body: tipList([
                'Independent of <strong>M</strong> (on-screen motion boxes). Uses background frame differencing for mouse-sized movement.',
                'While motion continues, JPEGs save locally every 5s (rolling MB quota).',
                'Configure <code>/etc/cookie-finder/web.env</code> and deploy the Cloudflare motion-notify Worker.',
                'Open gallery: Settings → View motion snapshots, or use the push notification link on LAN.',
            ]),
        };
    }

    if (kind === 'fps') {
        const rate = measuredStreamHz ? `${measuredStreamHz} Hz measured` : '~50 Hz target';
        return {
            title: 'Stream rate',
            summary: `MJPEG stream: ${rate}.`,
            body: tipList([
                'Actual FPS depends on camera, WiFi link quality, and browser load.',
                'If video stutters, move closer to the AP / use Ethernet, or reduce concurrent clients.',
                'Open network AP URL on the Pi hotspot: <code>http://192.168.12.1/</code>',
            ]),
        };
    }

    if (kind === 'system') {
        const gp = connectedGamepads && connectedGamepads.length > 0
            ? connectedGamepads[activeGamepadIndex]?.id || 'Browser gamepad'
            : 'None';
        const tunnel = cloudflareStatus.running
            ? (cloudflareStatus.url || 'Starting…')
            : 'Off';
        return {
            title: 'System details',
            summary: 'Gamepad, remote access, and stream rate.',
            body: tipList([
                `<strong>Gimbal daemon:</strong> ${rustStatus.running ? 'Running' : 'Down — motors need make on-the-pi-rust-daemon'}`,
                `<strong>Browser gamepad:</strong> ${gp}`,
                `<strong>Cloudflare tunnel:</strong> ${tunnel}`,
                `<strong>Stream:</strong> ${measuredStreamHz ? measuredStreamHz + ' Hz' : '~50 Hz'}`,
            ]),
        };
    }

    return {
        title: 'Status',
        summary: 'No tips available for this badge.',
        body: '',
    };
}

function openBadgeTips(kind) {
    const tip = buildBadgeTipContent(kind);
    openInfoTips({
        ...tip,
        footer: 'Tip: click any header badge for context-specific help.',
    });
}

function openShortcutTips(kind) {
    const tip = buildShortcutTipContent(kind);
    openInfoTips({
        ...tip,
        footer: 'Tip: click any shortcut row in Help for details. Press Esc to close.',
    });
}

function closeBadgeTips() {
    if (badgeTipsOverlay) badgeTipsOverlay.classList.remove('active');
}

if (closeBadgeTipsBtn) closeBadgeTipsBtn.addEventListener('click', closeBadgeTips);
if (badgeTipsOverlay) {
    badgeTipsOverlay.addEventListener('click', (e) => {
        if (e.target === badgeTipsOverlay) closeBadgeTips();
    });
}

document.querySelectorAll('[data-badge-tip]').forEach((badge) => {
    badge.addEventListener('click', () => {
        openBadgeTips(badge.getAttribute('data-badge-tip'));
    });
});

const helpOverlayEl = document.getElementById('helpOverlay');
if (helpOverlayEl) {
    helpOverlayEl.addEventListener('click', (e) => {
        const row = e.target.closest('[data-shortcut-tip]');
        if (!row || !helpOverlayEl.contains(row)) return;
        openShortcutTips(row.getAttribute('data-shortcut-tip'));
    });
}

document.addEventListener('keydown', (e) => {
    if (motionBurstReviewOverlay && motionBurstReviewOverlay.classList.contains('active')) {
        if (e.key === 'ArrowLeft') {
            stepMotionBurstFrame(-1);
            e.preventDefault();
            return;
        }
        if (e.key === 'ArrowRight') {
            stepMotionBurstFrame(1);
            e.preventDefault();
            return;
        }
        if (e.key === 'Escape') {
            closeMotionBurstReview();
            e.preventDefault();
            return;
        }
    }
    if (e.key !== 'Escape') return;
    const generic = document.getElementById('genericConfirmOverlay');
    if (generic && generic.classList.contains('active')) {
        generic.classList.remove('active');
        if (genericConfirmResolve) genericConfirmResolve(false);
        e.preventDefault();
        return;
    }
    if (badgeTipsOverlay && badgeTipsOverlay.classList.contains('active')) {
        closeBadgeTips();
        e.preventDefault();
        return;
    }
    const helpO = document.getElementById('helpOverlay');
    if (helpO && helpO.classList.contains('active')) {
        closeHelp();
        e.preventDefault();
        return;
    }
    if (settingsOverlay && settingsOverlay.classList.contains('active')) {
        closeSettings();
        e.preventDefault();
        return;
    }
    const connectO = document.getElementById('connectOverlay');
    if (connectO && connectO.classList.contains('active')) {
        connectO.classList.remove('active');
        e.preventDefault();
        return;
    }
    const motorO = document.getElementById('motorOverlay');
    if (motorO && motorO.classList.contains('active')) {
        motorO.classList.remove('active');
        e.preventDefault();
    }
});

({ pan: homePan, tilt: homeTilt } = loadPanTiltZero());
updatePanTiltIndicator();

// Cycle gamepad button in settings modal
const cycleBtnSettings = document.getElementById('btn_cycle_gamepad_settings');
if (cycleBtnSettings) {
    cycleBtnSettings.addEventListener('click', cycleGamepad);
}

// Reconnect button in settings modal
const reconnectBtnSettings = document.getElementById('btn_reconnect_settings');
if (reconnectBtnSettings) {
    reconnectBtnSettings.addEventListener('click', () => {
        fetch('/reconnect', { method: 'POST' })
            .then(() => showToast('Camera reconnect requested', { variant: 'success' }))
            .catch((e) => showToast(e.message || 'Reconnect failed', { variant: 'error' }));
    });
}

function openPoweroffConfirm() {
    const overlay = document.getElementById('poweroffConfirmOverlay');
    const summary = document.getElementById('poweroffConfirmSummary');
    const confirmBtn = document.getElementById('btn_poweroff_confirm');
    const cancelBtn = document.getElementById('btn_poweroff_cancel');
    if (!overlay) return;
    if (summary) {
        summary.textContent =
            'The WiFi LED will pulse slow → fast → slow, then the Orange Pi will power off. ' +
            'To turn it back on, unplug and replug power.';
    }
    if (confirmBtn) {
        confirmBtn.disabled = false;
        confirmBtn.textContent = 'Shut down';
    }
    if (cancelBtn) {
        cancelBtn.disabled = false;
        cancelBtn.textContent = 'Cancel';
    }
    overlay.classList.add('active');
}

function closePoweroffConfirm() {
    const overlay = document.getElementById('poweroffConfirmOverlay');
    if (overlay) overlay.classList.remove('active');
}

function confirmPoweroff() {
    const confirmBtn = document.getElementById('btn_poweroff_confirm');
    const cancelBtn = document.getElementById('btn_poweroff_cancel');
    const closeBtn = document.getElementById('closePoweroffConfirmBtn');
    const settingsShutdownBtn = document.getElementById('btn_poweroff_settings');
    if (confirmBtn) {
        confirmBtn.disabled = true;
        confirmBtn.textContent = 'Shutting down…';
    }
    if (cancelBtn) cancelBtn.disabled = true;
    if (closeBtn) closeBtn.disabled = true;
    if (settingsShutdownBtn) settingsShutdownBtn.disabled = true;

    fetch('/system/poweroff', { method: 'POST' })
        .then((r) => r.json())
        .then((data) => {
            if (data.powering_off) {
                applyWifiStatus({ powering_off: true });
            }
            if (data.status === 'error') {
                showToast(data.message || 'Shutdown failed', { variant: 'error' });
                if (confirmBtn) {
                    confirmBtn.disabled = false;
                    confirmBtn.textContent = 'Shut down';
                }
                if (cancelBtn) cancelBtn.disabled = false;
                if (closeBtn) closeBtn.disabled = false;
                if (settingsShutdownBtn) settingsShutdownBtn.disabled = false;
                return;
            }
            const summary = document.getElementById('poweroffConfirmSummary');
            if (summary) {
                summary.textContent = data.message ||
                    'Shutting down… watch the WiFi LED (slow → fast → slow). This page will disconnect.';
            }
            if (cancelBtn) {
                cancelBtn.disabled = false;
                cancelBtn.textContent = 'Close';
            }
        })
        .catch((e) => {
            console.error('Poweroff error:', e);
            const summary = document.getElementById('poweroffConfirmSummary');
            if (summary) {
                summary.textContent =
                    'Connection lost — the Orange Pi is likely powering off. Watch the WiFi LED.';
            }
            applyWifiStatus({ powering_off: true });
        });
}

const poweroffSettingsBtn = document.getElementById('btn_poweroff_settings');
if (poweroffSettingsBtn) {
    poweroffSettingsBtn.addEventListener('click', openPoweroffConfirm);
}
const poweroffConfirmOverlay = document.getElementById('poweroffConfirmOverlay');
const closePoweroffConfirmBtn = document.getElementById('closePoweroffConfirmBtn');
const poweroffCancelBtn = document.getElementById('btn_poweroff_cancel');
const poweroffConfirmBtn = document.getElementById('btn_poweroff_confirm');
if (closePoweroffConfirmBtn) closePoweroffConfirmBtn.addEventListener('click', closePoweroffConfirm);
if (poweroffCancelBtn) poweroffCancelBtn.addEventListener('click', closePoweroffConfirm);
if (poweroffConfirmBtn) poweroffConfirmBtn.addEventListener('click', confirmPoweroff);
if (poweroffConfirmOverlay) {
    poweroffConfirmOverlay.addEventListener('click', (e) => {
        if (e.target === poweroffConfirmOverlay) closePoweroffConfirm();
    });
}

// --- Software update (Settings → Software) ---
let softwareStatus = null;
let softwareBusy = false;
let softwareUpdating = false;
let softwarePollTimer = null;

function escapeHtml(value) {
    return String(value == null ? '' : value)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}

function shortSha(sha) {
    if (!sha) return 'unknown';
    return String(sha).slice(0, 7);
}

function softwarePhaseLabel(phase) {
    switch (phase) {
        case 'scheduled':
            return 'Starting update…';
        case 'pulling':
            return 'Pulling from GitHub…';
        case 'building':
            return 'Syncing dependencies…';
        case 'restarting':
            return 'Restarting web service…';
        case 'done':
            return 'Update complete.';
        case 'error':
            return 'Update failed.';
        default:
            return 'Updating Cookie Finder…';
    }
}

function setSoftwareAlerts(html) {
    const el = document.getElementById('softwareAlerts');
    if (el) el.innerHTML = html || '';
}

function renderSoftwareStatus(status, opts) {
    softwareStatus = status || null;
    const line = document.getElementById('softwareStatusLine');
    const meta = document.getElementById('softwareStatusMeta');
    const checkBtn = document.getElementById('btn_software_check');
    const updateBtn = document.getElementById('btn_software_update');
    const details = document.getElementById('softwareCommitsDetails');
    const summary = document.getElementById('softwareCommitsSummary');
    const list = document.getElementById('softwareCommitsList');
    if (!line || !updateBtn) return;

    if (!status) {
        line.textContent = 'Checking software…';
        if (meta) meta.textContent = '';
        updateBtn.disabled = true;
        return;
    }

    let chip = '';
    if (status.update_available) {
        chip = '<span class="software-chip software-chip-update">Update available</span>';
    } else if (status.fetch_ok && !status.dirty && status.behind_count === 0) {
        chip = '<span class="software-chip software-chip-ok">Up to date</span>';
    } else if (!status.available) {
        chip = '<span class="software-chip software-chip-na">Unavailable</span>';
    }

    line.innerHTML = `Cookie Finder app${chip}`;
    if (meta) {
        let text = shortSha(status.current_sha);
        if (status.branch) text += ` · ${status.branch}`;
        if (status.remote_sha && status.remote_sha !== status.current_sha) {
            text += ` → ${shortSha(status.remote_sha)}`;
        }
        if (status.behind_count > 0) text += ` · ${status.behind_count} behind`;
        meta.textContent = text;
    }

    const alerts = [];
    if (!status.available) {
        let msg = status.reason || 'Software update is not available on this host.';
        if (status.setup_command) msg += ` Run: ${status.setup_command}`;
        alerts.push(`<div class="software-alert software-alert-warn">${escapeHtml(msg)}</div>`);
    }
    if (status.available && status.dirty) {
        alerts.push(
            '<div class="software-alert software-alert-warn">' +
            'Local changes detected. Update is blocked until the working tree is clean.' +
            '</div>'
        );
    }
    if (status.fetch_error && status.available) {
        alerts.push(
            `<div class="software-alert software-alert-warn">${escapeHtml(status.fetch_error)}</div>`
        );
    }
    if (opts && opts.error) {
        alerts.push(
            `<div class="software-alert software-alert-error">${escapeHtml(opts.error)}</div>`
        );
    }
    setSoftwareAlerts(alerts.join(''));

    if (details && summary && list) {
        const commits = status.commits || [];
        if (commits.length > 0) {
            details.hidden = false;
            summary.textContent = `Changes on main (${commits.length})`;
            list.innerHTML = commits.map((c) => {
                const extra = [c.author, c.date].filter(Boolean).join(' · ');
                return (
                    `<div>` +
                    `<span class="software-commit-sha">${escapeHtml(c.sha || '')}</span>` +
                    `<span class="software-commit-subject">${escapeHtml(c.subject || '')}` +
                    `${extra ? ` · ${escapeHtml(extra)}` : ''}</span>` +
                    `</div>`
                );
            }).join('');
        } else {
            details.hidden = true;
            list.innerHTML = '';
        }
    }

    const updateDisabled =
        softwareBusy || softwareUpdating || !status.update_available || !status.available;
    updateBtn.disabled = updateDisabled;
    if (checkBtn) checkBtn.disabled = softwareBusy || softwareUpdating;

    let title = '';
    if (!status.available) {
        title = status.reason || 'Software update is not available on this host.';
        if (status.setup_command) title += ` Run: ${status.setup_command}`;
    } else if (status.dirty) {
        title = 'Working tree has local changes.';
    } else if (!status.fetch_ok) {
        title = status.fetch_error || status.reason || 'Could not reach GitHub.';
    } else if (!status.update_available) {
        title = 'Already on the latest origin/main.';
    } else if (softwareBusy) {
        title = 'Busy…';
    }
    updateBtn.title = title;
}

function refreshSoftwareStatus(opts) {
    const quiet = opts && opts.quiet;
    return fetch('/system/software')
        .then((r) => {
            if (!r.ok) throw new Error(`HTTP ${r.status}`);
            return r.json();
        })
        .then((data) => {
            renderSoftwareStatus(data, opts && opts.error ? { error: opts.error } : null);
            return data;
        })
        .catch((e) => {
            if (!quiet) {
                renderSoftwareStatus(softwareStatus, {
                    error: e.message || String(e),
                });
                const line = document.getElementById('softwareStatusLine');
                if (line && !softwareStatus) line.textContent = 'Could not check software status.';
            }
            throw e;
        });
}

function showSoftwareUpdateOverlay(phase, message) {
    const overlay = document.getElementById('softwareUpdateOverlay');
    const phaseEl = document.getElementById('softwareUpdatePhase');
    const msgEl = document.getElementById('softwareUpdateMessage');
    if (phaseEl) phaseEl.textContent = softwarePhaseLabel(phase);
    if (msgEl) {
        msgEl.textContent =
            message ||
            'The app will reconnect when the service is back. Keep this page open.';
    }
    if (overlay) overlay.hidden = false;
}

function hideSoftwareUpdateOverlay() {
    const overlay = document.getElementById('softwareUpdateOverlay');
    if (overlay) overlay.hidden = true;
}

function stopSoftwareUpdatePoll() {
    if (softwarePollTimer) {
        window.clearInterval(softwarePollTimer);
        softwarePollTimer = null;
    }
}

function startSoftwareUpdatePoll() {
    stopSoftwareUpdatePoll();
    let consecutiveOk = 0;
    let seenDown = false;

    const tick = () => {
        fetch('/system/software')
            .then((r) => {
                if (!r.ok) throw new Error(`HTTP ${r.status}`);
                return r.json();
            })
            .then((next) => {
                softwareStatus = next;
                const phase = next.apply_state && next.apply_state.phase;
                const message = next.apply_state && next.apply_state.message;
                showSoftwareUpdateOverlay(phase, message);
                if (phase === 'error') {
                    softwareUpdating = false;
                    stopSoftwareUpdatePoll();
                    hideSoftwareUpdateOverlay();
                    renderSoftwareStatus(next, {
                        error: (next.apply_state && next.apply_state.message) || 'Software update failed.',
                    });
                    return;
                }
                const inFlight =
                    phase === 'scheduled' ||
                    phase === 'pulling' ||
                    phase === 'building' ||
                    phase === 'restarting';
                if (inFlight) {
                    consecutiveOk = 0;
                    return;
                }
                consecutiveOk += 1;
                if (consecutiveOk >= 2 && (phase === 'done' || (seenDown && !inFlight))) {
                    window.location.reload();
                }
            })
            .catch(() => {
                seenDown = true;
                consecutiveOk = 0;
                showSoftwareUpdateOverlay('restarting', 'Service restarting… waiting to reconnect.');
            });
    };

    softwarePollTimer = window.setInterval(tick, 2000);
    tick();
}

function openSoftwareUpdateConfirm() {
    const overlay = document.getElementById('softwareUpdateConfirmOverlay');
    const summary = document.getElementById('softwareUpdateConfirmSummary');
    if (!overlay) return;
    const behind = (softwareStatus && softwareStatus.behind_count) || 0;
    if (summary) {
        summary.textContent =
            `This pulls ${behind} commit${behind === 1 ? '' : 's'} from origin/main, ` +
            'runs uv sync, and restarts the web app. Keep this page open — it will reload when ready.';
    }
    overlay.classList.add('active');
}

function closeSoftwareUpdateConfirm() {
    const overlay = document.getElementById('softwareUpdateConfirmOverlay');
    if (overlay) overlay.classList.remove('active');
}

function confirmSoftwareUpdate() {
    closeSoftwareUpdateConfirm();
    closeSettings();
    softwareBusy = true;
    softwareUpdating = true;
    renderSoftwareStatus(softwareStatus);
    showSoftwareUpdateOverlay('scheduled', 'Update accepted; starting shortly…');

    fetch('/system/software/update', { method: 'POST' })
        .then(async (r) => {
            const data = await r.json().catch(() => ({}));
            if (!r.ok) {
                const detail = data.detail || data.message || `HTTP ${r.status}`;
                throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail));
            }
            return data;
        })
        .then(() => {
            startSoftwareUpdatePoll();
        })
        .catch((e) => {
            softwareUpdating = false;
            hideSoftwareUpdateOverlay();
            renderSoftwareStatus(softwareStatus, { error: e.message || String(e) });
            openSettings();
        })
        .finally(() => {
            softwareBusy = false;
            renderSoftwareStatus(softwareStatus);
        });
}

const softwareCheckBtn = document.getElementById('btn_software_check');
const softwareUpdateBtn = document.getElementById('btn_software_update');
if (softwareCheckBtn) {
    softwareCheckBtn.addEventListener('click', () => {
        softwareBusy = true;
        renderSoftwareStatus(softwareStatus);
        refreshSoftwareStatus()
            .catch(() => {})
            .finally(() => {
                softwareBusy = false;
                renderSoftwareStatus(softwareStatus);
            });
    });
}
if (softwareUpdateBtn) {
    softwareUpdateBtn.addEventListener('click', openSoftwareUpdateConfirm);
}
const softwareUpdateConfirmOverlay = document.getElementById('softwareUpdateConfirmOverlay');
const closeSoftwareUpdateConfirmBtn = document.getElementById('closeSoftwareUpdateConfirmBtn');
const softwareUpdateCancelBtn = document.getElementById('btn_software_update_cancel');
const softwareUpdateConfirmBtn = document.getElementById('btn_software_update_confirm');
if (closeSoftwareUpdateConfirmBtn) {
    closeSoftwareUpdateConfirmBtn.addEventListener('click', closeSoftwareUpdateConfirm);
}
if (softwareUpdateCancelBtn) softwareUpdateCancelBtn.addEventListener('click', closeSoftwareUpdateConfirm);
if (softwareUpdateConfirmBtn) softwareUpdateConfirmBtn.addEventListener('click', confirmSoftwareUpdate);
if (softwareUpdateConfirmOverlay) {
    softwareUpdateConfirmOverlay.addEventListener('click', (e) => {
        if (e.target === softwareUpdateConfirmOverlay) closeSoftwareUpdateConfirm();
    });
}

window.addEventListener('gamepadconnected', (e) => {
    updateGamepadStatus();
});

window.addEventListener('gamepaddisconnected', (e) => {
    updateGamepadStatus();
});

setInterval(() => {
    updateGamepadStatus();
    pollGamepadInput();
}, 50);

updateGamepadStatus();
updateGamepadAxisDisplay();

for (let i = 0; i < 4; i++) {
    const btn = document.getElementById('btn_pan_axis_' + i);
    if (btn) {
        btn.addEventListener('click', () => {
            gamepadPanAxis = i;
            updateGamepadAxisDisplay();
        });
    }
}

for (let i = 0; i < 4; i++) {
    const btn = document.getElementById('btn_tilt_axis_' + i);
    if (btn) {
        btn.addEventListener('click', () => {
            gamepadTiltAxis = i;
            updateGamepadAxisDisplay();
        });
    }
}

const invertPanBtn = document.getElementById('btn_invert_pan');
if (invertPanBtn) {
    invertPanBtn.addEventListener('click', () => {
        gamepadInvertPan = !gamepadInvertPan;
        updateGamepadAxisDisplay();
    });
}

const invertTiltBtn = document.getElementById('btn_invert_tilt');
if (invertTiltBtn) {
    invertTiltBtn.addEventListener('click', () => {
        gamepadInvertTilt = !gamepadInvertTilt;
        updateGamepadAxisDisplay();
    });
}

const normalPresetBtn = document.getElementById('btn_preset_normal');
if (normalPresetBtn) {
    normalPresetBtn.addEventListener('click', () => {
        applyPreset('normal');
    });
}

const verticalPresetBtn = document.getElementById('btn_preset_vertical');
if (verticalPresetBtn) {
    verticalPresetBtn.addEventListener('click', () => {
        applyPreset('vertical');
    });
}

// === PI BLUETOOTH GAMEPAD (BlueZ HID on the robot) ===
let bluetoothDevices = [];
let bluetoothScanning = false;
let hideUnknownDevices = true; // Default: hide Unknown Device
let bluetoothConnectingDevices = new Set(); // Track devices being connected
let bluetoothPairingDevices = new Set();

function bluetoothDeviceStatusText(device) {
    if (device.connected) return 'Connected';
    if (device.paired) return 'Paired';
    return 'Available';
}

function updateBluetoothUI() {
    const devicesList = document.getElementById('btDevicesList');
    const statusDisplay = document.getElementById('btStatusDisplay');
    const scanBtn = document.getElementById('btn_bt_scan');
    const stopBtn = document.getElementById('btn_bt_stop');

    if (bluetoothScanning) {
        scanBtn.style.display = 'none';
        stopBtn.style.display = 'block';
        statusDisplay.textContent = 'Scanning for devices...';
    } else {
        scanBtn.style.display = 'block';
        stopBtn.style.display = 'none';
    }

    // Filter devices if 'Hide Unknown' is checked
    let displayDevices = bluetoothDevices;
    if (hideUnknownDevices) {
        displayDevices = displayDevices.filter(d => d.name && !d.name.includes('Unknown'));
    }

    if (displayDevices.length === 0) {
        if (bluetoothDevices.length > 0 && hideUnknownDevices) {
            devicesList.innerHTML = `<div style="color: var(--text-tertiary); font-size: 11px; text-align: center; padding: var(--spacing-md);">
                ${bluetoothDevices.length} unknown devices hidden.<br>
                <a href="#" onclick="document.getElementById('chk_hide_unknown').click(); return false;" style="color: var(--accent); text-decoration: underline;">Show them</a>
             </div>`;
        } else {
            devicesList.innerHTML = '<div style="color: var(--text-tertiary); font-size: 11px; text-align: center; padding: var(--spacing-md);">No devices found. Click "Scan Devices" to start.</div>';
        }

        if (!bluetoothScanning) {
            statusDisplay.textContent = 'Ready to scan';
        }
        return;
    }

    statusDisplay.textContent = `Found ${displayDevices.length} device${displayDevices.length !== 1 ? 's' : ''}`;
    if (hideUnknownDevices && bluetoothDevices.length > displayDevices.length) {
        statusDisplay.textContent += ` (${bluetoothDevices.length - displayDevices.length} hidden)`;
    }

    devicesList.innerHTML = displayDevices.map(device => {
        const addressShort = device.address.substring(device.address.length - 5).toUpperCase();
        const statusText = bluetoothDeviceStatusText(device);
        const isConnecting = bluetoothConnectingDevices.has(device.address);
        const isPairing = bluetoothPairingDevices.has(device.address);
        const busy = isConnecting || isPairing;
        let actionButtons = '';
        if (!device.paired) {
            actionButtons += `<button class="btn-toggle" style="padding: 4px 6px; font-size: 9px; ${busy ? 'opacity: 0.6; cursor: not-allowed;' : ''}" onclick="bluetoothPair('${device.address}')" ${busy ? 'disabled' : ''}>${isPairing ? 'Pairing...' : 'Pair'}</button>`;
        }
        if (!device.connected) {
            actionButtons += `<button class="btn-toggle" style="padding: 4px 6px; font-size: 9px; ${busy ? 'opacity: 0.6; cursor: not-allowed;' : ''}" onclick="bluetoothConnect('${device.address}')" ${busy ? 'disabled' : ''}>${isConnecting ? 'Connecting...' : 'Connect'}</button>`;
        } else {
            actionButtons += `<button class="btn-toggle" style="padding: 4px 6px; font-size: 9px;" onclick="bluetoothDisconnect('${device.address}')">Disconnect</button>`;
        }
        actionButtons += `<button class="btn-toggle" style="padding: 4px 6px; font-size: 9px;" onclick="bluetoothSetActive('${device.address}')">Set Active</button>`;
        actionButtons += `<button class="btn-toggle" style="padding: 4px 6px; font-size: 9px;" onclick="bluetoothRemove('${device.address}')">Remove</button>`;

        return `
            <div style="
                padding: var(--spacing-sm);
                margin-bottom: var(--spacing-xs);
                background: rgba(45, 55, 72, 0.6);
                border: 1px solid var(--border-color);
                border-radius: var(--radius-sm);
                font-size: 11px;
            ">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
                    <div style="font-weight: 600; color: var(--text-primary);">
                        ${device.name || 'Unknown Device'}
                    </div>
                    <div style="font-size: 9px; color: var(--text-tertiary);">
                        ${addressShort}
                    </div>
                </div>
                <div style="margin-bottom: 4px; font-size: 10px; color: var(--accent);">
                    ${isConnecting ? 'Connecting...' : isPairing ? 'Pairing...' : statusText}
                </div>
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 3px;">
                    ${actionButtons}
                </div>
            </div>
        `;
    }).join('');
}

function updateConnectedBluetoothUI() {
    const connectedList = document.getElementById('btConnectedList');

    if (!bluetoothConnectedDevices || bluetoothConnectedDevices.length === 0) {
        connectedList.innerHTML = '<div style="color: var(--text-tertiary); font-size: 11px; text-align: center; padding: var(--spacing-md);">No devices connected</div>';
        return;
    }

    connectedList.innerHTML = bluetoothConnectedDevices.map(device => {
        const addressShort = device.address.substring(device.address.length - 5).toUpperCase();
        const isActive = device.is_active;

        return `
            <div style="
                padding: var(--spacing-sm);
                margin-bottom: var(--spacing-xs);
                background: ${isActive ? 'rgba(var(--accent-rgb), 0.15)' : 'rgba(var(--accent-rgb), 0.08)'};
                border: 2px solid ${isActive ? 'rgba(var(--accent-rgb), 0.5)' : 'rgba(var(--accent-rgb), 0.3)'};
                border-radius: var(--radius-sm);
                font-size: 11px;
                position: relative;
            ">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
                    <div style="font-weight: 600; color: var(--accent); display: flex; align-items: center; gap: 6px;">
                        ${device.name || 'Unknown Device'}
                        ${isActive ? '(active)' : ''}
                    </div>
                    <div style="font-size: 9px; color: var(--text-tertiary);">
                        ${addressShort}
                    </div>
                </div>
                ${isActive ? '<div style="font-size: 9px; color: var(--accent); margin-bottom: 4px; font-weight: bold;">ACTIVE INPUT</div>' : ''}
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 3px;">
                    ${!isActive ? `<button class="btn-toggle" style="padding: 4px 6px; font-size: 9px;" onclick="bluetoothSetActive('${device.address}')">Set Active</button>` : '<button class="btn-toggle" style="padding: 4px 6px; font-size: 9px; opacity: 0.5; cursor: default;">Active</button>'}
                    <button class="btn-toggle" style="padding: 4px 6px; font-size: 9px;" onclick="bluetoothDisconnect('${device.address}')">Disconnect</button>
                </div>
            </div>
        `;
    }).join('');
}

function applyBluetoothConnected(data) {
    if (!data) return;
    bluetoothConnectedDevices = data.connected_devices || [];
    updateConnectedBluetoothUI();
    updateStatusBadges();
}

function bluetoothPair(address) {
    bluetoothPairingDevices.add(address);
    updateBluetoothUI();
    if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({
            action: 'bluetooth_pair',
            address: address
        }));
    } else {
        bluetoothPairingDevices.delete(address);
        updateBluetoothUI();
    }
}

function bluetoothConnect(address) {
    bluetoothConnectingDevices.add(address);
    updateBluetoothUI();

    if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({
            action: 'bluetooth_connect',
            address: address
        }));
    } else {
        bluetoothConnectingDevices.delete(address);
        updateBluetoothUI();
    }
}

function bluetoothSetActive(address) {
    fetch(`/bluetooth/set-active/${address}`, { method: 'POST' })
        .then(r => r.json())
        .then(data => {
            console.log('[BT] Set active response:', data);
            const statusDisplay = document.getElementById('btStatusDisplay');
            if (statusDisplay && data.message) {
                statusDisplay.textContent = data.message;
                statusDisplay.style.color = data.status === 'success' ? '' : '#ff4444';
            }
        })
        .catch(e => console.error('Error setting active device:', e));
}

function bluetoothDisconnect(address) {
    if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({
            action: 'bluetooth_disconnect',
            address: address
        }));
    }
}

async function bluetoothRemove(address) {
    const ok = await showConfirm(`Remove (unpair) device ${address} from this robot?`, { title: 'Remove device', confirmLabel: 'Remove' });
    if (!ok) return;
    if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({
            action: 'bluetooth_remove',
            address: address
        }));
    }
}

function startBluetoothScan() {
    if (ws && ws.readyState === WebSocket.OPEN) {
        bluetoothScanning = true;
        updateBluetoothUI();
        ws.send(JSON.stringify({
            action: 'bluetooth_start_scan'
        }));
    }
}

function stopBluetoothScan() {
    if (ws && ws.readyState === WebSocket.OPEN) {
        bluetoothScanning = false;
        updateBluetoothUI();
        ws.send(JSON.stringify({
            action: 'bluetooth_stop_scan'
        }));
    }
}

// Bluetooth button event listeners
const btScanBtn = document.getElementById('btn_bt_scan');
if (btScanBtn) {
    btScanBtn.addEventListener('click', startBluetoothScan);
}

const btStopBtn = document.getElementById('btn_bt_stop');
if (btStopBtn) {
    btStopBtn.addEventListener('click', stopBluetoothScan);
}

// Bluetooth filter checkbox
const chkHideUnknown = document.getElementById('chk_hide_unknown');
if (chkHideUnknown) {
    chkHideUnknown.addEventListener('change', (e) => {
        hideUnknownDevices = e.target.checked;
        updateBluetoothUI();
    });
}

initPaletteSwatches();
initSettingsTabs();

connectWebSocket();
