"""Encode annotated thermal snapshots as JPEG bytes."""

from __future__ import annotations

import cv2
import numpy as np

from cookie_finder.camera.frame_rotation import rotate_bgr_clockwise
from cookie_finder.camera.processor import THERMAL_PALETTES
from cookie_finder.camera import video_rotation


def build_annotated_frame(
    frame_bgr: np.ndarray,
    contours: list,
    *,
    use_palette: bool = True,
) -> np.ndarray:
    """Draw alert boxes; optional inferno palette for readability."""
    display = frame_bgr.copy()
    if use_palette:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        _, colormap = THERMAL_PALETTES[0]
        display = cv2.applyColorMap(gray, colormap)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(display, (x, y), (x + w, y + h), (255, 80, 80), 2)
    return display


def encode_jpeg_bytes(
    frame_bgr: np.ndarray,
    contours: list,
    *,
    max_width: int,
    quality: int,
    use_palette: bool = True,
    rotate_output: bool = True,
) -> bytes | None:
    display = build_annotated_frame(
        frame_bgr, contours, use_palette=use_palette
    )
    h, w = display.shape[:2]
    if w > max_width > 0:
        scale = max_width / w
        display = cv2.resize(
            display,
            (max_width, max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    if rotate_output:
        rot = video_rotation.rotation_deg()
        if rot:
            display = rotate_bgr_clockwise(display, rot)
    ok, buf = cv2.imencode(
        ".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
    )
    if not ok:
        return None
    return buf.tobytes()