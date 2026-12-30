"""Rotate BGR frames to match UI clockwise video rotation."""

from __future__ import annotations

import cv2
import numpy as np


def rotate_bgr_clockwise(frame_bgr: np.ndarray, degrees: int) -> np.ndarray:
    """Rotate image clockwise by degrees (matches CSS rotate(+deg))."""
    deg = int(degrees) % 360
    if deg == 0:
        return frame_bgr
    if deg == 90:
        return cv2.rotate(frame_bgr, cv2.ROTATE_90_CLOCKWISE)
    if deg == 180:
        return cv2.rotate(frame_bgr, cv2.ROTATE_180)
    if deg == 270:
        return cv2.rotate(frame_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)

    h, w = frame_bgr.shape[:2]
    cx, cy = w * 0.5, h * 0.5
    matrix = cv2.getRotationMatrix2D((cx, cy), -deg, 1.0)
    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])
    nw = int(h * sin + w * cos)
    nh = int(h * cos + w * sin)
    matrix[0, 2] += nw * 0.5 - cx
    matrix[1, 2] += nh * 0.5 - cy
    return cv2.warpAffine(
        frame_bgr,
        matrix,
        (nw, nh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )