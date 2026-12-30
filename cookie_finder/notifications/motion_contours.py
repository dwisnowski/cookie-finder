"""Lightweight contour helpers for cross-thread motion jobs."""

from __future__ import annotations

import cv2
import numpy as np

Box = tuple[int, int, int, int]


def boxes_from_contours(contours: list) -> list[Box]:
    return [cv2.boundingRect(c) for c in contours]


def contours_from_boxes(boxes: list[Box]) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for x, y, w, h in boxes:
        out.append(
            np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.int32)
        )
    return out