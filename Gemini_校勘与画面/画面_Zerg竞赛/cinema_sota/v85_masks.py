"""Face blending masks for the V8.5 compositor."""

import math

import cv2
import numpy as np


def face_mask(xx, yy, dets, scale, *, tiny=False, face_gain=None):
    """Feather each ellipse on its own patch, using original frame coordinates."""
    height, width = xx.shape
    mask = np.zeros((height, width), dtype=np.float32)
    for det in dets:
        box = det["bbox"]
        strength = 1.0
        if tiny:
            # V8.9 passes a continuous size curve. A low detector confidence
            # must not replace a medium face with the tiny-face restoration.
            width608 = float(box[2] - box[0])
            strength = float(1 - face_gain(width608)) if face_gain is not None else float(width608 < 26)
            if strength <= 0:
                continue
        x1, y1, x2, y2 = [float(v) * scale for v in box]
        cx, cy = 0.5 * (x1 + x2), y1 + 0.45 * (y2 - y1)
        if tiny:
            rx, ry = max((x2 - x1) * 0.75, 16.0), max((y2 - y1) * 0.85, 20.0)
        else:
            rx, ry = max((x2 - x1) * 0.78, 18.0), max((y2 - y1) * 0.88, 22.0)

        # The ellipse vanishes at 1.22 radii. The float32 Gaussian at sigma 3
        # reaches 12 pixels. Keep 16 and align to 32 so OpenCV uses the same
        # vectorized path as the full frame, including at actual image edges.
        left = max(0, math.floor((cx - 1.22 * rx - 16) / 32) * 32)
        right = min(width, math.ceil((cx + 1.22 * rx + 16) / 32) * 32)
        top = max(0, math.floor((cy - 1.22 * ry - 16) / 32) * 32)
        bottom = min(height, math.ceil((cy + 1.22 * ry + 16) / 32) * 32)
        if left >= right or top >= bottom:
            continue
        patch = np.s_[top:bottom, left:right]
        dist = np.hypot((xx[patch] - cx) / rx, (yy[patch] - cy) / ry)
        alpha = cv2.GaussianBlur(np.clip((1.22 - dist) / 0.32, 0.0, 1.0), (0, 0), 3.0)
        if strength < 1:
            alpha *= strength
        np.maximum(mask[patch], alpha, out=mask[patch])
    return mask
