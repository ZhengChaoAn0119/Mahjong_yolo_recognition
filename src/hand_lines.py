"""
hand_lines.py
Where the opponents' concealed hands are, from detected tile backs (no fixed layout).

A small back-only detector (models/tile_backs) runs every couple of seconds; its boxes are
split into the three opponents by shape and side (the opposite seat's backs stand upright, the side
seats' lie across the line), and each hand line is fitted to them:

  side seat:  box centres lie on x = x0 + k * (y - y0) -- the same line hand_motion samples;
              tile pitch p(y) = p0 + dp * (y - y0) from the box heights (box h = 1.1 p)
  opposite:   one row; y band and x range from the boxes, pitch = median box width

The fitted geometry has hand_motion's layout (SIDES / TOP dicts) and replaces its defaults.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

W, H = 1128, 634
MIN_BOXES = 4                   # per side seat to fit a line
SIDE_H_TO_P = 1.1               # side-seat back box height / tile pitch (autolabel's boxes)


def _robust_line(y, x):
    """x = a + k * y by least squares, refit once without points off by > 2.5 MAD."""
    A = np.stack([np.ones_like(y), y], 1)
    coef = np.linalg.lstsq(A, x, rcond=None)[0]
    r = np.abs(x - A @ coef)
    keep = r <= max(2.5 * np.median(r) * 1.4826, 2.0)
    if keep.sum() >= 3 and not keep.all():
        coef = np.linalg.lstsq(A[keep], x[keep], rcond=None)[0]
    return coef, keep


def split_seats(boxes: np.ndarray) -> dict:
    """boxes: N x 4 (x1, y1, x2, y2) -> {1: 下家, 2: 對家, 3: 上家} box arrays."""
    if len(boxes) == 0:
        return {1: boxes, 2: boxes, 3: boxes}
    w, h = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    upright = h > w
    return {2: boxes[upright], 1: boxes[~upright & (cx > W / 2)], 3: boxes[~upright & (cx <= W / 2)]}


def fit_side(b: np.ndarray, seat: int) -> Optional[dict]:
    if len(b) < MIN_BOXES:
        return None
    cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
    p = (b[:, 3] - b[:, 1]) / SIDE_H_TO_P
    (a, k), keep = _robust_line(cy, cx)
    cy, p = cy[keep], p[keep]
    y0 = float(np.median(cy))
    dp = float(np.polyfit(cy - y0, p, 1)[0]) if np.ptp(cy) > 50 else 0.0
    p0 = float(np.median(p - dp * (cy - y0)))
    back = -1 if seat == 1 else +1
    # box centres sit on the body line shifted to the back face by 0.55 p(y): x_c = x_body + back * 0.55 p,
    # so the body line is x_body = x_c - back * 0.55 p (slope k - back * 0.55 dp) -- hand_motion's SIDES layout
    x_at = a + k * cy
    xb0 = float(np.median(x_at - back * 0.55 * (p0 + dp * (cy - y0))))
    reach = 1.6 * p0                                     # room for the drawn tile at either end
    return dict(x0=xb0, y0=y0, k=float(k - back * 0.55 * dp), ymin=int(max(cy.min() - reach, 0)),
                ymax=int(min(cy.max() + reach, H)), p0=p0, dp=dp, back=back, pitch=p0)


def fit_top(b: np.ndarray) -> Optional[dict]:
    if len(b) < MIN_BOXES:
        return None
    c = np.sort((b[:, 0] + b[:, 2]) / 2)
    w = float(np.median(b[:, 2] - b[:, 0]))
    gaps = np.diff(c)
    gaps = gaps[(gaps > 0.5 * w) & (gaps < 2.5 * w)]                  # neighbours (not the drawn-tile gap)
    pitch = float(np.median(gaps)) if len(gaps) >= 3 else w           # box spacing: robust to box width
    y1, y2 = float(np.median(b[:, 1])), float(np.median(b[:, 3]))
    h = y2 - y1
    left, right = c.min() - 0.5 * pitch, c.max() + 0.5 * pitch
    return dict(x1=int(max(left - 2.2 * pitch, 0)), x2=int(min(right + 1.8 * pitch, W)),
                y1=int(round(y1 + 0.13 * h)), y2=int(round(y2 - 0.1 * h)), pitch=pitch)


def fit_lines(boxes) -> dict:
    """{1: side dict | None, 2: top dict | None, 3: side dict | None}"""
    seats = split_seats(np.asarray(boxes, np.float64).reshape(-1, 4))
    return {1: fit_side(seats[1], 1), 2: fit_top(seats[2]), 3: fit_side(seats[3], 3)}


class HandLocator:
    """Back-only detector -> fitted hand lines. Call locate(frame) every ~2 s (a few ms on the GPU)."""

    def __init__(self, weights, conf: float = 0.5, imgsz: int = 960):
        self.conf, self.imgsz = conf, imgsz
        onnx = Path(weights).with_suffix(".onnx")
        self.onnx = self.model = None
        if onnx.exists():
            from .infer import OnnxYolo
            self.onnx = OnnxYolo(onnx, conf, 0.5, threads=2)
        else:
            from ultralytics import YOLO
            self.model = YOLO(str(weights))

    def boxes(self, frame) -> np.ndarray:
        if self.onnx is not None:
            return np.array([d[2] for d in self.onnx.detect(frame)], np.float32).reshape(-1, 4)
        import cv2
        if frame.ndim == 3:                              # trained on grayscale, like the tile detector
            frame = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        r = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, iou=0.5, verbose=False)[0]
        return r.boxes.xyxy.cpu().numpy()

    def locate(self, frame) -> dict:
        return fit_lines(self.boxes(frame))
