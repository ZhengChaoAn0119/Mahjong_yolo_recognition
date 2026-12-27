"""
infer.py
Model inference without PyTorch: ONNX Runtime sessions, plus the YOLO pre / post processing in numpy.

    run = load_net(path_without_suffix, torch_loader)     # run(*arrays) -> [arrays]

The .onnx file next to the .pt is used when it exists (made by scripts/export_onnx.py); a developer checkout
without it falls back to PyTorch through torch_loader.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np


def session(path, threads: int = 0):
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads = threads
    o.add_session_config_entry("session.intra_op.allow_spinning", "0")     # idle threads must not burn the CPU
    return ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])


def load_net(path, torch_loader: Callable, threads: int = 1) -> Callable:
    """path: the .pt weights; the .onnx beside it is preferred."""
    onnx = Path(path).with_suffix(".onnx")
    if onnx.exists():
        s = session(onnx, threads)
        names = [i.name for i in s.get_inputs()]
        return lambda *xs: s.run(None, dict(zip(names, xs)))
    import torch
    net = torch_loader(path)

    def run(*xs):
        with torch.inference_mode():
            out = net(*(torch.from_numpy(np.asarray(x)) for x in xs))
        return [o.numpy() for o in (out if isinstance(out, tuple) else (out,))]
    return run


class OnnxYolo:
    """detect(frame) -> [(class, conf, (x1, y1, x2, y2))], class-agnostic NMS, grayscale input (as trained)."""

    def __init__(self, path, conf: float, iou: float, threads: int = 0, max_det: int = 300):
        self.s = session(path, threads)
        i = self.s.get_inputs()[0]
        self.name, (_, _, self.h, self.w) = i.name, i.shape
        self.conf, self.iou, self.max_det = conf, iou, max_det
        self.allowed: Optional[np.ndarray] = None

    def set_allowed_classes(self, cids=None):
        self.allowed = None if cids is None else np.asarray(sorted(cids))

    def _blob(self, frame) -> Tuple[np.ndarray, float, int, int]:
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        h, w = g.shape
        r = min(self.h / h, self.w / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        if (nh, nw) != (h, w):
            g = cv2.resize(g, (nw, nh), interpolation=cv2.INTER_LINEAR)
        top, left = (self.h - nh) // 2, (self.w - nw) // 2
        x = np.full((self.h, self.w), 114, np.uint8)
        x[top:top + nh, left:left + nw] = g
        x = x.astype(np.float32) / 255
        return np.broadcast_to(x, (1, 3, self.h, self.w)), r, top, left

    def detect(self, frame) -> List[tuple]:
        x, r, top, left = self._blob(frame)
        out = self.s.run(None, {self.name: np.ascontiguousarray(x)})[0][0]       # 4 + nc, N
        sc = out[4:]
        if self.allowed is not None:                     # the best *allowed* class wins (3P has no 2m-8m)
            mask = np.zeros(len(sc), bool)
            mask[self.allowed] = True
            mask[34:] = True                             # tile backs are never restricted
            sc = np.where(mask[:, None], sc, 0)
        cls, conf = sc.argmax(0), sc.max(0)
        keep = conf >= self.conf
        if not keep.any():
            return []
        cx, cy, w, h = out[:4, keep]
        cls, conf = cls[keep], conf[keep]
        x1, y1 = (cx - w / 2 - left) / r, (cy - h / 2 - top) / r
        w, h = w / r, h / r
        order = cv2.dnn.NMSBoxes(np.stack([x1, y1, w, h], 1).tolist(), conf.tolist(), self.conf, self.iou)
        return [(int(cls[i]), float(conf[i]), (float(x1[i]), float(y1[i]), float(x1[i] + w[i]), float(y1[i] + h[i])))
                for i in np.asarray(order).reshape(-1)[:self.max_det]]
