"""
detector.py
Pick the full-table detector this machine can run:

    TensorRT engine (src/fast_detector.py, ~5 ms) when tensorrt is installed and the .engine file exists
    (engines are machine-specific: build one with training/full_table/export.py), else
    ONNX Runtime on the CPU (best.onnx, ~30 ms; what the packaged app ships), else
    the Ultralytics / PyTorch weights (best.pt) of a developer checkout.

All expose detect(frame_bgr) -> [(model_cid, conf, (x1, y1, x2, y2))] and set_allowed_classes(cids).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import cv2


class TorchDetector:
    def __init__(self, weights, conf: float = 0.28, iou: float = 0.35, imgsz=(640, 1120)):
        import torch
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        self.conf, self.iou, self.imgsz = conf, iou, list(imgsz)
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.classes = None

    def set_allowed_classes(self, model_cids=None):
        self.classes = None if model_cids is None else sorted(model_cids)

    def detect(self, frame_bgr):
        # the model was trained on grayscale frames (3 identical channels)
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
        b = self.model.predict(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), conf=self.conf, iou=self.iou,
                               imgsz=self.imgsz, device=self.device, classes=self.classes,
                               agnostic_nms=True, verbose=False)[0].boxes
        return [(int(c), float(s), tuple(map(float, xy)))
                for c, s, xy in zip(b.cls.tolist(), b.conf.tolist(), b.xyxy.tolist())]


def load_detector(path, conf: float = 0.28):
    path = Path(path)
    if path.suffix == ".engine":
        if path.exists() and importlib.util.find_spec("tensorrt") is not None:
            from .fast_detector import FastDetector
            return FastDetector(str(path), conf=conf)
        path = path.with_name("best.pt")
    if path.with_suffix(".onnx").exists():
        from .infer import OnnxYolo
        return OnnxYolo(path.with_suffix(".onnx"), conf, 0.35)
    return TorchDetector(path, conf=conf)
