"""
fast_detector.py
Lean full-table tile detector: one TensorRT (FP16) pass over the whole
canonical 1128x634 frame, skipping the Ultralytics predictor's per-call
Python overhead.

Accepts engines exported by Ultralytics (`model.export(format="engine",
half=True, imgsz=[544, 960])`), which prefix the serialized engine with a
4-byte length + JSON metadata header. Handles both output layouts:
  - YOLOv8/11 style:   (1, 4 + nc, N) raw predictions -> conf filter + NMS here
  - YOLO26 end-to-end: (1, max_det, 6) [x1, y1, x2, y2, conf, cls] (NMS-free)

Usage:
    from src.fast_detector import FastDetector
    det = FastDetector("models/full_table/best_640x1120.engine")
    dets = det.detect(frame_bgr)          # -> List[(model_cid, conf, (x1, y1, x2, y2))]
"""
from __future__ import annotations

import json
from typing import List, Tuple

import cv2
import numpy as np
import tensorrt as trt
import torch
import torchvision

_TRT_LOGGER = trt.Logger(trt.Logger.WARNING)


class FastDetector:
    def __init__(self, engine_path, conf: float = 0.28, iou: float = 0.35,
                 agnostic: bool = True, max_det: int = 300):
        self.conf, self.iou, self.agnostic, self.max_det = conf, iou, agnostic, max_det
        self.device = torch.device("cuda:0")

        with open(engine_path, "rb") as f:
            raw = f.read()
        meta_len = int.from_bytes(raw[:4], byteorder="little")
        try:
            self.meta = json.loads(raw[4:4 + meta_len].decode())
            blob = raw[4 + meta_len:]
        except (UnicodeDecodeError, json.JSONDecodeError):
            self.meta, blob = {}, raw            # plain engine without Ultralytics header

        self.engine = trt.Runtime(_TRT_LOGGER).deserialize_cuda_engine(blob)
        self.context = self.engine.create_execution_context()

        self.in_name = self.out_name = None
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.in_name = name
            else:
                self.out_name = name
        in_shape = tuple(self.engine.get_tensor_shape(self.in_name))      # (1, 3, H, W)
        out_shape = tuple(self.engine.get_tensor_shape(self.out_name))
        self.in_h, self.in_w = in_shape[2], in_shape[3]
        self.in_dtype = torch.float16 if self.engine.get_tensor_dtype(self.in_name) == trt.DataType.HALF else torch.float32
        out_dtype = torch.float16 if self.engine.get_tensor_dtype(self.out_name) == trt.DataType.HALF else torch.float32

        self.inp = torch.empty(in_shape, dtype=self.in_dtype, device=self.device)
        self.out = torch.empty(out_shape, dtype=out_dtype, device=self.device)
        self.context.set_tensor_address(self.in_name, self.inp.data_ptr())
        self.context.set_tensor_address(self.out_name, self.out.data_ptr())
        self.end2end = len(out_shape) == 3 and out_shape[2] == 6
        self.stream = torch.cuda.Stream(self.device)
        self._letterbox_cache = None
        self.class_mask = None

    def set_allowed_classes(self, model_cids=None):
        """Restrict predictions to these model class ids (None = all). For sanma pass
        every class except 2m-8m: the best *allowed* class wins, so a 1m that looks a
        bit like 2m is still reported as 1m instead of being dropped."""
        if model_cids is None:
            self.class_mask = None
            return
        nc = self.out.shape[1] - 4 if not self.end2end else 0
        m = torch.zeros(nc, device=self.device, dtype=torch.float32)
        m[list(model_cids)] = 1.0
        m[34:] = 1.0                       # non-tile classes (tile backs) are never restricted
        self.class_mask = m

    # ── preprocessing ────────────────────────────────────────────────────────
    def _letterbox_params(self, h: int, w: int):
        if self._letterbox_cache and self._letterbox_cache[0] == (h, w):
            return self._letterbox_cache[1]
        r = min(self.in_h / h, self.in_w / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        top = (self.in_h - nh) // 2
        left = (self.in_w - nw) // 2
        params = (r, nh, nw, top, left)
        self._letterbox_cache = ((h, w), params)
        return params

    def _preprocess(self, frame_bgr: np.ndarray):
        h, w = frame_bgr.shape[:2]
        r, nh, nw, top, left = self._letterbox_params(h, w)
        # Grayscale like production (src/detector.py): the model was
        # trained on 3 identical channels, so one channel broadcast is equivalent.
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
        if (nh, nw) != (h, w):
            gray = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_LINEAR)
        g = torch.from_numpy(gray).to(self.device, non_blocking=True)
        self.inp.fill_(114 / 255)
        self.inp[0, :, top:top + nh, left:left + nw] = (g.to(self.in_dtype) / 255).unsqueeze(0)
        return r, top, left

    # ── inference ────────────────────────────────────────────────────────────
    @torch.inference_mode()
    def detect(self, frame_bgr: np.ndarray) -> List[Tuple[int, float, Tuple[float, float, float, float]]]:
        with torch.cuda.stream(self.stream):
            r, top, left = self._preprocess(frame_bgr)
            self.context.execute_async_v3(self.stream.cuda_stream)
            out = self.out[0].float()

            if self.end2end:                                  # (max_det, 6)
                out = out[out[:, 4] >= self.conf]
                boxes, scores, cls = out[:, :4], out[:, 4], out[:, 5].long()
            else:                                             # (4 + nc, N)
                out = out.T                                   # (N, 4 + nc)
                cls_scores = out[:, 4:]
                if self.class_mask is not None:               # e.g. 3P: 2m-8m don't exist
                    cls_scores = cls_scores * self.class_mask
                scores, cls = cls_scores.max(1)
                keep = scores >= self.conf
                out, scores, cls = out[keep], scores[keep], cls[keep]
                cx, cy, bw, bh = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
                boxes = torch.stack((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2), 1)
                if self.agnostic:
                    keep = torchvision.ops.nms(boxes, scores, self.iou)
                else:
                    keep = torchvision.ops.batched_nms(boxes, scores, cls, self.iou)
                keep = keep[: self.max_det]
                boxes, scores, cls = boxes[keep], scores[keep], cls[keep]

            boxes = boxes.clone()
            boxes[:, [0, 2]] -= left
            boxes[:, [1, 3]] -= top
            boxes /= r
            res = torch.cat((boxes, scores[:, None], cls[:, None].float()), 1).cpu().numpy()
        return [(int(c), float(s), (float(x1), float(y1), float(x2), float(y2)))
                for x1, y1, x2, y2, s, c in res]
