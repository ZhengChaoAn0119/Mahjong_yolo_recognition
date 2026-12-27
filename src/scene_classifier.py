"""
scene_classifier.py
Whole-frame scene classifier: what is the game screen showing right now?

    play   對局中 — parse tiles normally
    win    和了   — win result screen (the hand is over)
    draw   流局   — draw screen with revealed hands (the hand is over)
    score  點數變動 / end 終局 / other 其他 — not the table

Learned from per-frame labels (2,478 hand-labeled frames), not from
screen positions, so a new table style / layout only needs a few more labeled frames.
MobileNetV3-small (ImageNet init) on a 256x144 grayscale thumbnail; ~1-2 ms on the GPU.
"""
from __future__ import annotations

from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

SCENES = ("play", "win", "draw", "score", "end", "other")
SCENE_ZH = {"play": "對局中", "win": "和了", "draw": "流局", "score": "點數變動", "end": "終局", "other": "其他"}
IN_W, IN_H = 256, 144
MEAN, STD = 0.45, 0.25


def build_model(n_classes: int = len(SCENES), pretrained: bool = True) -> nn.Module:
    import torchvision
    m = torchvision.models.mobilenet_v3_small(weights="DEFAULT" if pretrained else None)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, n_classes)
    return m


def to_gray_small(img: np.ndarray, w: int = IN_W, h: int = IN_H) -> np.ndarray:
    """BGR / gray frame of any size -> uint8 gray w x h (the game is rendered 16:9)."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def to_tensor(gray: np.ndarray) -> torch.Tensor:
    """uint8 HxW (or NxHxW) -> float N x 3 x H x W, normalized."""
    t = torch.from_numpy(gray).float().div_(255).sub_(MEAN).div_(STD)
    if t.ndim == 2:
        t = t[None]
    return t[:, None].expand(-1, 3, -1, -1)


class SceneClassifier:
    """predict(frame) -> (scene, prob). `smooth` = majority vote over the last N predictions."""

    def __init__(self, ckpt: str | Path, device: str = "cuda", smooth: int = 5):
        self.device = device if torch.cuda.is_available() else "cpu"
        sd = torch.load(str(ckpt), map_location="cpu")
        self.scenes = tuple(sd.get("scenes", SCENES))
        self.model = build_model(len(self.scenes), pretrained=False)
        self.model.load_state_dict(sd["model"])
        self.model.eval().to(self.device)
        self.half = self.device == "cuda"
        if self.half:
            self.model.half()
        self.hist = deque(maxlen=smooth)

    @torch.inference_mode()
    def probs(self, frame: np.ndarray) -> np.ndarray:
        x = to_tensor(to_gray_small(frame)).to(self.device)
        if self.half:
            x = x.half()
        return torch.softmax(self.model(x).float(), 1)[0].cpu().numpy()

    def predict(self, frame: np.ndarray):
        p = self.probs(frame)
        k = int(p.argmax())
        self.hist.append(self.scenes[k])
        scene = Counter(self.hist).most_common(1)[0][0]
        return scene, float(p[k])
