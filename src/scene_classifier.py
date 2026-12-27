"""
scene_classifier.py
Whole-frame scene classifier: what is the game screen showing right now?

    play   對局中 — parse tiles normally
    win    和了   — win result screen (the hand is over)
    draw   流局   — draw screen with revealed hands (the hand is over)
    score  點數變動 / end 終局 / other 其他 — not the table

Learned from per-frame labels (2,478 hand-labeled frames), not from
screen positions, so a new table style / layout only needs a few more labeled frames.
MobileNetV3-small (ImageNet init) on a 256x144 grayscale thumbnail; under 1 ms on a CPU.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .infer import load_net

SCENES = ("play", "win", "draw", "score", "end", "other")
SCENE_ZH = {"play": "對局中", "win": "和了", "draw": "流局", "score": "點數變動", "end": "終局", "other": "其他"}
IN_W, IN_H = 256, 144
MEAN, STD = 0.45, 0.25


def to_gray_small(img: np.ndarray, w: int = IN_W, h: int = IN_H) -> np.ndarray:
    """BGR / gray frame of any size -> uint8 gray w x h (the game is rendered 16:9)."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


class SceneClassifier:
    """predict(frame) -> (scene, prob) of this frame alone; the tracker weighs it against the table evidence."""

    def __init__(self, ckpt: str | Path):
        def torch_net(pt):
            from .torch_nets import load_scene
            return load_scene(pt)[0]
        self.scenes = SCENES
        self.net = load_net(ckpt, torch_net)

    def probs(self, frame: np.ndarray) -> np.ndarray:
        g = (to_gray_small(frame).astype(np.float32) / 255 - MEAN) / STD
        z = self.net(np.ascontiguousarray(np.broadcast_to(g, (1, 3, IN_H, IN_W))))[0][0]
        e = np.exp(z - z.max())
        return e / e.sum()

    def predict(self, frame: np.ndarray):
        p = self.probs(frame)
        k = int(p.argmax())
        return self.scenes[k], float(p[k])
