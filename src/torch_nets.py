"""
torch_nets.py
PyTorch definitions of the small networks. Only the exporter (scripts/export_onnx.py) and the fallback for a
checkout without .onnx files import this; the app itself runs on ONNX Runtime and never loads torch.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def scene_net(n_classes: int, pretrained: bool = False) -> nn.Module:
    import torchvision
    m = torchvision.models.mobilenet_v3_small(weights="DEFAULT" if pretrained else None)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, n_classes)
    return m


def _conv(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))


class GlyphNet(nn.Module):
    def __init__(self, n_chars: int):
        super().__init__()
        self.f = nn.Sequential(_conv(1, 16), _conv(16, 32), _conv(32, 64), nn.Flatten(), nn.Dropout(0.3),
                               nn.Linear(64 * 3 * 2, n_chars))

    def forward(self, x):
        return self.f(x)


class WindNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(_conv(1, 16), _conv(16, 32), _conv(32, 32), nn.Flatten(), nn.Dropout(0.3),
                               nn.Linear(32 * 9, 5))

    def forward(self, x):
        return self.f(x)


def load_scene(pt):
    sd = torch.load(str(pt), map_location="cpu")
    m = scene_net(len(sd["scenes"]))
    m.load_state_dict(sd["model"])
    return m.eval(), tuple(sd["scenes"])


def load_reader(pt, n_chars: int = 0):
    m = GlyphNet(n_chars) if n_chars else WindNet()
    m.load_state_dict(torch.load(str(pt), map_location="cpu"))
    return m.eval()


def load_discard(pt):
    from .discard_model import DiscardNet
    ck = torch.load(str(pt), map_location="cpu", weights_only=True)
    m = DiscardNet(channels=ck.get("channels", 128), n_blocks=ck.get("blocks", 8))
    m.load_state_dict(ck["model_state"])
    return m.eval()
