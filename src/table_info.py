"""
table_info.py
Reads the game info shown on screen, so the user never types it in:
round wind + kyoku (東3局), tiles left in the wall (余N), honba, riichi sticks on the table (立直),
the four scores and every seat's wind (the 東 seat is the dealer).

Stage 1 (2026-11-29):
  - fields are cropped at the Majsoul default layout positions (runs/reader/fields.py boxes);
    a learned field detector is the planned replacement so other layouts / styles carry over
  - glyphs are segmented and read by a small CNN trained from clustered glyphs (runs/reader/);
    seat-wind markers by a CNN trained on labels derived from turn order
  - every read is checked with game rules before it is trusted:
      round = 東|南|西|北 + 1-4 + 局,  余 = number,  scores end in 00,
      sum(scores) + 1000 x deposits == 100000 (4P) / 105000 (3P),
      seat winds follow turn order (3P: E-S-W over the occupied seats)
    and must repeat on STABLE_READS consecutive reads; otherwise the last good value is kept.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models" / "reader"
CHARS = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'x', '余', '北', '南', '局', '東', '西']
WINDS = ['東', '南', '西', '北', '空']
STABLE_READS = 3

FIELDS = {                     # name: (x1, y1, x2, y2, rotation to upright) on the canonical 1128x634 frame
    "round":   (528, 226, 590, 247, 0),
    "left":    (528, 249, 590, 269, 0),
    "score0":  (535, 273, 592, 294, 0),
    "score1":  (605, 226, 628, 270, 90),
    "score2":  (535, 204, 592, 225, 180),
    "score3":  (504, 227, 526, 270, 270),
    "wind0":   (468, 287, 498, 313, 0),
    "wind1":   (624, 286, 655, 313, 90),
    "wind2":   (614, 180, 652, 212, 180),
    "wind3":   (475, 184, 503, 209, 270),
    "kyotaku": (44, 80, 86, 106, 0),
    "honba":   (144, 80, 186, 106, 0),
}
_ROT = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
_UNIT = {"score0": 0.75, "score2": 0.77, "score1": 0.38, "score3": 0.38}   # one digit's width / height
GW, GH = 20, 28


def _crop(img, name, scale=3, box=None):
    """Crop a field upright. box = (x1, y1, x2, y2) on the canonical frame overrides the fixed position
    (e.g. from the learned field detector); the crop is resized to the field's nominal size either way."""
    x1, y1, x2, y2, rot = FIELDS[name]
    bx1, by1, bx2, by2 = box if box is not None else (x1, y1, x2, y2)
    sx, sy = img.shape[1] / 1128, img.shape[0] / 634
    c = img[max(0, int(by1 * sy)):int(by2 * sy), max(0, int(bx1 * sx)):int(bx2 * sx)]
    if c.size == 0:
        c = np.zeros((y2 - y1, x2 - x1, 3), np.uint8)
    c = cv2.resize(c, ((x2 - x1) * scale, (y2 - y1) * scale), interpolation=cv2.INTER_CUBIC)
    return cv2.rotate(c, _ROT[rot]) if rot else c


def _segment(c, field=None):
    g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY) if c.ndim == 3 else c
    g = cv2.GaussianBlur(g, (3, 3), 0)
    _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if b.mean() > 127:
        return []
    H, W = b.shape
    n, _, st, _ = cv2.connectedComponentsWithStats(b, 8)
    boxes = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 12 or h < H * 0.25 or x == 0 or x + w >= W or y + h >= H or y == 0 and h < H * 0.5:
            continue
        boxes.append([x, y, x + w, y + h])
    boxes.sort()
    merged = []
    for bx in boxes:
        if merged and bx[0] < merged[-1][2] - 2:
            m = merged[-1]
            merged[-1] = [min(m[0], bx[0]), min(m[1], bx[1]), max(m[2], bx[2]), max(m[3], bx[3])]
        else:
            merged.append(bx)
    unit = _UNIT.get(field)
    if unit:
        split = []
        for x1, y1, x2, y2 in merged:
            k = max(1, int(round((x2 - x1) / max(y2 - y1, 1) / unit)))
            split += [[x1 + (x2 - x1) * j // k, y1, x1 + (x2 - x1) * (j + 1) // k, y2] for j in range(k)]
        merged = split
    out = []
    for x1, y1, x2, y2 in merged:
        gl = b[y1:y2, x1:x2]
        s = GH / max(y2 - y1, (x2 - x1) * GH / GW)
        gl = cv2.resize(gl, (max(1, int((x2 - x1) * s)), max(1, int((y2 - y1) * s))), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((GH, GW), np.uint8)
        oy, ox = (GH - gl.shape[0]) // 2, (GW - gl.shape[1]) // 2
        canvas[oy:oy + gl.shape[0], ox:ox + gl.shape[1]] = gl
        out.append(canvas)
    return out


def _conv(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))


class _GlyphNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(_conv(1, 16), _conv(16, 32), _conv(32, 64), nn.Flatten(), nn.Dropout(0.3),
                               nn.Linear(64 * 3 * 2, len(CHARS)))

    def forward(self, x):
        return self.f(x)


class _WindNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(_conv(1, 16), _conv(16, 32), _conv(32, 32), nn.Flatten(), nn.Dropout(0.3),
                               nn.Linear(32 * 9, 5))

    def forward(self, x):
        return self.f(x)


@dataclass
class TableInfo:
    round_wind: Optional[int] = None      # 0 東 1 南 2 西 3 北
    kyoku: Optional[int] = None           # 1-4
    left: Optional[int] = None            # tiles left in the wall
    honba: Optional[int] = None
    kyotaku: Optional[int] = None
    scores: List[Optional[int]] = field(default_factory=lambda: [None] * 4)   # relative seats, None = empty (3P)
    winds: List[Optional[int]] = field(default_factory=lambda: [None] * 4)    # seat wind per relative seat
    valid: bool = False                   # all checks passed at least once

    @property
    def dealer(self) -> Optional[int]:
        return self.winds.index(0) if 0 in self.winds else None

    def summary(self) -> str:
        if not self.valid:
            return "對局資訊：讀取中…"
        names = ("自家", "下家", "對家", "上家")
        sc = "  ".join(f"{names[i]} {s}" for i, s in enumerate(self.scores) if s is not None)
        return (f"{'東南西北'[self.round_wind]}{self.kyoku}局  {self.honba}本場  立直 {self.kyotaku}  余 {self.left}\n"
                f"{sc}")


def parse_reads(r: dict):
    """Raw strings -> (values dict, list of rule violations)."""
    out, errs = {}, []
    m = re.fullmatch(r'([東南西北])([1-4])局', r.get('round', ''))
    if m:
        out['round'] = ('東南西北'.index(m[1]), int(m[2]))
    else:
        errs.append('round')
    m = re.fullmatch(r'余(\d{1,3})', r.get('left', ''))
    if m:
        out['left'] = int(m[1])
    else:
        errs.append('left')
    for k in ('kyotaku', 'honba'):
        t = r.get(k, '').lstrip('x')
        if re.fullmatch(r'\d{1,2}', t):
            out[k] = int(t)
        else:
            errs.append(k)
    sc = []
    for i in range(4):
        t = r.get(f'score{i}', '')
        if t == '':
            sc.append(None)
        elif re.fullmatch(r'\d{1,6}', t) and t.endswith('00'):
            sc.append(int(t))
        else:
            sc.append(None)
            errs.append(f'score{i}')
    out['scores'] = sc
    if not errs:
        n = sum(s is not None for s in sc)
        total = {4: 100000, 3: 105000}.get(n)
        if total is None or sum(s for s in sc if s is not None) + 1000 * out['kyotaku'] != total:
            errs.append('sum')
    w = r.get('winds')
    if w:
        empty = [x == 4 for x in w]
        if _winds_ok(w, empty) and [s is None for s in sc] == empty:
            out['winds'] = [None if x == 4 else x for x in w]
        else:
            errs.append('winds')
    return out, errs


def _winds_ok(w, empty):
    if empty[0] or w[0] > 3:
        return False
    if not any(empty):
        return all(w[i] == (w[0] + i) % 4 for i in range(4))
    if sum(empty) != 1 or w[0] == 3:
        return False
    k = w[0]
    for i in range(4):
        if empty[i]:
            continue
        if w[i] != k % 3:
            return False
        k += 1
    return True


class TableInfoReader:
    def __init__(self, device: str = "cpu"):
        self.device = device
        self.glyph = _GlyphNet()
        self.glyph.load_state_dict(torch.load(MODELS / "glyph_net.pt", map_location="cpu"))
        self.wind = _WindNet()
        self.wind.load_state_dict(torch.load(MODELS / "wind_net.pt", map_location="cpu"))
        self.glyph.eval().to(device)
        self.wind.eval().to(device)
        self.info = TableInfo()
        self._pending, self._count = None, 0
        self.last_errors: List[str] = []

    @torch.inference_mode()
    def read_raw(self, frame: np.ndarray, boxes: Optional[dict] = None) -> dict:
        """boxes: optional {field name: (x1, y1, x2, y2)} replacing the fixed FIELDS positions."""
        boxes = boxes or {}
        names = ["round", "left", "score0", "score1", "score2", "score3", "kyotaku", "honba"]
        glyphs, owner = [], []
        for n in names:
            for g in _segment(_crop(frame, n, box=boxes.get(n)), n):
                glyphs.append(g)
                owner.append(n)
        r = {n: "" for n in names}
        if glyphs:
            x = torch.tensor(np.stack(glyphs) / 255.0, dtype=torch.float32)[:, None].to(self.device)
            for n, k in zip(owner, self.glyph(x).argmax(1).tolist()):
                r[n] += CHARS[k]
        w = [cv2.resize(cv2.cvtColor(_crop(frame, f"wind{i}", 1, box=boxes.get(f"wind{i}")), cv2.COLOR_BGR2GRAY), (24, 24),
                        interpolation=cv2.INTER_AREA) for i in range(4)]
        x = torch.tensor(np.stack(w) / 255.0, dtype=torch.float32)[:, None].to(self.device)
        r["winds"] = self.wind(x).argmax(1).tolist()
        return r

    def update(self, frame: np.ndarray) -> TableInfo:
        """Read one frame; the info changes only after STABLE_READS identical valid reads."""
        vals, errs = parse_reads(self.read_raw(frame))
        self.last_errors = errs
        if errs:
            self._pending, self._count = None, 0
            return self.info
        key = (vals['round'], vals['honba'], vals['kyotaku'], tuple(vals['scores']), tuple(vals.get('winds', ())))
        if key == self._pending:
            self._count += 1
        else:
            self._pending, self._count = key, 1
        if self._count >= STABLE_READS:
            i = self.info
            i.round_wind, i.kyoku = vals['round']
            i.honba, i.kyotaku, i.scores = vals['honba'], vals['kyotaku'], vals['scores']
            i.winds = vals['winds']
            i.valid = True
        if self.info.valid:
            self.info.left = vals['left']        # changes every draw; already rule-checked this frame
        return self.info
