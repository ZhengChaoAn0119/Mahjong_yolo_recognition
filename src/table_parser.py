"""
table_parser.py
Full-table detections -> structured table (who owns which tile).

Input : detections from FastDetector.detect() on the canonical 1128x634 frame,
        i.e. [(model_cid, conf, (x1, y1, x2, y2)), ...]
Output: TableSnapshot — own hand (+ drawn tile), the 4 discard ponds in
        discard order, the 4 meld areas grouped into sets, dora indicators.

Seats are relative to the player: 0 = 自家 (bottom), 1 = 下家 (right),
2 = 對家 (top), 3 = 上家 (left) — the same order build_tenhou_dataset.py uses
for opponents (actor+1, +2, +3), so the DiscardNet encoder can use it directly.

Geometry was fitted on the 289 labeled frames of dataset/full_table
(both 3P and 4P tables share the same layout):
  - dora indicators : top-left box
  - own hand row    : y > 520; full-size tiles (h > 75) are the concealed hand,
                      smaller ones at its right end are own melds / kita
  - ponds           : inside CENTER_POLY, split by the centre score placard;
                      tiles beyond two placard edges (pond corners) go by
                      orientation (bottom/top ponds upright, left/right sideways)
  - melds           : outside the pond — each player's melds sit on their
                      right-hand side: top-right = 下家, top-left = 對家,
                      bottom-left = 上家
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .tile_codec import MODEL_TO_TILE, N_TILES, TILE_NAMES

SEAT_NAMES = ("自家", "下家", "對家", "上家")

CANON_W, CANON_H = 1128, 634
CENTER_POLY = np.array([[390, 125], [740, 125], [879, 292], [879, 481],
                        [740, 526], [390, 526], [247, 481], [247, 292]], np.int32)
PLACARD = (474, 180, 654, 330)        # centre score placard (x1, y1, x2, y2)
DORA_BOX = (190, 70)                  # cx < 190 and cy < 70
HAND_Y = 520
HAND_MIN_X = 120
HAND_MELD_GAP = 0.9                   # own melds sit right of the hand after a gap > 0.9 tile width
                                      # (drawn-tile gap is only ~0.16)
KITA_SELF = (700, 455)                # own 拔北 row: cx > 700 and cy > 455 inside the pond polygon


@dataclass
class Tile:
    tid: int                          # standard tile id 0-33 (tile_codec order)
    conf: float
    xyxy: Tuple[float, float, float, float]
    aka: bool = False                 # red five (set by mark_aka from the colour frame)
    corner: tuple = ()                # pond corner: the seats whose ponds meet there (classify)

    @property
    def name(self) -> str:
        return TILE_NAMES[self.tid]

    @property
    def cx(self) -> float:
        return (self.xyxy[0] + self.xyxy[2]) / 2

    @property
    def cy(self) -> float:
        return (self.xyxy[1] + self.xyxy[3]) / 2

    @property
    def w(self) -> float:
        return self.xyxy[2] - self.xyxy[0]

    @property
    def h(self) -> float:
        return self.xyxy[3] - self.xyxy[1]


@dataclass
class TableSnapshot:
    """One frame's parsed table. Lists are in reading / discard order."""
    hand: List[Tile] = field(default_factory=list)            # concealed, left -> right, without drawn
    drawn: Optional[Tile] = None                              # just-drawn tile (separated by a gap)
    ponds: List[List[Tile]] = field(default_factory=lambda: [[] for _ in range(4)])
    melds: List[List[List[Tile]]] = field(default_factory=lambda: [[] for _ in range(4)])
    dora: List[Tile] = field(default_factory=list)
    riichi_tile: List[Optional[int]] = field(default_factory=lambda: [None] * 4)  # pond index of a sideways tile
    seat_of: List[Tuple[Tile, str]] = field(default_factory=list)  # every tile with its zone key, for drawing
    # opponents' concealed hands (tile backs, detector class `back`), per seat, from the hand's start
    backs: List[List[Tuple[float, float, float, float]]] = field(default_factory=lambda: [[] for _ in range(4)])
    opp_drawn: List[bool] = field(default_factory=lambda: [False] * 4)   # a drawn tile sits apart at the end
    opp_hole: List[bool] = field(default_factory=lambda: [False] * 4)    # a tile is missing inside the hand

    # ── convenience ──────────────────────────────────────────────────────────
    def hand_tids(self, with_drawn: bool = True) -> List[int]:
        t = [x.tid for x in self.hand]
        if with_drawn and self.drawn is not None:
            t.append(self.drawn.tid)
        return t

    def n_tiles(self) -> int:
        return len(self.seat_of)

    @property
    def is_table(self) -> bool:
        """Looks like a game table: a dora indicator in its box and a hand row.
        False on the lobby / result screens, where only scattered false positives appear."""
        return len(self.dora) >= 1 and len(self.hand) + (self.drawn is not None) >= 1


# ─────────────────────────────────────────────────────────────────────────────

def _in_poly(x: float, y: float) -> bool:
    return cv2.pointPolygonTest(CENTER_POLY, (float(x), float(y)), False) >= 0


def classify(t: Tile, sx: float = 1.0, sy: float = 1.0, sanma: bool = False) -> str:
    """Zone key for one tile: 'dora' | 'hand' | 'meld0'..'meld3' | 'pond0'..'pond3'.
    sx/sy scale frame coords to canonical coords (1.0 when the frame is 1128x634)."""
    cx, cy, w, h = t.cx * sx, t.cy * sy, t.w * sx, t.h * sy
    if cx < DORA_BOX[0] and cy < DORA_BOX[1]:
        return "dora"
    if cy > HAND_Y and cx > HAND_MIN_X:
        return "hand"                           # split into hand / own melds in parse()
    if not _in_poly(cx, cy):
        if cy < 120:
            return "meld1" if cx >= 760 else "meld2"
        if cx >= CANON_W / 2:
            return "meld0" if cy >= 400 else "meld1"
        return "meld3"
    if sanma and cx > KITA_SELF[0] and cy > KITA_SELF[1]:
        return "meld0"                          # own kita (sanma only), right of own pond
    px1, py1, px2, py2 = PLACARD
    sides = [s for s, cond in ((0, cy > py2), (1, cx > px2), (2, cy < py1), (3, cx < px1)) if cond]
    if not sides:
        return "pond0"                          # on the placard itself — rare, nearest to own pond
    if len(sides) > 1:                          # pond corner: decide by tile orientation (parse() then
        t.corner = tuple(sides)                 # re-checks it against the row it lines up with)
        upright = h > w * 1.05
        match = [s for s in sides if (s in (0, 2)) == upright]
        sides = match or sides
    return f"pond{sides[0]}"


# Pond reading order per seat, in screen coords: (row key, position-in-row key).
# Rows grow away from the placard; within a row tiles go left->right from that player's view.
_POND_ORDER = {
    0: (lambda t: t.cy, lambda t: t.cx),        # self: rows downwards, left -> right
    1: (lambda t: t.cx, lambda t: -t.cy),       # right: rows rightwards, bottom -> top
    2: (lambda t: -t.cy, lambda t: -t.cx),      # top: rows upwards, right -> left
    3: (lambda t: -t.cx, lambda t: t.cy),       # left: rows leftwards, top -> bottom
}


def _order_pond(seat: int, tiles: List[Tile]) -> List[Tile]:
    if not tiles:
        return tiles
    row_key, pos_key = _POND_ORDER[seat]
    size = float(np.median([min(t.w, t.h) for t in tiles]))
    tiles = sorted(tiles, key=row_key)
    rows, cur = [], [tiles[0]]
    for t in tiles[1:]:
        if abs(row_key(t) - row_key(cur[-1])) > 0.55 * size:
            rows.append(cur)
            cur = [t]
        else:
            cur.append(t)
    rows.append(cur)
    rows = [sorted(r, key=pos_key) for r in rows]
    panels = [r for r in rows if _overlay_row(r, [o for o in rows if o is not r])]
    rows = [r for r in rows if not any(r is p for p in panels)]
    # the panel's captions (e.g. 無役) sit right under its tiles and can be read as a lone sideways tile,
    # which then stands in for the pond tile the panel hides: drop anything inside the panel's footprint
    for p in panels:
        x1, y1 = min(t.xyxy[0] for t in p), min(t.xyxy[1] for t in p)
        x2 = max(t.xyxy[2] for t in p)
        y2 = max(t.xyxy[3] for t in p) + 0.6 * float(np.median([t.h for t in p]))
        rows = [[t for t in r if not (x1 <= t.cx <= x2 and y1 <= t.cy <= y2)] for r in rows]
    return [t for r in rows for t in r if r]


def _overlay_row(row: List[Tile], others: List[List[Tile]]) -> bool:
    """A tile panel drawn over the pond (the 聽牌 hint shown while choosing the riichi tile, call
    choices): its tiles are much taller than the pond rows and stand apart, pond tiles touch.
    Relative to the pond itself, so it does not depend on the layout."""
    if others:
        # tile area, row median vs the largest other row: the hint panel ~2.2x, the front row of a far
        # pond only ~1.5x its half-covered back rows
        def area(ts):
            return float(np.median([t.w * t.h for t in ts]))
        if area(row) > 1.8 * max(area(r) for r in others):
            return True
    if len(row) < 2:
        return False
    gaps = [max(abs(b.cx - a.cx), abs(b.cy - a.cy)) / max(min(a.w, a.h), min(b.w, b.h), 1)
            for a, b in zip(row, row[1:])]
    pitch = [g - 1 for g in gaps]                      # space between neighbours, in tile sizes
    return all(0.2 < p < 0.7 for p in pitch)


def _sideways_index(seat: int, pond: List[Tile]) -> Optional[int]:
    """Index of a tile rotated against the rest of the pond (riichi declaration tile). Heuristic."""
    if len(pond) < 3:
        return None
    ratios = np.array([t.h / max(t.w, 1) for t in pond])
    med = float(np.median(ratios))
    for i, r in enumerate(ratios):
        if (med >= 1.0 and r < med * 0.72) or (med < 1.0 and r > med * 1.35):
            return i
    return None


def _group(tiles: List[Tile], horizontal: bool) -> List[List[Tile]]:
    """Split a meld area into sets by gaps along its main axis."""
    if not tiles:
        return []
    key = (lambda t: t.cx) if horizontal else (lambda t: t.cy)
    lo = (lambda t: t.xyxy[0]) if horizontal else (lambda t: t.xyxy[1])
    hi = (lambda t: t.xyxy[2]) if horizontal else (lambda t: t.xyxy[3])
    tiles = sorted(tiles, key=key)
    size = float(np.median([min(t.w, t.h) for t in tiles]))
    groups, cur = [], [tiles[0]]
    for t in tiles[1:]:
        if lo(t) - hi(cur[-1]) > 0.25 * size:
            groups.append(cur)
            cur = [t]
        else:
            cur.append(t)
    groups.append(cur)
    return groups


NORTH = 30
HAKU = 31


def _ankan_backs(tids: Sequence[int]) -> bool:
    """A concealed kan with its two face-down tiles read as 白 (orange-back skins: the detector has no back
    class and calls a blank back 白, 20261209_210318 10:52). 白 X X 白 with X != 白 is no legal set
    otherwise, so it can only be the kan of X shown between two backs."""
    return len(tids) == 4 and tids[0] == tids[3] == HAKU and tids[1] == tids[2] != HAKU


def valid_set(tids: Sequence[int], sanma: bool = False) -> bool:
    """One called set: chi (3 consecutive, same suit), pon (3 same), kan (4 same; a concealed kan shows
    only 2 faces between two backs), kita (1 north, sanma only)."""
    t = sorted(tids)
    if len(t) == 1:
        return sanma and t[0] == NORTH
    if len(t) == 2:
        return t[0] == t[1]
    if len(t) == 4:
        return len(set(t)) == 1
    if len(t) == 3:
        if len(set(t)) == 1:
            return True
        # chi: 3 consecutive number tiles of one suit (no chi in 3P)
        return not sanma and t[2] < 27 and t[0] // 9 == t[2] // 9 and t[1] == t[0] + 1 and t[2] == t[0] + 2
    return False


def _split_sets(tiles: List[Tile], horizontal: bool, sanma: bool) -> List[List[Tile]]:
    """Meld area -> sets. The gap rule alone merges neighbouring melds (they sit almost flush),
    so the row is cut into contiguous valid sets, preferring cuts at the widest gaps.
    Falls back to the gap grouping when no valid split exists (the tracker then rejects it)."""
    if not tiles:
        return []
    # separate rows first (own kita row above the own meld row, kita column beside side melds)
    cross = (lambda t: t.cy) if horizontal else (lambda t: t.cx)
    size = float(np.median([min(t.w, t.h) for t in tiles]))
    tiles = sorted(tiles, key=cross)
    rows, cur = [], [tiles[0]]
    for t in tiles[1:]:
        if cross(t) - cross(cur[-1]) > 1.3 * size:      # kakan stacked tile is ~1 size off; kita rows ~2+
            rows.append(cur)
            cur = [t]
        else:
            cur.append(t)
    rows.append(cur)
    if len(rows) > 1:
        return [g for r in rows for g in _split_row(r, horizontal, sanma)]
    return _split_row(tiles, horizontal, sanma)


def split_melds(tiles: List[Tile], seat: int, sanma: bool) -> List[List[Tile]]:
    """One seat's meld tiles -> sets (also used by the tracker after it corrects a misread tile)."""
    # own / 對家 melds run horizontally; 下家 / 上家 melds run down the screen edges
    groups = _split_sets(tiles, horizontal=seat in (0, 2), sanma=sanma)
    if sanma:   # 3P: kita tiles are laid side by side; a north-only group is one kita per tile, not a kan
        groups = [x for g in groups
                  for x in ([[t] for t in g] if len(g) < 4 and all(t.tid == NORTH for t in g) else [g])]
    return groups


def _split_row(tiles: List[Tile], horizontal: bool, sanma: bool) -> List[List[Tile]]:
    key = (lambda t: t.cx) if horizontal else (lambda t: t.cy)
    lo = (lambda t: t.xyxy[0]) if horizontal else (lambda t: t.xyxy[1])
    hi = (lambda t: t.xyxy[2]) if horizontal else (lambda t: t.xyxy[3])
    tiles = sorted(tiles, key=key)
    n = len(tiles)
    size = float(np.median([min(t.w, t.h) for t in tiles]))
    gap = [(lo(tiles[i + 1]) - hi(tiles[i])) / max(size, 1) for i in range(n - 1)]
    # best[i] = (score, cuts) for tiles[:i]; score rewards cutting at gaps and not cutting where tiles touch
    best = [None] * (n + 1)
    best[0] = (0.0, [])
    for j in range(1, n + 1):
        for k in (1, 2, 3, 4):
            i = j - k
            if i < 0 or best[i] is None:
                continue
            tids = [t.tid for t in tiles[i:j]]
            if not (valid_set(tids, sanma) or _ankan_backs(tids)):
                continue
            inner = sum(max(g, 0) for g in gap[i:j - 1])            # big gaps inside a set are suspicious
            cut = gap[j - 1] if j < n else 0.0
            sc = best[i][0] + cut - 2 * inner
            if best[j] is None or sc > best[j][0]:
                best[j] = (sc, best[i][1] + [j])
    if best[n] is None:
        return _group(tiles, horizontal)
    out, i = [], 0
    for j in best[n][1]:
        g = tiles[i:j]
        out.append(g[1:3] if _ankan_backs([t.tid for t in g]) else g)   # the kan's 2 faces, backs dropped
        i = j
    return out


def _upright(t: Tile) -> bool:
    return t.h > t.w * 1.05


def _absorb_pond_overflow(buckets: dict):
    """Tiles that spilled past the pond polygon (long ponds, riichi rows) end up in a meld bucket.
    A meld-bucket tile that touches a pond tile of the same orientation joins that pond.
    Relative (adjacency) rule, so it does not depend on exact pond extents."""
    moved = True
    while moved:
        moved = False
        for m in range(4):
            keep = []
            for t in buckets[f"meld{m}"]:
                best, best_d = None, None
                for p in range(4):
                    for q in buckets[f"pond{p}"]:
                        if _upright(q) != _upright(t) and not (p in (0, 2)) == (not _upright(t)):
                            continue
                        size = min(q.w, q.h)
                        dx = max(abs(t.cx - q.cx) - (t.w + q.w) / 2, 0)
                        dy = max(abs(t.cy - q.cy) - (t.h + q.h) / 2, 0)
                        d = max(dx, dy)
                        if d < 0.25 * size and (best_d is None or d < best_d):
                            best, best_d = p, d
                if best is None:
                    keep.append(t)
                else:
                    buckets[f"pond{best}"].append(t)
                    moved = True
            buckets[f"meld{m}"] = keep


def _settle_corners(buckets: dict):
    """A tile in a pond corner (beside two ponds) whose orientation test is near its limit (a nearly
    square box) flips between the two ponds frame by frame. A pond row is a straight line of touching
    tiles, so it joins the pond whose row it continues: seats 0 / 2 rows run along x, 1 / 3 along y."""
    for p in range(4):
        for t in list(buckets[f"pond{p}"]):
            sides = t.corner
            if not sides:
                continue
            fits = []
            for s in sides:
                for q in buckets[f"pond{s}"]:
                    if q is t or q.corner:
                        continue
                    size = min(q.w, q.h)
                    along, across = (abs(t.cx - q.cx), abs(t.cy - q.cy)) if s in (0, 2) else                         (abs(t.cy - q.cy), abs(t.cx - q.cx))
                    if across < 0.3 * size and along < 1.4 * max(q.w, q.h):
                        fits.append(s)
                        break
            if len(fits) == 1 and fits[0] != p:
                buckets[f"pond{p}"].remove(t)
                buckets[f"pond{fits[0]}"].append(t)


def _touch(a: Tile, b: Tile, tol: float) -> bool:
    dx = max(abs(a.cx - b.cx) - (a.w + b.w) / 2, 0)
    dy = max(abs(a.cy - b.cy) - (a.h + b.h) / 2, 0)
    return max(dx, dy) < tol * min(a.w, a.h, b.w, b.h)


def _vote_meld_owner(buckets: dict):
    """A seat's melds form one connected strip; the fixed screen split can cut a long strip in two
    (e.g. 下家's column reaching below y=400). Connected meld tiles take the majority owner."""
    tiles = [(t, m) for m in range(4) for t in buckets[f"meld{m}"]]
    n = len(tiles)
    if n < 2:
        return
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            if _touch(tiles[i][0], tiles[j][0], 0.35):
                parent[find(i)] = find(j)
    comps = {}
    for i in range(n):
        comps.setdefault(find(i), []).append(i)
    out = {m: [] for m in range(4)}
    for members in comps.values():
        votes = [tiles[i][1] for i in members]
        owner = max(set(votes), key=votes.count)
        out[owner] += [tiles[i][0] for i in members]
    for m in range(4):
        buckets[f"meld{m}"] = out[m]


FIVES = (4, 13, 22)                   # 5m 5p 5s
AKA_RED = 0.10       # old area-based threshold (red_share); kept for the review tools
# red share of the ink (red_ink), per five: normal 5m <= ~0.6 (its 萬 is red), 5p <= 0.2, 5s <= 0.3;
# red fives >= 0.9 in screenshots, down to ~0.5-0.6 for small / sideways / dimmed tiles in mp4 recordings
AKA_INK = {4: 0.62, 13: 0.45, 22: 0.45}


def red_share(frame: np.ndarray, xyxy) -> float:
    """Share of saturated red pixels on a tile face (colour BGR frame)."""
    x1, y1, x2, y2 = (int(round(v)) for v in xyxy)
    crop = frame[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)]
    if crop.size == 0 or crop.ndim != 3:
        return 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    v_min = 0.35 * float(hsv[..., 2].max())          # relative: dimmed tiles (effects) still count
    red = ((hsv[..., 0] < 10) | (hsv[..., 0] > 170)) & (hsv[..., 1] > 90) & (hsv[..., 2] > v_min)
    return float(red.mean())


def red_ink(frame: np.ndarray, xyxy, margin: float = 0.12) -> float:
    """Share of the ink on a tile face that is red. A red five is drawn entirely in red; a normal five
    already has some red (5m's 萬, the centre of 5p / 5s), so the share of the ink -- not of the area --
    separates them. Ink = dark or saturated pixels (dark red strokes count as ink, and as red by hue);
    the inner crop keeps the pink table cloth out. Checked on screenshots and on mp4 recordings."""
    x1, y1, x2, y2 = xyxy
    w, h = x2 - x1, y2 - y1
    c = frame[max(0, int(y1 + margin * h)):max(0, int(y2 - margin * h)),
              max(0, int(x1 + margin * w)):max(0, int(x2 - margin * w))]
    if c.size == 0 or c.ndim != 3:
        return 0.0
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV).astype(np.int32)
    hh, ss, vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    ink = (vv < 0.6 * float(vv.max())) | (ss > 100)
    red = ink & ((hh < 10) | (hh > 165)) & (ss > 100)
    return float(red.sum()) / max(int(ink.sum()), 1)


def dora_face_down(frame) -> bool:
    """The first of the five indicator slots looks like the fifth: a back, whatever its skin."""
    import cv2
    a, b = frame[28:74, 17:49], frame[24:78, 143:187]
    _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(b, a, cv2.TM_CCOEFF_NORMED))
    if score <= 0.8:
        return False
    # the outline of a 白 matches a back too (live 20261230 19:47: that whole deal was taken for "still being dealt"),
    # its colour does not. Relative to the brightness, for a dimmed screen: a back 2-5 %, a 白 9 %
    inner = (slice(6, -6), slice(5, -5))
    back = b[y:y + a.shape[0], x:x + a.shape[1]][inner]
    return float(cv2.absdiff(a[inner], back).mean()) < 0.07 * float(back.mean())


def mark_aka(snap: "TableSnapshot", frame: np.ndarray, sx: float = 1.0, sy: float = 1.0):
    """The detector works on grayscale (style-robust), where a red five looks like any five.
    Colour decides it: Majsoul's red fives are drawn entirely in red."""
    if frame is None or frame.ndim != 3:
        return
    best = {}
    tiles = [t for t, _ in snap.seat_of]
    if snap.drawn is not None:          # popped off the hand bucket, so it is not in seat_of
        tiles.append(snap.drawn)
    for t in tiles:
        if t.tid in FIVES:
            t.aka = False
            r = red_ink(frame, t.xyxy)
            if r >= AKA_INK[t.tid] and r > best.get(t.tid, (0.0, None))[0]:
                best[t.tid] = (r, t)
    for _, t in best.values():          # game rule: one red five per suit, so keep the reddest
        t.aka = True


BACK_DRAWN_GAP = 0.3       # x pitch: the drawn tile sits apart from the hand
BACK_HOLE_GAP = 0.6        # x pitch: a missing tile inside the hand (a cut is in progress)


def _parse_backs(snap: "TableSnapshot", backs, sx: float, sy: float):
    """Opponents' hands from tile backs. Each hand starts at a fixed end (下家: bottom, 對家: right,
    上家: top) and its drawn tile sits apart at the other end; a hole inside the hand means a tile is
    being cut from it (tedashi). Gaps are measured in the hand's own pitch, so the size on screen
    does not matter."""
    seats = {1: [], 2: [], 3: []}
    for b in backs:
        cx, cy = (b[0] + b[2]) / 2 * sx, (b[1] + b[3]) / 2 * sy
        if cy < 70 and 300 < cx < 880:
            seats[2].append(b)
        elif cx < 330:
            seats[3].append(b)
        elif cx > 800:
            seats[1].append(b)
    key = {1: lambda b: -(b[1] + b[3]), 2: lambda b: -(b[0] + b[2]), 3: lambda b: b[1] + b[3]}
    for s, bs in seats.items():
        bs.sort(key=key[s])
        snap.backs[s] = bs
        if len(bs) < 3:
            continue
        cen = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in bs]
        d = [float(np.hypot(cen[i + 1][0] - cen[i][0], cen[i + 1][1] - cen[i][1])) for i in range(len(cen) - 1)]
        gaps = []
        for i, x in enumerate(d):                       # local pitch: side hands grow towards the viewer
            near = [d[j] for j in range(max(0, i - 2), min(len(d), i + 3)) if j != i]
            gaps.append(x / float(np.median(near)) - 1.0 if near else 0.0)
        snap.opp_drawn[s] = gaps[-1] >= BACK_DRAWN_GAP
        inner = gaps[:-1] if snap.opp_drawn[s] else gaps
        snap.opp_hole[s] = any(g >= BACK_HOLE_GAP for g in inner)


def parse(dets: Sequence[Tuple[int, float, Tuple[float, float, float, float]]],
          frame_w: int = CANON_W, frame_h: int = CANON_H, sanma: bool = False) -> TableSnapshot:
    sx, sy = CANON_W / frame_w, CANON_H / frame_h
    snap = TableSnapshot()
    buckets = {k: [] for k in ("dora", "hand", *(f"meld{i}" for i in range(4)), *(f"pond{i}" for i in range(4)))}
    backs = []
    for cid, conf, box in dets:
        if cid >= len(MODEL_TO_TILE):                   # tile back (opponent's hand)
            backs.append(tuple(float(v) for v in box))
            continue
        t = Tile(int(MODEL_TO_TILE[cid]), float(conf), tuple(float(v) for v in box))
        buckets[classify(t, sx, sy, sanma)].append(t)

    snap.dora = sorted(buckets["dora"], key=lambda t: t.cx)
    _settle_corners(buckets)
    _absorb_pond_overflow(buckets)
    _vote_meld_owner(buckets)

    # Hand row: concealed hand on the left, own melds on the right after a big gap.
    # Relative rules (not absolute sizes) so a hand that sinks / shrinks during animations still splits right.
    row = sorted(buckets["hand"], key=lambda t: t.cx)
    hand = row
    if row:
        wmed = float(np.median([t.w for t in row]))
        for i in range(1, len(row)):
            if row[i].xyxy[0] - row[i - 1].xyxy[2] > HAND_MELD_GAP * wmed:
                hand, buckets["meld0"] = row[:i], buckets["meld0"] + row[i:]
                break
        if len(hand) >= 3:                      # melds are noticeably shorter than hand tiles
            hmed = float(np.median([t.h for t in hand]))
            short = [t for t in hand if t.h < 0.78 * hmed]
            if short and all(t.cx > max(x.cx for x in hand if x not in short) for t in short):
                hand = [t for t in hand if t not in short]
                buckets["meld0"] += short
    buckets["hand"] = hand
    if len(hand) >= 2:
        gap = hand[-1].xyxy[0] - hand[-2].xyxy[2]
        # drawn-tile gap ~0.16x tile width (labeled data); gaps inside the hand <= 0.10x
        if gap > 0.12 * float(np.median([t.w for t in hand])):
            snap.drawn = hand.pop()
    snap.hand = hand

    for s in range(4):
        snap.ponds[s] = _order_pond(s, buckets[f"pond{s}"])
        snap.riichi_tile[s] = _sideways_index(s, snap.ponds[s])
        snap.melds[s] = split_melds(buckets[f"meld{s}"], s, sanma)
    snap.seat_of = [(t, z) for z, ts in buckets.items() for t in ts]
    _parse_backs(snap, backs, sx, sy)
    return snap


def counts34(tids: Sequence[int]) -> np.ndarray:
    c = np.zeros(N_TILES, dtype=np.int32)
    for t in tids:
        c[t] += 1
    return c
