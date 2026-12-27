"""
hand_motion.py
Opponents' tsumogiri / tedashi from *where* their concealed hand changes -- no detector, no labels.

Every frame, each opponent's hand line is reduced to a 1-D brightness profile (mean gray of a small
window every pixel along the line). Tile-back skins do not matter: only changes are used.

  * a draw shows up as a change at one end of the hand (the drawn tile appears apart from it);
  * at the discard, tsumogiri changes only that same spot (the drawn tile leaves, the hand stays);
    tedashi changes the inside of the hand (a tile leaves the middle, then the drawn tile slides in).

Judged by the order of events, never by seconds: the drawn tile is sorted into the hand only after the discard lies
in the pond. So when the pond shows the discard, the drawn tile's place is empty after a tsumogiri and still taken
after a tedashi. The pond itself cannot tell (both kinds of discard look the same there), it marks the moment.

Where the hand lines are comes from the detected tile backs (src/hand_lines.py, set with
HandWatcher.set_geometry); until a fit is available the default layout's lines below are used.
"""
from __future__ import annotations

import warnings

import cv2
import numpy as np

# side seats: centre line of the tile bodies x = x0 + k * (y - y0); pitch p = p0 + dp * (y - y0);
# the sampled window sits between the body and the back face (back = side of the back face)
SIDES = {
    1: dict(x0=956.0, y0=138.7, k=0.331, ymin=92, ymax=490, p0=20.4, dp=0.0335, back=-1, pitch=26.1),   # 下家
    3: dict(x0=179.2, y0=114.6, k=-0.324, ymin=62, ymax=420, p0=20.0, dp=0.0335, back=+1, pitch=23.1),  # 上家
}
TOP = dict(x1=368, x2=836, y1=8, y2=38, pitch=27.85)                                                   # 對家
# which end of each profile the drawn tile sits at (index 0 = start of the profile)
DRAWN_END = {1: 0, 2: 0, 3: -1}        # 下家: top (small y), 對家: left (small x), 上家: bottom


def _side_plan(g):
    ys = np.arange(int(g["ymin"]), int(g["ymax"]))
    p = g["p0"] + g["dp"] * (ys - g["y0"])
    xc = g["x0"] + g["k"] * (ys - g["y0"]) + g["back"] * 0.55 * p
    half = 0.4 * p
    a, b = (xc - half).astype(int), (xc + half).astype(int)
    x_lo, x_hi = max(int(a.min()), 0), int(b.max())
    return ys, np.clip(a - x_lo, 0, None), b - x_lo, x_lo, x_hi


def _gray(crop):
    return (crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)).astype(np.float32)


DEFAULT_GEOM = {1: SIDES[1], 2: TOP, 3: SIDES[3]}
_PLANS: dict = {}


def _plan(geom):
    key = id(geom)
    if key not in _PLANS or _PLANS[key][0] is not geom:
        _PLANS.clear() if len(_PLANS) > 8 else None
        _PLANS[key] = (geom, {s: _side_plan(geom[s]) for s in (1, 3)})
    return _PLANS[key][1]


def profiles(frame: np.ndarray, geom: dict = None) -> dict:
    """{seat: 1-D float32 profile} for 下家 (1), 對家 (2), 上家 (3) on a canonical BGR / gray frame.
    geom: {1: side, 2: top, 3: side} (hand_lines.fit_lines layout), default = the default layout.
    Only small crops around the three hand lines are touched (~0.3 ms)."""
    geom = geom or DEFAULT_GEOM
    out = {}
    for s, (ys, a, b, x_lo, x_hi) in _plan(geom).items():
        g = _gray(frame[ys[0]:ys[-1] + 1, x_lo:min(x_hi, frame.shape[1])])
        n = min(len(ys), g.shape[0])
        b = np.minimum(b[:n], g.shape[1])
        a = np.minimum(a[:n], b)
        cs = np.concatenate([np.zeros((n, 1), np.float32), np.cumsum(g[:n], axis=1)], axis=1)
        r = np.arange(n)
        prof = np.zeros(len(ys), np.float32)
        prof[:n] = (cs[r, b] - cs[r, a]) / np.maximum(b - a, 1)
        out[s] = prof
    t = geom[2]
    out[2] = _gray(frame[t["y1"]:t["y2"], t["x1"]:t["x2"]]).mean(0)
    return out


def pitch_of(seat: int, geom: dict = None) -> float:
    """Typical tile size of a seat's hand (px): the pitch where its tiles usually are, fixed per fit."""
    return float((geom or DEFAULT_GEOM)[seat]["pitch"])


# ── deciding tsumogiri / tedashi ──────────────────────────────────────────────────────────────────
PITCH = {1: 22.0, 2: 27.85, 3: 22.0}   # tile pitch along each profile (px)
DEV = 35.0                             # a profile point differs from the hand by more than this: a hole
SAME = 15.0                            # ... and is "the same" below this
ARM = 30.0                             # brighter than the hand by this: the arm / fingers
HOLE_W = (0.4, 1.8)                    # hole width in pitches
DRAWN_W = (0.4, 3.2)                   # width of the drawn tile's place in pitches (it lies apart from the hand)
CLEAR = 0.7                            # share of that place that must look taken / empty
REST_FRAMES = 60                       # frames before the draw whose median is the resting hand
MAX_FRAMES = 2000                      # frames kept at most (memory only)


def _segments(m):
    out, i, n = [], 0, len(m)
    while i < n:
        if m[i]:
            j = i
            while j < n and m[j]:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def _close(m, gap):
    out, segs = m.copy(), _segments(m)
    for (_, b1), (a2, _) in zip(segs, segs[1:]):
        if a2 - b1 <= gap:
            out[b1:a2] = True
    return out


def _hole(row, whole, p, lo) -> bool:
    """A tile is missing inside the hand (from index lo on), compared with the uncut hand."""
    dev = np.abs(row - whole) > DEV
    k = int(0.6 * p)
    return any(a >= lo and HOLE_W[0] * p <= b - a <= HOLE_W[1] * p and b <= len(dev) - 2
               and dev[max(0, a - k):a].mean() < 0.3 and dev[b:b + k].mean() < 0.3
               for a, b in _segments(_close(dev, 0.3 * p)))


def _changed(x, y, p) -> bool:
    return any(b - a >= 0.4 * p for a, b in _segments(np.abs(x - y) >= SAME))


def _drawn_place(row, rest, p):
    """(a, b) of the drawn tile: the outermost stretch by which the hand differs from its resting state, if it is
    as wide as a tile; None if nothing, or something else, is there."""
    for a, b in _segments(_close(np.abs(row - rest) >= SAME, 0.3 * p)):
        if b - a >= 0.2 * p:
            return (a, b) if DRAWN_W[0] * p <= b - a <= DRAWN_W[1] * p else None
    return None


def judge(rest, turn, landed, p):
    """True = tsumogiri, False = tedashi, None = could not see it. Profiles with the drawn-tile end first.
    rest: the hand before the draw; turn: frames from the draw until the discard lies in the pond;
    landed: the frame on which the pond first shows it, and any after it; p: tile pitch."""
    top = rest.max() + ARM
    whole = place = last = None                   # the hand with the drawn tile, uncut; that tile's place

    def taken(row):
        """True: the drawn tile lies at its place, False: the place is empty, None: covered."""
        a, b = place
        w, r = whole[a:b], rest[a:b]
        if row[a:b].max() > max(w.max(), r.max()) + ARM:
            return None
        m = np.abs(w - r) >= SAME
        x, y = np.abs(row[a:b] - w)[m], np.abs(row[a:b] - r)[m]
        return True if np.mean(x < 0.5 * y) > CLEAR else False if np.mean(y < 0.5 * x) > CLEAR else None
    for row in turn:
        free = row.max() <= top
        if free:
            new = _drawn_place(row, rest, p)
            if new is not None and (place is None or new[1] <= place[0]      # further out, all else as it was: that is it
                                    and not _changed(row[new[1]:], whole[new[1]:], p)):
                place, whole, last = new, row, True
                continue
        if whole is None:
            continue
        t = taken(row)
        last = last if t is None else t
        if t and free:
            if _hole(row, whole, p, place[1]):
                return False
            whole = row                           # follows slow changes of the light
    if whole is None:
        return None
    for i, row in enumerate(landed):
        t = taken(row)
        if t:
            return False                          # the discard is in the pond, the drawn tile still in the hand
        if t is False:                            # empty later on: it may have been sorted in meanwhile
            return True if i == 0 or last is False else None
    return True if last is False else None


def oriented(seat: int, profile: np.ndarray) -> np.ndarray:
    """Profiles with the drawn-tile end first (上家's profile runs the other way)."""
    return profile[::-1] if seat == 3 else profile


def remap(seat: int, prof: np.ndarray, g_from: dict, g_to: dict):
    """An oriented profile sampled on hand line g_from, re-sampled on g_to (same line, other extents:
    the extents only grow while a hand is watched); NaN where g_from did not reach, None if the line moved."""
    if g_from is g_to or g_from == g_to:
        return prof
    if not _same_line(seat, g_from, g_to):
        return None
    lo, hi = ("x1", "x2") if seat == 2 else ("ymin", "ymax")
    out = np.full(int(g_to[hi]) - int(g_to[lo]), np.nan, np.float32)
    src = oriented(seat, prof)                      # back to line order (oriented() is its own inverse)
    a = max(int(g_from[lo]), int(g_to[lo]))
    b = min(int(g_from[lo]) + len(src), int(g_to[hi]))
    if b > a:
        out[a - int(g_to[lo]):b - int(g_to[lo])] = src[a - int(g_from[lo]):b - int(g_from[lo])]
    return oriented(seat, out)


def _same_line(seat: int, a: dict, b: dict) -> bool:
    """Same hand line up to fitting noise (extents may differ: the hand grows and shrinks)."""
    if seat == 2:
        return (abs(a["y1"] - b["y1"]) <= 3 and abs(a["y2"] - b["y2"]) <= 3
                and abs(a.get("pitch", PITCH[2]) - b.get("pitch", PITCH[2])) < 2.5)

    def at(g, y=300.0):
        return g["x0"] + g["k"] * (y - g["y0"]), g["p0"] + g["dp"] * (y - g["y0"])
    (xa, pa), (xb, pb) = at(a), at(b)
    return abs(xa - xb) < 4 and abs(a["k"] - b["k"]) < 0.03 and abs(pa - pb) < 2


def _extents(seat: int, g: dict, cur: dict = None) -> dict:
    """Extents snapped outwards to 20 px steps; with cur, the union of both (expand only)."""
    lo, hi = ("x1", "x2") if seat == 2 else ("ymin", "ymax")
    out = dict(g)
    out[lo], out[hi] = int(g[lo]) // 20 * 20, -(-int(g[hi]) // 20) * 20
    if cur is not None:
        out[lo], out[hi] = min(out[lo], cur[lo]), max(out[hi], cur[hi])
    return out


class HandWatcher:
    """Keeps the opponents' hand profiles and answers tsumogiri / tedashi for their discards. Per frame:
        watcher.push(frame, wall)                  # wall = tiles left (None if not read)
        watcher.action(kind, seat, ref)            # every logged discard / call / new_kyoku, in order
        for ref, value in watcher.ready(): ...     # answers
        watcher.set_geometry(hand_lines.fit_lines(...))   # every few seconds, from detected backs
    A discard is answered on the frame that shows it in the pond. If the arm covers the drawn tile's place then, the
    next frames may still tell; the next action of the game closes the question (None = could not be seen)."""

    def __init__(self):
        self.geom = dict(DEFAULT_GEOM)
        self._cand = {1: None, 2: None, 3: None}
        self.reset()

    def set_geometry(self, fit: dict) -> bool:
        """Adopt fitted hand lines. A moved line is taken after two fits agree on it (one bad frame, e.g.
        an arm over the hand, does not move it); same line = extents grow only. Returns True if the
        geometry changed (profiles taken before are moved onto the new line, see remap)."""
        new = dict(self.geom)
        for s in (1, 2, 3):
            f = fit.get(s)
            if f is None:
                continue
            if _same_line(s, new[s], f):                  # keep the line, only the extents grow
                lo, hi = ("x1", "x2") if s == 2 else ("ymin", "ymax")
                grown = _extents(s, f, new[s])
                new[s] = {**new[s], lo: grown[lo], hi: grown[hi]}
                self._cand[s] = None
            elif self._cand[s] is not None and _same_line(s, self._cand[s], f):
                new[s], self._cand[s] = _extents(s, f), None
            else:
                self._cand[s] = f
        if all(new[s] == self.geom[s] for s in (1, 2, 3)):
            return False
        self.geom = new
        return True

    def pitch(self, seat: int) -> float:
        """judge()'s pitch, scaled from the tuned default by the fitted / default tile size."""
        return PITCH[seat] * pitch_of(seat, self.geom) / pitch_of(seat, DEFAULT_GEOM)

    def push(self, frame: np.ndarray, wall=None):
        pr = profiles(frame, self.geom)
        self.push_profiles({s: oriented(s, pr[s]) for s in (1, 2, 3)}, wall)

    def push_profiles(self, prof: dict, wall=None):
        self._frames.append((wall, self.geom, prof))
        self._n += 1                              # frames are named by their running number
        if len(self._frames) > MAX_FRAMES:
            del self._frames[:MAX_FRAMES // 4]

    def _rows(self, seat: int, i: int, j: int) -> list:
        """Profiles of frames i .. j-1 on the present hand line (NaN where it was not sampled)."""
        first = self._n - len(self._frames)
        rows = (remap(seat, f[2][seat], f[1][seat], self.geom[seat])
                for f in self._frames[max(i - first, 0):max(j - first, 0)])
        return [r for r in rows if r is not None]

    def _draw_at(self, seat: int, i: int) -> int:
        """First frame of the seat's turn that ends on frame i: the wall count went down for its draw; without
        a count, the action before it."""
        first = self._n - len(self._frames)
        k = i - 1 - first                         # the frame before: the next seat may have drawn on frame i
        if k < 0:
            return i
        if self._frames[k][0] is None:
            return max(self._last, self._own[seat])
        while k > 0 and self._frames[k - 1][0] == self._frames[k][0]:
            k -= 1
        return k + first if k + first > self._own[seat] else max(self._last, self._own[seat])

    def action(self, kind: str, seat=None, ref=None, answer: bool = True):
        now = self._n - 1                         # the frame it was seen on
        for q in self._open:                      # the next action: these hands have settled
            q["closed"] = now
        if kind == "new_kyoku":
            self._own = dict.fromkeys((1, 2, 3), now + 1)
        elif seat in (1, 2, 3):
            if kind == "discard" and answer and now >= 0:
                self._open.append({"seat": seat, "ref": ref, "at": now, "draw": self._draw_at(seat, now),
                                   "own": self._own[seat], "closed": None})
            self._own[seat] = now + 1
        self._last = now + 1

    def _answer(self, q: dict):
        s, at = q["seat"], q["at"]
        turn, landed = self._rows(s, q["draw"], at), self._rows(s, at, q["closed"] or self._n)
        rest = self._rows(s, max(q["own"], q["draw"] - REST_FRAMES), q["draw"])
        v = self._judge(s, rest, turn, landed)
        if v is None and q["closed"]:             # no resting hand before the draw (a kan): the settled one after it
            v = self._judge(s, landed, turn, landed)
        return v

    def _judge(self, seat: int, rest: list, turn: list, landed: list):
        if not rest or not turn or not landed:
            return None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)      # columns never sampled
            rest, some = np.nanmedian(rest, 0), np.nanmedian(turn, 0)
        rest = np.nan_to_num(np.where(np.isnan(rest), some, rest))
        turn, landed = ([np.where(np.isnan(x), rest, x) for x in y] for y in (turn, landed))
        return judge(rest, turn, landed, self.pitch(seat))

    def ready(self) -> list:
        out, keep = [], []
        for q in self._open:
            v = self._answer(q)
            if v is None and q["closed"] is None:
                keep.append(q)
            else:
                out.append((q["ref"], v))
        self._open = keep
        return out

    def reset(self):
        self._frames, self._n = [], 0             # (wall, hand lines, {seat: profile})
        self._last, self._own = 0, dict.fromkeys((1, 2, 3), 0)   # first frame after the last action / own action
        self._open = []
