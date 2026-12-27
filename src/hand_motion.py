"""
hand_motion.py
Opponents' tsumogiri / tedashi from *where* their concealed hand changes -- no detector, no labels.

Every frame, each opponent's hand line is reduced to a 1-D brightness profile (mean gray of a small
window every pixel along the line). Tile-back skins do not matter: only changes are used.

  * a draw shows up as a change at one end of the hand (the drawn tile appears apart from it);
  * at the discard, tsumogiri changes only that same spot (the drawn tile leaves, the hand stays);
    tedashi changes the inside of the hand (a tile leaves the middle, then the drawn tile slides in).

Where the hand lines are comes from the detected tile backs (src/hand_lines.py, set with
HandWatcher.set_geometry); until a fit is available the default layout's lines below are used.
"""
from __future__ import annotations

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
# Tuned on 43 hand-checked discards of one 4P recording, then frozen and checked on 30 held-out 4P
# discards and 11 from a 3P recording with other tile backs: 82 / 84 correct overall.
PITCH = {1: 22.0, 2: 27.85, 3: 22.0}   # tile pitch along each profile (px)
DEV = 35.0                             # a profile point differs from the settled hand by more than this
SAME = 15.0                            # ... and is "the same" before vs after the discard below this
ARM = 30.0                             # frame brighter than the settled hand by this: the arm / fingers
HOLE_W = (0.4, 1.8)                    # hole width in pitches
PRE = (-1.4, -0.8)                     # seconds around the discard event: hand before the cut
WATCH = (-1.2, 0.35)                   # ... where the hole is looked for
POST = (1.5, 2.5)                      # ... settled hand after the drawn tile was sorted in
MIN_SEEN = 0.1                         # hole seen over at least this span (s)
MIN_FRAMES = 3                         # usable (arm-free) frames needed in WATCH, else unknown
DRAWN_GONE = -0.45                     # drawn tile last seen after this (s, rel. to the event) -> tedashi
DRAWN_SEEN = (-1.4, 1.2)               # ... looked for in this window
# Fast answer: the settled hand after a discard looks the same before the next draw (13 backs, same
# places), so the seat's settled hand from its previous turn stands in for POST and the answer is
# ready at the discard event itself instead of POST[1] later. 245 hand-checked discards: see handoff.
FAST_S = 0.0                           # frames up to the event already decide it (same accuracy as 0.2 s)
# pitches of the hand that may differ between ref and the hand before the cut (the drawn tile + slack);
# more = the ref does not fit (hand moved). Calls / new deals drop refs explicitly (HandWatcher.called).
REF_DIFF_MAX = 8.0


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


def decide(times: np.ndarray, prof: np.ndarray, t_event: float, seat: int, pitch: float = None,
           ref: np.ndarray = None):
    """True = tsumogiri, False = tedashi, None = could not see it.
    prof: frames x positions for this seat, drawn-tile end first (see oriented()).
    ref: the seat's settled hand from its previous turn (NaN where unknown) used as the hand after the
    discard, so frames up to the event are enough; None when it does not fit the hand before the cut."""
    def window(a, b):
        return prof[(times >= t_event + a) & (times <= t_event + b)]
    p = pitch or PITCH[seat]
    pre = window(*PRE)
    if len(pre) == 0:
        return None
    pre = np.median(pre, 0)
    if ref is not None:
        post = np.where(np.isnan(ref), pre, ref).astype(np.float32)
        if np.sum(np.abs(post - pre) >= SAME) > REF_DIFF_MAX * p:
            return None                           # the hand changed since (a call, a new deal): no reference
    else:
        post = window(*POST)
        if len(post) == 0:
            return None
        post = np.median(post, 0)
    same = np.abs(post - pre) < SAME              # a tile here before and after (not the drawn tile's spot)
    sel = (times >= t_event + WATCH[0]) & (times <= t_event + WATCH[1])
    usable, seen = 0, []
    for t, row in zip(times[sel], prof[sel]):
        if row.max() > post.max() + ARM:
            continue
        usable += 1
        dev = (np.abs(row - post) > DEV) & same
        closed, segs = dev.copy(), _segments(dev)
        for (_, b1), (a2, _) in zip(segs, segs[1:]):
            if a2 - b1 <= 0.3 * p:
                closed[b1:a2] = True
        for a, b in _segments(closed):
            if not (HOLE_W[0] * p <= b - a <= HOLE_W[1] * p) or a < 2 or b > len(dev) - 2:
                continue
            k = int(0.6 * p)
            if dev[max(0, a - k):a].mean() < 0.3 and dev[b:b + k].mean() < 0.3:
                seen.append(t)
                break
    if len(seen) >= 2 and seen[-1] - seen[0] >= MIN_SEEN - 1e-6:
        return False
    # The drawn tile's timing (works whatever the backs look like, also when the hole only shows under
    # the arm): tsumogiri takes it with the arm before the tile lands in the pond; tedashi leaves it at
    # its spot until it is sorted in after the discard. Checked on 137 hand-labelled discards:
    # tsumogiri last seen <= -0.55 s (54 / 55), tedashi >= -0.32 s (82 / 82).
    last = _drawn_last_seen(times, prof, pre, post, t_event, p)
    if last is not None:
        return bool(last <= t_event + DRAWN_GONE)
    return True if usable >= MIN_FRAMES else None


def _drawn_last_seen(times, prof, pre, post, t_event, p):
    """Last arm-free frame time where the drawn tile is still at its spot (the first stretch, from the
    drawn end, that differs between before and after); None if there is no such stretch / frame."""
    segs = [(a, b) for a, b in _segments(np.abs(post - pre) >= SAME) if b - a >= 0.4 * p]
    if not segs:
        return None
    a, b = segs[0]
    last = None
    sel = (times >= t_event + DRAWN_SEEN[0]) & (times <= t_event + DRAWN_SEEN[1])
    for t, r in zip(times[sel], prof[sel]):
        if r.max() > post.max() + ARM:
            continue
        if np.mean(np.abs(r[a:b] - pre[a:b]) < np.abs(r[a:b] - post[a:b])) > 0.6:
            last = t
    return last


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
    """Keeps ~4 s of hand profiles and answers tsumogiri / tedashi for opponent discards. Usage per frame:
        watcher.push(t, frame)                     # every frame
        watcher.ask(seat, t_event, ref)            # every opponent discard (answer=False: already known,
                                                   # only its settled hand is kept as the next reference)
        for ref, value in watcher.ready(t): ...    # answers that are due
        watcher.set_geometry(hand_lines.fit_lines(...))   # every few seconds, from detected backs
    The first answer comes FAST_S after the discard, against the seat's settled hand from its previous
    turn (tell it about calls and new deals: called(), new_kyoku()). Once this hand has settled
    (POST[1]) it is decided again the slow way; a different answer
    (or the first one, if the fast one could not be given) is reported then, so a ref may come twice."""
    KEEP_S = 4.5

    def __init__(self):
        self.t, self.p = [], {1: [], 2: [], 3: []}
        self.pending = []
        self.geom = dict(DEFAULT_GEOM)
        self._cand = {1: None, 2: None, 3: None}
        self.refs = {}                     # seat -> (hand line, settled profile) after its last discard
        self._called = set()               # seats with a call this kyoku (their hand is shorter now)

    def set_geometry(self, fit: dict) -> bool:
        """Adopt fitted hand lines. A moved line is taken after two fits agree on it (one bad frame, e.g.
        an arm over the hand, does not move it); same line = extents grow only. Returns True if the
        geometry changed (the profile history is then dropped: profiles change length)."""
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
        self.t, self.p = [], {1: [], 2: [], 3: []}
        return True

    def pitch(self, seat: int) -> float:
        """decide()'s pitch, scaled from the tuned default by the fitted / default tile size."""
        return PITCH[seat] * pitch_of(seat, self.geom) / pitch_of(seat, DEFAULT_GEOM)

    def push(self, t: float, frame: np.ndarray):
        pr = profiles(frame, self.geom)
        self.t.append(t)
        for s in (1, 2, 3):
            self.p[s].append(oriented(s, pr[s]))
        while self.t and t - self.t[0] > self.KEEP_S:
            self.t.pop(0)
            for s in (1, 2, 3):
                self.p[s].pop(0)

    def ask(self, seat: int, t_event: float, ref, answer: bool = True):
        # [seat, t_event, ref, answer wanted, value reported so far ("none yet" = Ellipsis)]
        self.pending.append([seat, t_event, ref, answer, ...])

    def _ref(self, seat: int):
        r = self.refs.get(seat)
        return None if r is None else remap(seat, r[1], r[0], self.geom[seat])

    def ready(self, now: float):
        out, keep = [], []
        times = np.array(self.t)
        for item in self.pending:
            seat, te, ref, answer, told = item
            prof = np.array(self.p[seat], np.float32) if len(times) else None
            if now < te + POST[1]:
                if answer and told is ... and now >= te + FAST_S and prof is not None:
                    r = self._ref(seat)
                    v = decide(times, prof, te, seat, self.pitch(seat), ref=r) if r is not None else None
                    if v is not None:
                        out.append((ref, v))
                        item[4] = v
                keep.append(item)
                continue
            if prof is None:
                if answer and told is ...:
                    out.append((ref, None))
                continue
            post = prof[(times >= te + POST[0]) & (times <= te + POST[1])]
            if len(post):                                  # this hand settled: next turn's reference
                self.refs[seat] = (self.geom[seat], np.median(post, 0))
            if answer:
                v = decide(times, prof, te, seat, self.pitch(seat))
                if told is ... or (v is not None and v != told):
                    out.append((ref, v))
        self.pending = keep
        return out

    def called(self, seat: int):
        """The seat called: its hand changed, the old reference is gone (the discard after the call is
        tedashi by rule, and its settled hand is the next reference)."""
        self.refs.pop(seat, None)
        self._called.add(seat)

    def new_kyoku(self):
        """A fresh deal: 13 tiles again, so a seat that called last kyoku has no valid reference."""
        for s in self._called:
            self.refs.pop(s, None)
        self._called = set()

    def reset(self):
        self.pending = []
        self.refs = {}
        self._called = set()
