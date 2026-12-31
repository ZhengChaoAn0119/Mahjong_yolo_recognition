"""
table_tracker.py
Temporal layer: per-frame TableSnapshot -> stable TableState + game events.

Evidence mode (4P, normal play): a reading is believed because the table adds up on that frame with the
wall count 余 N, the turn order and my own hand -- not because it stayed on screen. See WALL_LIVE,
_conserved and _believed. The rest of this header describes the older rules it builds on; their waiting
times (SLOW_*, NEW_KYOKU_S, ...) apply only while no wall count can be read, and in 3P.

Each zone (hand, dora, each pond, each meld area) is confirmed independently:
its content must be identical for `stable_frames` consecutive frames before it
replaces the stable value. A tile flying across the table or a one-frame
misread then only delays that one zone instead of the whole table.

Events come from diffs between successive stable values:
  discard   — a pond grew by exactly one tile at the end (riichi if that tile is sideways)
  call      — a meld area gained a set (chi / pon / kan / kita)
  dora      — a new dora indicator appeared
  draw      — own drawn tile appeared (my turn)
  new_kyoku — the ponds were cleared
  fix       — anything else (usually a misread that got corrected)

Game rules (2026-11-28) on top of the per-zone legality:
  - a pond losing its last tile is only a call when some other seat shows a new set containing that
    tile; otherwise it is a hidden tile (hand animation / cursor) and is ignored
  - the same seat cannot discard twice in a row unless it called (pon / chi / kan / kita) in between
  - a new meld must be a valid set: chi (4P only), pon, kan, concealed kan, kita (3P only)
  - calls record where the tile came from; chi only from the caller's 上家
  - `actions` keeps a tenhou-style ordered log (discard / call with source) for later export
Scenes: with a SceneClassifier the pipeline passes `scene`; win / draw screens end the hand
(局終, state frozen until the next deal), score / end / other screens are 非牌桌.

The stable TableState is what advisors (efficiency now, DiscardNet later) consume.

Screen phases (business logic — what to trust):
  非牌桌     no dora indicator / hand row (lobby, result, end-of-game screens) -> state frozen
  局間       two or more zones change in ways no game move explains, at the same time
             (ranking overlay, win / draw screens covering the table) -> frozen until a new
             kyoku is dealt or the table reappears unchanged
  對局中     normal: zones update under the legality rules below. Short occlusions (the
             game's hand animation over a pond) never last long enough to be accepted.

Legality: a change that a real game move can produce (pond +1 tile, pond -1 last tile = called,
meld +1 set, dora +1, any hand change) is accepted after `stable_frames` frames. A same-length
change (misread corrected) needs SLOW_FIX_S, anything else (pond shrinking by several tiles,
several tiles appearing at once) needs SLOW_ODD_S of persistence. A new kyoku (all ponds empty,
13+ tiles in hand) resets the table.
"""
from __future__ import annotations

import time
from bisect import bisect_right

import numpy as np
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

from .table_parser import (NORTH, SEAT_NAMES, TableSnapshot, Tile, _order_pond, _sideways_index, split_melds,
                           valid_set)


@dataclass
class GameEvent:
    t: float
    kind: str                 # discard | call | dora | draw | new_kyoku | fix
    seat: int                 # -1 when not seat-specific
    tiles: List[int]
    text: str


@dataclass
class TableState:
    """Stable view of the table (all zones confirmed)."""
    hand: List[Tile] = field(default_factory=list)
    drawn: Optional[Tile] = None
    ponds: List[List[Tile]] = field(default_factory=lambda: [[] for _ in range(4)])
    melds: List[List[List[Tile]]] = field(default_factory=lambda: [[] for _ in range(4)])
    dora: List[Tile] = field(default_factory=list)
    riichi: List[bool] = field(default_factory=lambda: [False] * 4)
    version: int = 0          # bumps on every stable change
    actions: List[dict] = field(default_factory=list)   # this kyoku's action log (advisor snapshots only)

    def hand_tids(self, with_drawn: bool = True) -> List[int]:
        t = [x.tid for x in self.hand]
        if with_drawn and self.drawn is not None:
            t.append(self.drawn.tid)
        return t

    @property
    def my_turn(self) -> bool:
        """Concealed tile count 14/11/8/5/2 -> I must discard."""
        n = len(self.hand_tids())
        return n > 0 and n % 3 == 2

def _sig(tiles: List[Tile]) -> Tuple[int, ...]:
    return tuple(t.tid for t in tiles)


_HONOR = {"east": "東", "south": "南", "west": "西", "north": "北", "white": "白", "green": "發", "red": "中"}
_SUIT = {"m": "萬", "p": "筒", "s": "索"}


def tile_label(tid: int) -> str:
    """Chinese display name: 5萬 / 3筒 / 7索 / 東 / 中."""
    from .tile_codec import TILE_NAMES
    n = TILE_NAMES[tid]
    return _HONOR.get(n) or f"{n[0]}{_SUIT[n[1]]}"


def _tn(tids) -> str:
    return " ".join(tile_label(t) for t in tids)


def dora_of(ind: int, sanma: bool = False) -> int:
    """Dora from its indicator: the next tile of the suit (9 -> 1, 北 -> 東, 中 -> 白); in 3P the
    manzu has only 1 / 9, so 1萬 -> 9萬 -> 1萬."""
    if sanma and ind in (0, 8):
        return 8 - ind
    if ind >= 31:
        return 31 + (ind - 31 + 1) % 3
    if ind >= 27:
        return 27 + (ind - 27 + 1) % 4
    return ind // 9 * 9 + (ind % 9 + 1) % 9


def is_dora(tile: "Tile", indicators, sanma: bool = False) -> int:
    """How many dora this tile counts as (indicated ones + a red five)."""
    return sum(dora_of(d.tid, sanma) == tile.tid for d in indicators) + bool(getattr(tile, "aka", False))


SLOW_FIX_S = 0.4          # same-length change (one tile re-read differently)
SLOW_ODD_S = 2.0          # change no single game move explains
NEW_KYOKU_S = 1.0         # all ponds empty + full hand this long -> new kyoku
DORA_HOLD_S = 1.0         # the kyoku's dora is logged once its indicator has held this long
DORA_NEW_S = 0.3          # ... or this long with a different dora indicator (a new deal for sure)
BETWEEN_S = 0.5           # >= 2 zones illegal this long -> 局間
RESUME_S = 1.0            # no zone illegal this long -> back to 對局中
RESYNC_S = 3.0            # in 局間: illegal zone content steady this long -> adopted silently
NOT_TABLE_FRAMES = 5      # consecutive non-table frames before the phase switches

HAND_FULL_S = 6.0         # my full hands this recent still count for a kan's tiles (see _own_kan_ok)
# no hold times for calls: a doubtful set waits for the game move that must follow it (see _meld_confirmed)
CALL_WINDOW_S = 3.0       # a pond tile taken and the new meld must show up within this window
# meld areas flicker (one tile misread now and then) and go through a slide-in animation, so a meld
# reading is voted over a short window instead of needing N identical frames in a row
MELD_VOTE_S = 0.5
# Evidence mode (4P, once the wall count 余 N on the screen is readable). Nothing is accepted because it stayed on
# screen for some time; a frame is believed when the whole table adds up on it:
#   tiles in the four ponds = tiles drawn (70 - N) - kans, or one less while a player holds a drawn tile
# (a chi / pon takes one tile away and adds a discard without a draw, so it cancels out). See _conserved.
WALL_LIVE = 70
BACK_AS = 31              # a tile back in a concealed kan is read as 白
SURE = 0.85               # detector confidence that settles a new tile alone (a faint one adds up over readings)
FIRM = 3.0                # confidence a reading must add up to before it overrules what was already accepted
TRACE_S = 4.0             # pond / meld readings kept for a debug dump (see _dump_trace)
MELD_VOTE_SHARE = 0.6
MELD_FIX_S = 5.0          # a call logged this recently may still be corrected (pon read as chi mid-animation)
REVEAL_TILES = 9          # this many tiles at once in an opponent's meld area = a hand laid open (九種九牌)
FIX_TOL = 0.5             # a remembered tile correction applies to the box at the same place (x tile size)
PHASE_TABLE, PHASE_BETWEEN, PHASE_NOT_TABLE, PHASE_RESULT = "對局中", "局間", "非牌桌", "局終"
HAND_HOLE = 0.5           # a hole this wide (x tile width) inside my hand = a tile left it (tedashi)
RESULT_SCENES = {"win": "和了", "draw": "流局"}


def _is_legal(zone: str, old, new) -> bool:
    """Can one game move turn `old` into `new` for this zone?"""
    if old is None:
        return True
    if zone == "hand":
        return True
    if zone.startswith("pond"):
        o, n = old[0], new[0]
        return (len(n) == len(o) + 1 and n[:-1] == o) or (len(n) == len(o) - 1 and n == o[:-1])             or (n == o)                                  # only the riichi marker changed
    if zone.startswith("meld"):
        if len(new) == len(old) + 1:                  # one new set, every old set still there
            return not _new_groups(new, old)
        if len(new) == len(old):                      # added kan: exactly one pon grows to 4, the rest unchanged
            gone, grown = _new_groups(new, old), _new_groups(old, new)
            return len(gone) == 1 and len(grown) == 1 and len(set(gone[0])) == 1 and len(gone[0]) == 3 \
                and len(grown[0]) == 4 and set(grown[0]) == set(gone[0])
        return False
    if zone == "dora":
        return len(new) == len(old) + 1 and new[:-1] == old
    return False


def _new_groups(old, new):
    """Sets in `new` that are not in `old` (multiset difference)."""
    rest = list(old or ())
    out = []
    for g in new:
        if g in rest:
            rest.remove(g)
        else:
            out.append(g)
    return out


def _sig_text(sig) -> str:
    """A pond / meld signature in tile names, for debug dumps."""
    if sig is None:
        return "-"
    if isinstance(sig, int):
        return tile_label(sig)
    return "[" + " ".join(_sig_text(x) for x in sig) + "]"


def _meld_tiles_besides_kita(groups) -> bool:
    tids = [t.tid for g in groups for t in g]
    return bool(tids) and not (len(tids) <= 4 and all(t == NORTH for t in tids))


def _keeps_tiles(old, new) -> bool:
    """Does the meld reading `new` still hold every tile of `old` (as a multiset)?"""
    if old is None:
        return True
    have = Counter(t for g in new for t in g)
    need = Counter(t for g in old for t in g)
    return all(have[t] >= n for t, n in need.items())


def _same_len(zone: str, old, new) -> bool:
    if old is None:
        return False
    if zone.startswith("pond"):
        return len(old[0]) == len(new[0])
    return len(old) == len(new)


class TableTracker:
    def __init__(self, stable_frames: int = 3, max_events: int = 200):
        self.stable_frames = stable_frames
        self.max_events = max_events
        self.state = TableState()
        self.events: List[GameEvent] = []
        self._cand: Dict[str, Tuple[tuple, int, object, float]] = {}   # zone -> (sig, count, value, first_seen)
        self._info: dict = {}                  # this frame's screen info (see observe_info)
        self._evidence = False                 # the wall count was readable: evidence mode
        self._wall: Optional[int] = None       # tiles left in the wall on the last frame that added up
        self._wall_log: Tuple[list, list] = ([], [])     # (times, counts) of its changes
        self._wall_discard: Optional[int] = None         # ... when the last discard was logged
        self._weight: Dict[str, float] = {}    # zone -> confidence its present reading has added up to
        self._snap_melds0: list = []           # my sets as read on this frame
        self._slots: List[list] = [[] for _ in range(4)]   # per pond slot: {tile id: confidence added up}
        self._corner: List[tuple] = []         # (cx, cy, seat): corner tiles whose owner the turn order told
        self._over_wall: Optional[int] = None  # ... when the hand was declared over
        self._stable_sig: Dict[str, tuple] = {}
        self.phase = PHASE_NOT_TABLE
        self._not_table_n = 0
        self._empty_since: Optional[float] = None
        self._resume_since: Optional[float] = None
        self.sanma = False                     # set by the pipeline (auto / manual 3P mode)
        self.actions: List[dict] = []          # ordered tenhou-style log of the current kyoku
        self.history: List[dict] = []          # every action of the session (all kyoku), for export / recording
        self.event_log: List[GameEvent] = []   # every event of the session (self.events keeps the last max_events)
        self._last_discarder: Optional[int] = None
        self._called_since: set = set()        # seats that called since the last discard
        self._takes: List[Tuple[int, int, float]] = []   # (seat, tile, t) pond tiles taken by a call
        self._my_drawn: Optional[int] = None   # my last drawn tile, for tsumogiri / tedashi
        # tedashi shows as a hole in the hand (the discarded hand tile leaves, the drawn tile then slides in),
        # also when the same kind as the drawn tile is cut -- tenhou counts that as tedashi too
        self._hand_gap_n = 0                   # consecutive frames with a hole in my hand
        self._hand_edges = None                # (left, right) x of my full hand, drawn tile apart
        self._hand_gap_seen = False            # a hole was seen since my last draw
        # opponents (from tile backs): drawn tile seen apart since their last discard / hole seen since then
        self._opp_drawn_seen = [False] * 4
        self._opp_hole_n = [0] * 4
        self._opp_hole_seen = [False] * 4
        self._backs_on = False                 # the detector reports tile backs (model with the `back` class)
        self._open_call: set = set()           # seats that pon/chi'd and have not discarded yet
        self._riichi_seats: set = set()        # seats whose riichi was logged this kyoku
        self._paid: set = set()                # seats seen paying their 1000 points this kyoku
        self._not_riichi: set = set()          # (seat, pond index) that looked sideways but was never paid
        self._sideways: list = [None] * 4      # (pond index, tile) read sideways on the last frame that added up
        self._now = 0.0
        self.dealer: Optional[int] = None      # relative seat of 親, from the game flow (see _set_dealer)
        self._meld_hist: Dict[int, list] = {k: [] for k in range(4)}   # (t, sig, value) in the vote window
        self._meld_raw: List[tuple] = [()] * 4                         # this frame's meld reading
        self._trace: List[tuple] = []          # (t, zone, raw sig) on every change of a pond / meld reading
        self.debug_dumps: List[dict] = []      # the trace before each rule-breaking fix (saved with a recording)
        self._tile_fix: List[list] = [[] for _ in range(4)]            # (cx, cy, raw tid, tid) per seat
        self._call_event: Dict[int, GameEvent] = {}                    # id(call action) -> its log event
        self._drew = False                     # my draw of this turn was logged (one per turn)
        self._hand_waiting: Optional[Counter] = None   # my hand while waiting (13 / 10 / ... tiles): what a call takes from
        self._hand_waiting_prev: Tuple[Optional[Counter], float] = (None, -1e9)   # the one before, and when replaced
        self._reveal_since: Optional[float] = None   # an opponent's hand laid open since (九種九牌)
        self._offer_hand: Optional[Counter] = None   # my waiting hand when another seat last discarded
        self._hand_full: List[tuple] = []           # (t, my hand on my turn: 14 / 11 / ... tiles), recent ones
        self._log_from_start = False                 # set at a new kyoku: the log then holds every call
        self._dumped: Dict[str, tuple] = {}         # the rule-breaking meld reading last dumped, per zone
        self._inferred: List[tuple] = []             # (seat, sorted set) calls logged from the game flow,
        # not from the meld area: the meld reading of that set, when it comes, is not logged again
        self._hand_over = False                # an abortive draw ended this hand (the next deal is a new one)
        self._dora_new_since: Optional[float] = None
        self._deal_cand: tuple = (None, 0.0)   # (ponds, since) that can only belong to a new deal
        self._n_hand_raw = 0
        self._dora_kyoku_logged = False        # this kyoku's dora is in the log
        self._dora_logged: tuple = ((), -1e9)  # (indicator set, time) last logged, kept across a new kyoku:
        # the set changes a moment before the new kyoku is confirmed -> not logged twice  # a dora set unlike the confirmed one seen since

    # ── evidence (see WALL_LIVE) ─────────────────────────────────────────────
    def observe_info(self, reading: Optional[dict]):
        """What this frame's centre panel shows ({"left": 42, ...}, rule-checked), before update()."""
        self._info = reading or {}

    def _conserved(self, snap: TableSnapshot, left: Optional[int]) -> bool:
        """Do the tiles on this one frame add up with its wall count? No while a tile is in flight, hidden by an
        arm / a window, or read twice."""
        if left is None:
            return False
        now = [sum(len(g) in (2, 4) and len({t.tid for t in g}) == 1 for g in m) for m in snap.melds]
        # a kan never goes away: a known one counts also while its backs are misread (but not after a new deal)
        known = [sum(len(g) in (2, 4) for g in (self._stable_sig.get(f"meld{s}") or ())) for s in range(4)]
        shown = sum(map(len, snap.ponds))
        return any(shown - (WALL_LIVE - left - kans) in (-1, 0) for kans in {sum(now), sum(map(max, now, known))})

    @staticmethod
    def _kan_faces(g: List[Tile]) -> List[Tile]:
        faces = [t for t in g if t.tid != BACK_AS]
        return faces if len(g) == 3 and len(faces) == 2 and faces[0].tid == faces[1].tid else g

    def _balance(self) -> Optional[int]:
        """Accepted pond tiles against the wall count: 0 = nobody holds a drawn tile, -1 = somebody does."""
        ponds = [self._stable_sig.get(f"pond{s}") for s in range(4)]
        if self._wall is None or None in ponds:
            return None
        kans = sum(len(g) in (2, 4) for s in range(4) for g in (self._stable_sig.get(f"meld{s}") or ()))
        return sum(len(p[0]) for p in ponds) - (WALL_LIVE - self._wall - kans)

    def _state_adds_up(self) -> bool:
        """Do the accepted ponds agree with the wall count?"""
        return self._balance() in (-1, 0)

    def _recent(self, t: float, secs: float, draws: int = 1) -> bool:
        """Is something seen at `t` still part of the present move? Counted in tiles drawn since; only without
        a wall count in seconds."""
        if not self._evidence or self._wall is None:
            return self._now - t <= secs
        i = bisect_right(self._wall_log[0], t) - 1
        return i < 0 or self._wall_log[1][i] - self._wall <= draws

    @staticmethod
    def _new_tile_conf(zone: str, old, value) -> float:
        """Confidence of the least certain tile a reading adds or changes."""
        if zone == "hand":
            tiles = list(value[0]) + ([value[1]] if value[1] is not None else [])
            have = Counter((old[0] + ((old[1],) if old[1] is not None else ())) if old else ())
        elif zone.startswith("pond"):
            tiles, have = list(value[0]), Counter()
            seq = old[0] if old else ()
            tiles = [t for i, t in enumerate(tiles) if i >= len(seq) or seq[i] != t.tid]
        elif zone.startswith("meld"):
            tiles = [t for g in value for t in g]
            have = Counter(t for g in (old or ()) for t in g)
        else:
            tiles, have = list(value), Counter(old or ())
        conf = 1.0
        for t in tiles:
            if have[t.tid] > 0:
                have[t.tid] -= 1
            else:
                conf = min(conf, t.conf)
        return conf

    def _due(self) -> Optional[int]:
        """The seat that discards next: after a call its caller, else the one after the last discarder."""
        for a in reversed(self.actions):
            if a["type"] == "call":
                return a["seat"]
            if a["type"] == "discard":
                return (a["seat"] + 1) % 4
        return self.dealer

    def _settle_corners(self, snap: TableSnapshot):
        """Where two ponds meet, a tile may be read into the neighbour's (mostly a sideways riichi tile). When a
        pond grows by a corner tile out of turn and the other seat of that corner is the one to discard, the
        tile is theirs, and stays theirs for the rest of the kyoku."""
        due = self._due()
        for s in range(4):
            old = self._stable_sig.get(f"pond{s}")
            for t in list(snap.ponds[s]):
                q = next((q for cx, cy, q in self._corner if q != s and abs(cx - t.cx) <= FIX_TOL * min(t.w, t.h)
                          and abs(cy - t.cy) <= FIX_TOL * min(t.w, t.h)), None)
                if q is None and due is not None and due != s and due in t.corner and old is not None \
                        and len(snap.ponds[s]) == len(old[0]) + 1 \
                        and tuple(u.tid for u in snap.ponds[s] if u is not t) == old[0]:
                    q = due
                    self._corner.append((t.cx, t.cy, q))
                if q is None:
                    continue
                snap.ponds[s] = [u for u in snap.ponds[s] if u is not t]
                snap.ponds[q] = _order_pond(q, snap.ponds[q] + [t])
                for k in (s, q):
                    snap.riichi_tile[k] = _sideways_index(k, snap.ponds[k])

    def _settle_pond(self, s: int, tiles: List[Tile]) -> List[Tile]:
        """Every pond slot is read again on each frame: its tile is the one its readings add up to, so a faint
        tile that flips between two kinds neither hides a new discard nor rewrites the pond back and forth."""
        old = self._stable_sig.get(f"pond{s}")
        slots, out = self._slots[s], []
        if old is None or not len(old[0]) <= len(tiles) <= len(old[0]) + 1:
            return tiles
        seq = [t.tid for t in tiles]
        if sum(a != b for a, b in zip(old[0], seq)) > 2:           # a tile in the middle is hidden: all moved up
            return tiles
        while len(slots) < len(old[0]):
            slots.append({old[0][len(slots)]: SURE})
        for i, t in enumerate(tiles):
            if i >= len(old[0]):                                   # new: _believed decides
                out.append(t)
                continue
            v = slots[i]
            v[t.tid] = v.get(t.tid, 0.0) + t.conf
            best = max(v, key=v.get)
            out.append(t if best == t.tid else replace(t, tid=best, aka=False))
        return out

    def _correct_slot(self, s: int, old, new, now: float):
        """A pond slot turned out to be another tile: its discard in the log is rewritten."""
        shown: List[dict] = []                           # the discards still lying in the pond, in order
        for a in self.actions:
            if a["type"] == "discard" and a["seat"] == s:
                shown.append(a)
            elif a["type"] == "call" and a.get("from") == s and shown and shown[-1]["tile"] in a["tiles"]:
                shown.pop()
        for i, (x, y) in enumerate(zip(old[0], new[0])):
            if x != y and i < len(shown) and shown[i]["tile"] == x:
                a = shown[i]
                a["tile"] = y
                if a.get("drawn") is not None and a.get("tsumogiri") is not None:
                    a["tsumogiri"] = a["drawn"] == y
                self._event(now, "fix", s, [y], f"{SEAT_NAMES[s]} 捨牌更正：{_tn([x])} → {_tn([y])}")

    def _believed(self, zone: str, old, sig, legal: bool, added: bool) -> bool:
        """Evidence mode: is this reading of `zone`, on a frame that adds up, good enough to accept?"""
        w = self._weight.get(zone, 0.0)
        if old is None:
            return w >= SURE
        if zone == "hand":
            sets = sum(len(g) >= 2 for g in self._snap_melds0)
            n = len(sig[0]) + (sig[1] is not None) + 3 * sets
            return w >= SURE if n in (13, 14) else w >= FIRM      # else mid-animation, or my set is not read yet
        if zone.startswith("pond"):
            if _same_len(zone, old, sig) and sum(a != b for a, b in zip(old[0], sig[0])) <= 2:
                return True                              # a slot's readings added up to another tile
            if not legal:                                # only when what was accepted is known to be off
                return w >= FIRM and not self._state_adds_up()
        if not legal:
            return w >= FIRM
        if zone.startswith("pond") and added:
            # a discard follows a draw (the wall shrank since the last one) or a call
            s = int(zone[-1])
            if s == 0 and self._n_hand_raw % 3 != 1:
                return False                             # my tile lies in the pond only once it left my hand
            if self._due() not in (None, s) and not self._set_pending(s):
                return w >= FIRM                         # not their turn: a tile picked up with the mouse, an arm
            moved = self._wall_discard is None or self._wall is None or self._wall < self._wall_discard
            if not (moved or s in self._called_since or s in self._open_call):
                m = self._cand.get(f"meld{s}")
                if not m or m[0] == self._stable_sig.get(f"meld{s}"):
                    return w >= FIRM
        return w >= SURE

    def _set_pending(self, seat: int) -> bool:
        """A legal new set of the seat is shown but waits for its discard (an open kan, see _meld_confirmed)."""
        old, c = self._stable_sig.get(f"meld{seat}"), self._cand.get(f"meld{seat}")
        return old is not None and c is not None and c[0] != old and self._legal(f"meld{seat}", old, c[0])

    def _wall_evidence(self, snap: TableSnapshot, n_hand: int, now: float) -> bool:
        """Follow the wall count on a frame that adds up. True when it shows a new deal: within a kyoku the wall
        only shrinks, so more tiles left than before means the tiles were dealt anew."""
        left = self._info["left"]
        mine = n_hand + 3 * sum(len(g) >= 2 for g in snap.melds[0])
        if mine not in (13, 14):
            return False
        fresh = self._wall is None and not any(snap.ponds)
        if fresh or self._wall is not None and left > self._wall:
            return True
        if self.phase == PHASE_RESULT and self._over_wall is not None and left < self._over_wall:
            # someone drew after the "win" / "draw" screen: the hand never ended, take the marker back
            for log in (self.actions, self.history):
                if log and (log[-1]["type"] == "win" or log[-1]["type"] == "draw" and "tile" not in log[-1]):
                    log.pop()
            self.phase, self._hand_over, self._over_wall = PHASE_TABLE, False, None
        self._see_wall(left, now)
        return False

    def _see_wall(self, left: int, now: float):
        if left != self._wall:
            self._wall = left
            self._wall_log[0].append(now)
            self._wall_log[1].append(left)

    # ── game rules ───────────────────────────────────────────────────────────
    def _legal(self, zone: str, old, new) -> bool:
        if not _is_legal(zone, old, new):
            return False
        if old is None or zone in ("hand", "dora"):
            return True
        if zone.startswith("pond"):
            s = int(zone[-1])
            o, n = old[0], new[0]
            if len(n) == len(o) + 1:                     # discard: no seat discards twice in a row without a call
                return self._last_discarder != s or s in self._called_since
            if len(n) == len(o) - 1:                     # taken: only if another seat now shows it in a new set
                tile = o[-1]
                if self._evidence and self._last_discarder not in (None, s):
                    return False                         # only the latest discard can be called
                for k in range(4):
                    if k == s:
                        continue
                    cand = self._cand.get(f"meld{k}")
                    sigs = ([cand[0]] if cand else []) + [self._meld_raw[k]]
                    if any(tile in g for sg in sigs for g in _new_groups(self._stable_sig.get(f"meld{k}"), sg)):
                        return True
                return self._sourceless_call(s, tile) is not None   # the meld was logged first (pond hidden)
            return True
        if zone.startswith("meld"):
            seat = int(zone[-1])
            if sum(len(g) > 1 for g in new) > 4:            # at most 4 sets (kita singles aside)
                return False
            for g in _new_groups(old, new):
                if not valid_set(g, self.sanma):
                    return False
                if len(g) in (2, 4) and not self._kan_ok(seat, g, old):
                    return False
                kind = self._call_kind(g, old)
                if kind == "吃" and self._call_source(seat, g, kind) == -1:
                    return False                             # chi only from 上家
                if seat == 0 and not self._own_kan_ok(g, kind):
                    return False
                if seat == 0 and kind in ("吃", "碰") and not self._own_call_possible(g):
                    return False                             # my hand could not have made it
                if kind in ("暗槓", "加槓") and not self._on_turn(seat):
                    return False                             # only on the seat's own turn
            if self._too_many_copies(seat, new):
                return False
            return True
        return True

    def _call_source(self, seat: int, g, kind: str) -> Optional[int]:
        """The seat whose discard this chi / pon / open kan took: the latest discard if it is still open (no
        draw or call after it), else a tile that just left a pond. None = no evidence (the discard may have
        been taken before it held still), -1 = only a seat a chi may not take from (not 上家)."""
        ok = (lambda p: p != seat and (kind != "吃" or p == (seat + 3) % 4))
        wrong = False
        for a in reversed(self.actions):
            if a["type"] in ("draw", "call"):
                break
            if a["type"] == "discard":
                if a["tile"] in g and a["seat"] != seat:
                    if ok(a["seat"]):
                        return a["seat"]
                    wrong = True
                break
        for p, t, t0 in self._takes:
            if t in g and self._recent(t0, CALL_WINDOW_S) and p != seat:
                if ok(p):
                    return p
                wrong = True
        for k in range(4):
            old, cand = self._stable_sig.get(f"pond{k}"), self._cand.get(f"pond{k}")
            if k != seat and old and cand and len(cand[0][0]) == len(old[0]) - 1 and old[0][-1] in g:
                if ok(k):
                    return k
                wrong = True
        # a discard taken before it held still: a raw reading of that pond showed it as a new last tile
        for t0, z, raw in self._trace:
            if not z.startswith("pond") or int(z[-1]) == seat or not self._recent(t0, CALL_WINDOW_S):
                continue
            k, old = int(z[-1]), self._stable_sig.get(z)
            n_old = len(old[0]) if old else 0
            if len(raw[0]) == n_old + 1 and raw[0][-1] in g:
                if ok(k):
                    return k
                wrong = True
        return -1 if wrong else None

    def _on_turn(self, seat: int) -> bool:
        """Is it `seat`'s turn (a concealed / added kan is only made then)? The seat after the last discarder,
        or the seat that just made a kan (another kan after the rinshan draw). Unknown at the kyoku start."""
        for a in reversed(self.actions):
            if a["type"] == "discard":
                return seat == (a["seat"] + 1) % 4
            if a["type"] == "call":
                return seat == a["seat"]
        return True

    def _meld_confirmed(self, seat: int, old, new) -> bool:
        """A legal new set is logged at once when the game shows where it came from; a doubtful one waits for the
        move that must follow it (no hold times):
          chi / pon / open kan without a seen source -> the caller's discard (_flush_meld)
          my concealed / added kan -> its tiles have left my hand
          another seat's concealed / added kan, an open kan -> a new dora indicator, or that seat's discard"""
        if old is None:
            return True                                  # the table as first seen: no move to confirm
        n_kans = sum(a["type"] == "call" and a.get("kind") in ("槓", "加槓", "暗槓") for a in self.actions)
        new_dora = len(self._stable_sig.get("dora") or ()) >= n_kans + 2
        for g in _new_groups(old, new):
            kind = self._call_kind(g, old)
            if kind in ("吃", "碰", "槓") and self._call_source(seat, g, kind) is None:
                return False
            if kind in ("暗槓", "加槓", "槓"):
                if seat == 0:
                    st = self.state
                    now = Counter(x.tid for x in st.hand + ([st.drawn] if st.drawn is not None else []))
                    if now[g[0]] > 0:
                        return False                     # the kan tiles are still in my hand: not yet
                elif not new_dora:
                    return False
        return True

    def _flush_meld(self, seat: int, now: float) -> bool:
        """`seat` discards: a legal set still waiting in its meld area is real (a misread does not come with
        the move after it). Logged before the discard. Not when the seat was seen drawing (its normal turn)."""
        z = f"meld{seat}"
        c, old = self._cand.get(z), self._stable_sig.get(z)
        if not c or c[0] == old or c[1] < (1 if self._evidence else self.stable_frames) or old is None or not self._legal(z, old, c[0]):
            return False
        news = _new_groups(old, c[0])
        drew = self._drew if seat == 0 else self._opp_drawn_seen[seat]
        if drew and any(self._call_kind(g, old) in ("吃", "碰") for g in news):
            return False                                 # it drew: a normal turn, not a call
        self._stable_sig[z] = c[0]
        self._apply(z, c[2], old, c[0], now)
        return True

    def _late_call_pos(self, seat: int, g, src: Optional[int]) -> Optional[int]:
        """The set held still only after its caller's discard was logged: [their discard, caller's discard].
        Index to log the call at (before the caller's discard), or None. Only with the source proven by the
        pond the tile left (src), so a normal turn after a misread is never turned into a call."""
        a = self.actions
        if src is None or src == seat or len(a) < 2:
            return None
        mine, prev = a[-1], a[-2]
        if mine["type"] == "discard" and mine["seat"] == seat and not mine.get("riichi") and \
                prev["type"] == "discard" and prev["seat"] == src and prev["tile"] in g:
            return len(a) - 1
        return None

    def _own_kan_ok(self, g, kind: str) -> bool:
        """My concealed kan needs the 4 tiles in my hand, my added kan the 4th one."""
        if kind not in ("暗槓", "加槓") or self._hand_waiting is None:
            return True
        t, need = g[0], (4 if kind == "暗槓" else 1)
        st = self.state
        now = Counter(x.tid for x in st.hand + ([st.drawn] if st.drawn is not None else []))
        return any(hw[t] + (self._my_drawn == t) >= need for hw in self._waiting_hands()) or now[t] >= need \
            or any(h[t] >= need for t0, h in self._hand_full if self._recent(t0, HAND_FULL_S, 2))

    def _too_many_copies(self, seat: int, new) -> bool:
        """No tile shows more than 4 times: every meld (a concealed kan's 2 faces = 4), the ponds (but a
        pond's last tile, which may be the one being called), the dora indicators, my hand for others' sets."""
        seen = Counter()
        for k in range(4):
            sig = new if k == seat else (self._stable_sig.get(f"meld{k}") or ())
            for g in sig:
                seen.update(g * 2 if len(g) == 2 else g)
            pond = self._stable_sig.get(f"pond{k}")
            if pond:
                seen.update(pond[0][:-1])
        seen.update(self._stable_sig.get("dora") or ())
        if seat != 0:
            h = self._stable_sig.get("hand")
            if h:
                seen.update(h[0] + ((h[1],) if h[1] is not None else ()))
        news = {t for g in _new_groups(self._stable_sig.get(f"meld{seat}"), new) for t in g}
        return any(seen[t] > 4 for t in news)

    def _own_call_possible(self, g) -> bool:
        """Game rule for my own chi / pon: besides the called tile, both tiles came from my hand. A set that
        my waiting hand could not have made is a misread (e.g. 4-赤5-6索 read as 4索 x3 mid-animation,
        20261207_175757 22:07)."""
        if len(g) != 3 or self._hand_waiting is None:
            return True
        for hw in self._waiting_hands():
            for x in set(g):
                rest = Counter(g)
                rest[x] -= 1
                if all(hw[t] >= c for t, c in rest.items()):
                    return True
        return False

    def _waiting_hands(self) -> List[Counter]:
        prev, t = self._hand_waiting_prev
        out = [self._hand_waiting] if self._hand_waiting is not None else []
        if prev is not None and self._recent(t, CALL_WINDOW_S):
            out.append(prev)
        return out

    def _recent_take(self, tile: int, seat: int) -> bool:
        """Did another seat's pond just give up `tile` (applied or still pending in the candidates)?"""
        if any(p != seat and t == tile and self._recent(t0, CALL_WINDOW_S) for p, t, t0 in self._takes):
            return True
        for k in range(4):
            old, cand = self._stable_sig.get(f"pond{k}"), self._cand.get(f"pond{k}")
            if k != seat and old and cand and len(cand[0][0]) == len(old[0]) - 1 and old[0][-1] == tile:
                return True
        return False

    def _kan_ok(self, seat: int, g, old_groups) -> bool:
        """Kan-shaped sets: concealed kan (2 faces), added kan (pon + 1), open kan (takes a discard)."""
        tile = g[0]
        if seat in self._open_call:                   # after pon / chi the caller must discard first
            return False
        if len(g) == 2:                               # concealed kan — but not a pon still sliding in
            return not self._recent_take(tile, seat)
        had_pon = any(len(o) == 3 and len(set(o)) == 1 and o[0] == tile for o in (old_groups or ()))
        return had_pon or self._recent_take(tile, seat)

    @staticmethod
    def _call_kind(g, old_groups) -> str:
        if len(g) == 1:
            return "拔北"
        if len(g) == 2:
            return "暗槓"
        if len(g) == 4:
            return "加槓" if any(len(o) == 3 and o[0] == g[0] and len(set(o)) == 1 for o in old_groups) else "槓"
        return "碰" if len(set(g)) == 1 else "吃"

    # ── zone extraction ──────────────────────────────────────────────────────
    @staticmethod
    def _zones(s: TableSnapshot):
        z = {
            "hand": ((_sig(s.hand), s.drawn.tid if s.drawn else None), (s.hand, s.drawn)),
            "dora": (_sig(s.dora), s.dora),
        }
        for i in range(4):
            z[f"pond{i}"] = ((_sig(s.ponds[i]), s.riichi_tile[i]), (s.ponds[i], s.riichi_tile[i]))
            z[f"meld{i}"] = (tuple(_sig(g) for g in s.melds[i]), s.melds[i])
        return z

    # ── main entry ───────────────────────────────────────────────────────────
    def update(self, snap: TableSnapshot, now: Optional[float] = None, scene: Optional[str] = None) -> bool:
        """Feed one frame. Returns True if the stable state changed.
        `scene` (from the SceneClassifier) overrides the tile-based table check when given."""
        now = time.time() if now is None else now
        self._now = now

        # ── phase gating ──
        if scene is not None and scene != "play":
            if scene in RESULT_SCENES:
                if self.phase != PHASE_RESULT:
                    self.phase, self._over_wall = PHASE_RESULT, self._wall
                    self._event(now, "result", -1, [], f"── {RESULT_SCENES[scene]} ──")
                    self._act({"t": now, "type": scene})
            else:
                self.phase = PHASE_NOT_TABLE
            self._not_table_n = 0
            self._weight.clear()
            self._cand.clear()                  # nothing seen on these screens counts toward stability
            for h in self._meld_hist.values():
                h.clear()
            return False
        if not snap.is_table:
            self._not_table_n += 1
            if self._not_table_n >= NOT_TABLE_FRAMES:
                self.phase = PHASE_NOT_TABLE
            return False
        self._not_table_n = 0
        for s in range(4):                               # one back of a concealed kan missed: 白 x x is no other set
            snap.melds[s] = [self._kan_faces(g) for g in snap.melds[s]]
        left = None if self.sanma else self._info.get("left")
        adds_up = self._conserved(snap, left)
        self._evidence = not self.sanma and (self._evidence or adds_up)
        self._snap_melds0 = snap.melds[0]

        n_hand = len(snap.hand) + (snap.drawn is not None)
        self._n_hand_raw = n_hand
        h = snap.hand
        # raw per-frame look (the animation is too short to wait for stability); only while the hand is
        # mid-cut: the drawn tile still beside it, or one tile short. A hand laid open at the end is not a cut.
        if len(h) >= 2 and (snap.drawn is not None or len(h) % 3 == 0):
            wmed = float(np.median([t.w for t in h]))
            hole = max(h[i + 1].xyxy[0] - h[i].xyxy[2] for i in range(len(h) - 1)) >= HAND_HOLE * wmed
            # a cut at either end leaves no hole inside: the hand's edge moves in by a tile instead
            # (東3局 13:09 of 20261203_215538: the leftmost 5m was cut, the drawn red 5m kept)
            full = snap.drawn is not None and len(h) % 3 == 1
            if self._hand_edges is not None and not full:
                left, right = self._hand_edges
                hole = hole or h[0].xyxy[0] - left >= HAND_HOLE * wmed or right - h[-1].xyxy[2] >= HAND_HOLE * wmed
            if full and not hole:
                self._hand_edges = (h[0].xyxy[0], h[-1].xyxy[2])
            self._hand_gap_n = self._hand_gap_n + 1 if hole else 0
            if self._hand_gap_n >= 2:
                self._hand_gap_seen = True
        if any(snap.backs):
            self._backs_on = True
        for o in (1, 2, 3):                              # opponents: same idea on their tile backs
            if snap.opp_drawn[o]:
                self._opp_drawn_seen[o] = True
                self._opp_hole_n[o] = self._opp_hole_n[o] + 1 if snap.opp_hole[o] else 0
                if self._opp_hole_n[o] >= 2:
                    self._opp_hole_seen[o] = True
            else:
                self._opp_hole_n[o] = 0
        if not any(snap.ponds) and n_hand == 14 and self.dealer is None and self.phase == PHASE_TABLE                 and (self._evidence and self._wall == WALL_LIVE - 1 or self._cand.get("hand", (None, 0))[1] >= 10):
            self._set_dealer(0, now)                     # dealt 14 tiles before any discard
        if self.phase == PHASE_TABLE and self._abortive_reveal(snap, now):
            return False
        # fresh deal: empty ponds and no melds (a hand laid open for 九種九牌 also has empty ponds); 3P kita
        # can be taken in the first second of a kyoku, so north tiles alone (<= 4 per seat) still count as none
        # dora indicators only grow within a kyoku: one that is not an extension of the confirmed set
        # (seen DORA_NEW_S) means a new deal -- no need to wait NEW_KYOKU_S, the dealer may cut within it
        new_d, old_d = [t.tid for t in snap.dora], [t.tid for t in self.state.dora]
        if new_d and old_d and new_d[:len(old_d)] != old_d:
            self._dora_new_since = self._dora_new_since or now
        else:
            self._dora_new_since = None
        dora_new = self._dora_new_since is not None and now - self._dora_new_since >= DORA_NEW_S
        if self._evidence:
            if adds_up and self._wall_evidence(snap, n_hand, now):
                self._new_kyoku(now)
                self._see_wall(left, now)
                for s in range(4):                       # dealt anew: no ponds, no sets (a stray box is no set)
                    self._stable_sig[f"pond{s}"], self._stable_sig[f"meld{s}"] = ((), None), ()
                if any(snap.ponds):
                    self._seed_ponds(snap, n_hand, now)
                    self._wall_discard = left
        elif not any(snap.ponds) and not any(_meld_tiles_besides_kita(m) for m in snap.melds) and n_hand >= 13:
            self._empty_since = self._empty_since or now
            if not self.actions:
                self._log_from_start = True          # a fresh deal seen before any move: the log will be complete
            if (now - self._empty_since >= NEW_KYOKU_S or dora_new) and                     (any(self.state.ponds) or self.phase != PHASE_TABLE or self._hand_over or dora_new):
                self._new_kyoku(now)
        else:
            self._empty_since = None
            if self._missed_deal(snap, n_hand, dora_new, now):
                self._new_kyoku(now)
                self._seed_ponds(snap, n_hand, now)

        self._repair_melds(snap)
        if self._evidence and adds_up and self._wall is not None and left > self._wall:
            return False                                 # the wall was refilled, the hands are still being dealt
        if self._evidence and adds_up:
            self._settle_corners(snap)
            for s in range(4):
                snap.ponds[s] = self._settle_pond(s, snap.ponds[s])
        zones = self._zones(snap)
        self._trace = [x for x in self._trace if now - x[0] <= TRACE_S]
        for zone, (sig, value) in zones.items():           # candidate bookkeeping
            prev = self._cand.get(zone)
            if zone.startswith(("meld", "pond")):
                last = next((x[2] for x in reversed(self._trace) if x[1] == zone), None)
                if last != sig:
                    self._trace.append((now, zone, sig))
            if self._evidence:
                if zone.startswith("meld"):
                    self._meld_raw[int(zone[-1])] = sig
                if zone != "hand" and not adds_up:       # something is hidden or in flight: this frame says nothing
                    continue
                same = prev is not None and prev[0] == sig
                c = self._new_tile_conf(zone, self._stable_sig.get(zone), value)
                self._weight[zone] = (self._weight.get(zone, 0.0) if same else 0.0) + c
                self._cand[zone] = (sig, prev[1] + 1 if same else 1, value, prev[3] if same else now)
                continue
            if zone.startswith("meld"):
                k = int(zone[-1])
                self._meld_raw[k] = sig
                sig, value, votes = self._vote(k, sig, value, now)
                if sig is None:                             # no clear reading right now: keep the candidate
                    continue
                same = prev is not None and prev[0] == sig
                self._cand[zone] = (sig, votes, value, prev[3] if same else now)
                continue
            same = prev is not None and prev[0] == sig
            self._cand[zone] = (sig, prev[1] + 1 if same else 1, value, prev[3] if same else now)

        if self.phase == PHASE_RESULT:          # hand over: wait for the next deal (handled above)
            return False

        if self._evidence:
            zones = {z: v for z, v in zones.items() if z in self._cand and (adds_up or z == "hand")}

        def illegal(zone):
            old, sig = self._stable_sig.get(zone), self._cand[zone][0]
            return old is not None and old != sig and not self._legal(zone, old, sig)

        between = self.phase == PHASE_BETWEEN and not self._evidence
        if self._evidence:
            if adds_up:
                self.phase = PHASE_TABLE
        elif not between:
            long_illegal = [z for z in zones if illegal(z) and now - self._cand[z][3] >= BETWEEN_S]
            if len(long_illegal) >= 2:
                self.phase, between = PHASE_BETWEEN, True
            else:
                self.phase = PHASE_TABLE

        # 局間 is not a hard freeze: legal moves keep updating, and a zone whose illegal content
        # stays put for RESYNC_S is adopted silently. Without this, a false 局間 mid-hand (overlay,
        # effect) never ended once play moved on (pond +2 is never "legal" vs the frozen state).
        changed, resynced = False, []
        # ponds before melds, so a call finds the tile its pond just gave up
        order = [z for z in zones if not z.startswith("meld")] + [z for z in zones if z.startswith("meld")]
        for zone in order:
            sig, count, value, first = self._cand[zone]
            old = self._stable_sig.get(zone)
            if old == sig or count < self.stable_frames and not self._evidence:
                continue
            legal = self._legal(zone, old, sig)
            if self._evidence:
                added = zone.startswith("pond") and old is not None and len(sig[0]) == len(old[0]) + 1
                if not self._believed(zone, old, sig, legal, added):
                    continue
            if zone.startswith("meld") and self._log_from_start and self._matches_log(int(zone[-1]), sig) \
                    and not self._matches_log(int(zone[-1]), old or ()):
                # exactly this kyoku's logged calls: nothing new to log, and a stable reading that differs was
                # a misread (20261212_202024 15:14 / 31:02: stuck all kyoku, tiles never leave a meld)
                s_ = int(zone[-1])
                self._stable_sig[zone] = sig
                self._apply(zone, value, None, sig, now)
                self._inferred = [x for x in self._inferred if x[0] != s_]
                if _new_groups(sig, old):
                    self._event(now, "fix", s_, [], f"{SEAT_NAMES[s_]} 副露依牌譜更正")
                changed = True
                continue
            if not legal and zone.startswith("meld") and self._correct_call(zone, old, sig, value, now):
                changed = True
                continue
            if legal and zone.startswith("meld") and not self._meld_confirmed(int(zone[-1]), old, sig):
                continue                                         # waits for the move that must follow, not a time
            if legal and zone.startswith("pond") and old is not None and len(sig[0]) == len(old[0]) + 1:
                changed |= self._flush_meld(int(zone[-1]), now)  # this seat's discard confirms its pending set
            if not legal and zone.startswith("meld") and not between:
                # a reading no game move explains is never adopted mid-kyoku (it stuck all kyoku and broke
                # Mortal: 20261212_202024 15:14). Only its legal part (a call it holds) or a reading that
                # matches the log (above) gets in. Held long enough: keep a debug dump, once per reading.
                if (self._weight.get(zone, 0) >= FIRM if self._evidence else now - first >= SLOW_ODD_S) \
                        and self._dumped.get(zone) != sig:
                    self._dumped[zone] = sig
                    s_ = int(zone[-1])
                    self._dump_trace(zone, old, sig, now)
                    if self._recover_calls(zone, old, sig, value, now):
                        changed = True
                        continue
                    self._event(now, "fix", s_, [], f"{SEAT_NAMES[s_]} 副露讀到不合規則的組合（未採用）")
                continue
            if not legal and not self._evidence:
                need = RESYNC_S if between else (SLOW_FIX_S if _same_len(zone, old, sig) else SLOW_ODD_S)
                if now - first < need:
                    continue
            self._stable_sig[zone] = sig
            if legal:
                self._apply(zone, value, old, sig, now)
            else:
                self._apply(zone, value, None, sig, now)       # silent: no bogus discard / call events
                if zone.startswith("pond") and self._evidence:
                    if _same_len(zone, old, sig):
                        self._correct_slot(int(zone[-1]), old, sig, now)
                elif zone.startswith("pond") and not between:
                    self._correct_discard(int(zone[-1]), old, sig, now)
                if between:
                    resynced.append(zone)
                    if zone.startswith("pond"):
                        self._last_discarder, self._called_since = None, set()   # turn order unknown now
                elif zone != "hand" and not _same_len(zone, old, sig):
                    s = int(zone[-1]) if zone[-1].isdigit() else -1
                    what = "牌河" if zone.startswith("pond") else "副露" if zone.startswith("meld") else "寶牌"
                    self._dump_trace(zone, old, sig, now)
                    if zone.startswith("meld") and self._recover_calls(zone, old, sig, value, now):
                        changed = True
                        continue
                    self._event(now, "fix", s, [], f"{SEAT_NAMES[s] if s >= 0 else ''} {what}辨識修正（不合規則，未記為動作）")
            changed = True
        if self._evidence and adds_up:
            changed |= self._see_riichi(snap, now)
        self._log_kyoku_dora(now)
        if between:
            if resynced:
                self._event(now, "fix", -1, [], f"牌桌重新同步（{len(resynced)} 區）")
            if not any(illegal(z) for z in zones):
                self._resume_since = self._resume_since or now
                if now - self._resume_since >= RESUME_S:
                    self.phase, self._resume_since = PHASE_TABLE, None
            else:
                self._resume_since = None
        if changed:
            self.state.version += 1
        return changed

    def _apply(self, zone: str, value, old_sig, new_sig, now: float, take_window: float = CALL_WINDOW_S):
        st = self.state
        first = old_sig is None
        if zone == "hand":
            st.hand, st.drawn = value
            n = len(st.hand) + (st.drawn is not None)
            if n % 3 == 2:                             # my turn's full hands: what a concealed / added kan takes from
                full = Counter(t.tid for t in st.hand + ([st.drawn] if st.drawn is not None else []))
                # kept a while: the rinshan draw can replace it before the kan's reading has held (12-12 19:03)
                self._hand_full = [(t0, h) for t0, h in self._hand_full if self._recent(t0, HAND_FULL_S, 2)] + [(now, full)]
            if n % 3 == 1:
                hw = Counter(t.tid for t in st.hand + ([st.drawn] if st.drawn is not None else []))
                if hw != self._hand_waiting:
                    # kept a moment: on a quick call my discard (hand 13 -> 10) can be read before the meld
                    self._hand_waiting_prev = (self._hand_waiting, now)
                    self._hand_waiting = hw
            # one draw per turn: the gap beside the drawn tile flickers, and sometimes it is not seen at all
            # (then the rightmost tile is the draw). Right after my chi / pon there is no draw.
            old_n = len(old_sig[0]) + (old_sig[1] is not None) if old_sig else n - 1
            if n % 3 == 2 and n == old_n + 1 and not self._drew and 0 not in self._open_call \
                    and (st.drawn is not None or st.hand):
                tile = st.drawn.tid if st.drawn is not None else st.hand[-1].tid
                self._drew = True
                self._hand_gap_seen = False            # a new draw: look for the hole from here on
                self._hand_edges = None                # and take this turn's hand edges afresh
                self._my_drawn = tile                  # remembered until my next discard / call
                if not first:
                    self._event(now, "draw", 0, [tile], f"摸牌 {_tn([tile])}")
                    # an action too: once I have drawn, the opponent discard before it can no longer be
                    # called (Mortal was asked about it mid-cut -- 20261203_215538 15:53)
                    self._act({"t": now, "type": "draw", "seat": 0, "tile": tile})
            elif st.drawn is not None and self._drew and self._my_drawn is not None:
                self._my_drawn = st.drawn.tid          # the drawn tile is seen apart only now: trust it
        elif zone == "dora":
            old_n = len(old_sig) if old_sig else 0
            st.dora = value
            if not first and len(new_sig) > old_n and new_sig[:old_n] == old_sig:
                ind = list(new_sig[old_n:])
                self._dora_logged = (tuple(new_sig), now)
                self._dora_kyoku_logged = True
                self._event(now, "dora", -1, ind, f"新寶牌指示 {_tn(ind)} → 寶牌 "
                            + _tn([dora_of(t, self.sanma) for t in ind]))
        elif zone.startswith("pond"):
            s = int(zone[-1])
            pond, riichi_idx = value
            old_seq = old_sig[0] if old_sig else ()
            new_seq = new_sig[0]
            st.ponds[s] = pond
            # evidence mode: a tile just put down may look sideways while the hand covers part of it
            st.riichi[s] = s in self._riichi_seats or riichi_idx is not None and (first or not self._evidence)
            if first:
                return
            if len(new_seq) == len(old_seq) + 1 and new_seq[:-1] == old_seq:
                if self._evidence and self._info.get("scores"):
                    # whoever discards now: a riichi before it that stood would be paid. (If the score is read late,
                    # the payment itself logs the riichi again.)
                    for q in self._riichi_seats - self._paid:
                        self._withdraw_riichi(q, now)
                riichi = riichi_idx == len(new_seq) - 1 and not self._evidence      # see _see_riichi
                tsumogiri = None                                # None = not seen (e.g. hidden by the arm)
                drawn = self._my_drawn if s == 0 else None      # my draw of this turn (Mortal's rebuild)
                if s == 0 and drawn is None and not self._drew:
                    self._infer_own_call(new_seq[-1], now)
                if s != 0:
                    self._offer_hand = Counter(self._hand_waiting) if self._hand_waiting is not None else None
                if s == 0:
                    tsumogiri = self._my_drawn == new_seq[-1] and not self._hand_gap_seen
                    self._my_drawn = None
                    self._drew = False
                elif s in self._open_call:
                    tsumogiri = False                           # no draw after a chi / pon (after a kan there is one)
                elif s in self._riichi_seats:
                    tsumogiri = True                            # the hand is fixed after riichi
                elif self._opp_drawn_seen[s]:
                    tsumogiri = not self._opp_hole_seen[s]
                if s != 0:
                    self._opp_drawn_seen[s] = self._opp_hole_seen[s] = False
                if tsumogiri is not None:
                    tag = "（摸切）" if tsumogiri else "（手切）"
                else:                                           # only claim "unknown" when backs are detected at all
                    tag = "（摸切／手切不明）" if self._backs_on else ""
                n_dora = is_dora(pond[-1], st.dora, self.sanma) if pond else 0
                mark = "［寶牌］" if n_dora == 1 else f"［寶牌×{n_dora}］" if n_dora else ""
                self._event(now, "discard", s, [new_seq[-1]],
                            f"{SEAT_NAMES[s]} 打 {_tn(new_seq[-1:])}{mark}{tag}")
                act = {"t": now, "type": "discard", "seat": s, "tile": new_seq[-1], "riichi": riichi,
                       "tsumogiri": tsumogiri}
                if drawn is not None:
                    act["drawn"] = drawn
                last = self.actions[-1] if self.actions else None
                if s == 3 and self._drew and self._last_discarder != 3 and last is not None \
                        and last["type"] == "draw" and last.get("seat") == 0 and "tile" in last:
                    # 上家 cannot discard between my draw and my discard: this tile came before the draw, only
                    # its pond was confirmed later (or in the same frame, 20261215_214614 40:49)
                    self._insert_before_last(act)
                else:
                    self._act(act)
                if riichi:
                    self.declare_riichi(s, now, "pond")
                # very first discard of the kyoku (count actions, not pond tiles: a called first discard
                # leaves the ponds empty, and the caller's discard is then not the dealer's)
                if sum(len(p) for p in st.ponds) == 1 and \
                        sum(a["type"] == "discard" for a in self.actions) == 1:
                    self._set_dealer(s, now)
                self._last_discarder, self._called_since = s, set()
                self._wall_discard = self._wall
                if self._balance() == -1:                       # the next seat has drawn already on this frame
                    self._wall_discard += 1
                self._open_call.discard(s)
            elif len(new_seq) == len(old_seq) - 1 and new_seq == old_seq[:-1]:
                del self._slots[s][len(new_seq):]
                a = self._sourceless_call(s, old_seq[-1])
                if a is not None:                               # the meld showed first: give it its source
                    a["from"] = s
                    ev = self._call_event.get(id(a))
                    if ev is not None:
                        ev.text += f"（{SEAT_NAMES[s]}的牌）"
                else:
                    self._takes.append((s, old_seq[-1], now))   # tile was called — the meld event reports it
            elif new_seq != old_seq:
                self._event(now, "fix", s, list(new_seq), f"{SEAT_NAMES[s]} 牌河辨識修正（{len(old_seq)}→{len(new_seq)} 張）")
        elif zone.startswith("meld"):
            s = int(zone[-1])
            st.melds[s] = value
            if first:
                return
            new_groups = _new_groups(old_sig, new_sig)
            if not new_groups:
                if new_sig != old_sig:
                    self._event(now, "fix", s, [], f"{SEAT_NAMES[s]} 副露辨識修正")
                return
            for g in list(new_groups):
                if (s, tuple(sorted(g))) in self._inferred:          # logged already (_infer_own_call)
                    self._inferred.remove((s, tuple(sorted(g))))
                    new_groups.remove(g)
            if not new_groups:
                return
            self._takes = [x for x in self._takes if self._recent(x[2], take_window)]
            late = False
            for g in new_groups:
                kind = self._call_kind(g, old_sig)
                src = None
                if kind in ("吃", "碰", "槓"):
                    for i, (p, tile, _) in enumerate(self._takes):
                        if p != s and tile in g:
                            src = p
                            del self._takes[i]
                            break
                    if kind == "槓" and src is None:
                        kind = "暗槓"
                    if src is None:                             # its pond still shows the tile: that slot is free now
                        for k in range(4):
                            p = self._stable_sig.get(f"pond{k}")
                            if k != s and k == self._last_discarder and p and p[0] and p[0][-1] in g:
                                del self._slots[k][len(p[0]) - 1:]
                text = f"{SEAT_NAMES[s]} {kind} {_tn(g)}"
                if src is not None:
                    text += f"（{SEAT_NAMES[src]}的牌）"
                if kind == "吃" and src is not None and src != (s + 3) % 4:
                    text += "  ⚠ 吃牌來源不是上家"
                ev = self._event(now, "call", s, list(g), text)
                act = {"t": now, "type": "call", "seat": s, "kind": kind, "tiles": list(g), "from": src}
                pos = self._late_call_pos(s, g, src) if kind in ("吃", "碰", "槓") else None
                if pos is not None:
                    late = True
                    self.actions.insert(pos, act)
                    hi = next((i for i in range(len(self.history) - 1, -1, -1)
                               if self.history[i] is self.actions[pos + 1]), len(self.history))
                    self.history.insert(hi, act)
                    if kind != "槓":
                        self.actions[pos + 1]["tsumogiri"] = False    # no draw after a chi / pon
                else:
                    self._act(act)
                self._call_event[id(act)] = ev
            if late:
                return                                          # the caller has discarded already
            self._called_since.add(s)
            if s == 0:
                self._my_drawn = None                           # after a call the discard comes from the hand
                self._drew = False                              # a kan is followed by the rinshan draw
                n = len(st.hand) + (st.drawn is not None)
                if any(self._call_kind(g, old_sig) in ("槓", "加槓", "暗槓") for g in new_groups) and n % 3 == 2:
                    tile = st.drawn.tid if st.drawn is not None else st.hand[-1].tid   # rinshan already in hand
                    self._drew, self._my_drawn, self._hand_gap_seen = True, tile, False
                    self._event(now, "draw", 0, [tile], f"摸牌 {_tn([tile])}")
                    self._act({"t": now, "type": "draw", "seat": 0, "tile": tile})
            if any(self._call_kind(g, old_sig) in ("吃", "碰") for g in new_groups):
                self._open_call.add(s)

    # ── meld robustness ──────────────────────────────────────────────────────
    def _vote(self, k: int, sig, value, now: float):
        """Most common meld reading of the last MELD_VOTE_S -> (sig, value, votes), or (None, None, 0)
        when no reading holds MELD_VOTE_SHARE of the frames."""
        h = self._meld_hist[k]
        h.append((now, sig, value))
        while h and now - h[0][0] > MELD_VOTE_S:
            h.pop(0)
        best, n = Counter(x[1] for x in h).most_common(1)[0]
        if n < MELD_VOTE_SHARE * len(h):
            return None, None, 0
        return best, next(x[2] for x in reversed(h) if x[1] == best), n

    def _abortive_reveal(self, snap: TableSnapshot, now: float) -> bool:
        """九種九牌: in the first go-around (no calls yet) an opponent lays all 14 tiles open, and they
        land in that seat's meld area. Many tiles appearing there at once is no call: the hand is over."""
        if any(a["type"] == "call" for a in self.actions) or sum(len(p) for p in self.state.ponds) > 4:
            self._reveal_since = None
            return False
        big = any(sum(len(g) for g in snap.melds[s]) >= REVEAL_TILES for s in (1, 2, 3))
        if not big:
            self._reveal_since = None
            return False
        self._reveal_since = self._reveal_since or now
        if not self._evidence and now - self._reveal_since < 0.3:
            return False
        s = max((1, 2, 3), key=lambda k: sum(len(g) for g in snap.melds[k]))
        self.phase = PHASE_RESULT
        self._hand_over, self._over_wall = True, self._wall
        self._event(now, "result", s, [], f"── 流局：{SEAT_NAMES[s]} 九種九牌 ──")
        self._act({"t": now, "type": "draw", "reason": "九種九牌", "seat": s})
        self._cand.clear()
        return True

    def _recover_calls(self, zone: str, old, sig, value, now: float) -> bool:
        """A meld reading adopted only after SLOW_ODD_S (it broke a rule against the stable one) may still
        hold a real chi / pon: a valid new set with a tile just taken from another seat's pond is that call
        (live 20261210_205329 13:08: 下家 chi 2萬 from me never logged -> Mortal hit an exhausted wall)."""
        s = int(zone[-1])
        found = []
        for g in _new_groups(old, sig):
            if len(g) == 3 and valid_set(g, self.sanma) and any(
                    p != s and t in g and self._recent(t0, CALL_WINDOW_S + SLOW_ODD_S)
                    and (len(set(g)) == 1 or p == (s + 3) % 4) for p, t, t0 in self._takes):
                if self._legal(zone, old, tuple(old or ()) + (g,)):     # every rule of a call, not only its shape
                    found.append(g)
        if not found:
            return False
        # adopt and log only the recovered sets: old + them, as if that reading had been legal
        keep = list(old or ()) + found
        new_sig, new_val = [], []
        for g, v in zip(sig, value):
            if g in keep:
                keep.remove(g)
                new_sig.append(g)
                new_val.append(v)
        if keep:
            return False
        new_sig = tuple(new_sig)
        self._stable_sig[zone] = new_sig
        self._apply(zone, new_val, old, new_sig, now, take_window=CALL_WINDOW_S + SLOW_ODD_S)
        return True

    def _infer_own_call(self, discard: int, now: float):
        """Game flow: my discard right after another seat's discard, with no draw of mine, means I called that
        tile. My hand tells which set: the two tiles that left it (besides this discard) + the called tile.
        Logged before the discard when the meld area missed it (live 20261212_202024 15:07 chi 2萬 / 30:59
        pon 1萬: the meld reading was a misread, never logged -> Mortal's rebuild failed all kyoku)."""
        last = next((a for a in reversed(self.actions) if a["type"] != "riichi"), None)   # a riichi tile can be called
        if last is None or last["type"] != "discard" or last["seat"] == 0 or self._offer_hand is None:
            return
        st = self.state
        now_hand = Counter(t.tid for t in st.hand + ([st.drawn] if st.drawn is not None else []))
        gone = self._offer_hand - now_hand
        lost = sum(self._offer_hand.values()) - sum(now_hand.values())
        if lost == 3 and gone[discard] >= 1:              # hand read after the discard
            gone[discard] -= 1
        elif lost != 2:
            return
        if sum(gone.values()) != 2 or any(now_hand[t] > self._offer_hand[t] for t in now_hand if t != discard):
            return
        c, p = last["tile"], last["seat"]
        g = tuple(sorted(list(gone.elements()) + [c]))
        if not valid_set(list(g), self.sanma) or (len(set(g)) > 1 and p != 3):   # chi only from 上家
            return
        kind = "碰" if len(set(g)) == 1 else "吃"
        ev = self._event(now, "call", 0, list(g), f"{SEAT_NAMES[0]} {kind} {_tn(list(g))}（{SEAT_NAMES[p]}的牌）")
        act = {"t": now, "type": "call", "seat": 0, "kind": kind, "tiles": list(g), "from": p, "inferred": True}
        self._act(act)
        self._call_event[id(act)] = ev
        self._inferred.append((0, g))
        self._takes = [x for x in self._takes if not (x[0] == p and x[1] == c)]

    def _matches_log(self, s: int, sig) -> bool:
        """Is this meld reading exactly the sets this kyoku's logged calls of seat `s` made?"""
        want: List[tuple] = []
        n_calls = 0
        for a in self.actions:
            if a["type"] != "call" or a["seat"] != s:
                continue
            n_calls += 1
            g = tuple(sorted(a["tiles"]))
            if a.get("kind") == "加槓":
                pon = (g[0],) * 3
                if pon not in want:
                    return False
                want.remove(pon)
            want.append(g)
        return n_calls > 0 and Counter(want) == Counter(tuple(sorted(g)) for g in sig)

    def _dump_trace(self, zone: str, old, sig, now: float):
        """Keep what the zone read in the seconds before a rule-breaking fix: live misses that a 10 fps
        recording cannot reproduce (20261209_210318 05:32, 20261210_205329 13:08) need the live readings."""
        txt = (lambda x: _sig_text(x if x is None else x[0])) if zone.startswith("pond") else _sig_text
        self.debug_dumps.append({"t": now, "zone": zone, "stable": txt(old), "adopted": txt(sig),
                                 "trace": [(round(t, 2), txt(x)) for t, z, x in self._trace if z == zone]})

    def _sourceless_call(self, pond_seat: int, tile: int) -> Optional[dict]:
        """A call logged moments ago that holds `tile` but found no pond it came from (the pond was hidden
        by the arm and gave the tile up only after the meld was logged)."""
        for a in reversed(self.actions):
            if not self._recent(a["t"], CALL_WINDOW_S):
                break
            if a["type"] == "call" and a["seat"] != pond_seat and a.get("from") is None                     and a.get("kind") in ("吃", "碰", "槓") and tile in a["tiles"]:
                return a
        return None

    def _called_candidates(self, seat: int) -> List[int]:
        """Tiles `seat` may just have called: the latest discard (if someone else's) and recent takes."""
        out = [t for p, t, t0 in self._takes if p != seat and self._recent(t0, CALL_WINDOW_S)]
        for a in reversed(self.actions):
            if a["type"] == "discard":
                if a["seat"] != seat:
                    out.append(a["tile"])
                break
        return list(dict.fromkeys(out))

    def _repair_melds(self, snap: TableSnapshot):
        """Game rules: the sideways tile of a new chi / pon / kan is the discard just taken, and sets
        already on the table never go away. When a seat's meld area does not split into valid sets, try
        reading exactly one tile as that discard or as a tile of the seat's existing sets; if that gives
        valid sets that keep the existing ones in exactly one way, use it and remember the correction
        for that box. My own sets must also come from my hand: a tile of my waiting hand is tried too,
        and when several readings fit, the one whose set is exactly the tiles that left my hand wins
        (20261205_163611 04:39: chi 1-2-3萬 read as 2萬 2萬 3萬).
        A repair is only a guess: one that puts a 5th copy of a tile on the table is dropped, and a remembered
        one gives way as soon as the area reads as valid sets without it (20261217_211325 15:28: a half-hidden
        pon 5萬 beside 東東東 was guessed to be a 4th 東, and that stuck: the pon was never logged)."""
        for s in range(4):
            groups = snap.melds[s]
            if not groups:
                continue
            tiles = [t for g in groups for t in g]
            fixed = [self._fixed_tile(s, t) for t in tiles]
            if any(a is not b for a, b in zip(fixed, tiles)) and self._reads_as_sets(s, groups):
                self._tile_fix[s] = [f for f in self._tile_fix[s] if not any(self._fix_hits(f, t) for t in tiles)]
                fixed = tiles
            if any(a is not b for a, b in zip(fixed, tiles)):
                groups = split_melds(fixed, s, self.sanma)
            if not all(valid_set([t.tid for t in g], self.sanma) for g in groups):
                found = {}
                old = self._stable_sig.get(f"meld{s}")
                kinds = self._called_candidates(s) + [t for g in (old or ()) for t in g]
                if s == 0 and self._hand_waiting:
                    kinds += sorted(self._hand_waiting)
                for x in dict.fromkeys(kinds):
                    for i, t in enumerate(fixed):
                        if t.tid == x:
                            continue
                        trial = fixed[:i] + [replace(t, tid=x, aka=False)] + fixed[i + 1:]
                        g2 = split_melds(trial, s, self.sanma)
                        if all(valid_set([u.tid for u in g], self.sanma) for g in g2) \
                                and _keeps_tiles(old, [_sig(g) for g in g2]) \
                                and not self._too_many_copies(s, tuple(_sig(g) for g in g2)):
                            if s == 0 and not all(self._own_call_possible(g)
                                                  for g in _new_groups(old, [_sig(g) for g in g2])):
                                continue
                            found.setdefault(tuple(sorted(_sig(g) for g in g2)), (i, x, g2))
                if len(found) > 1 and s == 0:
                    found = self._match_hand_change(snap, old, found)
                if len(found) == 1:
                    i, x, groups = next(iter(found.values()))
                    t = fixed[i]
                    self._tile_fix[s].append((t.cx, t.cy, t.tid, x))
            snap.melds[s] = groups

    def _match_hand_change(self, snap: TableSnapshot, old, found: dict) -> dict:
        """Readings of my meld area whose one new set = the called tile + the two tiles that left my hand."""
        now = Counter(t.tid for t in snap.hand + ([snap.drawn] if snap.drawn is not None else []))
        gone = None
        for hw in self._waiting_hands():
            d = hw - now
            if sum(d.values()) == 2 and all(now[t] <= hw[t] for t in now):
                gone = d
                break
        if gone is None:
            return found
        called = set(self._called_candidates(0))
        out = {}
        for key, (i, x, g2) in found.items():
            new = _new_groups(old, [_sig(g) for g in g2])
            if len(new) == 1 and len(new[0]) == 3 and any(
                    c in new[0] and Counter(new[0]) - Counter([c]) == gone for c in called):
                # either of two same-looking boxes may be the misread one: the sets are what counts
                out.setdefault(tuple(sorted(tuple(sorted(g)) for g in key)), (i, x, g2))
        return out

    def _reads_as_sets(self, s: int, groups) -> bool:
        """Is the raw reading of seat `s`'s melds fine as it is: valid sets that keep the known ones?"""
        sigs = [_sig(g) for g in groups]
        return all(valid_set(g, self.sanma) for g in sigs) and _keeps_tiles(self._stable_sig.get(f"meld{s}"), sigs)

    @staticmethod
    def _fix_hits(fix, t: Tile) -> bool:
        cx, cy, raw, _ = fix
        size = min(t.w, t.h)
        return t.tid == raw and abs(t.cx - cx) <= FIX_TOL * size and abs(t.cy - cy) <= FIX_TOL * size

    def _fixed_tile(self, s: int, t: Tile) -> Tile:
        for fix in self._tile_fix[s]:
            if self._fix_hits(fix, t):
                return replace(t, tid=fix[3], aka=False)
        return t

    def _correct_call(self, zone: str, old, sig, value, now: float) -> bool:
        """A call logged moments ago whose set now reads as another valid set of the same size
        (e.g. a pon read as a chi while it slid in): rewrite that action instead of ignoring the change."""
        s = int(zone[-1])
        if old is None or len(old) != len(sig):
            return False
        gone, new = _new_groups(sig, old), _new_groups(old, sig)
        if len(gone) != 1 or len(new) != 1 or len(gone[0]) != len(new[0]) or not valid_set(new[0], self.sanma):
            return False
        for a in reversed(self.actions):
            if a["type"] == "call" and a["seat"] == s and sorted(a["tiles"]) == sorted(gone[0]) \
                    and self._recent(a["t"], MELD_FIX_S, 4):
                before = f"{a['kind']} {_tn(a['tiles'])}"
                a["tiles"] = list(new[0])
                a["kind"] = self._call_kind(new[0], [g for g in sig if g != new[0]])
                self._stable_sig[zone] = sig
                self._apply(zone, value, None, sig, now)
                self._event(now, "fix", s, list(new[0]),
                            f"{SEAT_NAMES[s]} 副露更正：{before} → {a['kind']} {_tn(new[0])}")
                return True
        return False

    def _correct_discard(self, s: int, old, sig, now: float) -> None:
        """The last pond tile re-read as another tile soon after its discard was logged (misread while an
        overlay / the arm slid over it): rewrite that action, so Mortal's rebuild does not see a tile the
        hand never had (20261207_175757 17:28: 4萬 tsumogiri logged as 3索)."""
        o, n = old[0], sig[0]
        if not o or len(o) != len(n) or o[:-1] != n[:-1] or o[-1] == n[-1]:
            return
        for a in reversed(self.actions):
            if not self._recent(a["t"], MELD_FIX_S, 4):
                return
            if a["type"] == "discard" and a["seat"] == s:
                if a["tile"] != o[-1]:
                    return
                a["tile"] = n[-1]
                drawn = a.get("drawn")
                if drawn is not None and a.get("tsumogiri") is not None:
                    a["tsumogiri"] = drawn == n[-1]
                self._event(now, "fix", s, [n[-1]],
                            f"{SEAT_NAMES[s]} 捨牌更正：{_tn([o[-1]])} → {_tn([n[-1]])}")
                return
            if a["type"] in ("discard", "call"):           # a later action: too late to rewrite
                return

    def _set_dealer(self, seat: int, now: float):
        """The dealer is the one who discards first (and the only one dealt 14 tiles).
        Pure game flow, so it works for any table layout / style."""
        if self.dealer != seat:
            self.dealer = seat
            self._event(now, "info", seat, [], f"莊家：{SEAT_NAMES[seat]}")

    def _log_kyoku_dora(self, now):
        """Log the kyoku's dora once, when the hand is dealt and an indicator is confirmed. Not on the zone
        change itself: during the deal animation the slots show backs (sometimes read as 1索), and the
        set changes a moment before the new kyoku is confirmed."""
        ind = [t.tid for t in self.state.dora]
        if self._dora_kyoku_logged or not ind or self._n_hand_raw < 13 or self.phase != PHASE_TABLE:
            return
        cand = self._cand.get("dora")
        if cand is None or cand[0] != self._stable_sig.get("dora") or not self._evidence and now - cand[3] < DORA_HOLD_S:
            return                                        # the indicator flips over during the deal
        self._dora_kyoku_logged = True
        if tuple(ind) == self._dora_logged[0] and not self._evidence and now - self._dora_logged[1] < 5.0:
            return                                        # logged just before this kyoku was confirmed
        self._dora_logged = (tuple(ind), now)
        self._event(now, "dora", -1, ind, f"寶牌指示 {_tn(ind)} → 寶牌 " + _tn([dora_of(t, self.sanma) for t in ind]))

    def _new_kyoku(self, now):
        events, version, sanma = self.events, self.state.version, self.sanma
        history, event_log, dora_logged = self.history, self.event_log, self._dora_logged
        dumps, info, evidence, melds0 = self.debug_dumps, self._info, self._evidence, self._snap_melds0
        self.__init__(self.stable_frames, self.max_events)
        self._info, self._evidence, self._snap_melds0, self._now = info, evidence, melds0, now
        self.events, self.sanma, self._dora_logged = events, sanma, dora_logged
        self.history, self.event_log, self.debug_dumps = history, event_log, dumps   # a recording keeps them all
        self.history.append({"t": now, "type": "new_kyoku"})
        self._log_from_start = True                  # this kyoku's log is complete (not started / reset mid-kyoku)
        self.state.version = version + 1
        self.phase = PHASE_TABLE
        self._event(now, "new_kyoku", -1, [], "── 新的一局 ──")

    def _missed_deal(self, snap: TableSnapshot, n_hand: int, dora_new: bool, now: float) -> bool:
        """A new kyoku whose empty table was never seen: a window over the deal (the player card opened on the
        score screen) closed only after the first discards, so the log went on from the last kyoku and Mortal
        failed until the next one (20261215_214614 03:30). Game rule: within a kyoku a pond only grows, or
        loses its last tile to a call -- every old pond replaced means a new deal. Needs the hand to have
        ended (win / draw screen) or a new dora indicator as well."""
        key = None
        mine = n_hand + 3 * sum(len(g) >= 2 for g in snap.melds[0])
        ended = self._hand_over or any(a["type"] == "win" or (a["type"] == "draw" and "tile" not in a)
                                       for a in self.actions)
        if any(snap.ponds) and mine in (13, 14) and (ended or dora_new):
            old = [_sig(p) for p in self.state.ponds]
            new = [_sig(p) for p in snap.ponds]
            gone = [n[:len(o) - 1] != o[:-1] for o, n in zip(old, new) if len(o) >= 2]
            if (all(gone) if gone else ended and dora_new) and sum(map(len, new)) < max(5, sum(map(len, old))):
                key = tuple(new)
        if key is None or key != self._deal_cand[0]:
            self._deal_cand = (key, now)
            return False
        return now - self._deal_cand[1] >= DORA_NEW_S

    def _seed_ponds(self, snap: TableSnapshot, n_hand: int, now: float):
        """Log the discards already on the table when a deal was missed, in turn order: going back from the
        last discarder (上家 when I hold 14 tiles) must empty all four ponds. Calls made meanwhile cannot be
        ordered, so with sets on the table the discards are logged in plain turns and the log counts as partial."""
        counts = [len(p) for p in snap.ponds]
        orders = []
        for last in ((3,) if n_hand % 3 == 2 else (3, 2, 1, 0)):
            left, s, order = counts[:], last, []
            while left[s]:
                left[s] -= 1
                order.append((s, left[s]))
                s = (s - 1) % 4
            if not any(left):
                orders.append(order[::-1])
        called = any(_meld_tiles_besides_kita(m) for m in snap.melds)
        self._log_from_start = bool(orders) and not called
        order = orders[0] if orders else sorted(((s, i) for s in range(4) for i in range(counts[s])),
                                                key=lambda x: (x[1], x[0]))
        for s in range(4):
            zone = f"pond{s}"
            sig, value = self._zones(snap)[zone]
            self._stable_sig[zone] = sig
            self._apply(zone, value, None, sig, now)
        if len(orders) == 1 and not called:
            self._set_dealer(order[0][0], now)
        for s, i in order:
            tid = snap.ponds[s][i].tid
            riichi = snap.riichi_tile[s] == i
            self._event(now, "discard", s, [tid], f"{SEAT_NAMES[s]} 打 {_tn([tid])}（補記）")
            self._act({"t": now, "type": "discard", "seat": s, "tile": tid, "riichi": riichi,
                       "tsumogiri": None, "missed": True})
            if riichi:
                self.declare_riichi(s, now, "pond")
        if len(orders) == 1 and not called:
            self._last_discarder = order[-1][0]

    def _insert_before_last(self, a: dict):
        """Log an action that happened before the latest one."""
        last = self.actions[-1]
        self.actions.insert(len(self.actions) - 1, a)
        i = next((i for i in range(len(self.history) - 1, -1, -1) if self.history[i] is last), len(self.history))
        self.history.insert(i, a)

    def _withdraw_riichi(self, s: int, now: float):
        """Game rule: a riichi that stands is paid before anyone draws again. The seat discards once more and its
        1000 points were never paid: the tile only looked sideways."""
        self._riichi_seats.discard(s)
        if self._sideways[s] is not None:
            self._not_riichi.add((s, self._sideways[s][0]))
        self.state.riichi[s] = False
        for a in self.actions:
            if a["type"] == "discard" and a["seat"] == s:
                a["riichi"] = False
        for log in (self.actions, self.history):
            i = next((i for i in range(len(log) - 1, -1, -1) if log[i]["type"] == "riichi" and log[i]["seat"] == s), None)
            if i is not None:
                del log[i]
        self._event(now, "fix", s, [], f"{SEAT_NAMES[s]} 立直撤回（沒有支付 1000 點）")

    def _see_riichi(self, snap: TableSnapshot, now: float) -> bool:
        """Evidence mode, on a frame that adds up: a seat's last discard lies sideways on this frame and did on the
        one before too, the tile being the same -> its riichi. (All false ones of 7 recordings looked sideways only on
        the frame they landed on.) The 1000 points paid say it as well, see declare_riichi."""
        new = False
        for s in range(4):
            pond, i = snap.ponds[s], snap.riichi_tile[s]
            key = None if i is None or i != len(pond) - 1 else (i, pond[i].tid)
            seen, self._sideways[s] = self._sideways[s], key
            if key is None or key != seen or s in self._riichi_seats or (s, i) in self._not_riichi or self._open_hand(s):
                continue
            a = next((a for a in reversed(self.actions) if a["type"] == "discard" and a["seat"] == s), None)
            if a is not None and a["tile"] == key[1] and _sig(self.state.ponds[s]) == _sig(pond):
                a["riichi"] = True
                new |= self.declare_riichi(s, now, "pond")
        return new

    def _open_hand(self, s: int) -> bool:
        """Rule: a hand with a chi / pon / open kan cannot riichi."""
        return any(len(g) == 3 for g in self.state.melds[s]) or \
            any(a["type"] == "call" and a["seat"] == s and a.get("kind") != "暗槓" for a in self.actions)

    def observe_offer(self, buttons, snap: TableSnapshot) -> None:
        """The game offers 吃 / 碰 / 槓 only on a tile that fits my hand. If the discard in the log does not, it was
        misread (live 20261228 19:43: 6索 read as 9索 inside the glow around a new discard): its slot takes the kind
        that fits, the one read there before if there are several."""
        a = next((a for a in reversed(self.actions) if a["type"] != "riichi"), None)
        want = {"吃", "碰", "槓"} & set(buttons)
        if not want or a is None or a["type"] != "discard" or a["seat"] == 0 or self.state.my_turn:
            return
        s, mine = a["seat"], Counter(t.tid for t in self.state.hand)
        for k in range(4):                               # the offer is about this discard, not one still to be logged
            if len(snap.ponds[k]) != len((self._stable_sig.get(f"pond{k}") or ((),))[0]):
                return
        seq = self._stable_sig[f"pond{s}"][0]
        if not seq or seq[-1] != a["tile"] or len(self._slots[s]) != len(seq):
            return

        def fits(t):
            near = [t + d for d in (-2, -1, 1, 2)]
            have = [n for n in near if t < 27 and 0 <= n < 27 and n // 9 == t // 9 and mine[n]]
            chi = s == 3 and any({x, y} <= set(have) for x, y in ((t - 2, t - 1), (t - 1, t + 1), (t + 1, t + 2)))
            return ("碰" not in want or mine[t] >= 2) and ("槓" not in want or mine[t] >= 3) and ("吃" not in want or chi)
        if fits(a["tile"]):
            return
        seen = self._slots[s][-1]
        ok = [t for t in range(34) if fits(t)]
        read = [t for t in ok if t in seen]
        best = max(read, key=seen.get) if read else ok[0] if len(ok) == 1 else None
        if best is not None:
            self._slots[s][-1] = {best: 1e6}             # settled: the next frame corrects the log (_settle_pond)

    def declare_riichi(self, s: int, now: float, source: str) -> bool:
        """Log a riichi once per seat and kyoku. source: "pond" (sideways discard) or "score"
        (the seat paid 1000 into the riichi sticks). Returns True if it was new."""
        if source == "score":
            self._paid.add(s)
        if s in self._riichi_seats or self._open_hand(s):
            return False
        self._riichi_seats.add(s)
        self.state.riichi[s] = True
        self._event(now, "riichi", s, [], f"{SEAT_NAMES[s]} 立直")
        self._act({"t": now, "type": "riichi", "seat": s, "source": source})
        self.state.version += 1
        return True

    def _act(self, a: dict):
        self.actions.append(a)
        self.history.append(a)

    def _event(self, now, kind, seat, tiles, text):
        ev = GameEvent(now, kind, seat, tiles, text)
        self.events.append(ev)
        self.event_log.append(ev)
        if len(self.events) > self.max_events:
            del self.events[: len(self.events) - self.max_events]
        return ev

    def reset(self):
        history, event_log, dumps = self.history, self.event_log, self.debug_dumps   # the session log survives a manual reset
        self.__init__(self.stable_frames, self.max_events)
        self.history, self.event_log, self.debug_dumps = history, event_log, dumps
