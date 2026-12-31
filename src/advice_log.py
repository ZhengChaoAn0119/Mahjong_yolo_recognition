"""Per-decision advice log: one JSON line for every decision the advisor was asked about (my turn, or an
opponent's discard I could call), with the table state it saw and what it answered -- or why it gave no
answer. Written live by TablePipeline (logs/advice/<stamp>.jsonl, flushed per line so a crash keeps it).

Record fields:
  t          wall time (the same clock as the recording's _times.txt and the tracker's actions)
  version    tracker state version
  kind       "turn" (my turn) or "call" (answer to an opponent discard / added kan)
  status     ok / fail (rebuild failed or advisor error) / none (my turn, 14 tiles, but no answer) /
             transition (my turn but not 14 tiles: win screen, hand laid open) / pending (after my call)
  summary    the advisor's summary text
  hand, drawn, melds   my tiles as labels (赤 prefix for red fives)
  n          hand + 3 x sets (14 = my turn, 13 = waiting, 11 = call not confirmed yet)
  best       best discard (my turn), top: up to 3 (label, q-gap)
  call       {"seat", "tile", "summary", "options": [[text, discard after, q-gap]]} for call advice
  ms         advisor time
  actions    number of actions in this kyoku, last: the last few actions (for failures)
"""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import List, Optional

from .advisors import Advice
from .mortal_advisor import impossible_hand, kyoku_over
from .table_tracker import TableState, tile_label

LOG_DIR = Path(__file__).resolve().parents[1] / "logs/advice"
FAIL_MARKS = ("失敗", "錯誤")


def _lab(t) -> str:
    return ("赤" if getattr(t, "aka", False) else "") + tile_label(t.tid)


def _act_text(a: dict) -> str:
    s = f"{a['type']}"
    if a.get("seat") is not None:
        s += f" s{a['seat']}"
    if a.get("kind"):
        s += f" {a['kind']}"
    if a.get("tile") is not None:
        s += f" {tile_label(a['tile'])}"
    if a.get("tiles"):
        s += " " + "".join(tile_label(x) for x in a["tiles"])
    if a.get("from") is not None:
        s += f" from s{a['from']}"
    if a.get("tsumogiri") is not None:
        s += " 摸切" if a["tsumogiri"] else " 手切"
    return s


def status_of(adv: Optional[Advice], state: TableState) -> str:
    if adv is None:
        sets = sum(1 for g in state.melds[0] if len(g) >= 2)
        n = len(state.hand) + (state.drawn is not None) + 3 * sets
        return "none" if n == 14 and not kyoku_over(state.actions) and not impossible_hand(state) \
            else "transition"
    if any(m in adv.summary for m in FAIL_MARKS):
        return "fail"
    if not state.my_turn and adv.call is None:
        return "pending"
    return "ok"


def record(state: TableState, adv: Optional[Advice], t: Optional[float] = None) -> dict:
    sets = sum(1 for g in state.melds[0] if len(g) >= 2)
    r = {
        "t": round(time.time() if t is None else t, 3),
        "version": state.version,
        "source": adv.source if adv is not None else "",
        "kind": "turn" if state.my_turn else "call",
        "status": status_of(adv, state),
        "summary": adv.summary if adv is not None else "",
        "hand": [_lab(x) for x in state.hand],
        "drawn": _lab(state.drawn) if state.drawn is not None else None,
        "melds": ["".join(_lab(x) for x in g) for g in state.melds[0]],
        "n": len(state.hand) + (state.drawn is not None) + 3 * sets,
        "actions": len(state.actions),
    }
    if adv is not None:
        r["ms"] = round(adv.ms, 1)
        if adv.suggestions:
            r["best"] = ("赤" if adv.suggestions[0].aka else "") + tile_label(adv.suggestions[0].tid)
            r["top"] = [[("赤" if s.aka else "") + tile_label(s.tid), s.label] for s in adv.suggestions[:3]]
        if adv.call:
            c = adv.call
            r["call"] = {"seat": c.get("seat"), "tile": tile_label(c["tile"]) if c.get("tile") is not None else None,
                         "options": [[o[0], tile_label(o[3]) if len(o) > 3 and o[3] is not None else None,
                                      round(float(o[2]), 2)] for o in c.get("options", [])]}
    if r["status"] != "ok":
        r["last"] = [_act_text(a) for a in state.actions[-8:]]
    return r


def _same(a: dict, b: dict) -> bool:
    # "actions": the same hand and answer one go-around later is a new decision (20261218_212756 12:17: 白 drawn
    # twice in a row; the 2nd answer was dropped as a repeat, so the log could not show whether it was given)
    keys = ("kind", "status", "summary", "hand", "drawn", "melds", "best", "call", "actions")
    return all(a.get(k) == b.get(k) for k in keys)


class AdviceLog:
    """Keeps the session's records (for the recording's _log.json) and appends each to a JSONL file.
    A record equal to the previous one (same state and answer, only a newer version) is not repeated."""

    def __init__(self, path: Optional[Path] = None):
        # the packaged app keeps nothing of its users' games on disk
        if path is None and not getattr(sys, "frozen", False):
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            path = LOG_DIR / f"{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
        self.path = path
        self.keep = False                              # a recording is running: it takes the records at its end
        self.records: List[dict] = []
        self._lock = threading.Lock()
        self._f = None

    def add(self, state: TableState, adv: Optional[Advice], t: Optional[float] = None) -> Optional[dict]:
        r = record(state, adv, t)
        with self._lock:
            if self.records and _same(self.records[-1], r):
                return None
            self.records.append(r)
            if self.path is None:
                if not self.keep:
                    del self.records[:-1]              # only the last one, to tell a repeat
                return r
            try:
                if self._f is None:
                    self._f = open(self.path, "a", encoding="utf-8")
                self._f.write(json.dumps(r, ensure_ascii=False) + "\n")
                self._f.flush()
            except OSError as e:                   # logging must never stop the advisor
                print("advice log:", e)
        return r

    def since(self, t0: float) -> List[dict]:
        with self._lock:
            return [r for r in self.records if r["t"] >= t0]

    def close(self):
        with self._lock:
            if self._f is not None:
                self._f.close()
                self._f = None
