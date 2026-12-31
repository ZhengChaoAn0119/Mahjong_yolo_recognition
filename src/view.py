"""
view.py
What a user interface needs to show, as plain data: one dict per moment, no pixels, no widgets, no text to parse.
core_service.py sends it as JSON; any front end can draw it.
"""
from __future__ import annotations

from typing import Optional

from .autoplay import friend_room, plan, ranked_room
from .mjai_codec import tile_to_mjai
from .table_tracker import PHASE_TABLE

CALL_ACTION = {"吃": "chi", "碰": "pon", "槓": "kan", "榮和": "ron", "跳過": "pass"}
TURN_ACTION = {"建議：立直": "riichi", "建議：自摸和了": "tsumo", "建議：槓": "kan", "建議：九種九牌": "abort"}


def tile(tid: int, aka: bool = False) -> str:
    return tile_to_mjai(int(tid), bool(aka))


def _advice(r) -> Optional[object]:
    st = r.state
    fresh = [a for a in r.advice.values() if a is not None and st is not None and a.state_version == st.version]
    return fresh[0] if fresh else None


def pick(r) -> Optional[dict]:
    """The one answer for this moment, or None. action: discard riichi tsumo kan abort / chi pon kan ron pass"""
    st, adv = r.state, _advice(r)
    if adv is None or r.phase != PHASE_TABLE or r.sanma:          # no model plays three-player mahjong
        return None
    if adv.call:
        opts = adv.call.get("options") or []
        if not opts:
            return None
        text, tiles, _, nxt = opts[0]
        aka = (adv.call.get("next_aka") or [False])[0]
        return {"action": CALL_ACTION.get(text, text), "target": tile(adv.call["tile"]), "from": adv.call.get("seat"),
                "set": [tile(t) for t in tiles], "then": None if nxt is None else tile(nxt, aka), "alts": []}
    sg = adv.suggestions
    action = next((a for k, a in TURN_ACTION.items() if adv.summary.startswith(k)), None)
    if action is None and (not sg or not st.my_turn or st.riichi[0]):
        return None
    out = {"action": action or "discard", "tile": None, "alts": []}
    if sg and action in (None, "riichi"):
        d = st.drawn
        out["tile"] = tile(sg[0].tid, sg[0].aka)
        out["score"] = round(float(sg[0].score), 3)
        out["tsumogiri"] = d is not None and d.tid == sg[0].tid and bool(d.aka) == bool(sg[0].aka)
        out["alts"] = [{"tile": tile(s.tid, s.aka), "score": round(float(s.score), 3)} for s in sg[1:4]]
    return out


def room(r) -> str:
    """friend / ranked / unknown: which kind of table this is (autoplay.py enforces the room guard by itself)."""
    if r.frame is None or r.phase != PHASE_TABLE:
        return "unknown"
    return "ranked" if ranked_room(r.frame) else "friend" if friend_room(r.frame) else "unknown"


def view(r, auto=None, suggest: bool = True) -> dict:
    st = r.state
    playing = r.phase == PHASE_TABLE and st is not None
    problem = None
    adv = _advice(r)
    if playing and adv is not None and ("失敗" in adv.summary or "錯誤" in adv.summary):
        problem = "advice_failed"
    elif r.error and r.window_found:
        problem = "read_failed"
    return {
        "type": "view", "game": "found" if r.window_found else "missing", "playing": playing, "room": room(r),
        "sanma": bool(r.sanma), "riichi": bool(playing and st.riichi[0]),
        "my_turn": bool(playing and st.my_turn),
        "hand": [tile(t.tid, t.aka) for t in st.hand] if playing else [],
        "drawn": tile(st.drawn.tid, st.drawn.aka) if playing and st.drawn is not None else None,
        "pick": pick(r) if suggest else None, "problem": problem,
        "guard": bool(getattr(auto, "guard", True)),
        "suggest": suggest, "auto": bool(auto is not None and auto.enabled),
        "auto_next": bool(auto is not None and auto.enabled and plan(r)[0] is not None),
    }
