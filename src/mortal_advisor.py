"""
mortal_advisor.py
Mortal-S42 (third_party/Mortal-S42, Mortal v4 network, Apache-2.0 weights) as a table_app advisor.

Mortal is stateful: it reads the whole kyoku as an mjai event stream. The App sees the table, not a
log, so on every own turn the stream is rebuilt from the tracker's action log of this kyoku
(TableState.actions: discards, calls, riichi, in order) plus the current hand, dora and GameContext:

  * opponents: hands and draws hidden ('?'), like any mjai bot sees them;
  * me: the opening 13 tiles are never seen, so every own discard is replayed as "drew it, cut it"
    (tsumogiri); the opening hand is then the current concealed hand + the tiles my calls consumed
    + the tile cut right after each chi / pon. Only my own tedashi flags are lost.

Relative seats (0 = me, 1 = 下家 ...) are used as mjai seats; libriichi takes the dealer from `oya`.
Four-player only (the model was not trained for 3P). The bot runs in a worker process, so the
detect loop never waits on it (Python work in a thread would hold the GIL and stall it).
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import List, Optional

from .advisors import Advice, GameContext, Suggestion
from .mjai_codec import tile_to_mjai, mjai_to_tile
from .table_tracker import TableState

PROJECT_ROOT = Path(__file__).resolve().parents[1]
S42_DIR = PROJECT_ROOT / "third_party" / "Mortal-S42"
MORTAL_ONNX = S42_DIR / "weights" / "mortal.onnx"
WIND = "ESWN"
# Mortal v4 action space (46): 0-33 discard by kind, 34-36 discard red 5m/5p/5s, 37 riichi,
# 38-40 chi (low / mid / high), 41 pon, 42 kan, 43 agari, 44 ryukyoku, 45 pass
AKA_ACTION = {34: 4, 35: 13, 36: 22}
ACTION_TEXT = {37: "立直", 38: "吃", 39: "吃", 40: "吃", 41: "碰", 42: "槓", 43: "和了", 44: "九種九牌", 45: "跳過"}


def _p(tid: int, aka: bool = False) -> str:
    return tile_to_mjai(tid, aka)


def mjai_to_tid(pai: str) -> int:
    return mjai_to_tile(pai)[0]


def build_events(actions: List[dict], hand, drawn, dora, ctx: GameContext,
                 use_draws: bool = True) -> Optional[List[dict]]:
    """Tracker actions of this kyoku + my concealed tiles -> mjai events (seat 0 = me), or None when
    the pieces don't add up to a legal kyoku (e.g. a missed tile).

    My own discards use the draw the tracker saw that turn (`drawn` in the action), so the rebuilt
    opening hand stays the same all kyoku long and the worker can feed only the new events. If those
    draws don't add up (a misread draw), every own discard is replayed as "drew it, cut it" instead."""
    if not dora:
        return None
    if use_draws:
        out = _build(actions, hand, drawn, dora, ctx, True)
        return out if out is not None else _build(actions, hand, drawn, dora, ctx, False)
    return _build(actions, hand, drawn, dora, ctx, False)


def _build(actions: List[dict], hand, drawn, dora, ctx: GameContext, use_draws: bool) -> Optional[List[dict]]:
    from collections import Counter
    body: List[dict] = []
    need_draw = [True] * 4                   # the seat's next discard follows a draw (not a chi / pon)
    extra: List[int] = []                    # tiles my opening hand must have held
    minus: List[int] = []                    # my draws still in my hand (not part of the opening hand)
    last_dahai = None                        # (seat, tid)
    # a hand with an open set cannot riichi (rule): such a riichi is a misread, and libriichi aborts on it
    riichi_done = {a["seat"] for a in actions if a.get("type") == "call" and a.get("kind") != "暗槓"}
    riichi_next = set()                      # the riichi was logged just before its own discard
    n_dora = 1

    def draw(s, tid):
        body.append({"type": "tsumo", "actor": s, "pai": _p(tid) if s == 0 else "?"})

    def next_dora():
        nonlocal n_dora
        if n_dora < len(dora):
            body.append({"type": "dora", "dora_marker": _p(dora[n_dora].tid, getattr(dora[n_dora], "aka", False))})
            n_dora += 1

    for k, a in enumerate(actions):
        typ, s = a.get("type"), a.get("seat")
        if typ == "discard":
            tid = a["tile"]
            if need_draw[s]:
                d = a.get("drawn") if s == 0 and use_draws else None
                if d is None or d == tid:
                    draw(s, tid)
                    tg = True if s == 0 else bool(a.get("tsumogiri"))
                else:                                  # tedashi: the drew d stays, tid left the hand
                    draw(s, d)
                    tg = False
                    extra.append(tid)
                    minus.append(d)
            else:
                tg = False
                if s == 0:
                    extra.append(tid)
            reach = s not in riichi_done and (a.get("riichi") or s in riichi_next)
            if reach:
                body.append({"type": "reach", "actor": s})
            body.append({"type": "dahai", "actor": s, "pai": _p(tid), "tsumogiri": tg})
            if reach:
                body.append({"type": "reach_accepted", "actor": s})
                riichi_done.add(s)
            need_draw[s] = True
            last_dahai = (s, tid)
        elif typ == "riichi" and s not in riichi_done:
            # seen from the score / sticks only: the riichi tile was this seat's last discard, unless it is this
            # seat's turn (上家 discarded last): then the 1000 points were read before the tile that is about to
            # lie down (live 20261228 19:38: the win after it had no answer)
            if last_dahai is not None and last_dahai[0] == (s + 3) % 4:
                then = next((b["seat"] for b in actions[k + 1:] if b.get("type") == "discard"), s)
                if then == s:
                    riichi_next.add(s)
                    continue
            for i in range(len(body) - 1, -1, -1):
                if body[i]["type"] == "dahai" and body[i]["actor"] == s:
                    body.insert(i + 1, {"type": "reach_accepted", "actor": s})
                    body.insert(i, {"type": "reach", "actor": s})
                    riichi_done.add(s)
                    break
        elif typ == "call":
            kind, g = a.get("kind"), list(a.get("tiles") or [])
            if kind in ("吃", "碰", "槓"):
                if last_dahai is None or last_dahai[1] not in g or                         (a.get("from") is not None and a["from"] != last_dahai[0]):
                    # the called discard was never logged (taken before it held still): put it back,
                    # from the logged source or, for a chi, the caller's kamicha. All meld tiles are
                    # visible anyway, so which one was called hardly matters for my decisions.
                    src = a.get("from") if a.get("from") is not None else (s + 3) % 4
                    if src == s:
                        return None
                    t = g[0]
                    draw(src, t)
                    body.append({"type": "dahai", "actor": src, "pai": _p(t), "tsumogiri": False})
                    need_draw[src] = True
                    last_dahai = (src, t)
                src = a.get("from") if a.get("from") is not None else last_dahai[0]
                called = last_dahai[1]
                consumed = list(g)
                consumed.remove(called)
                mtype = {"吃": "chi", "碰": "pon", "槓": "daiminkan"}[kind]
                body.append({"type": mtype, "actor": s, "target": src, "pai": _p(called),
                             "consumed": [_p(t) for t in consumed]})
                if s == 0:
                    extra += consumed
                need_draw[s] = kind == "槓"           # after a kan: rinshan draw
                if kind == "槓":
                    next_dora()
            elif kind in ("暗槓", "加槓"):
                k = g[0]
                if need_draw[s]:
                    draw(s, k)
                if kind == "暗槓":
                    body.append({"type": "ankan", "actor": s, "consumed": [_p(k)] * 4})
                    if s == 0:
                        extra += [k] * 3
                else:
                    body.append({"type": "kakan", "actor": s, "pai": _p(k), "consumed": [_p(k)] * 3})
                need_draw[s] = True
                next_dora()
            else:                                      # 拔北: three-player only
                return None
    hand = list(hand)
    if drawn is None and need_draw[0] and len(hand) + len(extra) - len(minus) == 14:
        drawn = hand.pop()                     # the drawn tile was not seen apart: it is the rightmost one
    if drawn is not None:
        body.append({"type": "tsumo", "actor": 0, "pai": _p(drawn.tid, getattr(drawn, "aka", False))})
    pool = Counter(t.tid for t in hand) + Counter(extra)
    pool.subtract(Counter(minus))
    if any(v < 0 for v in pool.values()) or sum(pool.values()) != 13:
        return None
    tehai = []
    for t in hand:                                   # keep the red fives seen in hand
        if pool[t.tid] > 0:
            tehai.append(_p(t.tid, getattr(t, "aka", False)))
            pool[t.tid] -= 1
    tehai += [_p(t) for t, n in pool.items() for _ in range(n)]
    _mark_own_aka(body, tehai, hand, drawn)
    scores = [int(x) if x is not None else 25000 for x in (list(ctx.scores) + [25000] * 4)[:4]]
    start = {"type": "start_kyoku", "bakaze": WIND[ctx.round_wind % 4],
             "dora_marker": _p(dora[0].tid, getattr(dora[0], "aka", False)),
             "kyoku": max(1, min(4, int(ctx.kyoku or 1))), "honba": int(ctx.honba or 0),
             "kyotaku": int(ctx.kyotaku or 0), "oya": int(ctx.dealer_seat) % 4, "scores": scores,
             "tehais": [tehai] + [["?"] * 13 for _ in range(3)]}
    _drop_impossible(body, tehai, dora)
    return [{"type": "start_game", "names": ["me", "shimo", "toimen", "kami"]}, start] + body


def _mark_own_aka(body: List[dict], tehai: List[str], hand, drawn) -> None:
    """My past draws are logged by kind only, so a red five drawn earlier and still held would reach
    Mortal as a plain five (and it would then advise cutting a "plain" five I do not have). For each
    red five in my hand now, mark the draw it came from: my latest draw of that kind that was not cut
    straight away, else a copy in the opening hand."""
    now = list(hand) + ([drawn] if drawn is not None else [])
    for k in {_p(t.tid) for t in now if getattr(t, "aka", False)}:
        if k + "r" in tehai or any(e["type"] == "tsumo" and e["actor"] == 0 and e["pai"] == k + "r" for e in body):
            continue
        for i in range(len(body) - 1, -1, -1):
            e = body[i]
            if e["type"] == "tsumo" and e["actor"] == 0 and e["pai"] == k:
                nxt = body[i + 1] if i + 1 < len(body) else None
                if nxt is not None and nxt["type"] == "dahai" and nxt["actor"] == 0 and nxt["pai"] == k                         and nxt.get("tsumogiri"):
                    continue                         # this copy was cut at once: not the red one
                e["pai"] = k + "r"
                break
        else:
            if k in tehai:
                tehai[tehai.index(k)] = k + "r"


def _kind(pai: str) -> str:
    return pai[:2] if len(pai) == 3 and pai.endswith("r") else pai


def _drop_impossible(body: List[dict], tehai: List[str], dora) -> None:
    """A kind can be seen at most 4 times. More means a misread opponent discard (libriichi panics on
    such a stream), so drop that discard with its draw: losing one pond tile beats losing the advice."""
    from collections import Counter
    for _ in range(4):
        seen = Counter(_kind(p) for p in tehai)
        seen.update(_kind(_p(d.tid)) for d in dora)
        for e in body:
            t, a = e["type"], e.get("actor")
            if t == "tsumo" and a == 0 or t == "dahai" and a != 0:
                seen[_kind(e["pai"])] += 1
            elif t in ("chi", "pon", "daiminkan", "ankan") and a != 0:
                seen.update(_kind(c) for c in e["consumed"])
            elif t == "kakan" and a != 0:
                seen[_kind(e["pai"])] += 1
        over = {k for k, n in seen.items() if n > 4 and k != "?"}
        if not over:
            return
        for i, e in enumerate(body[:-1]):              # never the last event (the one to answer)
            nxt = body[i + 1]
            if e["type"] == "dahai" and e["actor"] != 0 and _kind(e["pai"]) in over                     and nxt["type"] not in ("chi", "pon", "daiminkan", "reach_accepted"):
                lo = i - 1 if i > 0 and body[i - 1]["type"] == "tsumo" and body[i - 1]["actor"] == e["actor"] else i
                del body[lo:i + 1]
                break
        else:
            return


# ── worker process ───────────────────────────────────────────────────────────
_ENGINE = None


class OnnxEngine:
    """The engine object libriichi calls back into (see Mortal's engine.py), on ONNX Runtime."""
    engine_type = "mortal"
    is_oracle = False
    version = 4
    enable_quick_eval = False
    enable_rule_based_agari_guard = True
    name = "S42.8k"

    def __init__(self, path):
        from .infer import session
        self.s = session(path, 4)

    def react_batch(self, obs, masks, invisible_obs):
        import numpy as np
        masks = np.stack(masks)
        q = self.s.run(None, {"obs": np.stack(obs).astype(np.float32), "mask": masks})[0]
        return q.argmax(-1).tolist(), q.tolist(), masks.tolist(), [True] * len(q)


def _die_with_parent():
    """The app was closed or killed: do not stay behind (a pool worker would wait for work forever)."""
    import multiprocessing
    import os
    import threading
    parent = multiprocessing.parent_process()
    if parent is not None:
        threading.Thread(target=lambda: (parent.join(), os._exit(0)), daemon=True).start()


def _worker_init(device: str):
    global _ENGINE
    _die_with_parent()
    if MORTAL_ONNX.exists():
        sys.path.insert(0, str(S42_DIR / "runtime" / "mortal"))   # libriichi
        _ENGINE = OnnxEngine(MORTAL_ONNX)
        return
    sys.path.insert(0, str(S42_DIR))
    from inference import load_engine                       # third_party/Mortal-S42/inference.py
    try:
        _ENGINE = load_engine(device)
    except Exception:
        _ENGINE = load_engine("cpu")


def _ranked(meta: dict) -> List[tuple]:
    """meta -> [(action, q)] for every legal action, best first."""
    bits, qs = int(meta.get("mask_bits", 0)), meta.get("q_values") or []
    acts = [i for i in range(46) if bits >> i & 1]
    return sorted(zip(acts, qs), key=lambda x: -x[1])


def _norm(x):
    """Event comparison key: red-five marks, consumed order and tsumogiri flags (filled in seconds
    later for opponents) do not force a replay from the start."""
    if isinstance(x, dict):
        return tuple(sorted((k, _norm(v)) for k, v in x.items() if k != "tsumogiri"))
    if isinstance(x, list):
        items = [_norm(v) for v in x]
        return tuple(sorted(items, key=repr)) if all(isinstance(v, str) for v in items) else tuple(items)
    if isinstance(x, str) and len(x) == 3 and x.endswith("r"):
        return x[:2]
    return x


def _key(e: dict):
    """Feed key: my own tiles keep their red-five mark (a red five seen late must reach Mortal, or it
    keeps answering for a plain one); opponents' marks are ignored (see _norm)."""
    if e.get("type") == "start_kyoku":
        return ("start_kyoku", _norm({k: v for k, v in e.items() if k != "tehais"}), tuple(sorted(e["tehais"][0])))
    if e.get("actor") == 0 and e.get("type") in ("tsumo", "dahai"):
        return (e["type"], e.get("pai"))
    return _norm(e)


class _Feeder:
    """A Mortal bot that has seen `fed`; a request whose events extend `fed` costs only the new events
    (one network call per decision point) instead of a replay of the whole kyoku (~0.6 s late on GPU)."""

    def __init__(self):
        self.bot, self.fed, self.resp, self.dirty = None, [], [], True

    def run(self, events: List[dict]) -> Optional[dict]:
        from libriichi.mjai import Bot
        keys = [_key(e) for e in events]
        n = len(self.fed)
        if not self.dirty and self.bot is not None and n >= len(keys) and keys == self.fed[:len(keys)]:
            return self.resp[len(keys) - 1] if keys else None     # asked about an earlier point again
        if self.dirty or self.bot is None or n > len(keys) or keys[:n] != self.fed:
            self.bot, self.fed, self.resp, self.dirty, n = Bot(_ENGINE, 0), [], [], False, 0
        try:
            for ev, k in zip(events[n:], keys[n:]):
                raw = self.bot.react(json.dumps(ev))
                self.fed.append(k)
                self.resp.append(None if raw is None else json.loads(raw))
        except BaseException as e:            # libriichi panics (pyo3 PanicException is no Exception)
            self.dirty = True
            raise RuntimeError(f"libriichi: {str(e)[:60]}（{ev.get('type')}）") from None
        return self.resp[-1] if self.resp else None

    def probe(self, events: List[dict], extra: dict) -> Optional[dict]:
        """Answer to a hypothetical next event (my riichi / my call); the bot is rebuilt next time."""
        self.run(events)
        self.dirty = True
        try:
            raw = self.bot.react(json.dumps(extra))
        except BaseException:
            return None
        return None if raw is None else json.loads(raw)


_MAIN = _Feeder()          # only ever sees the real game
_SPEC = _Feeder()          # used for "what if" probes


def decide(events: List[dict]) -> Optional[dict]:
    """Answer to the last event (+ the discard that goes with a riichi), with every legal action's
    Q-value. Incremental: see _Feeder."""
    r = _MAIN.run(events)
    if r is None:
        return None
    meta = r.get("meta") or {}
    out = {"type": r["type"], "pai": r.get("pai"), "consumed": r.get("consumed"),
           "ranked": _ranked(meta), "furiten": bool(meta.get("at_furiten")), "shanten": meta.get("shanten")}
    if r["type"] == "reach":                                  # which tile to cut with the riichi
        f = _SPEC.probe(events, {"type": "reach", "actor": 0})
        if f:
            out["followup"] = {"type": f["type"], "pai": f.get("pai"), "ranked": _ranked(f.get("meta") or {})}
    return out


def _call_event(act: int, target: dict, hand_pai: List[str], best: dict) -> Optional[dict]:
    """mjai chi / pon event for Mortal action `act` against the opponent's dahai `target`."""
    pai = target["pai"]
    kind = pai.rstrip("r")
    if act == 41:
        need = [kind, kind]
        typ = "pon"
    else:
        n, suit = int(kind[0]), kind[1]
        off = {38: (1, 2), 39: (-1, 1), 40: (-2, -1)}[act]
        need = [f"{n + d}{suit}" for d in off]
        typ = "chi"
    if best.get("type") == typ and best.get("consumed") and \
            sorted(c.rstrip("r") for c in best["consumed"]) == sorted(need):
        consumed = list(best["consumed"])               # Mortal's own pick (which red five to keep)
    else:
        pool, consumed = list(hand_pai), []
        for k in need:                                  # plain tile first, the red five only if needed
            pick = k if k in pool else (k + "r" if k + "r" in pool else None)
            if pick is None:
                return None
            pool.remove(pick)
            consumed.append(pick)
    return {"type": typ, "actor": 0, "target": target["actor"], "pai": pai, "consumed": consumed}


def decide_call(events: List[dict], hand_pai: List[str]) -> Optional[dict]:
    """Answer to an opponent's discard, plus the discard Mortal would make right after its chi / pon
    (on screen before the call is even made; once the call is real the main bot answers in ms)."""
    out = decide(events)
    if out is None or events[-1].get("type") != "dahai":
        return out
    follow = {}
    best = out["ranked"][0][0] if out["ranked"] else None
    if best in (38, 39, 40, 41):                    # the discard right after Mortal's own call
        ev = _call_event(best, events[-1], hand_pai, out)
        r = _SPEC.probe(events, ev) if ev else None
        if r and r["type"] == "dahai":
            follow[best] = r["pai"]
    out["followups"] = follow
    return out


def os_abort():
    """For the tests: the worker dies the way libriichi makes it die."""
    import os
    os.abort()


def _warm() -> bool:
    return _ENGINE is not None


# ── advisor ──────────────────────────────────────────────────────────────────
class MortalAdvisor:
    name = "Mortal"

    def __init__(self, device: str = "cuda", enabled: bool = True):
        self.available = False
        self.status = "未載入"
        self._pool = None
        if not enabled:
            self.status = "停用"
            return
        if not (S42_DIR / "runtime" / "mortal").exists() or not list((S42_DIR / "runtime" / "mortal").glob("libriichi*")):
            self.status = "缺 third_party/Mortal-S42（或尚未 build_runtime.py）"
            return
        try:
            self._device = device
            self._start()
            self.available = True
            self.status = "Mortal-S42（四麻）"
        except Exception as e:
            self.status = f"載入失敗：{e}"
            self.close()

    def _start(self):
        self._pool = ProcessPoolExecutor(max_workers=1, initializer=_worker_init, initargs=(self._device,))
        if not self._pool.submit(_warm).result(timeout=120):
            raise RuntimeError("engine not loaded")

    def _ask(self, fn, *args):
        """One question to the worker. libriichi can abort its whole process on a stream it finds illegal; the pool is
        unusable from then on (live 20261228: no advice for a game and a half), so a new worker is started."""
        try:
            return self._pool.submit(fn, *args).result(timeout=10)
        except BrokenProcessPool:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._start()
            raise RuntimeError("AI 重新啟動") from None

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None

    def advise(self, state: TableState, ctx: GameContext) -> Optional[Advice]:
        if not self.available or kyoku_over(state.actions) or impossible_hand(state):
            return None
        sets = sum(1 for g in state.melds[0] if len(g) >= 2)          # my chi / pon / kan (not kita)
        n = len(state.hand_tids()) + 3 * sets
        if not state.my_turn:
            # 13 tiles while waiting; fewer = a transition frame (win cut-in, end screen), not a decision
            return self._advise_call(state, ctx) if n == 13 else None
        if ctx.n_players != 4:
            return Advice(self.name, [], "只支援四麻", 0.0, state.version)
        if n == 11 and state.drawn is None and call_target(state.actions) is not None:
            return self._pending_call(state)       # right after my chi / pon, the meld not confirmed yet
        if n != 14:                    # anything else is a transition frame (e.g. the hand laid open on a win)
            return None
        t0 = time.perf_counter()
        events = build_events(state.actions, state.hand, state.drawn, state.dora, ctx)
        if events is None:
            return Advice(self.name, [], "牌譜重建失敗（漏看了牌？）", 0.0, state.version)
        try:
            d = self._ask(decide, events)
        except Exception as e:
            return Advice(self.name, [], f"錯誤：{str(e).splitlines()[0][:80]}", 0.0, state.version)
        if d is None:
            return None
        ms = (time.perf_counter() - t0) * 1000
        summary = ""
        disc = d
        furiten = "（振聽）" if d.get("furiten") else ""
        if d["type"] == "reach":
            summary = "建議：立直"
            disc = d.get("followup") or d
        elif d["type"] == "ryukyoku":
            summary = "建議：九種九牌"
        elif d["type"] == "hora":
            summary = "建議：自摸和了"
        elif d["type"] in ("ankan", "kakan"):
            summary = "建議：槓"
        sugg, best = [], None
        for act, q in disc["ranked"]:
            tid = AKA_ACTION.get(act, act) if act < 37 else None
            if best is None:
                best = q
            if tid is None:
                if act in ACTION_TEXT and act != 45 and not summary:
                    summary = f"可{ACTION_TEXT[act]}（Q {q - best:+.2f}）"
                continue
            aka = act in AKA_ACTION          # red and plain five are separate actions: keep both
            if any(x.tid == tid and x.aka == aka for x in sugg):
                continue
            sugg.append(Suggestion(int(tid), float(q), "最佳" if q == best else f"{q - best:+.2f}", aka=aka))
        return Advice(self.name, sugg, summary + furiten, ms, state.version)

    def _pending_call(self, state: TableState) -> Advice:
        """I just called: the hand already shrank but the new set is still being confirmed. Show the
        discard Mortal worked out with its call advice instead of failing the rebuild."""
        call = getattr(self, "_last_call", None)
        if call and call["options"] and call["options"][0][3] is not None:
            text, _, _, nxt = call["options"][0]
            return Advice(self.name, [Suggestion(int(nxt), 0.0, "最佳", aka=call["next_aka"][0])],
                          f"{text}之後打這張（副露確認中）", 0.0, state.version)
        return Advice(self.name, [], "副露確認中…", 0.0, state.version)

    def _advise_call(self, state: TableState, ctx: GameContext) -> Optional[Advice]:
        """An opponent just discarded (or added a kan): chi / pon / kan / ron, or pass."""
        tgt = call_target(state.actions)
        if tgt is None or len(state.hand_tids()) % 3 != 1 or ctx.n_players != 4:
            return None
        t0 = time.perf_counter()
        events = build_events(state.actions, state.hand, None, state.dora, ctx)
        if events is None:                   # say so (and log it): a silent gap looks like "no call possible"
            return Advice(self.name, [], "牌譜重建失敗，無法判斷能否鳴牌（漏看了牌？）", 0.0, state.version)
        while events and events[-1]["type"] in ("reach_accepted", "dora"):
            events.pop()                     # the decision belongs to the discard / kakan itself
        hand_pai = [_p(t.tid, getattr(t, "aka", False)) for t in state.hand]
        try:
            d = self._ask(decide_call, events, hand_pai)
        except Exception as e:
            return Advice(self.name, [], f"錯誤：{str(e).splitlines()[0][:80]}", 0.0, state.version)
        if d is None:                        # nothing legal to answer with
            return None
        ms = (time.perf_counter() - t0) * 1000
        call = call_options(tgt, d["ranked"], d.get("followups") or {})
        self._last_call = call
        tag = "（振聽）" if d.get("furiten") else ""
        return Advice(self.name, [], f"建議：{call['best']}{tag}", ms, state.version, call=call)


def impossible_hand(state: TableState) -> bool:
    """More than 4 of a kind among my tiles cannot be a real hand: on a 流局 my noten hand is turned face
    down and an orange-back skin reads as 白 x10 (20261210_205329 28:12) -- a transition, not a decision."""
    from collections import Counter
    mine = state.hand_tids() + [t.tid for g in state.melds[0] if len(g) >= 2 for t in g]
    return any(n > 4 for n in Counter(mine).values())


def kyoku_over(actions: List[dict]) -> bool:
    """The kyoku's log already ended (win / draw screen, score result): the frames until the next deal
    is confirmed mix the new hand with the old melds and log -- no decision (20261209_210318 17:31).
    "draw" is also my tile draw (it carries the tile); the 流局 / 九種九牌 ones do not."""
    if not actions:
        return False
    a = actions[-1]
    return a["type"] in ("win", "result") or (a["type"] == "draw" and "tile" not in a)


def call_target(actions: List[dict]) -> Optional[dict]:
    """The opponent action I may answer right now: their discard (chi / pon / kan / ron) or their
    added kan (chankan). None once anything else happened after it."""
    for a in reversed(actions):
        if a.get("type") == "riichi":        # logged after the riichi discard itself
            continue
        if a.get("seat") == 0:
            return None
        if a.get("type") == "discard" or (a.get("type") == "call" and a.get("kind") == "加槓"):
            return a
        return None
    return None


def call_options(tgt: dict, ranked: List[tuple], followups: Optional[dict] = None) -> dict:
    """Mortal's ranked legal answers -> readable options with the meld tiles."""
    c = tgt["tile"] if tgt.get("type") == "discard" else (tgt.get("tiles") or [0])[0]
    opts, aka, best = [], [], None
    for act, q in ranked:
        if best is None:
            best = q
        if act == 38:
            text, tiles = "吃", [c, c + 1, c + 2]
        elif act == 39:
            text, tiles = "吃", [c - 1, c, c + 1]
        elif act == 40:
            text, tiles = "吃", [c - 2, c - 1, c]
        elif act == 41:
            text, tiles = "碰", [c] * 3
        elif act == 42:
            text, tiles = "槓", [c] * 4
        elif act == 43:
            text, tiles = "榮和", [c]
        elif act == 45:
            text, tiles = "跳過", []
        else:
            continue
        nxt = (followups or {}).get(act)
        opts.append((text, tiles, float(q - best), mjai_to_tid(nxt) if nxt else None))
        aka.append(bool(nxt) and nxt.endswith("r"))   # the discard after the call is the red five
    return {"seat": tgt.get("seat"), "tile": c, "best": opts[0][0] if opts else "跳過", "options": opts,
            "next_aka": aka}
