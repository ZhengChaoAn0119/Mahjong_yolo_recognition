from __future__ import annotations

import ctypes
import ctypes.wintypes
import json
import sys
import threading
import time
import traceback
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

from .hand_tile import find_hand_tile
from .table_parser import AKA_INK, FIVES, MODEL_TO_TILE, Tile, red_ink
from .table_tracker import PHASE_TABLE, tile_label
from .user_dir import settings_dir

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(__file__).resolve().parent / "autoplay_assets"
OUT_DIR = ROOT / "runs" / "autoplay"

# y1, y2, x1, x2: the action button row above the hand
BTN_BAND = (430, 540, 250, 1050)
# template score: shown >= 0.75, absent <= 0.49 (99 recorded samples)
BTN_MIN = 0.7
# the room name under the score box ("金之間 · 四人南")
ROOM_BOX = (95, 150, 0, 220)
# 之間 on ranked tables >= 0.96, lobby / other screens <= 0.44
RANKED_MIN = 0.8
# 友人場 in friend rooms >= 0.73, ranked rooms <= 0.56 (596 frames of 10 recordings)
FRIEND_MIN = 0.65
RANKED_REFUSED = "自動打牌：段位場不可使用，已關閉（只限友人房對電腦）"
# Optional file, ignored by git and not shipped; installed: %APPDATA%/<app id>/dev_settings.json. These hold without it, and for a name it leaves out or
# gives anything but true / false:
#   record      record every game to recordings/ (src/game_recorder.py)
#   play_again  after a game press 確認 ... 再來一場
#   room_guard  auto-play in friend rooms only; always on in the packaged app, whatever the file says
DEV_FILE = settings_dir() / "dev_settings.json"
DEV_DEFAULTS = {"record": False, "play_again": False, "room_guard": True}

# When to click is decided by what the frame shows (see ready_to_act), never by how long it has been shown.
# The times below are only limits after which a step counts as failed.
VERIFY_S = 3.0                         # a click must change the table within this time
# a call / win button (or the tile to cut, mid-animation) may show up
BUTTON_WAIT_S = 2.5
# this late; only then is it a bundle
# my turn this long with nothing to click -> bundle
STUCK_S = 8.0
MOVE_TOL = 6                           # px: a cursor move this large is the user's
# the user's cursor must be still this long before a click
USER_IDLE_S = 0.4
# ... unless a decision has waited this long for it: then take over
TAKEOVER_S = 3.0
# after a click the cursor rests here (table centre): a hovered hand
PARK = (564, 300)
# tile is raised by the game and would disturb the hand reading
LIFT_PX = 12                           # a hand tile under the cursor rises ~28 px
LIFT_WAIT_S = 2.0                      # limit only: click anyway if the rise is never seen
GLIDE_S = 0.15                         # cursor travel time to a target

CALL_BUTTON = {"吃": "吃", "碰": "碰", "槓": "槓", "榮和": "和", "跳過": "跳過"}
TURN_BUTTON = {"建議：立直": "立直", "建議：自摸和了": "自摸", "建議：槓": "槓", "建議：九種九牌": "流局"}
# the tsumo button may read 和 like the ron one
BUTTON_ALIASES = {"自摸": ("自摸", "和")}
# px between button centres in the row (碰 433 / 槓 596 / 跳過 765)
BTN_STEP = 167
BTN_HALF = 42                          # half a template's width


def _read(p: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


_TEMPLATES: Optional[dict] = None


def templates() -> dict:
    global _TEMPLATES
    if _TEMPLATES is None:
        _TEMPLATES = {p.stem[4:]: _read(p) for p in ASSETS.glob("btn_*.png")}
        _TEMPLATES["__ranked__"] = _read(ASSETS / "room_ranked.png")
        _TEMPLATES["__friend__"] = _read(ASSETS / "room_friend.png")
        for name in ("title", "again", "ok", "dialog"):
            _TEMPLATES[f"__end_{name}__"] = _read(ASSETS / f"end_{name}.png")
    return _TEMPLATES


# ── screen reading (pure) ─────────────────────────────────────────────────────
def find_buttons(frame: np.ndarray) -> dict:
    """Action buttons on screen -> {name: (cx, cy, score)} in frame pixels."""
    y1, y2, x1, x2 = BTN_BAND
    band = frame[y1:y2, x1:x2]
    out = {}
    for name, t in templates().items():
        if name.startswith("__"):
            continue
        res = cv2.matchTemplate(band, t, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(res)
        if score >= BTN_MIN:
            out[name] = (x1 + x + t.shape[1] / 2, y1 +
                         y + t.shape[0] / 2, float(score))
    return out


def offered(frame: np.ndarray) -> bool:
    """Are there buttons at all? 跳過 is always the last one, in its place (1 ms; find_buttons takes 30)."""
    y1, y2, _, _ = BTN_BAND
    return float(cv2.matchTemplate(frame[y1:y2, 660:860], templates()["跳過"], cv2.TM_CCOEFF_NORMED).max()) >= BTN_MIN


def unknown_slot(buttons: dict) -> Optional[Tuple[float, float]]:
    """The first button slot left of 跳過 that no known button fills: where an unnamed button sits."""
    if "跳過" not in buttons:
        return None
    sx, sy, _ = buttons["跳過"]
    for k in (1, 2, 3):
        x = sx - k * BTN_STEP
        if x - BTN_HALF < BTN_BAND[2]:
            return None
        if all(abs(x - b[0]) > BTN_STEP / 3 for n, b in buttons.items() if n != "跳過"):
            return x, sy
    return None


# After the last hand: a row of screens under the title 終局, each with 確認; the last one of a ranked game also has
# 再來一場, and both appear in the same frame. Measured on 38 recordings: title >= 0.96 on all of them, <= 0.68
# elsewhere; 再來一場 >= 0.95 / <= 0.37.
END_TITLE_BOX = (25, 85, 480, 640)
END_BTN_BAND = (545, 615, 780, 1100)
AGAIN, OK = "再來一場", "確認"
END_COLOUR = {AGAIN: (858, (100, 100, 80), (125, 255, 255)), OK: (1023, (15, 80, 150), (35, 255, 255))}   # x, HSV
END_BLANK = (700, 600)                                   # nothing to press here: skips a reward that waits for a click


def _band_match(frame: np.ndarray, box: tuple, name: str) -> Tuple[float, float, float]:
    y1, y2, x1, x2 = box
    t = templates()[name]
    _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(frame[y1:y2, x1:x2], t, cv2.TM_CCOEFF_NORMED))
    return float(score), x1 + x + t.shape[1] / 2, y1 + y + t.shape[0] / 2


def end_screen(frame: np.ndarray) -> bool:
    return _band_match(frame, END_TITLE_BOX, "__end_title__")[0] >= 0.85


def end_button_shown(frame: np.ndarray, name: str) -> bool:
    """By its colour, so also while the cursor lies on it or it is pressed (the text match drops then)."""
    x, lo, hi = END_COLOUR[name]
    hsv = cv2.cvtColor(frame[566:594, x - 55:x + 55], cv2.COLOR_BGR2HSV)
    return float((cv2.inRange(hsv, lo, hi) > 0).mean()) > 0.4


def end_button(frame: np.ndarray) -> Optional[Tuple[str, float, float]]:
    """The button to press on an end screen: 再來一場 where there is one, else 確認."""
    score, x, y = _band_match(frame, END_BTN_BAND, "__end_again__")
    if score >= 0.85:
        return AGAIN, x, y
    score, x, y = _band_match(frame, END_BTN_BAND, "__end_ok__")
    if score >= 0.75 and not end_button_shown(frame, AGAIN):       # 確認 beside 再來一場 would leave to the lobby
        return OK, x, y
    return None


# 再來一場 asks once more: 「要再進行一場 … 的匹配對局嗎？」 確認 / 取消. Its title: 1.0, elsewhere <= 0.25.
DIALOG_BOX = (115, 175, 480, 650)
DIALOG_OK = (458, 464)


def again_dialog(frame: np.ndarray) -> bool:
    x, y = DIALOG_OK
    hsv = cv2.cvtColor(frame[y - 14:y + 14, x - 55:x + 55], cv2.COLOR_BGR2HSV)
    gold = float((cv2.inRange(hsv, *END_COLOUR[OK][1:]) > 0).mean())
    return gold > 0.4 and _band_match(frame, DIALOG_BOX, "__end_dialog__")[0] >= 0.85


def _room_score(frame: np.ndarray, name: str) -> float:
    y1, y2, x1, x2 = ROOM_BOX
    return float(cv2.matchTemplate(frame[y1:y2, x1:x2], templates()[name], cv2.TM_CCOEFF_NORMED).max())


def dev_setting(name: str, path: Optional[Path] = None) -> bool:
    """A switch of the settings file, else its default."""
    default = DEV_DEFAULTS[name]
    if name == "room_guard" and getattr(sys, "frozen", False):
        return default
    try:
        value = json.loads((path or DEV_FILE).read_text(encoding="utf-8-sig")).get(name)
    except (OSError, ValueError, AttributeError):
        return default
    return value if isinstance(value, bool) else default


def room_guard(path: Optional[Path] = None) -> bool:
    """Is auto-play limited to friend rooms? Yes, unless the developer's file says false in so many words."""
    return dev_setting("room_guard", path)


def ranked_room(frame: np.ndarray) -> bool:
    return _room_score(frame, "__ranked__") >= RANKED_MIN


def friend_room(frame: np.ndarray) -> bool:
    """The room label reads 友人場. With the room guard on, auto-play clicks only on frames that show it: a ranked room, a tournament
    or a covered label all fail the same way (no click). It cannot tell CPU opponents from people."""
    return not ranked_room(frame) and _room_score(frame, "__friend__") >= FRIEND_MIN


def ready_to_act(r) -> bool:
    """Does this very frame show the table the decision was made for? During an animation the hand on screen
    is not the confirmed one (a tile is flying, sliding in or covered), so nothing is clicked."""
    if r.snap is None or r.state is None:
        return False
    def tiles(x):
        return sorted(t.tid for t in list(x.hand) + ([x.drawn] if x.drawn is not None else []))
    return tiles(r.snap) == tiles(r.state)


def hand_sorted(r) -> bool:
    """My first turn as the dealer: the tiles are still flying to their places, a click would hit another tile
    (live 20261228 19:28: meant 西, hit 赤5筒). In place = in the game's order. 理 (auto sort) off: no order to wait for."""
    if r.state.ponds[0] or r.state.melds[0]:
        return True
    lamp = cv2.cvtColor(r.frame[308:336, 12:36], cv2.COLOR_BGR2HSV)
    if cv2.inRange(lamp, (40, 100, 100), (80, 255, 255)).mean() / 255 < 0.2:
        return True
    ids = [t.tid for t in sorted(r.snap.hand, key=lambda t: t.cx)]
    if r.snap.drawn is None:
        ids = ids[:-1]
    return ids == sorted(ids)


def dealer_opening(r) -> bool:
    """Nothing has been discarded or called yet: the dealer's first discard, right after the deal."""
    return r.state is not None and not any(r.state.ponds) and not any(r.state.melds)


def tile_lifted(r, x: float) -> bool:
    """The game raises the hand tile under the cursor (at x): it is taking input."""
    if r.snap is None or len(r.snap.hand) < 3:
        return False
    t = min(list(r.snap.hand) + ([r.snap.drawn] if r.snap.drawn is not None else []), key=lambda t: abs(t.cx - x))
    row = float(np.median([x.xyxy[1] for x in r.snap.hand]))
    return row - t.xyxy[1] > LIFT_PX


def at_table(r) -> bool:
    return r.frame is not None and r.scene in ("", "play") and r.phase == PHASE_TABLE


# ── what to do (pure) ─────────────────────────────────────────────────────────
@dataclass
class Plan:
    key: tuple                                   # one decision: acted on once
    kind: str                                    # turn / call
    text: str                                    # readable, for the log
    # ("button", name) / ("tile", tid, aka)
    steps: List[tuple] = field(default_factory=list)
    # a pass / win whose button never shows (within BUTTON_WAIT_S):
    optional: bool = False
    # nothing to click, no bundle
    # my tiles (kinds, sorted) of the chi / pon to make, for the game's 請選擇要吃的牌 panel
    choose: tuple = ()


CHOICE_BAND = (400, 505)                 # the panel's tiles: above my hand (it starts at 540), below my pond


def call_choices(r) -> List[Tuple[tuple, int, float, float]]:
    """The groups on the panel the game opens when a call can be made in several ways:
    [(kinds sorted, red fives, x, y)], left to right. Empty when no panel is open."""
    lo, hi = CHOICE_BAND
    ts = sorted((Tile(int(MODEL_TO_TILE[c]), float(s), tuple(map(float, b))) for c, s, b in r.dets
                 if c < len(MODEL_TO_TILE) and b[1] >= lo and b[3] <= hi and b[3] - b[1] > 60), key=lambda t: t.cx)
    groups: List[list] = []
    for t in ts:
        if groups and t.cx - groups[-1][-1].cx < 1.15 * t.w:       # tiles of one group touch
            groups[-1].append(t)
        else:
            groups.append([t])
    if len(groups) < 2 or min(map(len, groups)) < 2:               # one way only is no panel
        return []
    # each tile by itself: the one red five may be offered in several groups
    red = {id(t) for t in ts if t.tid in FIVES and red_ink(r.frame, t.xyxy) >= AKA_INK[t.tid]}
    return [(tuple(sorted(t.tid for t in g)), sum(id(t) in red for t in g), sum(t.cx for t in g) / len(g),
             sum(t.cy for t in g) / len(g)) for g in groups]


def decision_key(st, adv, n_actions: int) -> Optional[tuple]:
    """One decision: the action-log length tells two turns with the same hand apart (live 20261218_224905 02:36:
    after 4 tsumogiri the same hand drew 4萬 again, and the decision counted as done already -> no click).
    n_actions comes from the tracker (Result.n_actions): TableState.actions is empty outside the advisors."""
    if st is None:
        return None
    hand = tuple(t.tid for t in st.hand)
    drawn = st.drawn.tid if st.drawn is not None else None
    if adv is not None and adv.call:
        return ("call", n_actions, adv.call.get("seat"), adv.call.get("tile"))
    return ("turn", n_actions, hand, drawn)


def plan(r, advisor: str = "Mortal") -> Tuple[Optional[Plan], str]:
    """-> (plan, reason when None). Only fresh advice (made for the state on screen now) is acted on."""
    st = r.state
    if st is None or r.phase != PHASE_TABLE or (r.scene and r.scene != "play"):
        return None, "not_playing"
    if getattr(r, "sanma", False):                       # no model plays three-player mahjong
        return None, "sanma"
    adv = r.advice.get(advisor)
    if adv is None:
        return None, "no_advice"
    if adv.state_version != st.version:
        return None, "stale_advice"
    if "失敗" in adv.summary or "錯誤" in adv.summary:
        return None, "advice_failed"
    key = decision_key(st, adv, r.n_actions)
    if adv.call:
        opts = adv.call.get("options") or []
        if not opts:
            return None, "no_options"
        text = opts[0][0]
        mine = list(opts[0][1])
        if text in ("吃", "碰"):
            mine.remove(adv.call["tile"])
        # a pass, or a win the game's 自動和了 takes by itself, needs no button
        p = Plan(key, "call", f"{text} {tile_label(adv.call['tile'])}", [("button", CALL_BUTTON.get(text, text))],
                 optional=text in ("跳過", "榮和"), choose=tuple(sorted(mine)) if text in ("吃", "碰") else ())
        return p, ""
    sg = adv.suggestions[0] if adv.suggestions else None
    for prefix, btn in TURN_BUTTON.items():
        if adv.summary.startswith(prefix):
            steps = [("button", btn)]
            if btn == "立直" and sg is not None:
                steps.append(("tile", sg.tid, sg.aka))
                return Plan(key, "turn", f"立直 打 {tile_label(sg.tid)}", steps), ""
            return Plan(key, "turn", btn, steps, optional=btn == "自摸"), ""
    if st.riichi[0]:
        # the game cuts the drawn tile by itself
        return None, "riichi_auto"
    if sg is None or not st.my_turn:
        return None, "nothing_to_do"
    return Plan(key, "turn", f"打 {'赤' if sg.aka else ''}{tile_label(sg.tid)}", [("tile", sg.tid, sg.aka)]), ""


def effect_seen(p: Plan, r, buttons: dict) -> bool:
    """Did the table move on from the decision this plan answered?"""
    st = r.state
    if st is None:
        return False
    if p.steps[-1][0] == "tile":
        # only my own discard ends my turn: another seat's discard logged late also changes the count, and the hand
        # was then decided and clicked a second time (live 20261229 18:31:06: 6筒, then 2筒)
        return not st.my_turn
    if r.n_actions != p.key[1]:
        return True
    if p.kind == "call":
        return not buttons                               # answered: the buttons are gone
    return not st.my_turn


# ── input ─────────────────────────────────────────────────────────────────────
class WinMouse:
    """Clicks at screen coordinates (the process is DPI-aware through mss, like the captured rect)."""

    def __init__(self):
        self.u = ctypes.windll.user32

    def pos(self) -> Tuple[int, int]:
        p = ctypes.wintypes.POINT()
        self.u.GetCursorPos(ctypes.byref(p))
        return p.x, p.y

    def foreground(self) -> int:
        return int(self.u.GetForegroundWindow() or 0)

    def focus(self, hwnd: int) -> bool:
        if self.foreground() != hwnd:
            self.u.SetForegroundWindow(hwnd)
            time.sleep(0.1)
        return self.foreground() == hwnd

    def covered(self, x: int, y: int, hwnd: int) -> bool:
        """Another window (this app's own, say) lies over the point: a click would not reach the game."""
        top = self.u.WindowFromPoint(ctypes.wintypes.POINT(int(x), int(y)))
        return int(self.u.GetAncestor(top, 2) or 0) != int(self.u.GetAncestor(hwnd, 2) or 0)     # GA_ROOT

    def move(self, x: int, y: int):
        self.u.SetCursorPos(int(x), int(y))

    def glide(self, x: int, y: int, secs: float = GLIDE_S):
        x0, y0 = self.pos()
        n = 8
        for i in range(1, n + 1):
            f = i / n
            f = f * f * (3 - 2 * f)                     # ease in / out
            self.u.SetCursorPos(int(x0 + (x - x0) * f), int(y0 + (y - y0) * f))
            time.sleep(secs / n)

    def click(self, x: int, y: int):
        self.glide(x, y)
        time.sleep(0.05)
        self.u.mouse_event(0x0002, 0, 0, 0, 0)          # left down
        time.sleep(0.05)
        self.u.mouse_event(0x0004, 0, 0, 0, 0)          # left up


# ── the player ────────────────────────────────────────────────────────────────
class AutoPlayer(threading.Thread):
    """Polls pipe.latest() and clicks Mortal's answer. on_status(text) reports state changes to the UI."""

    def __init__(self, pipe, on_status: Callable[[str], None] = print, mouse=None, out_dir: Path = OUT_DIR,
                 debug: bool = True, guard: Optional[bool] = None):
        super().__init__(daemon=True, name="AutoPlayer")
        self.pipe, self._ui_status = pipe, on_status
        self.mouse = mouse or WinMouse()
        self.enabled = False
        # room guard: on = friend rooms only; off = any table. No UI switch on purpose, see room_guard()
        self.guard = room_guard() if guard is None else guard
        self.again = dev_setting("play_again")   # developer: after a game press 確認 ... 再來一場
        self.next_game = False                           # 再來一場 was pressed, no table yet
        self._played = False                             # auto-play clicked in this game: only then its end is ours
        self._end_tries = 0
        self._end_since: Optional[float] = None
        self.debug = debug                               # keep screenshots / logs of what went wrong (developer)
        # a friend room was seen since F6 (only for the status text: every click checks its own frame)
        self._room_ok = False
        self.status = "自動打牌：關（F6）"
        self._stop = threading.Event()
        self._out_root = out_dir
        self.out: Optional[Path] = None
        # decision keys acted on / given up
        self._done: set = set()
        self._first: dict = {}                           # key -> first time it was seen
        self._tries: Counter = Counter()
        self._bundled: set = set()
        # cursor as last seen / last put by us
        self._seen: Optional[Tuple[int, int]] = None
        # the user moved the mouse: no click before this
        self._user_until = 0.0
        # (plan key, since) held back for the user
        self._held: Optional[Tuple[tuple, float]] = None
        self._covered = False                            # a window lay over the point to click
        self._takeover = False
        self._turn_since: Optional[Tuple[tuple, float]] = None
        self._buttons_since: Optional[Tuple[int, float]] = None
        self._button_tries = 0                           # clicks on the buttons of _buttons_since
        self.stats: Counter = Counter()
        self.log: List[dict] = []

    def on_status(self, text: str):
        """Every status change also goes to runs/autoplay/events.log (why it paused / stopped is otherwise only
        a toast: live 20261218_225923 stopped 2 s after a click and nothing told why)."""
        self._trace("status", text=text)
        if not self.debug:
            self._ui_status(text)
            return
        try:
            self._out_root.mkdir(parents=True, exist_ok=True)
            with open(self._out_root / "events.log", "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {text}\n")
        except OSError:
            pass
        self._ui_status(text)

    def record_to(self, out: Optional[Path]):
        """Keep clicks and pictures of what went wrong in this folder (src/game_recorder.py); None ends it."""
        self._write_summary()
        if out is not None:
            self.stats, self.log = Counter(), []
        self.out = out

    def _trace(self, kind: str, **more):
        out = self.out
        if out is None:
            return
        t = time.time()
        row = {"t": round(t, 3), "time": time.strftime("%H:%M:%S", time.localtime(t)), "kind": kind, **more}
        try:
            with open(out / "clicks.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        except OSError:                                  # a record must never stop the player
            pass

    # ── control ──
    def toggle(self):
        if self.enabled:
            self._set(False, "自動打牌：關（F6）")
            return
        r = self.pipe.latest()
        # off the table: the room is checked on reaching one
        self._room_ok = at_table(r) and (not self.guard or friend_room(r.frame))
        if self.guard and at_table(r) and ranked_room(r.frame):
            self.on_status(RANKED_REFUSED)
            return
        if self.debug and self.out is None:
            self.out = self._out_root / time.strftime("%Y%m%d_%H%M%S")
            self.out.mkdir(parents=True, exist_ok=True)
        self._seen = None
        if not self.guard:
            self.on_status("段位場防護已關閉（dev_settings.json），段位場也會自動打牌")
        self._set(True, "自動打牌：開（F6 關閉；移動滑鼠時暫緩點擊）" if self._room_ok
                  else "自動打牌：開，等待進入牌桌（F6 關閉）")
        hwnd = getattr(self.pipe.capture, "_hwnd", None)
        if hwnd and self.pipe.game_rect:                 # right after the user's own click it is allowed
            self.mouse.focus(hwnd)

    def _set(self, on: bool, text: str):
        self.enabled = on
        self.status = text
        if not on:
            self.next_game = False
            self._write_summary()
        self.on_status(text)

    def stop(self):
        self._stop.set()
        self._write_summary()

    # ── loop ──
    def run(self):
        while not self._stop.is_set():
            try:
                if self.enabled:
                    self._watch_user()
                    self._tick()
            except Exception as e:                       # never let a bug click on: stop and report
                self._trace("error", trace=traceback.format_exc())
                self._set(False, f"自動打牌錯誤，已停止：{type(e).__name__}: {e}")
            self._stop.wait(0.05)

    def _watch_user(self):
        """A cursor that moved since we last saw / put it is the user's: hold clicks until it rests."""
        p = self.mouse.pos()
        if self._seen is not None and (abs(p[0] - self._seen[0]) > MOVE_TOL or abs(p[1] - self._seen[1]) > MOVE_TOL):
            self._user_until = time.time() + USER_IDLE_S
        self._seen = p

    def user_busy(self) -> bool:
        return time.time() < self._user_until

    def _tick(self):
        r = self.pipe.latest()
        if r.frame is None:                              # no capture yet: find_buttons needs a frame
            return
        if self.again and self._played and end_screen(r.frame):
            self._after_game(r)
            return
        if self.again and self.next_game and again_dialog(r.frame):      # only the one our own 再來一場 opened
            if self._press("再來一場的確認", *DIALOG_OK, again_dialog):
                self.on_status("自動打牌：配對中，等待下一桌")
            return
        if not at_table(r):
            return
        self.next_game, self._end_tries, self._end_since = False, 0, None
        # every frame, not once per F6: the next table may be another room
        if self.guard and ranked_room(r.frame):
            self._room_ok = False
            self._set(False, RANKED_REFUSED)
            return
        if self.guard and not friend_room(r.frame):      # not shown to be a friend room: hands off
            return
        if not self._room_ok:
            self._room_ok = True
            self.on_status("自動打牌：偵測到牌桌，開始執行")
        now = time.time()
        p, why = plan(r)
        self._watch(r, p, why, now)
        self._takeover = False
        # user first: wait for the mouse to rest ...
        if p is not None and self.user_busy():
            if self._held is None or self._held[0] != p.key:
                self._held = (p.key, now)
            if now - self._held[1] < TAKEOVER_S:
                return
            self._takeover = True                        # ... but not past the game's patience
            self.on_status("自動打牌：接手滑鼠（等太久）")
        if p is None:
            self._unanswered(r, now)
            return
        self._buttons_since = None
        if p.choose and self._choose(p, r):
            return
        if p.key in self._done:
            return
        first = self._first.setdefault(p.key, now)
        if not ready_to_act(r):
            return
        if p.steps[-1][0] == "tile" and not hand_sorted(r):
            return
        buttons = find_buttons(r.frame)
        # None: go; "": wait quietly; else wait, then bundle
        missing = None
        if p.steps[0][0] == "button" and self._button(buttons, p.steps[0][1]) is None:
            # an optional one still waits: the button slides in after the advice (live 20261218_225539 東2局:
            # 榮和 marked done before its button showed, then the button was passed as unanswered)
            missing = "" if p.optional else "no_button"
        elif p.steps[0][0] == "tile" and find_hand_tile(r.snap, p.steps[0][1], p.steps[0][2]) is None:
            # still sliding in: wait like for a button
            missing = "tile_not_found"
        if missing is not None:
            if now - first >= BUTTON_WAIT_S:
                slot = unknown_slot(
                    buttons) if p.steps[0][0] == "button" else None
                if slot is not None:                     # a button is shown that no template names
                    name = p.steps[0][1]
                    if ("unknown", p.key) not in self._bundled:
                        self._bundled.add(("unknown", p.key))
                        self._bundle(f"unknown_button_{name}", r, p, buttons, extra={
                                     "button_x": round(slot[0])})
                    if name == "自摸" and len(p.steps) == 1:
                        # 自摸 + 跳過 only: the other slot is the win
                        self._execute(p, r, at=slot)
                        return
                elif missing and ("missing", p.key) not in self._bundled:
                    self._bundled.add(("missing", p.key))
                    self._bundle(missing, r, p, buttons)
                # not given up: it is still clicked if it shows up before the table moves on
            return
        self._execute(p, r)

    def _watch(self, r, p, why: str, now: float):
        """My turn with nothing clicked for STUCK_S -> bundle once (the 'stuck' reports)."""
        st = r.state
        if st is None or r.phase != PHASE_TABLE or not st.my_turn or st.riichi[0]:
            self._turn_since = None
            return
        key = decision_key(st, None, r.n_actions)
        if self._turn_since is None or self._turn_since[0] != key:
            self._turn_since = (key, now)
            return
        if now - self._turn_since[1] >= STUCK_S and ("stuck", key) not in self._bundled:
            self._bundled.add(("stuck", key))
            self._bundle(f"stuck_{why or 'unclicked'}",
                         r, p, find_buttons(r.frame))

    def _unanswered(self, r, now: float):
        """The game offers buttons but Mortal has no answer for them (e.g. a call the App's log did not see
        coming): keep a bundle and pass, so the game does not wait for its timer. A win offered is taken."""
        buttons = find_buttons(r.frame)
        if "跳過" not in buttons or r.state is None:
            self._buttons_since = None
            return
        n = r.n_actions
        if self._buttons_since is None or self._buttons_since[0] != n:
            self._buttons_since, self._button_tries = (n, now), 0
            return
        name = next((b for b in ("和", "自摸") if b in buttons), "跳過")
        # after riichi a win is always taken: nothing to wait for. Otherwise Mortal may still answer (it can decline)
        sure = name != "跳過" and r.state.riichi[0]
        if (not sure and now - self._buttons_since[1] < BUTTON_WAIT_S) or self._button_tries >= 2:
            return
        if self._button_tries == 0 and ("unanswered", self._buttons_since) not in self._bundled:
            self._bundled.add(("unanswered", self._buttons_since))
            self._bundle("buttons_unanswered", r, None, buttons)
        x, y, _ = buttons[name]
        if self._click(x, y, f"{name}（沒有答案）"):
            self._button_tries += 1
            t0 = time.time()                             # the cursor stays until the game took it, see _execute
            while time.time() - t0 < VERIFY_S and not self._stop.is_set():
                cur = self.pipe.latest()
                if cur.frame is not None and not find_buttons(cur.frame):
                    self._trace("taken", what=name, after=round(time.time() - t0, 2))
                    break
                time.sleep(0.03)
            else:
                self._trace("no_effect", what=name)
            self._park()
            self.stats[("win" if name != "跳過" else "pass") +
                       ":unanswered"] += 1

    @staticmethod
    def _button(buttons: dict, name: str):
        for n in BUTTON_ALIASES.get(name, (name,)):
            if n in buttons:
                return buttons[n]
        return None

    def _screen(self, x: float, y: float) -> Tuple[int, int]:
        gx, gy, gw, gh = self.pipe.game_rect
        return int(gx + x * gw / 1128), int(gy + y * gh / 634)

    def _click(self, x: float, y: float, what: str = "", live: Optional[Callable[[], bool]] = None) -> bool:
        """`live`: hover first and click only once this holds (the game shows that it takes input)."""
        hwnd = getattr(self.pipe.capture, "_hwnd", None)
        if not self.pipe.game_rect or not hwnd:
            return False
        # Windows may refuse to bring the game forward (the user just clicked the app's own window, another process).
        # No matter: covered() below makes sure the click lands on the game, and the click itself activates it.
        self.mouse.focus(hwnd)
        self._watch_user()
        if self.user_busy() and not self._takeover:
            return False
        sx, sy = self._screen(x, y)
        if self.mouse.covered(sx, sy, hwnd):
            if not self._covered:
                self._covered = True
                self.on_status("自動打牌：有視窗擋住要點的位置，移開後繼續")
            return False
        if self._covered:
            self._covered = False
            self.on_status("自動打牌：繼續")
        if live is not None:
            self.mouse.glide(sx, sy)
            self._seen = (sx, sy)
            t0 = time.time()
            while not live() and time.time() - t0 < LIFT_WAIT_S and not self._stop.is_set():
                self._watch_user()
                if self.user_busy() and not self._takeover:
                    return False
                time.sleep(0.03)
            self._trace("live", what=what, after=round(time.time() - t0, 2))
        self._trace("click", x=round(x), y=round(y), what=what, takeover=self._takeover)
        self.mouse.click(sx, sy)
        self._seen = (sx, sy)
        return True

    def _park(self):
        if self.pipe.game_rect:
            px, py = self._screen(*PARK)
            self.mouse.move(px, py)
            self._seen = (px, py)

    def _after_button(self, name: str):
        """The first frame on which the button just clicked is gone: the game took it, the next step may follow.
        A step that never goes through ends in the caller's own checks (after VERIFY_S)."""
        t0 = time.time()
        while True:
            cur = self.pipe.latest()
            if cur.frame is not None and self._button(find_buttons(cur.frame), name) is None and ready_to_act(cur):
                return cur
            if time.time() - t0 >= VERIFY_S or self._stop.is_set():
                return cur
            time.sleep(0.02)

    def _choose(self, p: Plan, r) -> bool:
        """The panel 請選擇要吃的牌 is open: click the tiles Mortal calls with (the red five where both would do,
        as Mortal counts on). The cursor stays there until the panel is gone. False when no panel is open."""
        ways = call_choices(r)
        if not ways:
            return False
        hit = max((w for w in ways if w[0] == p.choose), key=lambda w: w[1], default=None)
        if hit is None:
            if ("choice", p.key) not in self._bundled:
                self._bundled.add(("choice", p.key))
                self._bundle("choice_not_found", r, p, {}, extra={"offered": ways})
            return True
        if not self._click(hit[2], hit[3], f"選擇吃碰 {p.text}"):
            return True
        t0 = time.time()
        while call_choices(self.pipe.latest()) and time.time() - t0 < VERIFY_S and not self._stop.is_set():
            time.sleep(0.03)
        self._park()
        return True

    def _after_game(self, r):
        """On the end screens: 確認 until 再來一場 shows, then that."""
        b = end_button(r.frame)
        now = time.time()
        if b is None:
            if self._end_since is None:
                self._end_since = now
            # a reward may wait for a click anywhere; on an animation the same click does no harm
            elif now - self._end_since >= BUTTON_WAIT_S and not any(end_button_shown(r.frame, n) for n in (AGAIN, OK)) \
                    and self._click(*END_BLANK, "終局：空白處"):
                self._end_since = None
                self._park()
            return
        self._end_since = None
        name, x, y = b
        if not self._press(name, x, y, lambda f: end_button_shown(f, name)):
            return
        if name == AGAIN:
            self._played, self.next_game = False, True
            self.on_status("自動打牌：再來一場，等待下一桌")

    def _press(self, name: str, x: float, y: float, shown: Callable[[np.ndarray], bool]) -> bool:
        """Click a button after the game; the cursor stays until it is gone. Given up after three tries."""
        if self._end_tries >= 3 or not self._click(x, y, f"終局：{name}"):
            return False
        t0, gone = time.time(), False
        while not gone and time.time() - t0 < VERIFY_S and not self._stop.is_set():
            time.sleep(0.03)
            cur = self.pipe.latest()
            gone = cur.frame is not None and not shown(cur.frame)
        self._park()
        if not gone:
            self._end_tries += 1
            self._trace("no_effect", what=name)
            if self._end_tries == 3:
                self._bundle("end_button", self.pipe.latest(), None, {})
            return False
        self._end_tries = 0
        self._trace("taken", what=name, after=round(time.time() - t0, 2))
        return True

    def _execute(self, p: Plan, r, at: Optional[Tuple[float, float]] = None):
        self._tries[p.key] += 1
        clicked = []
        for i, step in enumerate(p.steps):
            cur = self._after_button(p.steps[i - 1][1]) if i else r
            if step[0] == "button":
                b = at if (i == 0 and at is not None) else self._button(
                    find_buttons(cur.frame), step[1])
                if b is None:
                    self._bundle("button_gone", cur, p,
                                 find_buttons(cur.frame))
                    self._done.add(p.key)
                    return
                x, y = b[0], b[1]
            else:
                t = find_hand_tile(cur.snap, step[1], step[2])
                if t is None:
                    self._bundle("tile_not_found", cur, p,
                                 find_buttons(cur.frame))
                    self._done.add(p.key)
                    return
                x, y = (t.xyxy[0] + t.xyxy[2]) / 2, (t.xyxy[1] + t.xyxy[3]) / 2
            # right after the deal the game ignores clicks for a moment although the hand and the timer are shown
            # (live 20261228-29: 8 dealer openings lost their first click; the tile rose only after it)
            live = None
            if step[0] == "tile" and dealer_opening(cur):
                live = lambda x=x: tile_lifted(self.pipe.latest(), x)
            if not self._click(x, y, f"{p.text}：{step[1] if step[0] == 'button' else tile_label(step[1])}", live):
                return
            self._played = True
            clicked.append((step, round(x), round(y)))
        # A button takes the click where the cursor is when the game handles the release: moved away at once, the click
        # is lost (live 2026-12-27: every 跳過, both tries). So the cursor stays until the buttons are gone, or the tile
        # has left my hand (live 2026-12-28: 2 of 102 discards were lost).
        parked = moved_on = False
        n_before = self._hand_count(cur) if p.steps[-1][0] == "tile" else 0
        t0 = time.time()
        while time.time() - t0 < VERIFY_S and not self._stop.is_set():
            cur = self.pipe.latest()
            moved_on = effect_seen(p, cur, find_buttons(cur.frame) if cur.frame is not None else {})
            if moved_on:
                break
            if n_before and not parked and 0 < self._hand_count(cur) < n_before:
                self._park()
                parked = True
            time.sleep(0.03)
        if not parked:
            self._park()
        if moved_on:
            self._done.add(p.key)
            self.stats[f"{p.kind}:{p.text.split()[0]}"] += 1
            self.log.append({"t": time.time(), "plan": p.text, "clicks": clicked, "try": self._tries[p.key]})
            self._trace("taken", what=p.text, after=round(time.time() - t0, 2))
            return
        self._trace("no_effect", what=p.text)
        if self._tries[p.key] >= 2:                      # retried once already
            self._bundle("no_effect", self.pipe.latest(), p,
                         find_buttons(self.pipe.latest().frame), clicked)
            self._done.add(p.key)

    @staticmethod
    def _hand_count(r) -> int:
        return 0 if r.snap is None else len(r.snap.hand) + (r.snap.drawn is not None)

    # ── feedback ──
    def _bundle(self, reason: str, r, p: Optional[Plan], buttons: dict, clicked=None, extra: Optional[dict] = None):
        self.stats["bundle:" + reason] += 1
        out = self.out
        if out is None:
            return
        n = sum(v for k, v in self.stats.items() if k.startswith("bundle:"))
        stem = out / f"{n:03d}_{reason}"
        if r.frame is not None:
            cv2.imencode(".png", r.frame)[1].tofile(
                str(stem.with_suffix(".png")))
        st = r.state
        adv = r.advice.get("Mortal")
        info = {
            "t": time.time(), "reason": reason, "phase": r.phase, "scene": r.scene,
            "plan": None if p is None else {"text": p.text, "kind": p.kind, "steps": p.steps},
            "clicked": clicked, "buttons": {k: [round(v[0]), round(v[1]), round(v[2], 2)] for k, v in buttons.items()},
            "hand": [t.name for t in st.hand] if st else None,
            "drawn": st.drawn.name if st and st.drawn is not None else None,
            "melds": [[t.name for t in g] for g in st.melds[0]] if st else None,
            "version": st.version if st else None,
            "last_actions": (st.actions[-12:] if st else None),
            "advice": None if adv is None else {"summary": adv.summary, "state_version": adv.state_version,
                                                "best": [(tile_label(s.tid), s.aka) for s in adv.suggestions[:3]],
                                                "call": adv.call},
            "snap_hand": [t.name for t in r.snap.hand] if r.snap else None,
            "snap_drawn": r.snap.drawn.name if r.snap and r.snap.drawn is not None else None,
            **(extra or {}),
        }
        stem.with_suffix(".json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str),
                                             encoding="utf-8")
        self._trace("picture", file=stem.name + ".png")
        if self.debug:
            self.on_status(f"自動打牌：已存除錯資料 {stem.name}")

    def _write_summary(self):
        if self.out is None:
            return
        (self.out / "summary.json").write_text(json.dumps(
            {"stats": dict(self.stats), "actions": self.log}, ensure_ascii=False, indent=1, default=str),
            encoding="utf-8")
