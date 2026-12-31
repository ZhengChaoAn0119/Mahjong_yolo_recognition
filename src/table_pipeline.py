"""
table_pipeline.py
Background pipeline: capture -> detect -> parse -> track -> advise.

    DetectLoop thread  : grabs the game window, runs the detector, parses the table,
                         feeds TableTracker; publishes the latest Result.
    Advisor thread     : whenever the stable state changes, runs every enabled advisor (Mortal-S42):
                         my discard on my turn, chi / pon / kan / ron right after an opponent's discard.

The UI only reads `pipeline.latest()` — it never blocks on the GPU.

Data collection: save_frame() writes the current frame as a grayscale canonical
PNG to dataset/full_table/images_raw/ (the same place training/full_table/capture.py
writes), so it can go straight into label.py. With auto_save_lowconf
on, frames containing a detection below `lowconf` are saved automatically
(rate-limited) — targeted data for the tiles the model is unsure about.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from .advice_log import AdviceLog
from .advisors import Advice, GameContext
from .autoplay import find_buttons, offered
from .table_parser import TableSnapshot, dora_face_down, mark_aka, parse
from .table_tracker import PHASE_TABLE, GameEvent, TableState, TableTracker
from .tile_codec import SANMA_MODEL_CIDS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKS_WEIGHTS = PROJECT_ROOT / "models/tile_backs/best.pt"   # tile backs -> hand lines
DEFAULT_ENGINE = PROJECT_ROOT / "models/full_table/best_640x1120.engine"
SCENE_SURE = 0.8                                          # a less certain scene reading keeps the last scene
DEFAULT_SCENE = PROJECT_ROOT / "models/scene/best.pt"    # scene classifier; optional
RAW_DIR = PROJECT_ROOT / "dataset/full_table/images_raw"
COLOR_DIR = PROJECT_ROOT / "dataset/full_table/images_color"   # same numbering, original colors (aka / UI text)
LABELED_DIRS = [PROJECT_ROOT / "dataset/full_table/images" / s for s in ("train", "val")]


@dataclass
class Result:
    frame: Optional[np.ndarray] = None       # canonical BGR 1128x634
    dets: list = field(default_factory=list)
    snap: Optional[TableSnapshot] = None
    state: Optional[TableState] = None       # stable state (shared object, read-only for the UI)
    events: List[GameEvent] = field(default_factory=list)
    advice: dict = field(default_factory=dict)   # advisor name -> Advice
    window_found: bool = False
    capture_ms: float = 0.0
    detect_ms: float = 0.0
    parse_ms: float = 0.0
    fps: float = 0.0
    frame_id: int = 0
    error: str = ""
    phase: str = ""
    sanma: bool = False
    scene: str = ""                          # scene classifier output ("" when not loaded)
    scene_ms: float = 0.0
    n_actions: int = 0                       # length of the tracker's action log (state.actions is filled only
                                             # in the advisors' snapshots): one decision vs. the next


class TablePipeline:
    def __init__(self, engine_path=DEFAULT_ENGINE, advisors=(), conf: float = 0.28,
                 max_fps: float = 30.0, stable_frames: int = 3, replay_dir=None, replay_hold: float = 1.5,
                 scene_ckpt=DEFAULT_SCENE):
        from .detector import load_detector
        from .screen_capture import ScreenCapture
        self.detector = load_detector(engine_path, conf=conf)
        self.engine_name = Path(engine_path).parent.name
        self.capture = ScreenCapture()
        self.info_reader = None
        try:                                    # on-screen game info (round, honba, deposits, scores, winds)
            from .table_info import TableInfoReader
            self.info_reader = TableInfoReader()
        except Exception as e:                  # missing weights -> fall back to the game flow only
            print("table info reader not loaded:", e)
        self.scene_clf = None
        if scene_ckpt and Path(scene_ckpt).exists():
            from .scene_classifier import SceneClassifier
            self.scene_clf = SceneClassifier(scene_ckpt)
        # replay: cycle through saved frames instead of the live window (testing without the game)
        self.replay = sorted(p for p in Path(replay_dir).iterdir() if p.suffix in (".png", ".webp", ".jpg")) if replay_dir else None
        self.replay_hold = replay_hold
        self.tracker = TableTracker(stable_frames=stable_frames)
        self.advisors = list(advisors)
        self.enabled = {a.name: a.available for a in self.advisors}
        self.ctx = GameContext()
        self.max_fps = max_fps
        self.mode = "auto"                     # "auto" | "4p" | "3p"
        self.sanma = False
        self.lowconf = 0.5
        self.auto_save_lowconf = False
        self._last_auto_save = 0.0
        self.recorder = None                    # src/recorder.Recorder while recording (validation videos)
        self.game_rect = None                   # game client area (x, y, w, h) on screen, for the in-game overlay
        from .hand_motion import HandWatcher
        self.hand_watch = HandWatcher()         # opponents' tsumogiri / tedashi from their hand lines
        self.hand_locator = None                # where those hand lines are, from detected tile backs
        try:
            if BACKS_WEIGHTS.exists():
                from .hand_lines import HandLocator
                self.hand_locator = HandLocator(BACKS_WEIGHTS)
        except Exception as e:                  # no locator -> the default layout's hand lines
            print("hand locator not loaded:", e)
        self._locate_t = -1e9
        self._seen_actions = 0
        self._seen_tail: set = set()            # ids of the last seen actions (one can be logged before them)

        self._lock = threading.Lock()
        self._result = Result()
        self._advice = {}
        self.advice_log = AdviceLog()           # every decision and its answer -> logs/advice/<stamp>.jsonl
        self._paused = threading.Event()
        self._stop = threading.Event()
        self._advise_wake = threading.Event()
        self._threads = [threading.Thread(target=self._detect_loop, name="DetectLoop", daemon=True),
                         threading.Thread(target=self._advise_loop, name="Advisor", daemon=True)]

    # ── control ──────────────────────────────────────────────────────────────
    def start(self):
        for t in self._threads:
            t.start()

    def stop(self):
        self._stop.set()
        self._advise_wake.set()
        self.advice_log.close()

    def set_paused(self, paused: bool):
        (self._paused.set if paused else self._paused.clear)()

    @property
    def paused(self) -> bool:
        return self._paused.is_set()

    def reset_state(self):
        with self._lock:
            self.tracker.reset()
            self.hand_watch.reset()
            self._advice = {}

    def set_mode(self, mode: str):
        self.mode = mode
        if mode != "auto":
            self._set_sanma(mode == "3p")

    def _set_sanma(self, on: bool):
        if on == self.sanma:
            return
        self.sanma = on
        self.tracker.sanma = on
        self.ctx.n_players = 3 if on else 4
        # 3P has no 2m-8m: the best allowed class wins instead (e.g. a doubtful 1m stays 1m)
        self.detector.set_allowed_classes(SANMA_MODEL_CIDS if on else None)

    def _auto_mode(self, st: TableState):
        """Sanma if exactly one opponent seat stays completely empty while the other two have discards."""
        if self.mode != "auto":
            return
        if self.info_reader is not None and self.info_reader.info.valid:
            return                              # the score panel decided it (see _apply_info)
        sizes = [len(st.ponds[s]) + sum(len(g) for g in st.melds[s]) for s in (1, 2, 3)]
        if sorted(sizes)[1] >= 4:
            self._set_sanma(sizes.count(0) == 1)

    def _apply_info(self, info) -> bool:
        """Game context, all automatic: the screen reader when its read passed the rule checks,
        else the dealer from the game flow (first discarder). Returns True if the context changed."""
        c = self.ctx
        before = (c.round_wind, c.dealer_seat, c.kyoku, c.honba, c.kyotaku, tuple(c.scores))
        if info is not None and info.valid:
            if self.mode == "auto":             # 3P = exactly one seat without a score (game rule, no layout)
                self._set_sanma(sum(x is None for x in info.scores) == 1)
            self._log_result(info)
            c.round_wind, c.kyoku, c.honba, c.kyotaku = info.round_wind, info.kyoku, info.honba, info.kyotaku
            c.scores = [s if s is not None else 0 for s in info.scores]
            if info.dealer is not None:
                c.dealer_seat = info.dealer
        elif (self.info_reader is None or not self.info_reader.info.valid) and self.tracker.dealer is not None:
            c.dealer_seat = self.tracker.dealer
        return before != (c.round_wind, c.dealer_seat, c.kyoku, c.honba, c.kyotaku, tuple(c.scores))

    LOCATE_EVERY_S = 2.0

    def _watch_hands(self, frame, now: float, scene) -> bool:
        """Opponents' tsumogiri / tedashi (src/hand_motion): the discards that no rule settles (after a
        chi / pon always tedashi, after riichi always tsumogiri, see the tracker) are answered from the hand
        line, as a rule on the frame that shows the discard (action + event text). Called under the lock."""
        tr = self.tracker
        if scene in (None, "play"):
            if self.hand_locator is not None and now - self._locate_t >= self.LOCATE_EVERY_S:
                self._locate_t = now
                try:
                    self.hand_watch.set_geometry(self.hand_locator.locate(frame))
                except Exception as e:
                    print("hand locator failed:", e)
                    self.hand_locator = None
            self.hand_watch.push(frame, tr._wall)
        for a in tr.history[max(0, self._seen_actions - 3):]:
            if id(a) in self._seen_tail:
                continue
            if a.get("type") in ("discard", "call", "new_kyoku"):
                ev = None if a["type"] != "discard" else next(
                    (e for e in reversed(tr.event_log)
                     if e.kind == "discard" and e.seat == a["seat"] and e.t == a["t"]), None)
                self.hand_watch.action(a["type"], a.get("seat"), (a, ev), answer=a.get("tsumogiri") is None and not a.get("missed"))
        self._seen_actions = len(tr.history)
        self._seen_tail = {id(a) for a in tr.history[-4:]}
        changed = False
        for (a, ev), value in self.hand_watch.ready():
            a["tsumogiri"] = value
            if ev is not None:
                tag = "（摸切）" if value else "（手切）" if value is False else "（摸切／手切不明）"
                for old in ("（摸切）", "（手切）", "（摸切／手切不明）"):
                    if ev.text.endswith(old):
                        ev.text = ev.text[:-len(old)]
                ev.text += tag
            changed = True
        if changed:
            tr.state.version += 1               # the UI redraws the event log on a version change
        return changed

    def _log_result(self, info):
        """Who won and how much, from the score change between two hands (game rule, no layout):
        the seats whose score went up won (tsumo / ron) or got tenpai payments (draw)."""
        key = (info.round_wind, info.kyoku, info.honba)
        prev = getattr(self, "_hand_key", None)
        if prev is not None and key != prev and self._hand_scores is not None:
            deltas = [None if a is None or b is None else b - a for a, b in zip(self._hand_scores, info.scores)]
            if any(d for d in deltas if d):
                from .table_parser import SEAT_NAMES
                txt = "  ".join(f"{SEAT_NAMES[i]} {d:+d}" for i, d in enumerate(deltas) if d)
                self.tracker._event(time.time(), "result", -1, [], f"本局結算：{txt}")
                self.tracker._act({"t": time.time(), "type": "result", "deltas": deltas,
                                             "kyotaku_before": self._hand_kyotaku})
        elif key == prev and self._hand_scores is not None and info.kyotaku > (self._hand_kyotaku or 0):
            # riichi (game rule): the sticks grew by k and exactly k seats paid exactly 1000
            paid = [i for i, (a, b) in enumerate(zip(self._hand_scores, info.scores))
                    if a is not None and b is not None and a - b == 1000]
            if len(paid) == info.kyotaku - (self._hand_kyotaku or 0):
                for s in paid:
                    self.tracker.declare_riichi(s, time.time(), "score")
        if key != prev:
            self._hand_key = key
        self._hand_scores, self._hand_kyotaku = list(info.scores), info.kyotaku

    def latest(self) -> Result:
        with self._lock:
            return self._result

    # ── detection loop ───────────────────────────────────────────────────────
    def _detect_loop(self):
        fid, t_prev, fps = 0, time.perf_counter(), 0.0
        rect, rect_t, scene = None, -1e9, None
        replay_idx, replay_img = -1, None
        while not self._stop.is_set():
            if self._paused.is_set():
                time.sleep(0.05)
                continue
            t0 = time.perf_counter()
            if self.replay:
                idx = int(time.time() / self.replay_hold) % len(self.replay)
                if idx != replay_idx:
                    replay_idx, replay_img = idx, cv2.imread(str(self.replay[idx]))
                rect, rect_t = (0, 0, 0, 0), t0
            elif t0 - rect_t > 0.5:                           # window lookup (EnumWindows) twice a second
                rect, rect_t = self.capture._find_game_window(), t0
                self.game_rect = rect
            if rect is None:
                with self._lock:
                    self._result = Result(window_found=False, state=self.tracker.state,
                                          events=list(self.tracker.events[-40:]), advice=dict(self._advice),
                                          error="找不到雀魂視窗（標題需含 雀魂 / Mahjong Soul）")
                time.sleep(0.3)
                continue
            try:
                found = True
                if self.replay:
                    frame = replay_img.copy()
                else:
                    frame = self.capture._capture_mss(rect) if self.capture._mss_ok else self.capture.capture()
                t1 = time.perf_counter()
                rec = self.recorder
                if rec is not None:
                    rec.push(frame)
                # scene first: on win / draw / score / lobby screens the tracker ignores the tiles anyway,
                # so the detector is skipped there (and no low-confidence frame is saved from them)
                ts = time.perf_counter()
                if self.scene_clf is not None:
                    seen, sure = self.scene_clf.predict(frame)
                    if sure >= SCENE_SURE or scene is None:
                        scene = seen
                scene_ms = (time.perf_counter() - ts) * 1000
                if scene in (None, "play"):
                    dets = self.detector.detect(frame)
                    snap = parse(dets, frame.shape[1], frame.shape[0], sanma=self.sanma)
                    mark_aka(snap, frame)
                    if len(snap.dora) == 1 and dora_face_down(frame):
                        snap.dora = []                       # still being dealt: the back reads as some tile
                else:
                    dets, snap = [], TableSnapshot()
                t2 = time.perf_counter()
                info = None
                if self.info_reader is not None and scene in (None, "play"):
                    info = self.info_reader.update(frame)     # every frame: its wall count is what the tracker
                with self._lock:                              # checks the tiles of the same frame against
                    now = time.time()
                    self.tracker.observe_info(self.info_reader.reading if info is not None else None)
                    changed = self.tracker.update(snap, now, scene=scene)
                    changed |= self._watch_hands(frame, now, scene)
                    if scene == "play" and not self.tracker.state.my_turn and offered(frame):
                        self.tracker.observe_offer(find_buttons(frame), snap)
                    changed |= self._apply_info(info)
                    if changed:
                        self._auto_mode(self.tracker.state)
                t3 = time.perf_counter()
                err = ""
            except Exception as e:                          # keep running; show the error in the UI
                frame, dets, snap, changed, found, err = None, [], None, False, False, f"{type(e).__name__}: {e}"
                scene, scene_ms = None, 0.0
                t1 = t2 = t3 = time.perf_counter()
                time.sleep(0.2)

            fid += 1
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6)) if fid > 1 else 0.0
            t_prev = now
            with self._lock:
                self._result = Result(frame, dets, snap, self.tracker.state, list(self.tracker.events[-40:]),
                                      dict(self._advice), found, (t1 - t0) * 1000, (t2 - t1) * 1000,
                                      (t3 - t2) * 1000, fps, fid, err, self.tracker.phase, self.sanma,
                                      scene or "", scene_ms, len(self.tracker.actions))
            if changed:
                self._advise_wake.set()
            if frame is not None and self.auto_save_lowconf and dets and scene in (None, "play") and \
                    min(d[1] for d in dets) < self.lowconf and time.time() - self._last_auto_save > 3.0:
                self._last_auto_save = time.time()
                self.save_frame(frame)

            budget = 1.0 / self.max_fps if self.max_fps > 0 else 0.0
            spare = budget - (time.perf_counter() - t0)
            if spare > 0:
                time.sleep(spare)

    # ── advisor loop ─────────────────────────────────────────────────────────
    def _advise_loop(self):
        last_version = -1
        while not self._stop.is_set():
            self._advise_wake.wait(timeout=0.5)
            self._advise_wake.clear()
            with self._lock:
                st = self.tracker.state
                version = st.version
                in_play = self.tracker.phase == PHASE_TABLE
                # snapshot the bits advisors read so the detect thread can keep mutating
                st_copy = TableState(list(st.hand), st.drawn, [list(p) for p in st.ponds],
                                     [list(m) for m in st.melds], list(st.dora), list(st.riichi), version,
                                     list(self.tracker.actions))
            if version == last_version:
                continue
            last_version = version
            new = {}
            if in_play:                                     # my discard, or an answer to theirs
                for a in self.advisors:
                    if not self.enabled.get(a.name):
                        continue
                    try:
                        adv = a.advise(st_copy, self.ctx)
                    except Exception as e:
                        adv = Advice(a.name, [], f"錯誤：{e}")
                    if adv is not None:
                        new[a.name] = adv
                    if adv is not None or st_copy.my_turn:     # opponents' discards with nothing to answer: skip
                        try:
                            self.advice_log.add(st_copy, adv)
                        except Exception as e:              # the log must never stop the advice
                            print("advice log:", e)
            with self._lock:
                self._advice = new

    # ── data collection ──────────────────────────────────────────────────────
    def start_recording(self, fps: float = 10.0, out_dir: Optional[Path] = None):
        from .recorder import REC_DIR, Recorder
        if self.recorder is None:
            self.recorder = Recorder(fps, out_dir or REC_DIR)
            self.advice_log.keep = True
        return self.recorder.path

    def stop_recording(self) -> Optional[Path]:
        rec, self.recorder = self.recorder, None
        if rec is None:
            return None
        with self._lock:
            # this recording's part of the session only (a 2nd recording repeated the 1st one's log)
            events = [e for e in self.tracker.event_log if e.t >= rec.t0]
            actions = [a for a in self.tracker.history if a["t"] >= rec.t0]
            debug = [d for d in self.tracker.debug_dumps if d["t"] >= rec.t0]
        advice = self.advice_log.since(rec.t0)
        self.advice_log.keep = False
        return rec.stop(events, actions, advice, debug)

    def save_frame(self, frame: Optional[np.ndarray] = None) -> Optional[Path]:
        if frame is None:
            frame = self.latest().frame
        if frame is None:
            return None
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        # include images_raw/skipped so a number is never reused (moving a duplicate there would overwrite)
        nums = [int(p.stem) for d in (RAW_DIR, RAW_DIR / "skipped", *LABELED_DIRS)
                for p in d.glob("*.*") if p.stem.isdigit()]
        out = RAW_DIR / f"{max(nums, default=0) + 1:04d}.png"
        gray = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        cv2.imwrite(str(out), gray)
        COLOR_DIR.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(COLOR_DIR / out.name), frame)       # red fives are only visible in color
        return out
