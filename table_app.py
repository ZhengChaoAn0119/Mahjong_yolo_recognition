"""
table_app.py
Full-table Mahjong Soul companion — live recognition monitor + discard advice.

Architecture (each layer only talks to the next one):

    ScreenCapture ─► detector (TensorRT / PyTorch) ─► table_parser.parse ─► TableTracker
         (src/table_pipeline.py, background thread)                       │ stable TableState + events
                                                                          ▼
                                     advisor: Mortal-S42 (discard / riichi / calls / ron), or DiscardNet
                                                                          ▼
                                                              this UI (reads pipeline.latest())

Layout:
    left : live view with boxes coloured by owner (綠 自家 / 紅 下家 / 藍 對家 / 黃 上家 / 紫 寶牌),
           red-labelled = low confidence; event log underneath
    right: status, my hand, each seat's pond + melds, dora, advice,
           game context (winds / dealer / scores, read from the screen), controls

Hotkeys (global, work while the game has focus):
    F7  record / stop
    F8  pause / resume
    F9  switch view: full window -> mini (only the move to make) -> marks on the game itself
    F10 save current frame to dataset/full_table/images_raw/ (for labeling)
    F6  auto-play on / off (only with --autoplay; friend rooms against the CPU only, see src/autoplay.py)

Usage:
    python table_app.py
    python table_app.py --replay dataset/full_table/images/val     # test without the game
    python table_app.py --ui mini        # or --ui overlay; the last view used is remembered
    python table_app.py --autoplay       # test run: Mortal plays a friend room vs the CPU (F6), records itself
"""
from __future__ import annotations

import argparse
import importlib.util
import sys

if importlib.util.find_spec("cv2") is None or importlib.util.find_spec("ultralytics") is None:
    sys.exit(f"這個 Python（{sys.executable}）缺少相依套件，請先執行：pip install -r requirements.txt")

import ctypes
import ctypes.wintypes
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.advisors import DiscardNetAdvisor
from src.autoplay import AutoPlayer
from src.hand_tile import find_hand_tile
from src.mortal_advisor import MortalAdvisor
from src.scene_classifier import SCENE_ZH
from src.table_parser import SEAT_NAMES
from src.table_pipeline import DEFAULT_ENGINE, TablePipeline
from src.table_tracker import dora_of, tile_label
from src.tile_codec import TILE_NAMES

# ── look ─────────────────────────────────────────────────────────────────────
BG, PANEL, CARD, BORDER = "#12121f", "#1a1f35", "#1f2640", "#2a3050"
TEXT, MUTED, BEST, WARN, DANGER = "#dce3f0", "#6b7394", "#00e676", "#ff9800", "#ef5350"
DORA = "#c850e6"                      # dora outline (pond / hand)
TSUMOGIRI_FACE = "#a9a59a"            # pond tile face of a tsumogiri discard (grey, like the game)
WIN_BG, CALL_BG, RIICHI_BG = "#ff5252", "#ffc107", "#ff8a3d"
SKIP_COL = "#b0bec5"               # Mortal says pass on a call: light grey, readable over the game
BANNERS = {"建議：立直": ("立直！", RIICHI_BG), "建議：自摸和了": ("自摸和了！", WIN_BG),
           "建議：槓": ("槓！", CALL_BG), "建議：九種九牌": ("九種九牌 流局！", CALL_BG)}
SEAT_HEX = ["#4caf50", "#ef5350", "#42a5f5", "#ffca28"]          # 自家 下家 對家 上家
SEAT_BGR = [(80, 175, 76), (80, 83, 239), (245, 165, 66), (40, 202, 255)]
ZONE_BGR = {"hand": (255, 255, 255), "dora": (230, 80, 200)}
SUIT_FG = {"m": "#c62828", "p": "#1565c0", "s": "#2e7d32", "z": "#212121"}
HONOR = {"east": "東", "south": "南", "west": "西", "north": "北", "white": "白", "green": "發", "red": "中"}
SUIT_CH = {"m": "萬", "p": "筒", "s": "索"}
AKA_FACE, AKA_FG = "#ffd6d6", "#d50000"   # red five chips
FONT = "Microsoft JhengHei UI"
LOWCONF = 0.5


def zone_color(z: str):
    if z in ZONE_BGR:
        return ZONE_BGR[z]
    return SEAT_BGR[int(z[-1])]


# ── tile chips drawn on a Canvas ─────────────────────────────────────────────
def draw_tile(cv: tk.Canvas, x: int, y: int, tid: int, w: int = 22, h: int = 30,
              outline: str = "#9e9e9e", dim: bool = False, mark: str = "", face: str = "", aka: bool = False):
    name = TILE_NAMES[tid]
    face = face or ("#5a5f72" if dim else AKA_FACE if aka else "#f5f1e6")
    cv.create_rectangle(x, y, x + w, y + h, fill=face, outline=outline, width=2 if outline != "#9e9e9e" else 1)
    if name in HONOR:
        fg = "#c62828" if name == "red" else "#2e7d32" if name == "green" else SUIT_FG["z"]
        cv.create_text(x + w / 2, y + h / 2, text=HONOR[name], fill=fg, font=(FONT, int(h * 0.42), "bold"))
    else:
        suit = name[1]
        fg = AKA_FG if aka else SUIT_FG[suit]
        cv.create_text(x + w / 2, y + h * 0.33, text=name[0], fill=fg, font=(FONT, int(h * 0.36), "bold"))
        cv.create_text(x + w / 2, y + h * 0.75, text=SUIT_CH[suit], fill=fg, font=(FONT, int(h * 0.24)))
    if aka:                                   # red five: pink face + a 赤 badge in the corner
        cv.create_oval(x + w - 9, y - 4, x + w + 4, y + 9, fill=AKA_FG, outline="")
        cv.create_text(x + w - 2.5, y + 2.5, text="赤", fill="white", font=(FONT, 6, "bold"))
    if mark:
        cv.create_text(x + w / 2, y + h + 8, text=mark, fill=TEXT, font=(FONT, 8))


def tile_row(cv: tk.Canvas, x: int, y: int, tids, w=22, h=30, gap=2, max_w=None, outline_fn=None, face_fn=None,
             aka_fn=None):
    """Draw tiles left->right, wrapping at max_w. Returns the y below the last row."""
    x0 = x
    for i, t in enumerate(tids):
        if max_w and x + w > x0 + max_w:
            x, y = x0, y + h + 3
        draw_tile(cv, x, y, t, w, h, outline=outline_fn(i) if outline_fn else "#9e9e9e",
                  face=face_fn(i) if face_fn else "", aka=bool(aka_fn and aka_fn(i)))
        x += w + gap
    return y + h


# ── global hotkeys (RegisterHotKey, same approach as advisor_controller.HotkeyManager) ──
class Hotkeys(threading.Thread):
    def __init__(self, root: tk.Tk, bindings: dict):
        super().__init__(daemon=True, name="Hotkeys")
        self.root, self.bindings, self._stop = root, bindings, threading.Event()

    def run(self):
        u = ctypes.windll.user32
        hwnd = u.CreateWindowExW(0, "STATIC", "", 0, 0, 0, 0, 0, None, None, None, None)
        ids = {}
        for i, (vk, cb) in enumerate(self.bindings.items(), start=1):
            if u.RegisterHotKey(hwnd, i, 0x4000, vk):
                ids[i] = cb
        msg = ctypes.wintypes.MSG()
        while not self._stop.is_set():
            if u.PeekMessageW(ctypes.byref(msg), hwnd, 0, 0, 1):
                if msg.message == 0x0312 and msg.wParam in ids:
                    self.root.after(0, ids[msg.wParam])
            else:
                self._stop.wait(0.05)
        for i in ids:
            u.UnregisterHotKey(hwnd, i)

    def stop(self):
        self._stop.set()


def discard_text(st, tid: int, aka: bool) -> str:
    """Which copy to cut: 赤5萬 / 5萬（非赤） when the hand holds both a red and a plain five of that
    kind, plus 摸切 (the tile just drawn) or 手切 (from the hand). The source is left out when the
    drawn tile was not seen apart, since the two cannot be told apart then."""
    mine = (list(st.hand) + ([st.drawn] if st.drawn is not None else [])) if st is not None else []
    notes = []
    if not aka and any(t.tid == tid and getattr(t, "aka", False) for t in mine):
        notes.append("非赤")
    d = st.drawn if st is not None else None
    if d is not None:
        if d.tid == tid and bool(getattr(d, "aka", False)) == aka:
            notes.append("摸切")
        elif any(t.tid == tid for t in st.hand):
            notes.append("手切")
        elif d.tid == tid:
            notes.append("摸切")
    return ("赤" if aka else "") + tile_label(tid) + (f"（{'，'.join(notes)}）" if notes else "")


# ── compact modes: one answer, in a small window or marked on the game itself ──
@dataclass
class Pick:
    text: str                      # what to do: 打 5萬（摸切） / 碰！ 之後打 東 / 立直！ 打 …
    color: str
    tid: Optional[int] = None      # my tile to cut (marked in the game)
    aka: bool = False
    tag: str = ""                  # short label on the in-game mark: 打 / 立直 / 自摸 / 碰 …
    call: Optional[dict] = None    # the opponent discard this answers (Advice.call)
    banner: bool = False           # an action beyond a plain discard (drawn loud)


def advice_pick(adv, st) -> Optional[Pick]:
    """The advisor's one answer for the compact modes (same rules as the full window's banner + discard)."""
    if adv is None:
        return None
    if adv.call:
        c = adv.call
        if not c["options"]:
            return None
        text, _, _, nxt = c["options"][0]
        if text == "跳過":
            return Pick("跳過", SKIP_COL, tag="跳過", call=c)     # quiet, but still marked in the game
        aka = (c.get("next_aka") or [False])[0]
        return Pick(f"{text}！" + (f"　之後打 {discard_text(st, nxt, aka)}" if nxt is not None else ""),
                    WIN_BG if text == "榮和" else CALL_BG, tag=text, call=c, banner=True)
    sg = adv.suggestions[0] if adv.suggestions else None
    for key, (text, color) in BANNERS.items():
        if adv.summary.startswith(key):
            if key == "建議：立直" and sg is not None:
                return Pick(f"{text}　打 {discard_text(st, sg.tid, sg.aka)}", color, sg.tid, sg.aka, "立直",
                            banner=True)
            if key == "建議：自摸和了" and st is not None and st.drawn is not None:
                return Pick(text, color, st.drawn.tid, bool(getattr(st.drawn, "aka", False)), "自摸", banner=True)
            return Pick(text, color, tag=text.rstrip("！"), banner=True)
    if st is not None and st.riichi[0]:
        return Pick("立直中：摸切", WARN)          # nothing to choose until tsumo / kan / ron
    if sg is None:
        return None
    return Pick(f"打 {discard_text(st, sg.tid, sg.aka)}", BEST, sg.tid, sg.aka, "打")


def exclude_from_capture(win: tk.Misc, click_through: bool = False):
    """Keep our window out of screen grabs (the game is captured as a screen region with mss, so a window
    on top of it would be fed to the detector and recorded). Windows 10 2004+: WDA_EXCLUDEFROMCAPTURE."""
    try:
        win.update_idletasks()
        hwnd = int(win.wm_frame(), 16)
        u = ctypes.windll.user32
        u.SetWindowDisplayAffinity(hwnd, 0x11)
        if click_through:          # WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
            ex = u.GetWindowLongW(hwnd, -20)
            u.SetWindowLongW(hwnd, -20, ex | 0x80000 | 0x20 | 0x80 | 0x08000000)
    except Exception as e:
        print("exclude_from_capture:", e)


class MiniWindow:
    """Small always-on-top window: only the move to make. Right click for the menu, F9 switches modes."""
    W, H = 320, 84
    POS_FILE = PROJECT_ROOT / "runs" / "table_app_mini.txt"

    def __init__(self, app: "TableApp"):
        self.app = app
        self.win = tk.Toplevel(app.root)
        self.win.title("打牌建議")                # must not contain 雀魂/majsoul (window capture)
        self.win.configure(bg=BG)
        self.win.attributes("-topmost", True)
        self.win.resizable(False, False)
        self.cv = tk.Canvas(self.win, width=self.W, height=self.H, bg=PANEL, highlightthickness=0)
        self.cv.pack()
        self.win.protocol("WM_DELETE_WINDOW", app.close)
        menu = tk.Menu(self.win, tearoff=0)
        menu.add_command(label="完整介面", command=lambda: app.set_mode("full"))
        menu.add_command(label="遊戲內標註", command=lambda: app.set_mode("overlay"))
        menu.add_separator()
        menu.add_command(label="結束", command=app.close)
        self.cv.bind("<Button-3>", lambda e: menu.tk_popup(e.x_root, e.y_root))
        try:
            x, y = map(int, self.POS_FILE.read_text().split())
            self.win.geometry(f"+{x}+{y}")
        except Exception:
            pass
        self._key = None
        exclude_from_capture(self.win)
        self.win.withdraw()

    def show(self):
        self.win.deiconify()
        self._key = None

    def hide(self):
        self.save_position()
        self.win.withdraw()

    def save_position(self):
        try:
            if self.win.winfo_viewable():
                self.POS_FILE.write_text(f"{self.win.winfo_x()} {self.win.winfo_y()}")
        except Exception:
            pass

    def draw(self, pick: Optional[Pick], waiting: str, status: str):
        key = (pick.text, pick.color, pick.tid, pick.aka) if pick else waiting, status
        if key == self._key:
            return
        self._key = key
        cv, W, H = self.cv, self.W, self.H
        cv.delete("all")
        if pick is None:
            cv.create_text(W / 2, 32, text=waiting, fill=MUTED, font=(FONT, 12))
        else:
            fg = pick.color
            if pick.banner:
                cv.create_rectangle(0, 0, W, 64, fill=pick.color, outline="")
                fg = "#111111"
            x = 10
            if pick.tid is not None:
                draw_tile(cv, x, 8, pick.tid, 36, 48, outline=fg if not pick.banner else "#111111", aka=pick.aka)
                x += 46
            cv.create_text(x, 32, anchor="w", text=pick.text, fill=fg, width=W - x - 6,
                           font=(FONT, 15 if len(pick.text) <= 12 else 12, "bold"))
        cv.create_text(6, H - 4, anchor="sw", text=status, fill=MUTED, font=(FONT, 8))
        cv.create_text(W - 6, H - 4, anchor="se", text="F9 切換 · 右鍵選單", fill=MUTED, font=(FONT, 8))


class GlowFrame:
    """Auto-play on: a glowing ring around the game window (outside it, click-through, kept out of screen
    grabs), pulsing slowly so it is plain at a glance that the App has the mouse."""
    KEY = "#010203"
    B = 12                                             # ring width (px) outside the game's client area

    def __init__(self, root: tk.Tk):
        self.win = tk.Toplevel(root)
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        self.win.configure(bg=self.KEY)
        self.win.attributes("-transparentcolor", self.KEY)
        self.cv = tk.Canvas(self.win, bg=self.KEY, highlightthickness=0)
        self.cv.pack(fill="both", expand=True)
        self.win.geometry("10x10+0+0")
        exclude_from_capture(self.win, click_through=True)
        self.win.withdraw()
        self._rect, self._phase = None, 0

    def hide(self):
        if self.win.state() != "withdrawn":
            self.win.withdraw()
        self._rect = None

    def update(self, rect, busy: bool = False):
        if not rect or not rect[2]:
            self.hide()
            return
        x, y, w, h = rect
        b = self.B
        if rect != self._rect:
            self._rect = rect
            self.win.geometry(f"{w + 2 * b}x{h + 2 * b}+{x - b}+{y - b}")
            self.win.deiconify()
            self.win.attributes("-topmost", True)
        self._phase = (self._phase + 1) % 50
        k = 0.65 + 0.35 * abs(25 - self._phase) / 25   # slow pulse
        base = (255, 170, 60) if busy else (90, 170, 255)   # amber: waiting for the user's mouse
        self.cv.delete("all")
        for i in range(b):                             # bright at the window edge, fading outward
            f = k * (1 - i / b) ** 1.6
            col = "#%02x%02x%02x" % tuple(max(4, int(c * f)) for c in base)
            self.cv.create_rectangle(b - 1 - i, b - 1 - i, w + b + i, h + b + i, outline=col)


class Overlay:
    """Transparent, click-through layer over the game window: frames the tile to cut (or the discard to
    call), with a short label. Shown only while the game is the foreground window."""
    KEY = "#010203"                # colour keyed out = transparent

    def __init__(self, app: "TableApp"):
        self.app = app
        self.win = tk.Toplevel(app.root)
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        self.win.configure(bg=self.KEY)
        self.win.attributes("-transparentcolor", self.KEY)
        self.cv = tk.Canvas(self.win, bg=self.KEY, highlightthickness=0)
        self.cv.pack(fill="both", expand=True)
        self.win.geometry("10x10+0+0")
        exclude_from_capture(self.win, click_through=True)
        self.win.withdraw()
        self._rect = None
        self._key = None

    def hide(self):
        if self.win.state() != "withdrawn":
            self.win.withdraw()
        self._key = None

    def update(self, rect, game_hwnd, pick: Optional[Pick], snap, status: str):
        u = ctypes.windll.user32
        if rect is None or not rect[2] or (game_hwnd and u.GetForegroundWindow() != game_hwnd):
            self.hide()
            return
        if rect != self._rect or self.win.state() == "withdrawn":
            x, y, w, h = rect
            self.win.geometry(f"{w}x{h}+{x}+{y}")
            self.win.deiconify()
            self._rect, self._key = rect, None
        sx, sy = rect[2] / 1128, rect[3] / 634
        marks = []
        if pick is not None and pick.tid is not None:
            t = find_hand_tile(snap, pick.tid, pick.aka)
            if t is not None:
                marks.append((t.xyxy, pick.tag or "打", pick.color))
        if pick is not None and pick.call is not None and pick.tag and snap is not None:
            c = pick.call
            pond = snap.ponds[c["seat"]] if 0 <= c.get("seat", -1) < 4 else []
            if pond and pond[-1].tid == c["tile"]:
                marks.append((pond[-1].xyxy, pick.tag, pick.color))
        text = pick.text if pick is not None and (pick.banner or pick.call is not None) else ""
        key = (tuple((tuple(int(v) for v in b), g, col) for b, g, col in marks), text, status, self._rect)
        if key == self._key:
            return
        self._key = key
        cv = self.cv
        cv.delete("all")
        fs = max(10, int(16 * sy))
        for (x1, y1, x2, y2), tag, col in marks:
            x1, y1, x2, y2 = x1 * sx, y1 * sy, x2 * sx, y2 * sy
            cv.create_rectangle(x1 - 2, y1 - 2, x2 + 2, y2 + 2, outline=col, width=max(3, int(4 * sy)))
            ty = y1 - fs - 8
            cv.create_rectangle(x1 - 2, ty - fs * 0.75, x1 + 2 + len(tag) * fs * 1.15, ty + fs * 0.75,
                                fill=col, outline="")
            cv.create_text(x1 + 2, ty, anchor="w", text=tag, fill="#111111", font=(FONT, fs, "bold"))
        if text:                     # riichi / call / win: also spelled out above the hand
            cx, cy = rect[2] * 0.45, rect[3] * 0.71     # above the tile labels
            cv.create_rectangle(cx - len(text) * fs * 0.62, cy - fs, cx + len(text) * fs * 0.62, cy + fs,
                                fill=pick.color, outline="")
            cv.create_text(cx, cy, text=text, fill="#111111", font=(FONT, fs, "bold"))
        # bottom-left corner, left of the hand (it starts at ~11% of the width): keep it short
        cv.create_text(4, rect[3] - 4, anchor="sw", text=status, fill="#9fa8c9", width=int(120 * sx),
                       font=(FONT, max(7, int(8 * sy))))


def make_advisor(kind: str, mortal_device: str):
    if kind == "discardnet":
        return DiscardNetAdvisor()
    mortal = MortalAdvisor(mortal_device, enabled=kind != "none")
    if kind == "auto" and not mortal.available:
        print(f"Mortal: {mortal.status} -> DiscardNet")
        return DiscardNetAdvisor()
    return mortal


# ─────────────────────────────────────────────────────────────────────────────
class TableApp:
    def __init__(self, args):
        self.args = args
        self.root = tk.Tk()
        self.root.title("全桌辨識監看")             # must not contain 雀魂/majsoul: the capture finds the game by title
        self.root.configure(bg=BG)
        self.root.attributes("-topmost", args.topmost)

        self.advisors = [make_advisor(args.advisor, args.mortal_device)]
        self.pipe = TablePipeline(args.engine, self.advisors, conf=args.conf, max_fps=args.max_fps,
                                  replay_dir=args.replay)
        self.vw, self.vh = int(1128 * args.view_scale), int(634 * args.view_scale)
        self._last_frame_id = -1
        self._last_info_key = None
        self._photo = None
        self._toast_until = 0.0

        self._build()
        self._place_window()
        self.mini = MiniWindow(self)
        self.overlay = Overlay(self)
        self.glow = GlowFrame(self.root)
        self.mode = "full"
        self.set_mode(args.ui or self._saved_mode())
        self.pipe.start()
        keys = {0x77: self.toggle_pause, 0x76: self.toggle_record, 0x78: self.next_mode,
                0x79: self.save_frame}                               # F7 record, F8 pause, F9 view, F10 save
        self.autoplay = None
        if args.autoplay:
            self.autoplay = AutoPlayer(self.pipe, on_status=lambda s: self.root.after(0, self._show_toast, s))
            self.autoplay.start()
            keys[0x75] = self.toggle_autoplay                        # F6
        self.hotkeys = Hotkeys(self.root, keys)
        self.hotkeys.start()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(30, self.tick)
        if args.selftest:
            secs, out = args.selftest
            self.root.after(int(float(secs) * 1000), lambda: self._selftest_shot(out))

    def _selftest_shot(self, out):
        from PIL import ImageGrab
        self.root.update()
        x, y = self.root.winfo_rootx(), self.root.winfo_rooty()
        ImageGrab.grab((x, y, x + self.root.winfo_width(), y + self.root.winfo_height())).save(out)
        self.close()

    # ── layout ───────────────────────────────────────────────────────────────
    def _build(self):
        st = ttk.Style()
        st.theme_use("clam")
        st.configure("TCombobox", fieldbackground=CARD, background=CARD, foreground=TEXT, arrowcolor=TEXT)
        st.map("TCombobox", fieldbackground=[("readonly", CARD)], foreground=[("readonly", TEXT)],
               selectbackground=[("readonly", CARD)], selectforeground=[("readonly", TEXT)])

        left = tk.Frame(self.root, bg=BG)
        left.pack(side="left", fill="both", expand=True, padx=(8, 4), pady=8)
        right = tk.Frame(self.root, bg=BG, width=400)
        right.pack(side="left", fill="y", padx=(4, 8), pady=8)

        # live view
        self.view = tk.Canvas(left, width=self.vw, height=self.vh, bg="#000", highlightthickness=0)
        self.view.pack(anchor="nw")
        self.view_img = self.view.create_image(0, 0, anchor="nw")
        self.view_msg = self.view.create_text(self.vw / 2, self.vh / 2, text="啟動中…", fill=TEXT, font=(FONT, 14))
        legend = tk.Frame(left, bg=BG)
        legend.pack(anchor="w", pady=(4, 6))
        for name, col in [*zip(SEAT_NAMES, SEAT_HEX), ("手牌", "#ffffff"), ("寶牌", "#c850e6"), ("低信心", DANGER)]:
            tk.Label(legend, text="■", fg=col, bg=BG, font=(FONT, 10)).pack(side="left")
            tk.Label(legend, text=name, fg=MUTED, bg=BG, font=(FONT, 9)).pack(side="left", padx=(0, 8))

        tk.Label(left, text="事件紀錄", fg=MUTED, bg=BG, font=(FONT, 9, "bold")).pack(anchor="w")
        self.log = tk.Listbox(left, bg=PANEL, fg=TEXT, font=(FONT, 10), height=9, borderwidth=0,
                              highlightthickness=0, activestyle="none", selectbackground=PANEL)
        self.log.pack(fill="both", expand=True)

        # status
        self.status = tk.Label(right, text="", fg=MUTED, bg=BG, font=("Consolas", 9), justify="left", anchor="nw",
                               height=3, wraplength=400)   # fixed size: the window size is fixed at start-up
        self.status.pack(fill="x")
        self.toast = tk.Label(right, text="", fg=BEST, bg=BG, font=(FONT, 9), anchor="w", height=1)
        self.toast.pack(fill="x")

        # table info canvas (hand / seats / dora)
        self.info = tk.Canvas(right, width=400, height=440, bg=PANEL, highlightthickness=0)
        self.info.pack(fill="x", pady=(2, 6))

        # advice
        self.advice = tk.Canvas(right, width=400, height=230, bg=PANEL, highlightthickness=0)
        self.advice.pack(fill="x", pady=(0, 6))

        # context + controls
        ctl = tk.Frame(right, bg=BG)
        ctl.pack(fill="x")
        # everything here is read from the screen / game flow — the user never types game info
        self.ctx_label = tk.Label(ctl, text="", fg=TEXT, bg=BG, font=(FONT, 9), justify="left", anchor="nw",
                                  height=2, wraplength=400)
        self.ctx_label.pack(fill="x")

        row = tk.Frame(right, bg=BG)
        row.pack(fill="x", pady=(6, 0))
        self.adv_vars = {}
        for a in self.advisors:
            v = tk.BooleanVar(value=a.available)
            self.adv_vars[a.name] = v
            cb = tk.Checkbutton(row, text=a.name, variable=v, command=self._adv_toggled, fg=TEXT, bg=BG,
                                selectcolor=CARD, activebackground=BG, activeforeground=TEXT, font=(FONT, 9))
            if not a.available:
                cb.configure(state="disabled")
            cb.pack(side="left")
        self.var_boxes = tk.BooleanVar(value=True)
        self.var_names = tk.BooleanVar(value=True)
        self.var_auto = tk.BooleanVar(value=False)
        for text, var in (("框線", self.var_boxes), ("牌名", self.var_names)):
            tk.Checkbutton(row, text=text, variable=var, fg=TEXT, bg=BG, selectcolor=CARD,
                           activebackground=BG, font=(FONT, 9)).pack(side="left")

        row2 = tk.Frame(right, bg=BG)
        row2.pack(fill="x", pady=(4, 0))
        btn = dict(bg=CARD, fg=TEXT, activebackground=BORDER, activeforeground=TEXT, relief="flat",
                   font=(FONT, 9), padx=8, pady=3)
        self.btn_pause = tk.Button(row2, text="⏸ 暫停 F8", command=self.toggle_pause, **btn)
        self.btn_pause.pack(side="left", padx=(0, 4))
        self.btn_rec = tk.Button(row2, text="⏺ 錄影 F7", command=self.toggle_record, **btn)
        self.btn_rec.pack(side="left", padx=4)
        tk.Button(row2, text="📷 存圖 F10", command=self.save_frame, **btn).pack(side="left", padx=4)
        tk.Button(row2, text="↺ 重置狀態", command=self.pipe.reset_state, **btn).pack(side="left", padx=4)
        tk.Checkbutton(row2, text=f"自動存低信心畫面（<{LOWCONF}）", variable=self.var_auto,
                       command=lambda: setattr(self.pipe, "auto_save_lowconf", self.var_auto.get()),
                       fg=MUTED, bg=BG, selectcolor=CARD, activebackground=BG, font=(FONT, 8)).pack(side="left")

    # ── window placement: fixed size, last position remembered, always fully on a screen ──
    POS_FILE = PROJECT_ROOT / "runs" / "table_app_window.txt"

    def _place_window(self):
        self.root.update_idletasks()
        w, h = self.root.winfo_reqwidth(), self.root.winfo_reqheight()
        u = ctypes.windll.user32
        vx, vy = u.GetSystemMetrics(76), u.GetSystemMetrics(77)          # virtual desktop (all monitors)
        vw, vh = u.GetSystemMetrics(78), u.GetSystemMetrics(79)
        x, y = 40, 40
        try:
            x, y = map(int, self.POS_FILE.read_text().split())
        except Exception:
            pass
        x = min(max(x, vx), vx + vw - w)
        y = min(max(y, vy), vy + vh - h - 40)
        self.root.geometry(f"{w}x{h}+{x}+{y}")
        self.root.resizable(False, False)

    def _save_position(self):
        try:
            self.POS_FILE.parent.mkdir(exist_ok=True)
            self.POS_FILE.write_text(f"{self.root.winfo_x()} {self.root.winfo_y()}")
        except Exception:
            pass

    # ── views: full / mini / overlay ─────────────────────────────────────────
    MODES = ("full", "mini", "overlay")
    MODE_FILE = PROJECT_ROOT / "runs" / "table_app_ui.txt"
    MODE_ZH = {"full": "完整介面", "mini": "精簡建議", "overlay": "遊戲內標註"}

    def _saved_mode(self) -> str:
        try:
            m = self.MODE_FILE.read_text().strip()
            return m if m in self.MODES else "full"
        except Exception:
            return "full"

    def set_mode(self, mode: str):
        if self.mode == "full" and mode != "full":
            self._save_position()
        self.mode = mode
        if mode == "full":
            self.root.deiconify()
            self._last_info_key, self._last_frame_id = None, -1      # redraw everything
        else:
            self.root.withdraw()
        if mode == "mini":
            self.mini.show()
        else:
            self.mini.hide()
        if mode != "overlay":
            self.overlay.hide()
        try:
            self.MODE_FILE.write_text(mode)
        except Exception:
            pass

    def next_mode(self):
        self.set_mode(self.MODES[(self.MODES.index(self.mode) + 1) % len(self.MODES)])

    def _compact(self, r):
        """Mini window / overlay refresh: the advisor's one answer, plus a short status."""
        a = self.advisors[0]
        adv = r.advice.get(a.name) if a.available and self.pipe.enabled.get(a.name) else None
        st = r.state
        pick = advice_pick(adv, st)
        phase = self.pipe.tracker.phase
        if self.pipe.paused:
            status = "已暫停（F8）"
        elif r.error:
            status = r.error
        else:
            status = f"{phase or '偵測中'}  {r.fps:3.0f} FPS" + ("  ⏺ 錄影中" if self.pipe.recorder else "") \
                + ("  🤖 自動" if self.autoplay is not None and self.autoplay.enabled else "")
        if self.mode == "mini":
            waiting = (a.status if not a.available else f"{phase}：暫停建議" if phase != "對局中"
                       else "計算中…" if st is not None and st.my_turn else "等待出牌 / 鳴牌時機")
            self.mini.draw(pick, waiting, status)
        else:
            self.overlay.update(self.pipe.game_rect, self.pipe.capture._hwnd if not self.pipe.replay else None,
                                pick, r.snap, f"{a.name} F9" if phase == "對局中" and not self.pipe.paused
                                and not self.pipe.recorder else f"{a.name} F9  {status}")

    # ── actions ──────────────────────────────────────────────────────────────
    def _rerun_advisors(self):
        self.pipe.tracker.state.version += 1          # re-run advisors
        self.pipe._advise_wake.set()

    def _adv_toggled(self):
        for name, v in self.adv_vars.items():
            self.pipe.enabled[name] = v.get()
        self._rerun_advisors()

    def toggle_pause(self):
        self.pipe.set_paused(not self.pipe.paused)
        self.btn_pause.configure(text="▶ 繼續 F8" if self.pipe.paused else "⏸ 暫停 F8")

    def toggle_record(self):
        if self.pipe.recorder is None:
            p = self.pipe.start_recording()
            self.btn_rec.configure(text="⏹ 停止錄影 F7", fg=DANGER)
            self._show_toast(f"錄影中 → {p.relative_to(PROJECT_ROOT).as_posix()}")
        else:
            p = self.pipe.stop_recording()
            self.btn_rec.configure(text="⏺ 錄影 F7", fg=TEXT)
            self._show_toast(f"已存 {p.relative_to(PROJECT_ROOT).as_posix()}（含事件記錄）")

    def save_frame(self):
        p = self.pipe.save_frame()
        self._show_toast(f"已存 {p.relative_to(PROJECT_ROOT).as_posix()}" if p else "沒有畫面可存")

    def toggle_autoplay(self):
        self.autoplay.toggle()
        if self.autoplay.enabled and self.pipe.recorder is None:
            self.toggle_record()                    # every auto-played game is recorded for the offline replay

    def _show_toast(self, text):
        self.toast.configure(text=text)
        self._toast_until = time.time() + 3

    def close(self):
        if self.autoplay is not None:
            self.autoplay.stop()
        if self.pipe.recorder is not None:
            self.pipe.stop_recording()
        if self.mode == "full":
            self._save_position()
        self.mini.save_position()
        self.hotkeys.stop()
        self.pipe.stop()
        for a in self.advisors:
            if hasattr(a, "close"):
                a.close()                       # Mortal's worker process
        self.root.destroy()

    # ── refresh loop ─────────────────────────────────────────────────────────
    def tick(self):
        r = self.pipe.latest()
        try:
            ap = self.autoplay
            if ap is not None and ap.enabled and not self.pipe.replay:
                self.glow.update(self.pipe.game_rect, ap.user_busy())
            else:
                self.glow.hide()
            if self.mode != "full":
                self._compact(r)
                if self._toast_until and time.time() > self._toast_until:
                    self.toast.configure(text="")
                    self._toast_until = 0
                return
            if r.frame_id != self._last_frame_id:
                self._last_frame_id = r.frame_id
                self._draw_view(r)
            self._draw_status(r)
            st = r.state
            key = (st.version if st else -1, tuple((k, v.state_version, len(v.suggestions)) for k, v in r.advice.items()),
                   len(r.events))
            if key != self._last_info_key:
                self._last_info_key = key
                self._draw_info(st)
                self._draw_advice(st, r.advice)
                self._draw_log(r.events)
            if self._toast_until and time.time() > self._toast_until:
                self.toast.configure(text="")
                self._toast_until = 0
        finally:
            self.root.after(40, self.tick)

    def _draw_status(self, r):
        if self.pipe.paused:
            s = "● 已暫停"
        elif r.error:
            s = f"● {r.error}"
        else:
            n = r.snap.n_tiles() if r.snap else 0
            rule = "三麻" if r.sanma else "四麻"
            scene = (f"畫面 {SCENE_ZH.get(r.scene, r.scene)} {r.scene_ms:3.1f} ms   " if r.scene
                     else "（無畫面分類器）   ")
            s = (f"● {r.phase or '偵測中'}   {rule}   {r.fps:4.1f} FPS"
                 + ("   [回放模式]" if self.pipe.replay else "")
                 + f"\n  截圖 {r.capture_ms:4.1f} ms   偵測 {r.detect_ms:4.1f} ms   {scene}"
                 + f"\n  {n} 張牌   模型 {self.pipe.engine_name}"
                 + (f"\n  {self.autoplay.status}" if self.autoplay is not None else ""))
        fg = DANGER if r.error else WARN if (self.pipe.paused or (r.phase and r.phase != "對局中")) else BEST
        self.status.configure(text=s, fg=fg)
        self.ctx_label.configure(text=self._ctx_text())

    def _ctx_text(self) -> str:
        """Game info, all automatic: the on-screen reader (rule-checked), else the game flow."""
        ctx, tr, rd = self.pipe.ctx, self.pipe.tracker, self.pipe.info_reader
        if rd is not None and rd.info.valid:
            i = rd.info
            sc = "  ".join(f"{SEAT_NAMES[k]} {s}" for k, s in enumerate(i.scores) if s is not None)
            return (f"{'東南西北'[i.round_wind]}{i.kyoku}局 {i.honba}本場 立直{i.kyotaku} 余{i.left}   "
                    f"莊家 {SEAT_NAMES[ctx.dealer_seat]}  自風 {'東南西北'[ctx.seat_wind]}\n{sc}")
        dealer = SEAT_NAMES[tr.dealer] if tr.dealer is not None else "等待第一打"
        return f"莊家 {dealer}（由出牌順序）  自風 {'東南西北'[ctx.seat_wind]}\n對局資訊讀取中…"

    def _draw_view(self, r):
        if r.frame is None:
            self.view.itemconfigure(self.view_msg, text=r.error or "等待畫面…")
            return
        self.view.itemconfigure(self.view_msg, text="")
        img = r.frame.copy()
        if self.var_boxes.get() and r.snap:
            for t, z in r.snap.seat_of:
                x1, y1, x2, y2 = map(int, t.xyxy)
                low = t.conf < LOWCONF
                cv2.rectangle(img, (x1, y1), (x2, y2), (60, 60, 255) if low else zone_color(z), 3 if low else 2)
                if self.var_names.get() or low:
                    label = TILE_NAMES[t.tid] + (f" {t.conf:.2f}" if low else "")
                    cv2.putText(img, label, (x1, max(10, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                                (60, 60, 255) if low else (255, 255, 255), 1, cv2.LINE_AA)
            if r.snap.drawn is not None:
                x1, y1, x2, y2 = map(int, r.snap.drawn.xyxy)
                cv2.putText(img, "DRAW", (x1, y1 - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 230, 118), 1, cv2.LINE_AA)
        img = cv2.resize(img, (self.vw, self.vh), interpolation=cv2.INTER_AREA)
        self._photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        self.view.itemconfigure(self.view_img, image=self._photo)

    def _draw_info(self, st):
        cv = self.info
        cv.delete("all")
        if st is None:
            return
        y = 8
        hand = [t.tid for t in st.hand]
        turn = "  ◀ 輪到我出牌" if st.my_turn else ""
        cv.create_text(8, y, anchor="nw", text=f"手牌 {len(st.hand_tids())} 張{turn}",
                       fill=BEST if st.my_turn else TEXT, font=(FONT, 10, "bold"))
        y += 20
        low = [t.conf < LOWCONF for t in st.hand]
        sanma = self.pipe.tracker.sanma
        doras = {dora_of(d.tid, sanma) for d in st.dora}

        def is_dora(t):
            return t.tid in doras or getattr(t, "aka", False)
        tile_row(cv, 8, y, hand, w=24, h=33, gap=1, outline_fn=lambda i: DANGER if low[i] else
                 DORA if is_dora(st.hand[i]) else "#9e9e9e", aka_fn=lambda i: getattr(st.hand[i], "aka", False))
        if st.drawn is not None:
            draw_tile(cv, 8 + len(hand) * 25 + 8, y, st.drawn.tid, 24, 33, outline=BEST,
                      aka=getattr(st.drawn, "aka", False))
        self._legend(cv, 392, y - 21)
        y += 33 + 10

        for s in range(4):
            col = SEAT_HEX[s]
            riichi = "  立直" if st.riichi[s] else ""
            cv.create_rectangle(8, y + 2, 12, y + 14, fill=col, outline="")
            cv.create_text(16, y, anchor="nw", text=f"{SEAT_NAMES[s]}{riichi}", fill=col, font=(FONT, 9, "bold"))
            melds = [[t.tid for t in g] for g in st.melds[s]]
            if melds:
                mx = 392 - sum(len(g) * 17 + 6 for g in melds)
                for g in melds:
                    tile_row(cv, mx, y - 1, g, w=16, h=22, gap=1)
                    mx += len(g) * 17 + 6
            y += 22
            pond = [t.tid for t in st.ponds[s]]
            if pond:
                tg = self._pond_tsumogiri(s, pond)
                ptiles = st.ponds[s]
                y = tile_row(cv, 8, y, pond, w=18, h=25, gap=1, max_w=384,
                             outline_fn=lambda i, p=ptiles: DORA if is_dora(p[i]) else "#9e9e9e",
                             face_fn=lambda i, g=tg: TSUMOGIRI_FACE if g[i] else "",
                             aka_fn=lambda i, p=ptiles: getattr(p[i], "aka", False)) + 8
            else:
                cv.create_text(8, y, anchor="nw", text="（無棄牌）", fill=MUTED, font=(FONT, 8))
                y += 18
        cv.create_text(8, y, anchor="nw", text="寶牌指示", fill="#c850e6", font=(FONT, 9, "bold"))
        tile_row(cv, 70, y - 3, [t.tid for t in st.dora], w=18, h=25, gap=1)
        y += 28
        if y > int(cv["height"]):
            cv.create_text(392, int(cv["height"]) - 4, anchor="se", text="…", fill=MUTED)

    @staticmethod
    def _legend(cv, right, y):
        """Sample chips for the pond marks, right-aligned: [grey 5m] 摸切  [purple 5m] 寶牌."""
        x = right
        for label, kw in (("寶牌", dict(outline=DORA)), ("摸切", dict(face=TSUMOGIRI_FACE))):
            cv.create_text(x, y + 9, anchor="e", text=label, fill=TEXT, font=(FONT, 8))
            x -= 28 + 18
            draw_tile(cv, x, y - 2, 4, 16, 22, **kw)
            x -= 8
        cv.create_text(x, y + 9, anchor="e", text="牌河：", fill=MUTED, font=(FONT, 8))

    def _pond_tsumogiri(self, s: int, pond) -> list:
        """Per pond tile: True = tsumogiri, from this kyoku's discard actions in order (a discard that
        was called away is not in the pond, so the actions are matched by tile, in order)."""
        acts = []
        for a in list(self.pipe.tracker.history):
            if a.get("type") == "new_kyoku":
                acts = []
            elif a.get("type") == "discard" and a.get("seat") == s:
                acts.append(a)
        out, j = [], 0
        for tid in pond:
            k = j
            while k < len(acts) and acts[k]["tile"] != tid:
                k += 1
            if k < len(acts):
                out.append(acts[k].get("tsumogiri") is True)
                j = k + 1
            else:
                out.append(False)
        return out

    @staticmethod
    def _big_action(adv, st=None):
        """(text, colour) when Mortal wants more than a plain discard, else None."""
        if adv.call:
            c = adv.call
            if not c["options"] or c["best"] == "跳過":
                return None
            text, _, _, nxt = c["options"][0]
            aka = (c.get("next_aka") or [False])[0]
            return (f"{text}！" + (f"　之後打 {discard_text(st, nxt, aka)}" if nxt is not None else ""),
                    WIN_BG if text == "榮和" else CALL_BG)
        for key, (text, color) in BANNERS.items():
            if adv.summary.startswith(key):
                if key == "建議：立直" and adv.suggestions:
                    sg = adv.suggestions[0]
                    text += f"　打 {discard_text(st, sg.tid, sg.aka)}"
                return text, color
        return None

    def _banner(self, cv, y, text, color) -> int:
        """A loud strip for an action Mortal wants (riichi / call / win), so it is seen at a glance."""
        cv.create_rectangle(4, y, 396, y + 34, fill=color, outline="")
        cv.create_text(200, y + 17, text=text, fill="#111111", font=(FONT, 16, "bold"))
        return y + 40

    def _draw_advice(self, st, advice: dict):
        cv = self.advice
        cv.delete("all")
        y = 8
        cv.create_text(8, y, anchor="nw", text="打牌建議", fill=TEXT, font=(FONT, 10, "bold"))
        y += 22
        for a in self.advisors:
            adv = advice.get(a.name)
            big = self._big_action(adv, st) if adv is not None and self.pipe.enabled.get(a.name) else None
            if big is not None:
                y = self._banner(cv, y, *big)
            cv.create_text(8, y, anchor="nw", text=a.name, fill=BEST if adv else MUTED, font=(FONT, 9, "bold"))
            if not a.available:
                cv.create_text(90, y, anchor="nw", text=a.status, fill=MUTED, font=(FONT, 8), width=300)
                y += 30
                continue
            if not self.pipe.enabled.get(a.name):
                cv.create_text(90, y, anchor="nw", text="已關閉", fill=MUTED, font=(FONT, 8))
                y += 24
                continue
            if adv is None:
                phase = self.pipe.tracker.phase
                txt = (f"{phase}：暫停建議" if phase != "對局中" else
                       "等待出牌 / 鳴牌時機" if st is None or not st.my_turn else "計算中…")
                cv.create_text(90, y, anchor="nw", text=txt, fill=MUTED, font=(FONT, 8))
                y += 24
                continue
            if adv.call:
                y = self._draw_call(cv, y, adv)
                continue
            if big is None and st is not None and st.riichi[0]:
                # after my riichi every discard is the drawn tile: no discard list, only tsumo / kan / ron
                cv.create_text(90, y, anchor="nw", text="立直中：摸切即可，可和牌／槓時才提示", fill=WARN,
                               font=(FONT, 9, "bold"))
                y += 24
                continue
            cv.create_text(90, y, anchor="nw", text=f"{adv.summary}  ({adv.ms:.0f} ms)", fill=MUTED, font=(FONT, 8))
            y += 18
            x = 8
            for i, sg in enumerate(adv.suggestions[:7]):
                draw_tile(cv, x, y, sg.tid, 28, 38, outline=BEST if i == 0 else "#9e9e9e", mark=sg.label,
                          dim="退向" in sg.label, aka=sg.aka)
                x += 34
            y += 56
            if adv.suggestions:
                sg = adv.suggestions[0]           # which copy to cut: red or plain five, drawn tile or hand
                cv.create_text(8, y, anchor="nw", fill=BEST, font=(FONT, 10, "bold"), width=384,
                               text=f"打 {discard_text(st, sg.tid, sg.aka)}"
                                    + (f"　{sg.detail}" if sg.detail else ""))
                y += 24


    def _draw_call(self, cv, y, adv):
        """Answer to an opponent's discard: every legal option, best first, with its Q gap."""
        c = adv.call
        cv.create_text(90, y, anchor="nw", fill=MUTED, font=(FONT, 8),
                       text=f"{SEAT_NAMES[c['seat']]} 打出 → {adv.summary}  ({adv.ms:.0f} ms)")
        y += 18
        next_aka = c.get("next_aka") or [False] * len(c["options"])
        for i, (text, tiles, dq, nxt) in enumerate(c["options"][:4]):
            col = BEST if i == 0 else TEXT
            cv.create_text(8, y + 8, anchor="w", text=text, fill=col, font=(FONT, 11 if i == 0 else 9, "bold"))
            x = 52
            for t in tiles:
                draw_tile(cv, x, y, t, 20, 27, outline=col if t == c["tile"] else "#9e9e9e")
                x += 22
            if nxt is not None:                       # Mortal's discard right after this call
                cv.create_text(x + 4, y + 8, anchor="w", text="→打", fill=col, font=(FONT, 8))
                x += 26
                draw_tile(cv, x, y, nxt, 20, 27, outline=col, aka=next_aka[i])
                x += 22
            cv.create_text(x + 6, y + 8, anchor="w", text="最佳" if i == 0 else f"{dq:+.2f}",
                           fill=col, font=(FONT, 8))
            y += 31
        return y

    def _draw_log(self, events):
        self.log.delete(0, "end")
        colors = {"discard": TEXT, "call": WARN, "dora": "#c850e6", "draw": BEST, "new_kyoku": "#90caf9",
                  "fix": MUTED}
        for e in reversed(events[-60:]):
            self.log.insert("end", f"{time.strftime('%H:%M:%S', time.localtime(e.t))}  {e.text}")
            self.log.itemconfigure("end", fg=colors.get(e.kind, TEXT))

    def run(self):
        self.root.mainloop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default=str(DEFAULT_ENGINE),
                    help="TensorRT .engine or Ultralytics .pt (default: the .engine if usable, else best.pt)")
    ap.add_argument("--advisor", choices=["auto", "mortal", "discardnet", "none"], default="auto",
                    help="auto = Mortal-S42 when it is installed (scripts/setup_mortal.py), else DiscardNet")
    ap.add_argument("--mortal-device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--conf", type=float, default=0.28)
    ap.add_argument("--max-fps", type=float, default=30, help="cap the detection rate (0 = unlimited)")
    ap.add_argument("--view-scale", type=float, default=0.6)
    ap.add_argument("--replay", default=None, help="folder of saved frames to replay instead of the game")
    ap.add_argument("--topmost", action="store_true")
    ap.add_argument("--ui", choices=["full", "mini", "overlay"], default=None,
                    help="start view (default: the last one used); F9 switches while running")
    ap.add_argument("--autoplay", action="store_true",
                    help="enable F6 auto-play (friend room vs CPU only; stops for good in a ranked room)")
    ap.add_argument("--selftest", nargs=2, metavar=("SECONDS", "PNG"), help=argparse.SUPPRESS)
    TableApp(ap.parse_args()).run()


if __name__ == "__main__":
    main()
