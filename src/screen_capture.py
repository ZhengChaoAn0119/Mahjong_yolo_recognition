"""
screen_capture.py
Capture the Mahjong Soul game window and return a numpy BGR array at 1128×634.

1128×634 is the game's actual content aspect ratio (confirmed: the game window
can be resized freely but is aspect-locked, no letterboxing) — resizing to this
ratio is a uniform scale, not a stretch. All coordinates in table_parser.py and
table_info.py are defined in this canonical space.

Priority chain:
  1. mss  — DXGI Desktop Duplication, captures WebGL/hardware-accelerated correctly (~15ms)
  2. win32 BitBlt — may return black for WebGL canvas, but available without extra deps
  3. PIL ImageGrab — slowest, same WebGL limitation as win32, always available
"""
from __future__ import annotations
from typing import Optional, Tuple
import threading

import numpy as np
import cv2

TARGET_W, TARGET_H = 1128, 634

# Substrings to match in window title (case-insensitive)
WINDOW_TITLES = ["mahjong soul", "雀魂", "majsoul"]

# Dev-tool / editor / terminal titles that can false-positive against
# WINDOW_TITLES (e.g. VS Code's title bar includes the open folder name,
# so a project folder called "majsoul_yolo" matches "majsoul").
WINDOW_TITLE_EXCLUDE = [
    "visual studio code", " - code", "code.exe",
    "windows powershell", "powershell.exe", "windows terminal",
    "cmd.exe", "claude code", "- claude", "— claude",
    "全桌辨識",           # table_app.py's own window (title must never match the game)
    "file explorer", "檔案總管",   # a project folder called majsoul... open in File Explorer
    "majsoul_yolo",
]


def pick_window(found: list) -> tuple:
    """The game among (hwnd, x, y, w, h) whose titles match: its window is locked to the game's proportions, a
    browser page or editor that only mentions the game is not. Then the largest."""
    return max(found, key=lambda f: (abs(f[3] / f[4] / (TARGET_W / TARGET_H) - 1) < 0.02, f[3] * f[4]))


class ScreenCapture:
    """Captures the game window and returns BGR uint8 array at TARGET_W×TARGET_H."""

    def __init__(self, prefer_window: bool = True):
        self._prefer_window = prefer_window
        self._hwnd: Optional[int] = None
        self._mss_ok = False
        self._mode = "pil"        # last-used mode: "mss" | "win32" | "pil"
        self._tls = threading.local()  # per-thread mss instance
        self._init_mss()
        # Set initial mode to reflect what will actually be used
        if self._mss_ok:
            self._mode = "mss"
        # Logical screen dimensions (used to compute DPI scale factor).
        # Read via Win32 so they match tkinter's coordinate space.
        try:
            import ctypes
            self._screen_w = ctypes.windll.user32.GetSystemMetrics(0)  # SM_CXSCREEN
            self._screen_h = ctypes.windll.user32.GetSystemMetrics(1)  # SM_CYSCREEN
        except Exception:
            self._screen_w = 1920
            self._screen_h = 1080

    # ── Initialisation ────────────────────────────────────────────────────────

    def _init_mss(self):
        try:
            import mss as _mss   # noqa: F401
            self._mss_ok = True
        except ImportError:
            self._mss_ok = False

    def _get_sct(self):
        """Return (or create) a thread-local mss instance."""
        if not hasattr(self._tls, "sct") or self._tls.sct is None:
            import mss as _mss
            self._tls.sct = _mss.mss()
        return self._tls.sct

    # ── Window discovery ──────────────────────────────────────────────────────

    def _find_game_window(self) -> Optional[Tuple[int, int, int, int]]:
        """
        Search for a visible window whose title contains one of WINDOW_TITLES.
        Returns (x, y, w, h) of the window's CLIENT AREA in screen coordinates
        (title bar / borders excluded — the client area is what's actually
        aspect-locked to the game's content ratio, GetWindowRect's chrome isn't).
        Also updates self._hwnd for win32 capture.
        """
        try:
            import win32gui
            found: list = []

            def _enum(hwnd, _):
                if not win32gui.IsWindowVisible(hwnd):
                    return
                title = win32gui.GetWindowText(hwnd).lower()
                if any(e in title for e in WINDOW_TITLE_EXCLUDE):
                    return
                if any(t in title for t in WINDOW_TITLES):
                    cx1, cy1, cx2, cy2 = win32gui.GetClientRect(hwnd)
                    w, h = cx2 - cx1, cy2 - cy1
                    x1, y1 = win32gui.ClientToScreen(hwnd, (cx1, cy1))
                    if w > 100 and h > 100:
                        found.append((hwnd, x1, y1, w, h))

            win32gui.EnumWindows(_enum, None)
            if found:
                hwnd, x, y, w, h = pick_window(found)
                self._hwnd = hwnd
                return (x, y, w, h)
        except Exception:
            pass
        return None

    # ── Main capture entry point ──────────────────────────────────────────────

    def capture(self) -> np.ndarray:
        """
        Capture and return BGR uint8 array resized to TARGET_W×TARGET_H.
        Tries mss first, then win32, then PIL.
        """
        rect = self._find_game_window() if self._prefer_window else None

        if self._mss_ok:
            return self._capture_mss(rect)

        if rect is not None:
            try:
                return self._capture_win32(rect)
            except Exception:
                pass

        return self._capture_pil(rect)

    def capture_window_native(self) -> Optional[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
        """
        Find the game window and capture it at its native (un-resized) resolution.
        Returns (img, (x, y, w, h)) in screen coordinates, or None if the window
        can't be found. Since the window is aspect-locked to TARGET_W:TARGET_H,
        any ROI defined in canonical (TARGET_W, TARGET_H) space can be mapped onto
        this image with a uniform scale.
        """
        rect = self._find_game_window()
        if rect is None:
            return None
        if self._mss_ok:
            return self._capture_mss(rect, resize=False), rect
        try:
            return self._capture_win32(rect, resize=False), rect
        except Exception:
            return self._capture_pil(rect, resize=False), rect

    # ── mss path ──────────────────────────────────────────────────────────────

    def _capture_mss(self, rect: Optional[Tuple[int, int, int, int]],
                      resize: bool = True) -> np.ndarray:
        sct = self._get_sct()
        if rect is not None:
            x, y, w, h = rect
            monitor = {"top": y, "left": x, "width": w, "height": h}
        else:
            monitor = sct.monitors[1]   # primary monitor

        bgra = np.array(sct.grab(monitor), dtype=np.uint8)
        img = bgra[:, :, :3]   # BGRA → BGR (drop alpha)
        if resize and (img.shape[1] != TARGET_W or img.shape[0] != TARGET_H):
            img = cv2.resize(img, (TARGET_W, TARGET_H))
        self._mode = "mss"
        return img

    # ── win32 BitBlt path ─────────────────────────────────────────────────────

    def _capture_win32(self, rect: Tuple[int, int, int, int],
                        resize: bool = True) -> np.ndarray:
        import win32gui, win32ui, win32con
        x, y, w, h = rect
        hwnd = self._hwnd if self._hwnd else win32gui.GetDesktopWindow()

        hwnd_dc  = win32gui.GetWindowDC(hwnd)
        mfc_dc   = win32ui.CreateDCFromHandle(hwnd_dc)
        save_dc  = mfc_dc.CreateCompatibleDC()
        bmp      = win32ui.CreateBitmap()
        bmp.CreateCompatibleBitmap(mfc_dc, w, h)
        save_dc.SelectObject(bmp)
        save_dc.BitBlt((0, 0), (w, h), mfc_dc, (0, 0), win32con.SRCCOPY)

        bmp_info = bmp.GetInfo()
        bmp_str  = bmp.GetBitmapBits(True)
        img = np.frombuffer(bmp_str, dtype=np.uint8)
        img = img.reshape((bmp_info["bmHeight"], bmp_info["bmWidth"], 4))
        img = img[:, :, :3].copy()   # BGRA → BGR

        save_dc.DeleteDC()
        mfc_dc.DeleteDC()
        win32gui.ReleaseDC(hwnd, hwnd_dc)
        bmp.DeleteObject()

        if resize and (img.shape[1] != TARGET_W or img.shape[0] != TARGET_H):
            img = cv2.resize(img, (TARGET_W, TARGET_H))
        self._mode = "win32"
        return img

    # ── PIL fallback ──────────────────────────────────────────────────────────

    def _capture_pil(self, rect: Optional[Tuple[int, int, int, int]],
                      resize: bool = True) -> np.ndarray:
        from PIL import ImageGrab
        if rect is not None:
            x, y, w, h = rect
            pil_img = ImageGrab.grab(bbox=(x, y, x + w, y + h))
        else:
            pil_img = ImageGrab.grab()
        img = np.array(pil_img, dtype=np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        if resize and (img.shape[1] != TARGET_W or img.shape[0] != TARGET_H):
            img = cv2.resize(img, (TARGET_W, TARGET_H))
        self._mode = "pil"
        return img

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def is_valid_frame(img: np.ndarray) -> bool:
        """Returns False if the frame is all-black (WebGL capture may fail with BitBlt)."""
        return float(img.mean()) > 5.0
