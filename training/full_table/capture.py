"""
Capture full-table Mahjong Soul frames for labeling. The game window is found automatically, resized to
the canonical 1128x634 frame and saved as grayscale, exactly what the detector sees in the App.

    python training/full_table/capture.py        # C / Space = save, Q / Esc = quit

Bring the game to the foreground yourself first. Output: dataset/full_table/images_raw/<NNNN>.png
"""
import cv2
import tkinter as tk
from PIL import Image, ImageTk

from common import DATASET
from src.screen_capture import ScreenCapture, TARGET_H, TARGET_W

OUT_DIR = DATASET / "images_raw"
OUT_DIR.mkdir(parents=True, exist_ok=True)

POLL_MS = 500
PREVIEW_W, PREVIEW_H = 940, 528  # 1128x634 scaled down for the preview window


class CaptureApp:
    def __init__(self):
        self.capture = ScreenCapture(prefer_window=True)
        self.frame = None  # last captured canonical grayscale-3ch frame

        existing = list(OUT_DIR.rglob("*.png")) + list((DATASET / "images").rglob("*.*"))
        self.next_idx = max((int(p.stem) for p in existing if p.stem.isdigit()), default=0) + 1

        self.root = tk.Tk()
        self.root.title("Capture Full Table")
        self.root.configure(bg="#12121f")

        self.status = tk.StringVar(value="waiting for game window…")
        tk.Label(self.root, textvariable=self.status, fg="#9fd", bg="#12121f",
                 font=("Consolas", 10)).pack(anchor="w", padx=6, pady=(6, 0))

        self.canvas = tk.Canvas(self.root, width=PREVIEW_W, height=PREVIEW_H,
                                 bg="#000000", highlightthickness=0)
        self.canvas.pack(padx=6, pady=6)

        btn_row = tk.Frame(self.root, bg="#12121f")
        btn_row.pack(fill="x", padx=6, pady=6)
        tk.Button(btn_row, text="Capture [C]", command=self.do_capture,
                  bg="#2ecc71", font=("Consolas", 12, "bold")).pack(side="left", fill="x", expand=True)
        tk.Button(btn_row, text="Quit [Q]", command=self.root.destroy).pack(side="right")

        self.root.bind("<c>", lambda e: self.do_capture())
        self.root.bind("<space>", lambda e: self.do_capture())
        self.root.bind("<q>", lambda e: self.root.destroy())
        self.root.bind("<Escape>", lambda e: self.root.destroy())

        self._poll()
        self.root.mainloop()

    def _poll(self):
        native = self.capture.capture_window_native()
        if native is None:
            self.status.set(f"game window not found — bring it to the foreground  "
                             f"(next save: {self.next_idx:04d}.png)")
        else:
            raw, (wx, wy, ww, wh) = native
            if ScreenCapture.is_valid_frame(raw):
                canon = cv2.resize(raw, (TARGET_W, TARGET_H))
                self.frame = cv2.cvtColor(cv2.cvtColor(canon, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
                disp = cv2.resize(self.frame, (PREVIEW_W, PREVIEW_H))
                pil = Image.fromarray(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB))
                self._photo = ImageTk.PhotoImage(pil)
                self.canvas.delete("all")
                self.canvas.create_image(0, 0, anchor="nw", image=self._photo)
                self.status.set(f"window {ww}x{wh}  —  next save: {self.next_idx:04d}.png  "
                                 f"({len(list(OUT_DIR.glob('*.png')))} captured so far)")
            else:
                self.status.set("black frame — window occluded or capture failed")
        self.root.after(POLL_MS, self._poll)

    def do_capture(self):
        if self.frame is None:
            return
        out_path = OUT_DIR / f"{self.next_idx:04d}.png"
        cv2.imwrite(str(out_path), self.frame)
        self.status.set(f"saved {out_path.name}")
        self.next_idx += 1


if __name__ == "__main__":
    CaptureApp()
