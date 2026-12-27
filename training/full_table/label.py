"""
Semi-automatic labeling of full-table frames. For each new frame in dataset/full_table/images_raw/ the
current model drafts boxes and classes; you only fix what is wrong (reclass, delete, draw or stamp boxes).
Saving writes YOLO labels to dataset/full_table/{images,labels}/train/ and, every few frames, fine-tunes
the model in the background (finetune.py), so the drafts keep getting better during a session.

    python training/full_table/label.py
    python training/full_table/label.py --conf 0.15 --no-auto-retrain
"""
import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import tkinter as tk
from PIL import Image, ImageTk
from ultralytics import YOLO

from common import BEST, DATASET, NAMES as MODEL_NAMES, PROJECT_ROOT, RUNS, images
from src.tile_codec import MODEL_TO_TILE, TILE_NAMES

RAW_DIR = DATASET / "images_raw"
IMG_DIR = DATASET / "images" / "train"
LBL_DIR = DATASET / "labels" / "train"
FINETUNE_SCRIPT = Path(__file__).with_name("finetune.py")
INCREMENTAL_WEIGHTS = RUNS / "incremental" / "weights" / "best.pt"
IOU_THRESH = 0.35

SCALE   = 1.5
BOX_COLOR      = "#2ecc71"
BOX_COLOR_SEL  = "#e74c3c"
BOX_COLOR_NEW  = "#f1c40f"
BOX_COLOR_REF  = "#3498db"
MARQUEE_COLOR  = "#ffffff"

# Tkinter event.state modifier bitmasks (Windows)
MOD_SHIFT   = 0x0001
MOD_CONTROL = 0x0004
MOD_ALT     = 0x20000


def ensure_dirs():
    for d in (RAW_DIR, IMG_DIR, LBL_DIR):
        d.mkdir(parents=True, exist_ok=True)


def yolo_line(cls_id: int, xyxy, img_w: int, img_h: int) -> str:
    x1, y1, x2, y2 = xyxy
    cx = ((x1 + x2) / 2) / img_w
    cy = ((y1 + y2) / 2) / img_h
    w  = (x2 - x1) / img_w
    h  = (y2 - y1) / img_h
    return f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


class ReviewApp:
    def __init__(self, model_path: Path, conf: float,
                 retrain_every: int = 1, retrain_epochs: int = 15,
                 auto_retrain: bool = True):
        ensure_dirs()
        self.model = YOLO(str(model_path))
        self.conf = conf
        self.queue = self._build_queue()
        self.idx = -1

        # Incremental-retrain state: after every `retrain_every` saves, a
        # background subprocess fine-tunes from the currently-loaded weights
        # on everything labeled so far, and once it finishes the model here
        # hot-swaps to the improved checkpoint — draft quality should keep
        # climbing over the session instead of staying fixed at the starting
        # model's accuracy. Runs async so it never blocks labeling; if a save
        # happens while a retrain is still in flight, it just accumulates
        # toward the next round instead of overlapping.
        self._current_weights = Path(model_path)
        self._retrain_every   = max(1, retrain_every)
        self._retrain_epochs  = retrain_epochs
        self._auto_retrain    = auto_retrain
        self._saves_since_retrain = 0
        self._retrain_proc    = None
        self._retrain_round   = 0

        self.boxes = []
        self.selected: set[int] = set()   # multi-select
        self._last_clicked = None         # index used as the Alt-stamp size/class reference
        self.img_bgr = None
        self.img_path = None
        self._drag_start = None
        self._drag_id = None
        self._drag_mode = None            # "new_box" (Shift+drag) | "marquee" (plain drag)
        self._drag_ctrl = False           # marquee started with Ctrl held → union with selection

        self.root = tk.Tk()
        self.root.title("Full Table Label Review")
        self.root.configure(bg="#12121f")

        # Fit the window to the screen regardless of image/SCALE size — controls
        # are pinned via pack(side="bottom") below so they're always reachable,
        # and the image area scrolls if it doesn't fit.
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        win_w = min(1280, screen_w - 80)
        win_h = min(860, screen_h - 100)
        self.root.geometry(f"{win_w}x{win_h}")
        self.root.minsize(640, 480)

        # ── Controls (packed bottom-up first so they always keep their space) ──
        controls = tk.Frame(self.root, bg="#12121f")
        controls.pack(side="bottom", fill="x")

        hint = ("Click=select one | Ctrl+Click=add/remove from selection | "
                "Drag empty=marquee-select (like Explorer) | Del=delete all selected | "
                "Shift+Drag empty=draw new box | Alt+Click empty=stamp a copy of the "
                "reference box (blue outline) at that spot, same size+class")
        tk.Label(controls, text=hint, fg="#666", bg="#12121f", font=("Consolas", 9),
                 wraplength=win_w - 20, justify="left").pack(anchor="w", padx=6, pady=(0, 6))

        btn_row = tk.Frame(controls, bg="#12121f")
        btn_row.pack(fill="x", padx=6, pady=(0, 6))
        tk.Button(btn_row, text="Skip [N]", command=self.load_next).pack(side="left")
        tk.Button(btn_row, text="Not play [X]", command=self.not_play).pack(side="left", padx=(6, 0))
        tk.Button(btn_row, text="Save & Next", command=self.save_and_next,
                  bg="#2ecc71", font=("Consolas", 11, "bold")).pack(side="left", padx=6, fill="x", expand=True)
        tk.Button(btn_row, text="Finetune Now", command=lambda: self._start_retrain(force=True)
                  ).pack(side="left", padx=(6, 0))
        tk.Button(btn_row, text="Quit [Q]", command=self.root.destroy).pack(side="right")

        self.retrain_status = tk.StringVar(value="")
        tk.Label(controls, textvariable=self.retrain_status, fg="#3498db", bg="#12121f",
                 font=("Consolas", 9)).pack(anchor="w", padx=6)

        entry_row = tk.Frame(controls, bg="#12121f")
        entry_row.pack(fill="x", padx=6)
        tk.Label(entry_row, text="class:", fg="#ccc", bg="#12121f",
                 font=("Consolas", 11)).pack(side="left")
        self.cls_var = tk.StringVar()
        entry = tk.Entry(entry_row, textvariable=self.cls_var, font=("Consolas", 12), width=10)
        entry.pack(side="left", padx=6)
        entry.bind("<Return>", lambda e: self._apply_class())
        tk.Button(entry_row, text="Apply", command=self._apply_class).pack(side="left")
        tk.Button(entry_row, text="Delete Box [Del]", command=self._delete_selected).pack(side="left", padx=(12, 0))

        self.status = tk.StringVar()
        tk.Label(controls, textvariable=self.status, fg="#9fd", bg="#12121f",
                 font=("Consolas", 10), justify="left").pack(anchor="w", padx=6, pady=(6, 0))

        self.root.bind("<Delete>", lambda e: self._delete_selected()
                        if self.root.focus_get() is not entry else None)
        self.root.bind("<BackSpace>", lambda e: self._delete_selected()
                        if self.root.focus_get() is not entry else None)
        # Guarded by focus check: these single-letter shortcuts must not fire while
        # the class entry has focus, since 'n'/'q' are also valid text a class name
        # could start with typing through (e.g. "north").
        self.root.bind("<n>", lambda e: self.load_next()
                        if self.root.focus_get() is not entry else None)
        self.root.bind("<q>", lambda e: self.root.destroy()
                        if self.root.focus_get() is not entry else None)
        self.root.bind("<x>", lambda e: self.not_play()
                        if self.root.focus_get() is not entry else None)

        # ── Image area: scrollable, fills whatever space controls left behind ──
        canvas_frame = tk.Frame(self.root, bg="#12121f")
        canvas_frame.pack(side="top", fill="both", expand=True, padx=6, pady=6)

        vbar = tk.Scrollbar(canvas_frame, orient="vertical")
        hbar = tk.Scrollbar(canvas_frame, orient="horizontal")
        self.canvas = tk.Canvas(canvas_frame, bg="#000000", highlightthickness=0,
                                 yscrollcommand=vbar.set, xscrollcommand=hbar.set)
        vbar.config(command=self.canvas.yview)
        hbar.config(command=self.canvas.xview)
        vbar.pack(side="right", fill="y")
        hbar.pack(side="bottom", fill="x")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)

        self.load_next()
        self.root.mainloop()

    def _build_queue(self):
        labeled = {p.stem for s in ("train", "val") for p in images(s)}
        return sorted(p for p in RAW_DIR.glob("*.png") if p.stem not in labeled)

    def not_play(self):
        """Result / lobby / animation screen: out of the queue for good (images_raw/skipped)."""
        if self.img_path is None or not self.img_path.exists():
            return
        dst = RAW_DIR / "skipped"
        dst.mkdir(exist_ok=True)
        self.img_path.rename(dst / self.img_path.name)
        self.load_next()

    def load_next(self):
        self.idx += 1
        if self.idx >= len(self.queue):
            self.status.set(f"Done — no more unlabeled images in {RAW_DIR}")
            self.boxes = []
            self._redraw()
            return
        self.img_path = self.queue[self.idx]
        self.img_bgr = cv2.imread(str(self.img_path))
        h, w = self.img_bgr.shape[:2]

        # Images are already grayscale-3ch (saved that way by capture.py),
        # matching production preprocessing — no extra conversion needed here.
        # agnostic_nms=True: Ultralytics' default NMS only suppresses overlapping
        # boxes of the SAME predicted class. On this out-of-distribution full-frame
        # input the model sometimes wavers between two similar classes for one
        # physical tile (e.g. "7p"/"8p" both firing on the same spot) — since
        # they're different classes, per-class NMS lets both survive, showing up
        # as the same tile labeled twice. Class-agnostic NMS suppresses purely by
        # overlap, keeping only the single highest-confidence box per location.
        r = self.model(self.img_bgr, conf=self.conf, iou=IOU_THRESH, imgsz=1120,
                       agnostic_nms=True, max_det=150, verbose=False)[0]
        self.boxes = []
        for b in r.boxes:
            mid = int(b.cls[0])
            name = TILE_NAMES[int(MODEL_TO_TILE[mid])]
            xyxy = tuple(float(v) for v in b.xyxy[0])
            self.boxes.append({"cls": name, "xyxy": xyxy})
        self.boxes.sort(key=lambda d: (d["xyxy"][1], d["xyxy"][0]))
        self.selected = set()
        self._last_clicked = None
        self.status.set(f"[{self.idx + 1}/{len(self.queue)}] {self.img_path.name}  "
                         f"({w}x{h})  draft boxes: {len(self.boxes)}")
        self._redraw()

    def _redraw(self):
        if self.img_bgr is None:
            return
        h, w = self.img_bgr.shape[:2]
        disp_w, disp_h = int(w * SCALE), int(h * SCALE)
        disp = cv2.resize(self.img_bgr, (disp_w, disp_h))
        pil = Image.fromarray(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB))
        self._photo = ImageTk.PhotoImage(pil)
        # Canvas keeps whatever size the frame/pack gives it — scrollregion (not
        # canvas width/height) defines the pannable content area, so the window
        # never has to grow to fit the full image.
        self.canvas.config(scrollregion=(0, 0, disp_w, disp_h))
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self._photo)

        for i, box in enumerate(self.boxes):
            x1, y1, x2, y2 = box["xyxy"]
            cx1, cy1 = x1 * SCALE, y1 * SCALE
            cx2, cy2 = x2 * SCALE, y2 * SCALE
            if i in self.selected:
                color = BOX_COLOR_SEL
            elif i == self._last_clicked:
                color = BOX_COLOR_REF
            else:
                color = BOX_COLOR
            self.canvas.create_rectangle(cx1, cy1, cx2, cy2, outline=color, width=1)
            self.canvas.create_text(cx1 + 1, cy1 - 8, text=f"{i}:{box['cls']}",
                                     fill=color, anchor="nw", font=("Consolas", 8))

    def _hit_test(self, ix, iy):
        for i, box in enumerate(self.boxes):
            x1, y1, x2, y2 = box["xyxy"]
            if x1 <= ix <= x2 and y1 <= iy <= y2:
                return i
        return None

    def _select_single(self, i):
        self.selected = {i}
        self._last_clicked = i
        self.cls_var.set(self.boxes[i]["cls"])

    def _stamp_ref_box(self, cx, cy):
        """Alt+Click: duplicate the reference box's size+class, centered at (cx, cy)."""
        if self._last_clicked is None or self._last_clicked >= len(self.boxes):
            self.status.set("Alt+Click needs a reference box — click one first (it outlines blue).")
            return
        ref = self.boxes[self._last_clicked]
        rx1, ry1, rx2, ry2 = ref["xyxy"]
        rw, rh = rx2 - rx1, ry2 - ry1
        xyxy = (cx - rw / 2, cy - rh / 2, cx + rw / 2, cy + rh / 2)
        new_box = {"cls": ref["cls"], "xyxy": xyxy}
        self.boxes.append(new_box)
        new_idx = len(self.boxes) - 1
        self.boxes.sort(key=lambda d: (d["xyxy"][1], d["xyxy"][0]))
        new_idx = next(i for i, b in enumerate(self.boxes) if b is new_box)
        self.selected = {new_idx}
        # _last_clicked deliberately NOT moved to the new stamp — stays on the
        # original reference so repeated Alt+Clicks keep using the same size.
        self.cls_var.set(new_box["cls"])
        self._redraw()

    def _on_press(self, event):
        # canvasx/canvasy (not event.x/event.y) account for scroll offset now
        # that the canvas is scrollable.
        ix = self.canvas.canvasx(event.x) / SCALE
        iy = self.canvas.canvasy(event.y) / SCALE
        alt = bool(event.state & MOD_ALT)
        ctrl = bool(event.state & MOD_CONTROL)
        shift = bool(event.state & MOD_SHIFT)

        if alt:
            self._drag_start = None
            self._stamp_ref_box(ix, iy)
            return

        hit = self._hit_test(ix, iy)
        if hit is not None:
            if ctrl:
                if hit in self.selected:
                    self.selected.discard(hit)
                else:
                    self.selected.add(hit)
                self._last_clicked = hit
                if len(self.selected) == 1:
                    self.cls_var.set(self.boxes[next(iter(self.selected))]["cls"])
            else:
                self._select_single(hit)
            self._drag_start = None
            self._redraw()
        else:
            self._drag_start = (ix, iy)
            self._drag_mode = "new_box" if shift else "marquee"
            self._drag_ctrl = ctrl  # marquee: union with existing selection if held

    def _on_drag(self, event):
        if self._drag_start is None:
            return
        if self._drag_id:
            self.canvas.delete(self._drag_id)
        sx, sy = self._drag_start[0] * SCALE, self._drag_start[1] * SCALE
        cx, cy = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        if self._drag_mode == "new_box":
            self._drag_id = self.canvas.create_rectangle(
                sx, sy, cx, cy, outline=BOX_COLOR_NEW, width=2, dash=(4, 2))
        else:
            self._drag_id = self.canvas.create_rectangle(
                sx, sy, cx, cy, outline=MARQUEE_COLOR, width=1, dash=(2, 2))

    def _on_release(self, event):
        if self._drag_start is None:
            return
        ix2 = self.canvas.canvasx(event.x) / SCALE
        iy2 = self.canvas.canvasy(event.y) / SCALE
        x1, y1 = self._drag_start
        x2, y2 = ix2, iy2
        mode = self._drag_mode
        self._drag_start = None
        self._drag_mode = None
        if self._drag_id:
            self.canvas.delete(self._drag_id)
            self._drag_id = None

        rx1, ry1, rx2, ry2 = min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)
        if (rx2 - rx1) < 3 or (ry2 - ry1) < 3:
            if mode == "marquee":
                self.selected = set()   # plain click on empty space = deselect
                self._redraw()
            return

        if mode == "new_box":
            new_box = {"cls": "", "xyxy": (rx1, ry1, rx2, ry2)}
            self.boxes.append(new_box)
            self.boxes.sort(key=lambda d: (d["xyxy"][1], d["xyxy"][0]))
            new_idx = next(i for i, b in enumerate(self.boxes) if b is new_box)
            self.selected = {new_idx}
            self._last_clicked = new_idx
            self.cls_var.set("")
            self._redraw()
        else:  # marquee select — box selected if it intersects the drag rectangle
            hit = {i for i, b in enumerate(self.boxes)
                   if not (b["xyxy"][2] < rx1 or b["xyxy"][0] > rx2
                           or b["xyxy"][3] < ry1 or b["xyxy"][1] > ry2)}
            if getattr(self, "_drag_ctrl", False):
                self.selected |= hit
            else:
                self.selected = hit
            if hit:
                self._last_clicked = min(hit)
            self.status.set(f"selected {len(self.selected)} box(es)")
            self._redraw()

    def _apply_class(self):
        if not self.selected:
            return
        name = self.cls_var.get().strip().lower()
        if name not in MODEL_NAMES:
            self.status.set(f"'{name}' is not a valid class — must be one of {MODEL_NAMES}")
            return
        for i in self.selected:
            self.boxes[i]["cls"] = name
        self._redraw()

    def _delete_selected(self):
        if not self.selected:
            return
        n = len(self.selected)
        for i in sorted(self.selected, reverse=True):
            del self.boxes[i]
        self.selected = set()
        self._last_clicked = None
        self.status.set(f"deleted {n} box(es)")
        self._redraw()

    def save_and_next(self):
        if self.img_bgr is None:
            return
        empties = [i for i, b in enumerate(self.boxes) if not b["cls"]]
        if empties:
            self.status.set(f"Box(es) {empties} have no class set — fix before saving")
            return
        h, w = self.img_bgr.shape[:2]
        lines = [yolo_line(MODEL_NAMES.index(b["cls"]), b["xyxy"], w, h) for b in self.boxes]

        img_out = IMG_DIR / self.img_path.name
        lbl_out = LBL_DIR / (self.img_path.stem + ".txt")
        cv2.imwrite(str(img_out), self.img_bgr)
        lbl_out.write_text("\n".join(lines) + ("\n" if lines else ""))
        for cache in DATASET.rglob("*.cache"):          # Ultralytics label cache would be stale
            cache.unlink()
        self.status.set(f"saved {img_out.name} ({len(lines)} tiles)")

        self._saves_since_retrain += 1
        if self._auto_retrain and self._saves_since_retrain >= self._retrain_every:
            self._start_retrain()

        self.load_next()

    # ── Incremental background fine-tune ────────────────────────────────────
    def _start_retrain(self, force: bool = False):
        if self._retrain_proc is not None:
            if force:
                self.retrain_status.set("still fine-tuning the previous round — will pick up your new labels next round")
            return
        n_labeled = len(images("train"))
        if n_labeled == 0:
            if force:
                self.retrain_status.set("nothing labeled yet — save at least one image first")
            return
        self._saves_since_retrain = 0
        self._retrain_round += 1
        cmd = [sys.executable, str(FINETUNE_SCRIPT),
               "--base-weights", str(self._current_weights),
               "--epochs", str(self._retrain_epochs)]
        self._retrain_proc = subprocess.Popen(
            cmd, cwd=str(PROJECT_ROOT),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.retrain_status.set(f"fine-tuning round {self._retrain_round} in background "
                                 f"({n_labeled} labeled images so far)…")
        self.root.after(3000, self._poll_retrain)

    def _poll_retrain(self):
        if self._retrain_proc is None:
            return
        rc = self._retrain_proc.poll()
        if rc is None:
            self.root.after(3000, self._poll_retrain)
            return
        self._retrain_proc = None
        if rc == 0 and INCREMENTAL_WEIGHTS.exists():
            self.model = YOLO(str(INCREMENTAL_WEIGHTS))
            self._current_weights = INCREMENTAL_WEIGHTS
            self.retrain_status.set(f"model updated (round {self._retrain_round}) — "
                                     f"drafts on the next images should be better")
        else:
            self.retrain_status.set(f"fine-tune round {self._retrain_round} failed (exit {rc}) — "
                                     f"still using the previous model")


if __name__ == "__main__":
    # Resume from a previous session's fine-tuned weights if they exist,
    # instead of always restarting from the original base model.
    _default_model = str(INCREMENTAL_WEIGHTS) if INCREMENTAL_WEIGHTS.exists() else str(BEST)

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=_default_model)
    ap.add_argument("--conf", type=float, default=0.15,
                     help="draft detection confidence (low = more candidates to review, "
                          "including the wall-tile false positives you'll want to delete)")
    ap.add_argument("--retrain-every", type=int, default=1,
                     help="fine-tune in the background after this many saved labels "
                          "(default 1 — safe because it's async and won't overlap "
                          "if a previous round is still running)")
    ap.add_argument("--retrain-epochs", type=int, default=15)
    ap.add_argument("--no-auto-retrain", action="store_true",
                     help="disable automatic background fine-tuning; use the "
                          "'Finetune Now' button to trigger it manually instead")
    args = ap.parse_args()
    if args.model == _default_model and _default_model == str(INCREMENTAL_WEIGHTS):
        print(f"Resuming from previous fine-tuned weights: {INCREMENTAL_WEIGHTS}")
    ReviewApp(Path(args.model), args.conf,
              retrain_every=args.retrain_every,
              retrain_epochs=args.retrain_epochs,
              auto_retrain=not args.no_auto_retrain)
