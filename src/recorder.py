"""Session recorder for validation: the live game at a fixed rate into an .mp4, plus the
App's own event log at stop, so a hand can be checked action by action afterwards
(Majsoul has no downloadable game log). Encoding runs on its own thread; when it falls
behind, frames are dropped rather than slowing detection."""
from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path

import cv2

from .user_dir import recordings_dir

REC_DIR = recordings_dir()


class Recorder:
    def __init__(self, fps: float = 10.0, out_dir: Path = REC_DIR):
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.path = out_dir / f"{stamp}.mp4"
        self.times_path = out_dir / f"{stamp}_times.txt"   # wall time of every written frame
        self.fps = fps
        self.t0 = time.time()
        self._q: queue.Queue = queue.Queue(maxsize=30)
        self._last = 0.0
        self.frames = 0
        self.dropped = 0
        self._writer = None
        self._times = []
        self._t = threading.Thread(target=self._run, name="Recorder", daemon=True)
        self._t.start()

    def push(self, frame, now: float | None = None):
        now = time.time() if now is None else now
        if now - self._last < 0.9 / self.fps:
            return
        self._last = now
        try:
            self._q.put_nowait((now, frame.copy()))
        except queue.Full:
            self.dropped += 1

    def _run(self):
        while True:
            item = self._q.get()
            if item is None:
                break
            t, f = item
            if self._writer is None:
                h, w = f.shape[:2]
                self._writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
            self._writer.write(f)
            self._times.append(t)
            self.frames += 1
        if self._writer is not None:
            self._writer.release()
        self.times_path.write_text("\n".join(f"{t:.3f}" for t in self._times))

    def stop(self, events=None, actions=None, advice=None, debug=None) -> Path:
        self._q.put(None)
        self._t.join(timeout=10)
        log = {"video": self.path.name, "fps": self.fps, "frames": self.frames, "dropped": self.dropped,
               "events": [{"t": e.t, "kind": e.kind, "text": e.text} for e in (events or [])],
               "actions": list(actions or []),
               "advice": list(advice or []),          # src/advice_log.py records (one per decision)
               "debug": list(debug or [])}            # tracker readings before each rule-breaking fix
        self.path.with_name(self.path.stem + "_log.json").write_text(
            json.dumps(log, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        return self.path
