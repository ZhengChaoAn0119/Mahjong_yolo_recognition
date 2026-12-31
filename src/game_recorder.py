"""Developer's recording: {"record": true} in dev_settings.json. Every game goes to recordings/<stamp>/ by itself, from
the first frame at a table until the last end screen is gone (or the app closes; with
play_again until the next table):

    <stamp>.mp4, _times.txt    the game window, 10 fps, and the wall time of every frame
    <stamp>_log.json           events, actions and every answer of the advisor
    clicks.jsonl               each click of auto-play (frame pixels, 1128x634), whether the game took it, status texts
    NNN_<reason>.png / .json   the picture and state whenever auto-play got stuck or a click had no effect

The user interface has no switch for it; installed, recordings are kept in the user's Videos folder, majsoulY/.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

from .autoplay import at_table, dev_setting, end_screen
from .recorder import REC_DIR


def wanted() -> bool:
    return dev_setting("record")


class GameRecorder:
    def __init__(self, pipe, auto, root: Path = REC_DIR):
        self.pipe, self.auto, self.root = pipe, auto, root
        self.on, self.failed, self.ended = False, False, False

    def update(self, r):
        """Called for every result. A failure (full disk ...) ends the recording, never the game."""
        try:
            if r.frame is None:
                return
            if self.on:
                self.ended = self.ended or (r.scene == "end" and end_screen(r.frame))
                # waiting for the next table after 再來一場 still belongs to this recording
                if self.ended and not end_screen(r.frame) and not (self.auto.enabled and self.auto.next_game):
                    self.close()
            elif not self.on and not self.failed and at_table(r):
                out = self.root / time.strftime("%Y%m%d_%H%M%S")
                out.mkdir(parents=True, exist_ok=True)
                self.pipe.start_recording(out_dir=out)
                self.auto.record_to(out)
                self.on, self.ended = True, False
        except Exception as e:
            self.failed, self.on = True, False
            print(f"recording: {type(e).__name__}: {e}", file=sys.stderr)

    def close(self):
        if not self.on:
            return
        self.on = False
        try:
            self.auto.record_to(None)
            self.pipe.stop_recording()
        except Exception as e:
            print(f"recording: {type(e).__name__}: {e}", file=sys.stderr)
