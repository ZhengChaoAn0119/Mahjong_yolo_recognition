"""
core_service.py
The app's core without a window: reads the table, advises and (when told to) plays. A user interface starts it and
talks to it over stdin / stdout, one JSON object per line.

    in   {"cmd": "suggest", "on": true}      show suggestions
         {"cmd": "auto", "on": true}         auto-play (friend rooms only; no command changes that)
         {"cmd": "stop"}                     both off, now
         {"cmd": "quit"}
    out  {"type": "ready", "advisor": "Mortal", "auto": true, "protocol": 1}
         {"type": "view", ...}               src/view.py, sent when it changes
         {"type": "auto", "on": false, "code": "ranked", "text": "..."}     auto-play switched on / off;
                                          code: why it stopped or waits, see reason()
         {"type": "error", "text": "..."}

When stdin closes (the UI ended or crashed) auto-play stops and the core exits, so nothing is left running.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import threading
import time
from pathlib import Path

PROTOCOL = 1
ROOT = Path(__file__).resolve().parent


def reason(text: str) -> str:
    """Why auto-play stopped or waits, as a word a user interface can translate; "" when there is nothing to tell."""
    from src.autoplay import RANKED_REFUSED
    if text == RANKED_REFUSED:
        return "ranked"
    for part, code in (("不在最前面", "lost_focus"), ("錯誤", "error"), ("需要 Mortal", "no_model"), ("擋住", "covered")):
        if part in text:
            return code
    return ""


def auto_msg(on: bool, text: str) -> dict:
    return {"type": "auto", "on": on, "code": reason(text), "text": text}


class Service:
    def __init__(self, pipe, auto, send, suggest: bool = False, can_auto: bool = True, rec=None):
        self.pipe, self.auto, self.send, self.suggest, self.can_auto = pipe, auto, send, suggest, can_auto
        self.rec = rec                                   # src/game_recorder.py, the developer's recording
        self.done = threading.Event()
        self._last = None

    def handle(self, msg: dict):
        cmd, on = msg.get("cmd"), bool(msg.get("on"))
        if cmd == "suggest":
            self.suggest = on
        elif cmd == "auto":
            if on and not self.can_auto:
                self.send(auto_msg(False, "自動打牌需要 Mortal，目前無法使用"))
            elif on != self.auto.enabled:
                self.auto.toggle()                       # reports the outcome, and why when it refuses
            else:
                self.send(auto_msg(on, self.auto.status))
        elif cmd == "stop":
            self.suggest = False
            if self.auto.enabled:
                self.auto.toggle()
            else:
                self.send(auto_msg(False, self.auto.status))
        elif cmd == "quit":
            self.done.set()
        else:
            self.send({"type": "error", "text": f"unknown cmd: {cmd!r}"})

    def read(self, lines):
        """Runs until the UI closes the pipe."""
        for line in lines:
            if self.done.is_set():
                break
            if not line.strip():
                continue
            try:
                msg = json.loads(line)
                if not isinstance(msg, dict):
                    raise ValueError("not an object")
                self.handle(msg)
            except Exception as e:                       # one bad line must not take the stop command down with it
                self.send({"type": "error", "text": f"{type(e).__name__}: {e}"})
        self.done.set()

    def publish(self):
        from src.view import view
        r = self.pipe.latest()
        v = view(r, self.auto, self.suggest)
        if self.rec is not None:
            self.rec.update(r)
            v["rec"] = self.rec.on
        if v != self._last:
            self._last = v
            self.send(v)

    def close(self):
        self.auto.enabled = False
        self.auto.stop()
        if self.rec is not None:                         # before the pipeline: it closes the advisor's log
            self.rec.close()
        self.pipe.stop()
        for a in self.pipe.advisors:
            getattr(a, "close", lambda: None)()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replay", help="folder of saved frames instead of the live game (testing)")
    ap.add_argument("--replay-hold", type=float, default=1.5, help="seconds each saved frame is shown")
    args = ap.parse_args()
    # the protocol keeps the real stdout; whatever a library prints goes to stderr
    out = os.fdopen(os.dup(1), "w", encoding="utf-8", newline="\n")
    os.dup2(2, 1)
    lock = threading.Lock()

    def send(obj):
        with lock:
            try:
                out.write(json.dumps(obj, ensure_ascii=False) + "\n")
                out.flush()
            except (OSError, ValueError):                # the UI is gone
                service.done.set() if service else None
    service = None
    try:
        from src.advisors import DiscardNetAdvisor
        from src.autoplay import AutoPlayer
        from src.game_recorder import GameRecorder, wanted
        from src.mortal_advisor import MortalAdvisor
        from src.table_pipeline import TablePipeline
        advisor = MortalAdvisor("cpu")
        if not advisor.available:
            print("Mortal:", advisor.status, file=sys.stderr)
            advisor = DiscardNetAdvisor()
        pipe = TablePipeline(ROOT / "models/full_table/best.onnx", [advisor], replay_dir=args.replay,
                             replay_hold=args.replay_hold)
    except Exception as e:
        send({"type": "error", "text": f"{type(e).__name__}: {e}"})
        os._exit(1)
    auto = AutoPlayer(pipe, debug=False,
                      on_status=lambda s: send(auto_msg(auto.enabled, s)))
    service = Service(pipe, auto, send, can_auto=advisor.name == "Mortal",
                      rec=GameRecorder(pipe, auto) if wanted() else None)
    pipe.start()
    auto.start()
    # auto-play follows Mortal only: without it the switch would silently do nothing
    send({"type": "ready", "protocol": PROTOCOL, "advisor": advisor.name, "auto": service.can_auto})
    threading.Thread(target=service.read, args=(open(0, encoding="utf-8", closefd=False),), daemon=True).start()
    try:
        while not service.done.is_set():
            service.publish()
            time.sleep(0.03)
    finally:
        service.close()
        os._exit(0)                                      # threads inside native code must not keep it alive


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
