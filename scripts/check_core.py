"""Try a packaged core without the game: saved frames in, suggestions out, and nothing left running afterwards.

    python scripts/check_core.py build/core/core.exe

Suggestions need consecutive frames of one hand: the newest of recordings/ is used. Without a recording the separate
val frames only show that the core starts, reads the table and stops.
"""
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRAMES = ROOT / "build" / "replay"


def recorded() -> bool:
    """35 s of the newest recording that has answers, from just before the first one -> build/replay/*.png"""
    import cv2
    for log in sorted(ROOT.glob("recordings/*/*_log.json"), reverse=True):
        base = log.name[:-len("_log.json")]
        answers = [a["t"] for a in json.loads(log.read_text(encoding="utf-8"))["advice"] if a.get("status") == "ok"]
        if len(answers) < 5:
            continue
        times = [float(t) for t in log.with_name(base + "_times.txt").read_text().split()]
        video = cv2.VideoCapture(str(log.with_name(base + ".mp4")))
        video.set(cv2.CAP_PROP_POS_FRAMES, next((i for i, t in enumerate(times) if t > answers[0] - 6), 0))
        FRAMES.mkdir(parents=True, exist_ok=True)
        for old in FRAMES.glob("*.png"):
            old.unlink()
        for i in range(350):
            ok, frame = video.read()
            if not ok:
                break
            cv2.imwrite(str(FRAMES / f"{i:04d}.png"), frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        return True
    return False


def running(name: str) -> int:
    out = subprocess.run(["tasklist", "/FI", f"IMAGENAME eq {name}", "/FO", "CSV", "/NH"], capture_output=True).stdout
    return out.lower().count(name.lower().encode())


def main():
    exe = Path(sys.argv[1]).resolve()
    seconds, before, live = 40, running(exe.name), recorded()
    frames, hold = (FRAMES, "0.12") if live else (ROOT / "dataset/full_table/images/val", "1.5")
    t0 = time.time()
    p = subprocess.Popen([str(exe), "--replay", str(frames), "--replay-hold", hold],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=exe.parent)
    msgs, err = [], []
    threading.Thread(target=lambda: [msgs.append((time.time() - t0, json.loads(x))) for x in p.stdout], daemon=True).start()
    threading.Thread(target=lambda: err.extend(p.stderr), daemon=True).start()
    p.stdin.write(b'{"cmd": "suggest", "on": true}\n')
    p.stdin.flush()
    while time.time() - t0 < 80 and p.poll() is None:
        ready = [t for t, m in msgs if m["type"] == "ready"]
        if ready and time.time() - t0 > ready[0] + seconds:
            break
        time.sleep(0.2)
    p.stdin.close()                                      # what a closed or crashed window does
    try:
        code = p.wait(10)
    except subprocess.TimeoutExpired:
        p.kill()
        code = "did not stop"
    time.sleep(2)
    left = running(exe.name) - before
    ready = [(round(t, 1), m) for t, m in msgs if m["type"] == "ready"]
    views = [m for _, m in msgs if m["type"] == "view"]
    picks = [m["pick"] for m in views if m.get("pick")]
    errors = [m for _, m in msgs if m["type"] == "error"]
    print("ready", ready, "| views", len(views), "| suggestions", len(picks), "| guard", {m["guard"] for m in views},
          "| rec", {m.get("rec") for m in views}, "| exit", code, "| left running", left)
    if picks:
        print("e.g.", json.dumps(picks[0], ensure_ascii=False))
    print("errors", errors, b"".join(err)[-1500:].decode("utf-8", "replace"))
    ok = ready and ready[0][1]["advisor"] == "Mortal" and (picks or not live) and any(m["playing"] for m in views) and not errors and code == 0 and not left \
        and all(m["guard"] for m in views)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
