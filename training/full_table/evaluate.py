"""
App-level accuracy of the full-table detector on the held-out val split: instead of mAP, count every tile
(correct / wrong class / missed / false positive) at the App's confidence threshold, per table zone, plus
the share of frames read 100% correctly.

    python training/full_table/evaluate.py                                   # models/full_table/best.pt
    python training/full_table/evaluate.py models/full_table/best_640x1120.engine
"""
import argparse
from collections import Counter, defaultdict

import cv2

from common import BEST, CENTER_POLY, NAMES, images, label_path


def zone_of(cx, cy, w, h):
    sx, sy = cx * 1128 / w, cy * 634 / h
    if sx < 190 and sy < 70:
        return "dora"
    if sy > 520 and sx > 120:
        return "hand"
    if cv2.pointPolygonTest(CENTER_POLY, (float(sx), float(sy)), False) >= 0:
        return "pond"
    return "meld"


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter + 1e-9)


def load_gt(img_path, w, h):
    lbl = label_path(img_path)
    out = []
    for line in lbl.read_text().split("\n"):
        if not line.strip():
            continue
        c, x, y, bw, bh = map(float, line.split())
        out.append((int(c), ((x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h)))
    return out


def make_predictor(weights, conf, iou_thr):
    """Return img -> [(cls, [x1, y1, x2, y2])], through the same detectors the App uses."""
    from src.detector import TorchDetector
    if str(weights).endswith(".engine"):
        from src.fast_detector import FastDetector
        det = FastDetector(str(weights), conf=conf, iou=iou_thr)
    else:
        det = TorchDetector(weights, conf=conf, iou=iou_thr)
    return lambda img: [(c, list(b)) for c, s, b in det.detect(img)]


def evaluate(weights, imgs, conf, iou_thr):
    predict = make_predictor(weights, conf, iou_thr)
    stats = defaultdict(Counter)
    confusions = Counter()
    perfect = 0
    for p in imgs:
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        gt = load_gt(p, w, h)
        preds = predict(img)
        used = set()
        frame_ok = True
        for gc, gb in gt:
            z = zone_of((gb[0]+gb[2])/2, (gb[1]+gb[3])/2, w, h)
            stats[z]["gt"] += 1
            best, bj = 0.5, -1
            for j, (pc, pb) in enumerate(preds):
                if j not in used and (v := iou(gb, pb)) >= best:
                    best, bj = v, j
            if bj < 0:
                stats[z]["missed"] += 1
                frame_ok = False
                continue
            used.add(bj)
            if preds[bj][0] == gc:
                stats[z]["correct"] += 1
            else:
                stats[z]["wrong_cls"] += 1
                confusions[(NAMES[gc], NAMES[preds[bj][0]])] += 1
                frame_ok = False
        for j, (pc, pb) in enumerate(preds):
            if j not in used:
                stats[zone_of((pb[0]+pb[2])/2, (pb[1]+pb[3])/2, w, h)]["fp"] += 1
                frame_ok = False
        perfect += frame_ok
    return stats, confusions, perfect


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", nargs="*", default=[str(BEST)])
    ap.add_argument("--conf", type=float, default=0.28)
    ap.add_argument("--iou", type=float, default=0.35)
    args = ap.parse_args()

    imgs = images("val")
    for wpath in args.weights:
        stats, conf_pairs, perfect = evaluate(wpath, imgs, args.conf, args.iou)
        print(f"\n=== {wpath}  (conf={args.conf}, {len(imgs)} val frames) ===")
        print(f"{'zone':6} {'GT':>5} {'correct':>8} {'acc%':>6} {'wrong':>6} {'miss':>5} {'FP':>4}")
        tot = Counter()
        for z in ("hand", "pond", "meld", "dora"):
            s = stats[z]
            tot.update(s)
            acc = 100 * s["correct"] / s["gt"] if s["gt"] else float("nan")
            print(f"{z:6} {s['gt']:5} {s['correct']:8} {acc:6.2f} {s['wrong_cls']:6} {s['missed']:5} {s['fp']:4}")
        print(f"{'ALL':6} {tot['gt']:5} {tot['correct']:8} {100*tot['correct']/tot['gt']:6.2f} "
              f"{tot['wrong_cls']:6} {tot['missed']:5} {tot['fp']:4}")
        print(f"frames fully correct: {perfect}/{len(imgs)}")
        if conf_pairs:
            print("top confusions (true -> pred):",
                  ", ".join(f"{a}->{b} x{n}" for (a, b), n in conf_pairs.most_common(8)))


if __name__ == "__main__":
    main()
