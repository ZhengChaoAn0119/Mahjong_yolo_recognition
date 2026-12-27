"""
Top-1 accuracy of the single-tile classifier on dataset/tiles/test: hand tiles cropped from the full-table
val frames, captured months after the training crops and never trained on.

    python training/tile_classifier/evaluate.py
    python training/tile_classifier/evaluate.py --predict tile1.png tile2.png
"""
import argparse
from collections import Counter
from pathlib import Path

import cv2
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", nargs="?", default=str(PROJECT_ROOT / "models/tile_classifier/best.pt"))
    ap.add_argument("--data", type=Path, default=PROJECT_ROOT / "dataset/tiles/test")
    ap.add_argument("--predict", nargs="+", metavar="IMAGE", help="classify these tile crops instead")
    args = ap.parse_args()

    files = [Path(p) for p in args.predict] if args.predict else sorted(args.data.glob("*/*.png"))
    model, results = YOLO(args.weights), []
    for i in range(0, len(files), 64):
        batch = [cv2.imread(str(p)) for p in files[i:i + 64]]
        results += [(r.names[r.probs.top1], float(r.probs.top1conf)) for r in model.predict(batch, verbose=False)]

    if args.predict:
        for p, (name, conf) in zip(files, results):
            print(f"{p}: {name} ({conf:.1%})")
        return
    wrong = Counter((p.parent.name, name) for p, (name, _) in zip(files, results) if p.parent.name != name)
    n = len(files)
    print(f"top-1 {1 - sum(wrong.values()) / n:.2%} ({n - sum(wrong.values())}/{n})")
    print("confusions (true -> predicted):", ", ".join(f"{a}->{b} x{c}" for (a, b), c in wrong.most_common()))


if __name__ == "__main__":
    main()
