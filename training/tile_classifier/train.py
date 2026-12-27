"""
Train the single-tile classifier (YOLOv8s-cls, 34 classes, 96x96 color crops) in two stages:

  1. from ImageNet weights, with the classes a first baseline confused oversampled x4;
  2. a low-LR fine-tune with the pairs that were still confused oversampled again, augmented harder.

    python training/tile_classifier/train.py                 # -> runs/tile_classifier/stage2/weights/best.pt
    python training/tile_classifier/train.py --epochs 1 1    # smoke test
"""
import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET = PROJECT_ROOT / "dataset" / "tiles"
RUNS = PROJECT_ROOT / "runs" / "tile_classifier"

STAGE1 = dict(weak=("1m", "3m", "3s", "6m", "7p", "8p"), copies=3, contrast=0.30, brightness=30, angle=8, noise=8)
STAGE2 = dict(weak=("3m", "5m", "8p", "9m"), copies=5, contrast=0.45, brightness=45, angle=12, noise=15)


def augment(img, cfg):
    img = cv2.convertScaleAbs(img, alpha=random.uniform(1 - cfg["contrast"], 1 + cfg["contrast"]),
                              beta=random.randint(-cfg["brightness"], cfg["brightness"]))
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), random.uniform(-cfg["angle"], cfg["angle"]), 1.0)
    img = cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    noise = np.random.normal(0, random.uniform(0, cfg["noise"]), img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def oversample(src: Path, dst: Path, cfg):
    """Copy dataset `src` to `dst`, adding augmented copies of the weak classes' original train crops."""
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("*.cache", "test"))
    for cls in cfg["weak"]:
        for p in sorted((DATASET / "train" / cls).glob("*.png")):
            img = cv2.imread(str(p))
            for k in range(cfg["copies"]):
                cv2.imwrite(str(dst / "train" / cls / f"{dst.name}_{k}_{p.name}"), augment(img, cfg))
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, nargs=2, default=(80, 50), metavar=("STAGE1", "STAGE2"))
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()
    random.seed(42), np.random.seed(42)

    data = RUNS / "data"
    shutil.rmtree(data, ignore_errors=True)          # generated below
    data.mkdir(parents=True)
    common = dict(imgsz=96, batch=args.batch, device=args.device, patience=15, project=str(RUNS), exist_ok=True,
                  hsv_h=0.02, hsv_v=0.5, translate=0.1, scale=0.3, erasing=0.3)

    d1 = oversample(DATASET, data / "stage1", STAGE1)
    YOLO("yolov8s-cls.pt").train(data=str(d1), epochs=args.epochs[0], name="stage1", hsv_s=0.8, degrees=8, **common)
    d2 = oversample(d1, data / "stage2", STAGE2)
    YOLO(str(RUNS / "stage1/weights/best.pt")).train(data=str(d2), epochs=args.epochs[1], name="stage2",
                                                     lr0=0.001, hsv_s=0.9, degrees=12, **common)


if __name__ == "__main__":
    main()
