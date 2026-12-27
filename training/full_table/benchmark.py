"""
Detection latency of the App's detectors on val frames: 1128x634 BGR frame in -> tiles out, batch 1,
with pre- and post-processing (screen capture excluded). Run with nothing else on the GPU.

    python training/full_table/benchmark.py
    python training/full_table/benchmark.py models/full_table/best_640x1120.engine
"""
import argparse
import time

import cv2
import numpy as np
import torch

from common import BEST, images
from src.detector import TorchDetector


def timeit(fn, imgs, warmup=10, rounds=3):
    for im in imgs[:warmup]:
        fn(im)
    torch.cuda.synchronize()
    times = []
    for _ in range(rounds):
        for im in imgs:
            t = time.perf_counter()
            fn(im)                      # every backend returns host-side results -> already synced
            times.append(1000 * (time.perf_counter() - t))
    return float(np.percentile(times, 50)), float(np.percentile(times, 95))


def report(label, p50, p95):
    print(f"{label:48} p50 {p50:6.2f} ms  p95 {p95:6.2f} ms  -> {1000 / p50:6.1f} FPS", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", nargs="*", default=[str(BEST)])
    args = ap.parse_args()

    imgs = [cv2.imread(str(p)) for p in images("val")[:100]]
    print(f"{len(imgs)} frames {imgs[0].shape[1]}x{imgs[0].shape[0]}, GPU: {torch.cuda.get_device_name(0)}")
    for w in args.weights:
        if w.endswith(".engine"):
            from src.fast_detector import FastDetector
            det = FastDetector(w)
        else:
            det = TorchDetector(w)
        report(w, *timeit(det.detect, imgs))


if __name__ == "__main__":
    main()
