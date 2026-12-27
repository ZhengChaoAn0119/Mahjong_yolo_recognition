"""
Export a full-table .pt to a TensorRT FP16 engine with a rectangular input (the 1128x634 frame needs no
square padding), named by input size: best.pt -> best_640x1120.engine. Engines only run on the GPU and
driver they were built with.

    python training/full_table/export.py                       # models/full_table/best.pt, used by the App
    python training/full_table/export.py runs/full_table/v8n_1120/weights/best.pt --hw 544 960
"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

from common import BEST


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", nargs="?", default=str(BEST))
    ap.add_argument("--hw", nargs=2, type=int, default=[640, 1120], help="engine input height width")
    args = ap.parse_args()

    h, w = args.hw
    src = Path(args.weights)
    out = YOLO(str(src)).export(format="engine", half=True, imgsz=[h, w], batch=1,
                                dynamic=False, simplify=True, device=0, workspace=2)
    dst = src.with_name(f"{src.stem}_{h}x{w}.engine")
    shutil.move(out, dst)
    onnx = src.with_suffix(".onnx")
    if onnx.exists():
        onnx.unlink()            # intermediate only
    print(f"ENGINE {dst}")


if __name__ == "__main__":
    main()
