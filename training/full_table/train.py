"""
Train the full-table detector (YOLOv8n, 34 tile classes, 1128x634 grayscale frames).

    python training/full_table/augment.py
    python training/full_table/train.py --name v8n_1120            # recipe of models/full_table/best.pt
    python training/full_table/train.py --base yolo11s.pt --name 11s --data dataset/full_table/data.yaml
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

from common import DATASET, PROJECT_ROOT, RUNS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(PROJECT_ROOT / "models/full_table/synthetic_base.pt"),
                    help="starting weights; the default was pre-trained on synthetic tables")
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=1120)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr0", type=float, default=0.001)
    ap.add_argument("--amp", action="store_true", help="only on Tensor Core GPUs (not GTX 16xx)")
    ap.add_argument("--data", default=str(DATASET.with_name("full_table_aug") / "data.yaml"), help="dataset yaml")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true", help="continue runs/full_table/<name>/weights/last.pt")
    args = ap.parse_args()

    last = RUNS / args.name / "weights" / "last.pt"
    if args.resume and last.exists():
        YOLO(str(last)).train(resume=True)
        return

    data_yaml = Path(args.data)
    if not data_yaml.exists():
        raise FileNotFoundError(f"{data_yaml} missing — run augment.py first")

    YOLO(args.base).train(
        data          = str(data_yaml),
        workers       = args.workers,
        epochs        = args.epochs,
        imgsz         = args.imgsz,
        batch         = args.batch,
        device        = 0,
        amp           = args.amp,
        optimizer     = "AdamW",
        lr0           = args.lr0,
        lrf           = 0.05,
        cos_lr        = True,
        warmup_epochs = 2,
        patience      = 25,
        # The frame is a fixed-layout UI: tiles never flip, barely change
        # scale, and are already grayscale. Keep geometric aug mild.
        mosaic        = 0.5,
        close_mosaic  = 15,
        hsv_h         = 0.0,
        hsv_s         = 0.0,
        hsv_v         = 0.25,
        degrees       = 0.0,
        translate     = 0.05,
        scale         = 0.15,
        fliplr        = 0.0,
        flipud        = 0.0,
        project       = str(RUNS),
        name          = args.name,
        exist_ok      = True,
        plots         = True,
    )


if __name__ == "__main__":
    main()
