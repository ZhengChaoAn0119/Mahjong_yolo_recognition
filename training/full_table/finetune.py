"""
Short incremental fine-tune of the full-table detector on everything labeled so far. label.py starts it
in the background after every few saved frames, so the draft boxes keep improving while you label.

It continues from the current weights with a few low-LR epochs; mosaic is off (few images per round) and
AMP is off (a slowdown on GPUs without Tensor Cores such as the GTX 16xx).
"""
import argparse

from ultralytics import YOLO

from common import DATA_YAML, RUNS, images

RUN_NAME = "incremental"

# label.py watches this file to know when fresh weights are ready.
OUTPUT_WEIGHTS = RUNS / RUN_NAME / "weights" / "best.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-weights", required=True,
                     help="weights to continue fine-tuning from")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--imgsz", type=int, default=960,
                     help="matches the canonical 1128x634 frame's long side better than 640")
    ap.add_argument("--amp", action="store_true",
                     help="only pass this on a Tensor Core GPU (not the local GTX1660S)")
    args = ap.parse_args()

    n_images = len(images("train"))
    if n_images == 0:
        print("No labeled images yet: nothing to fine-tune on.")
        return
    batch = max(1, min(8, n_images))

    print(f"Fine-tuning from {args.base_weights} on {n_images} labeled image(s), "
          f"{args.epochs} epochs, batch={batch}")

    model = YOLO(args.base_weights)
    model.train(
        data         = str(DATA_YAML),
        epochs       = args.epochs,
        imgsz        = args.imgsz,
        batch        = batch,
        device       = 0,
        amp          = args.amp,
        optimizer    = "AdamW",
        lr0          = 0.0008,      # low — nudging an already-converged model, not training fresh
        lrf          = 0.5,
        warmup_epochs= 0,
        mosaic       = 0.0,         # too few images per round for mosaic to help
        hsv_h        = 0.0,
        hsv_s        = 0.0,
        hsv_v        = 0.2,
        degrees      = 3.0,
        translate    = 0.05,
        scale        = 0.1,
        fliplr       = 0.0,
        flipud       = 0.0,
        project      = str(RUNS),
        name         = RUN_NAME,
        exist_ok     = True,        # same path every round — fixed location to watch
        plots        = False,
        save_period  = -1,
        val          = False,       # measured separately with evaluate.py
        verbose      = False,
    )

    if OUTPUT_WEIGHTS.exists():
        print(f"OK: {OUTPUT_WEIGHTS}")
    else:
        print("WARNING: training finished but best.pt not found — check the run output above.")


if __name__ == "__main__":
    main()
