"""
Real-tile copy-paste augmentation for the full-table detector (train frames only; val is never read).

In every copy of a frame, a fraction of the tile boxes get their pixels replaced by a real crop of a
*different* class from another train frame -- but only from the same table region (e.g. "left player's
pond") and with box width / height within SIZE_TOL, so perspective, rotation (riichi / called tiles) and
scale all match. Manzu donors are oversampled: most remaining errors were manzu-vs-manzu, whose glyphs
are tiny at pond scale.

    python training/full_table/augment.py        # -> dataset/full_table_aug/
"""
import argparse
import math
import random
from collections import defaultdict
from pathlib import Path

import cv2

from common import CENTER_POLY, DATASET, NAMES, images, label_path

MANZU = {i for i, n in enumerate(NAMES) if n.endswith("m")}

SIZE_TOL     = 0.12   # donor box w/h must be within ±12% of target box
REPLACE_P    = 0.40   # fraction of boxes swapped per augmented frame
MANZU_WEIGHT = 4.0    # donor sampling weight for manzu classes (others 1.0)

CENTER = (564.0, 326.0)


def region_of(cx, cy, w, h):
    """(zone, side) — donors must share it so perspective/rotation match."""
    sx, sy = cx * 1128 / w, cy * 634 / h
    if sx < 190 and sy < 70:
        return "dora"
    if sy > 520 and sx > 120:
        return "hand"
    zone = "pond" if cv2.pointPolygonTest(CENTER_POLY, (float(sx), float(sy)), False) >= 0 else "meld"
    ang = math.degrees(math.atan2(sy - CENTER[1], sx - CENTER[0]))
    side = "right" if -45 <= ang < 45 else "bottom" if 45 <= ang < 135 else "top" if -135 <= ang < -45 else "left"
    return f"{zone}_{side}"


def read_labels(img_path: Path, w: int, h: int):
    lbl = label_path(img_path)
    out = []
    for line in lbl.read_text().splitlines():
        if line.strip():
            c, x, y, bw, bh = map(float, line.split())
            x1, y1 = int(round((x - bw / 2) * w)), int(round((y - bh / 2) * h))
            x2, y2 = int(round((x + bw / 2) * w)), int(round((y + bh / 2) * h))
            out.append([int(c), max(0, x1), max(0, y1), min(w, x2), min(h, y2)])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--copies", type=int, default=3, help="augmented frames per train frame")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=DATASET.with_name("full_table_aug"))
    args = ap.parse_args()
    rng = random.Random(args.seed)

    train_imgs = images("train")
    out_dir = args.out.resolve()
    (out_dir / "images" / "train").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels" / "train").mkdir(parents=True, exist_ok=True)

    # 1) donor pool: every train box, bucketed by region
    frames = []
    pool = defaultdict(list)          # region -> [(cls, w, h, patch)]
    for p in train_imgs:
        img = cv2.imread(str(p))
        H, W = img.shape[:2]
        boxes = read_labels(p, W, H)
        frames.append((p, img, boxes))
        for c, x1, y1, x2, y2 in boxes:
            if c < len(NAMES) and x2 - x1 >= 4 and y2 - y1 >= 4:
                pool[region_of((x1 + x2) / 2, (y1 + y2) / 2, W, H)].append(
                    (c, x2 - x1, y2 - y1, img[y1:y2, x1:x2].copy()))

    # 2) augmented frames
    n_out = n_swapped = 0
    swapped_to = defaultdict(int)
    for p, img, boxes in frames:
        H, W = img.shape[:2]
        for k in range(args.copies):
            out = img.copy()
            new_boxes = []
            for c, x1, y1, x2, y2 in boxes:
                bw, bh = x2 - x1, y2 - y1
                if c < len(NAMES) and bw >= 4 and bh >= 4 and rng.random() < REPLACE_P:
                    reg = region_of((x1 + x2) / 2, (y1 + y2) / 2, W, H)
                    cands = [d for d in pool[reg]
                             if d[0] != c
                             and abs(d[1] - bw) <= SIZE_TOL * bw
                             and abs(d[2] - bh) <= SIZE_TOL * bh]
                    if cands:
                        weights = [MANZU_WEIGHT if d[0] in MANZU else 1.0 for d in cands]
                        dc, _, _, patch = rng.choices(cands, weights=weights)[0]
                        out[y1:y2, x1:x2] = cv2.resize(patch, (bw, bh), interpolation=cv2.INTER_AREA)
                        c = dc
                        n_swapped += 1
                        swapped_to[NAMES[dc]] += 1
                new_boxes.append((c, x1, y1, x2, y2))

            stem = f"{p.stem}_aug{k}"
            cv2.imwrite(str(out_dir / "images" / "train" / f"{stem}.png"), out)
            with open(out_dir / "labels" / "train" / f"{stem}.txt", "w") as f:
                for c, x1, y1, x2, y2 in new_boxes:
                    f.write(f"{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                            f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n")
            n_out += 1

    # 3) data yaml: original train frames + augmented copies; val untouched
    (out_dir / "data.yaml").write_text(
        f"train: [{(DATASET / 'images/train').as_posix()}, {(out_dir / 'images/train').as_posix()}]\n"
        f"val: {(DATASET / 'images/val').as_posix()}\n"
        f"nc: {len(NAMES)}\n"
        f"names: [{', '.join(NAMES)}]\n", encoding="utf-8")

    top = sorted(swapped_to.items(), key=lambda kv: -kv[1])[:10]
    print(f"{len(frames)} train frames -> {n_out} augmented frames, {n_swapped} tiles swapped")
    print("most-pasted classes:", ", ".join(f"{k}:{v}" for k, v in top))
    print(f"data yaml: {out_dir / 'data.yaml'}")


if __name__ == "__main__":
    main()
