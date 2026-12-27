"""
Find likely LABEL errors: run a trained model over every labeled frame and list each box where model and
label disagree (class mismatch at IoU >= 0.5, or a labeled tile the model does not find). A model that
cannot fit a frame it was trained on is a strong hint that the label is wrong.

1. python training/full_table/audit_labels.py        # -> runs/label_audit/suspects.csv + suspects.png
2. look at suspects.png and fill the `fix` column of suspects.csv:
     model -> take the model's class | <name> -> that class (2m, west ...) | delete | (empty) keep
3. python training/full_table/audit_labels.py --apply runs/label_audit/suspects.csv
   (touched label files are backed up to runs/label_audit/backup/ first)
"""
import argparse
import csv
import shutil
import cv2
import numpy as np

from common import BEST, DATASET, NAMES, PROJECT_ROOT, images
from evaluate import iou, load_gt, make_predictor

OUT_DIR = PROJECT_ROOT / "runs" / "label_audit"


def audit(weights):
    predict = make_predictor(weights, 0.28, 0.35)
    rows, crops = [], []
    for p in images("train") + images("val"):
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        preds = predict(img)
        for i, (gc, gb) in enumerate(load_gt(p, w, h)):
            best = max(((iou(gb, pb), pc) for pc, pb in preds), default=(0, -1))
            if best[0] >= 0.5 and best[1] == gc:
                continue
            model_cls = NAMES[best[1]] if best[0] >= 0.5 else "(none)"
            rows.append(dict(id=len(rows), frame=p.stem, box=i, split=p.parent.name,
                             label=NAMES[gc], model=model_cls,
                             x1=int(gb[0]), y1=int(gb[1]), x2=int(gb[2]), y2=int(gb[3]), fix=""))
            x1, y1, x2, y2 = (int(max(0, v)) for v in gb)
            c = cv2.resize(img[y1:y2, x1:x2], (80, 100), interpolation=cv2.INTER_CUBIC)
            c = cv2.copyMakeBorder(c, 30, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            cv2.putText(c, f"#{rows[-1]['id']} {p.stem}", (1, 12), 0, 0.33, (0, 0, 0), 1)
            cv2.putText(c, f"{NAMES[gc]}>{model_cls}", (1, 26), 0, 0.38, (0, 0, 255), 1)
            crops.append(c)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "suspects.csv", "w", newline="", encoding="utf-8-sig") as f:   # BOM so Excel shows it right
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["id"])
        wr.writeheader()
        wr.writerows(rows)
    if crops:
        blank = np.full_like(crops[0], 255)
        sheet = [np.hstack(crops[i:i + 10] + [blank] * (10 - len(crops[i:i + 10])))
                 for i in range(0, len(crops), 10)]
        cv2.imwrite(str(OUT_DIR / "suspects.png"), np.vstack(sheet))
    print(f"{len(rows)} disputed boxes -> {OUT_DIR / 'suspects.csv'} / suspects.png")


def apply(csv_path):
    rows = [r for r in csv.DictReader(open(csv_path, encoding="utf-8-sig")) if r["fix"].strip()]
    backup = OUT_DIR / "backup"
    backup.mkdir(parents=True, exist_ok=True)
    by_frame = {}
    for r in rows:
        by_frame.setdefault((r["split"], r["frame"]), []).append(r)
    for (split, frame), fixes in by_frame.items():
        lbl = DATASET / "labels" / split / f"{frame}.txt"
        if not (backup / lbl.name).exists():
            shutil.copy2(lbl, backup / lbl.name)
        lines = [l for l in lbl.read_text().splitlines() if l.strip()]
        drop = set()
        for r in fixes:
            i, fix = int(r["box"]), r["fix"].strip()
            if fix == "delete":
                drop.add(i)
                continue
            name = r["model"] if fix == "model" else fix
            if name not in NAMES:
                print(f"skip #{r['id']}: unknown class '{name}'")
                continue
            parts = lines[i].split()
            parts[0] = str(NAMES.index(name))
            lines[i] = " ".join(parts)
        lbl.write_text("\n".join(l for j, l in enumerate(lines) if j not in drop) + "\n")
    print(f"applied {len(rows)} fixes to {len(by_frame)} label files (backups in {backup})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", nargs="?", default=str(BEST))
    ap.add_argument("--apply", metavar="CSV")
    args = ap.parse_args()
    if args.apply:
        apply(args.apply)
    else:
        audit(args.weights)


if __name__ == "__main__":
    main()
