"""Paths and table geometry shared by the full-table training scripts."""
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from src.tile_codec import MODEL_NAMES as NAMES  # noqa: E402,F401

DATASET = PROJECT_ROOT / "dataset" / "full_table"
DATA_YAML = DATASET / "data.yaml"
RUNS = PROJECT_ROOT / "runs" / "full_table"          # training output (not tracked)
BEST = PROJECT_ROOT / "models" / "full_table" / "best.pt"

# Discard-pond area of the canonical 1128x634 frame.
CENTER_POLY = np.array([[390, 125], [740, 125], [879, 292], [879, 481],
                        [740, 526], [390, 526], [247, 481], [247, 292]], np.int32)


def images(split):
    """Labeled frames of dataset/full_table/images/<split>."""
    return sorted(p for p in (DATASET / "images" / split).iterdir() if p.suffix in (".webp", ".png"))


def label_path(img_path):
    p = Path(img_path)
    return p.parents[2] / "labels" / p.parent.name / f"{p.stem}.txt"
