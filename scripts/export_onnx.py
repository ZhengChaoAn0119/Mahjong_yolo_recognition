"""Export every model the app runs to ONNX, next to its .pt, and check it against PyTorch.

    python scripts/export_onnx.py                 # needs torch + ultralytics (developer machine only)
    python scripts/export_onnx.py --mortal DIR    # also Mortal-S42 (default: third_party/Mortal-S42 if present)
"""
import argparse
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src import torch_nets as nets  # noqa: E402
from src.infer import session  # noqa: E402
from src.table_info import CHARS  # noqa: E402

M = ROOT / "models"


def export(net, xs, out: Path, names, batch=False):
    axes = {n: {0: "n"} for n in names} if batch else None
    torch.onnx.export(net, tuple(xs), str(out), input_names=names, opset_version=17, dynamo=False, dynamic_axes=axes)
    with torch.inference_mode():
        a = net(*xs)
    a = a if isinstance(a, tuple) else (a,)
    b = session(out).run(None, {n: x.numpy() for n, x in zip(names, xs)})
    worst = 0.0
    for x, y in zip(a, b):
        x, ok = x.numpy(), np.isfinite(x.numpy())
        assert (np.isfinite(y) == ok).all(), out
        worst = max(worst, float(np.abs(x[ok] - y[ok]).max()))
    assert worst < 1e-3, (out, worst)
    print(f"{out.relative_to(out.parents[1])}  max diff {worst:.1e}  {out.stat().st_size / 1e6:.1f} MB")


def yolo(pt: Path, imgsz):
    from ultralytics import YOLO
    with tempfile.TemporaryDirectory() as d:                 # ultralytics writes next to the weights
        w = shutil.copy(pt, d)
        f = YOLO(w).export(format="onnx", imgsz=imgsz, opset=17, simplify=False, dynamic=False, half=False, device="cpu")
        shutil.move(f, pt.with_suffix(".onnx"))
    print(pt.with_suffix(".onnx"))


def mortal(d: Path):
    sys.path.insert(0, str(d))
    from inference import load_engine
    e = load_engine("cpu")

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.brain, self.dqn = e.brain, e.dqn

        def forward(self, obs, mask):
            return self.dqn(self.brain(obs), mask)
    mask = torch.ones(2, 46, dtype=torch.bool)
    mask[:, 40:] = False
    export(Net().eval(), (torch.rand(2, 1012, 34), mask), d / "weights" / "mortal.onnx", ["obs", "mask"], batch=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mortal", type=Path, default=ROOT / "third_party" / "Mortal-S42")
    a = ap.parse_args()
    torch.manual_seed(0)
    export(nets.load_scene(M / "scene/best.pt")[0], [torch.rand(1, 3, 144, 256)], M / "scene/best.onnx", ["x"])
    export(nets.load_reader(M / "reader/glyph_net.pt", len(CHARS)), [torch.rand(5, 1, 28, 20)],
           M / "reader/glyph_net.onnx", ["x"], batch=True)
    export(nets.load_reader(M / "reader/wind_net.pt"), [torch.rand(4, 1, 24, 24)], M / "reader/wind_net.onnx", ["x"], batch=True)
    export(nets.load_discard(M / "discard_net/best.pt"), [torch.rand(1, 10, 34), torch.rand(1, 26)],
           M / "discard_net/best.onnx", ["c", "s"])
    yolo(M / "full_table/best.pt", [640, 1120])
    yolo(M / "tile_backs/best.pt", [544, 960])               # what imgsz=960 letterboxes a 1128x634 frame to
    if a.mortal.exists():
        mortal(a.mortal)


if __name__ == "__main__":
    main()
