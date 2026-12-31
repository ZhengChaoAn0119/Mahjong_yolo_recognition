# PyInstaller: core_service.py -> build/core/core.exe, without PyTorch. Run by scripts/build_app.py.
from pathlib import Path

ROOT = Path(SPECPATH).parent
MORTAL = "third_party/Mortal-S42"
FILES = [
    "models/full_table/best.onnx", "models/scene/best.onnx", "models/tile_backs/best.onnx",
    "models/discard_net/best.onnx", "models/reader/glyph_net.onnx", "models/reader/wind_net.onnx",
    f"{MORTAL}/weights/mortal.onnx", f"{MORTAL}/runtime/mortal/libriichi.cp312-win_amd64.pyd",
    f"{MORTAL}/NOTICE", f"{MORTAL}/README.md", f"{MORTAL}/runtime/LICENSE",
]
missing = [f for f in FILES if not (ROOT / f).exists()]
if missing:
    raise SystemExit(f"missing {missing}: run scripts/setup_mortal.py and scripts/export_onnx.py first")
datas = [(str(ROOT / f), str(Path(f).parent)) for f in FILES]
datas.append((str(ROOT / "src/autoplay_assets/*.png"), "src/autoplay_assets"))

a = Analysis([str(ROOT / "core_service.py")], pathex=[str(ROOT)], datas=datas,
             excludes=["torch", "torchvision", "ultralytics", "tensorrt", "numba", "tkinter", "matplotlib", "onnx"])
exe = EXE(PYZ(a.pure), a.scripts, [], exclude_binaries=True, name="core", console=True, upx=False)
COLLECT(exe, a.binaries, a.datas, name="core", upx=False)
