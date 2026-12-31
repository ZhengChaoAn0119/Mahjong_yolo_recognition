"""Build the Windows installer -> app/src-tauri/target/release/bundle/nsis/.

    uv venv --python 3.12 .venv
    uv pip install --python .venv/Scripts/python.exe -r packaging/requirements.txt
    .venv/Scripts/python.exe scripts/build_app.py

Needs the .onnx models (scripts/export_onnx.py), Mortal (scripts/setup_mortal.py), Node.js and Rust.
"""
import shutil
import subprocess
import sys
from importlib.metadata import distributions
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "build" / "core"


def run(*cmd, cwd=ROOT):
    print(">", *cmd, flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def licenses():
    out = CORE / "licenses"
    out.mkdir(exist_ok=True)
    shutil.copy(Path(sys.base_prefix) / "LICENSE.txt", out / "Python.txt")
    for d in distributions():
        for f in d.files or []:
            if ".dist-info" in str(f) and any(w in f.name.upper() for w in ("LICENSE", "LICENCE", "COPYING", "NOTICE")):
                shutil.copy(d.locate_file(f), out / f"{d.metadata['Name']}-{f.name}")
    ort = Path(find_spec("onnxruntime").origin).parent       # keeps its licenses in the package itself
    for name in ("LICENSE", "ThirdPartyNotices.txt"):
        shutil.copy(ort / name, out / f"onnxruntime-{name}")
    shutil.copy(ROOT / "app/node_modules/@fontsource-variable/noto-sans-tc/LICENSE", out / "NotoSansTC-LICENSE")


def main():
    run(sys.executable, "-m", "PyInstaller", "packaging/core.spec", "--noconfirm", "--log-level", "WARN",
        "--distpath", "build", "--workpath", "build/work")
    licenses()
    run(sys.executable, "scripts/check_core.py", str(CORE / "core.exe"))
    run("npm.cmd", "run", "tauri", "--", "build", "--config", "src-tauri/tauri.bundle.conf.json", cwd=ROOT / "app")


if __name__ == "__main__":
    main()
