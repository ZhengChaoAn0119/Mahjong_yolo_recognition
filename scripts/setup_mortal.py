"""Fetch and build Mortal-S42 (https://huggingface.co/haor/Mortal-S42) into third_party/Mortal-S42.

  1. download every file of the model repo (weights 43 MB + Mortal runtime source)
  2. check all files against the repo's SHA256SUMS.txt
  3. add a stub for the `exe-wrapper` workspace member the package leaves out (not used for inference)
  4. build the libriichi extension for this Python (needs Rust: https://rustup.rs, plus MSVC build tools)
  5. run the package's smoke test

    python scripts/setup_mortal.py
"""
import hashlib
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "third_party" / "Mortal-S42"
REPO = "haor/Mortal-S42"
STUB = """# Local stub: the published package omits this workspace member (not needed for inference).
[package]
name = "exe-wrapper"
version = "0.1.0"
edition = "2021"

[dependencies]
anyhow = "1"
dunce = "1"
"""


def main():
    meta = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{REPO}"))
    for s in meta["siblings"]:
        p = OUT / s["rfilename"]
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(f"https://huggingface.co/{REPO}/resolve/main/{s['rfilename']}", p)
    bad = []
    for line in (OUT / "SHA256SUMS.txt").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if hashlib.sha256((OUT / name.lstrip("*")).read_bytes()).hexdigest() != digest:
            bad.append(name)
    if bad:
        sys.exit(f"checksum mismatch: {bad}")
    print(len(meta["siblings"]), "files, checksums ok")
    stub = OUT / "runtime" / "exe-wrapper"
    (stub / "src").mkdir(parents=True, exist_ok=True)
    (stub / "Cargo.toml").write_text(STUB)
    (stub / "src" / "main.rs").write_text("fn main() {}\n")
    env = dict(os.environ)
    env["PATH"] = str(Path.home() / ".cargo" / "bin") + os.pathsep + env["PATH"]
    subprocess.run([sys.executable, "build_runtime.py"], cwd=OUT, env=env, check=True)
    subprocess.run([sys.executable, "inference.py", "--smoke", "--device", "cpu"], cwd=OUT, check=True,
                   stdout=subprocess.DEVNULL)
    print("smoke test passed:", OUT)


if __name__ == "__main__":
    main()
