"""Where the app's own files live: the repository in a checkout, the user's profile once installed (an update replaces
the installation folder)."""
import ctypes
import os
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_ID = "io.github.zhengchaoan0119.mahjong-assistant"          # as in app/src-tauri/tauri.conf.json
VIDEO_FOLDER = "majsoulY"
FOLDERID_VIDEOS = "18989B1D-99B5-455B-841C-AB7C74E4DDFC"


def installed() -> bool:
    return bool(getattr(sys, "frozen", False))


def settings_dir() -> Path:
    return Path(os.environ["APPDATA"]) / APP_ID if installed() else ROOT


def videos() -> Path:
    """The user's Videos folder, also when it was moved to another drive."""
    out = ctypes.c_wchar_p()
    fid = (ctypes.c_byte * 16).from_buffer_copy(uuid.UUID(FOLDERID_VIDEOS).bytes_le)
    try:
        if ctypes.windll.shell32.SHGetKnownFolderPath(ctypes.byref(fid), 0, None, ctypes.byref(out)) == 0:
            return Path(out.value)
    finally:
        ctypes.windll.ole32.CoTaskMemFree(out)
    return Path.home() / "Videos"


def recordings_dir() -> Path:
    return videos() / VIDEO_FOLDER if installed() else ROOT / "recordings"
