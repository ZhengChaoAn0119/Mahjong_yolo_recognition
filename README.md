# Mahjong YOLO Recognition

**English** | [繁體中文](README.zh-TW.md)

A Windows desktop app that watches a Mahjong Soul (雀魂) table, reads every tile on it with YOLOv8, rebuilds the game as a structured log, and suggests the next move. Built end to end by one person: data collection and labeling, model training, inference optimization, game-state tracking and UI. Developed [with AI assistance](#ai-assistance).

![Two turns of a real game: the app marks the tile to discard, then recommends riichi](docs/images/gameplay.gif)

*A recorded game in a friend room against the CPU, in auto-play test mode with Mortal. Draw, mark the discard (打), pass on a call (跳過), then riichi (立直). The recorder saves only the game image, so the marks were redrawn from the app's advice log.*

The full window shows what the app has read from the table:

![The app: live detection on the left, the reconstructed table and the suggested discard on the right](docs/images/table_app.png)

| | Result | Measured on |
|---|---|---|
| Full-table detection (34 classes) | **99.43 %** of tiles correct | 265 held-out frames, 11,652 tiles |
| Detection speed | **4.6 ms** (218 FPS), pre/post-processing included | GTX 1660 SUPER, TensorRT FP16 |
| Single-tile classification | **99.35 %** top-1 | 1,549 real crops, never trained on |
| Discard model (DiscardNet) | **68.6 %** top-1, 93.2 % top-3 vs. expert play | 701,078 held-out decisions |

## Use the app

**[Download the Windows installer](https://github.com/ZhengChaoAn0119/Mahjong_yolo_recognition/releases/latest)**: no Python or GPU needed. It is not code-signed, so Windows may show a warning. It installs the [desktop app](#desktop-app); the rest of this section runs the project from source.

You need Windows, Python 3.12, and preferably an NVIDIA GPU. The model weights are in the repo.

```powershell
git clone https://github.com/ZhengChaoAn0119/Mahjong_yolo_recognition.git
cd Mahjong_yolo_recognition
pip install -r requirements.txt
```

Try it without the game, on the bundled validation frames:

```powershell
python table_app.py --replay dataset/full_table/images/val
```

To use it live, open Mahjong Soul in a window or browser, keep it visible, and run:

```powershell
python table_app.py
```

The app finds the game window by its title and reads the round, winds and scores from the screen, so there is nothing to type in. The interface is in Traditional Chinese.

| Key | Action |
|---|---|
| F9 | Switch view: full window → mini window → marks drawn over the game |
| F8 | Pause / resume |
| F7 | Record a session |
| F10 | Save the current frame for labeling |
| F6 | Auto-play on / off (only with `--autoplay`) |

### Desktop app

`app/` holds a newer, smaller interface built with Tauri and TypeScript. It shows only the move to make, can shrink to a capsule that floats over the game, and runs on ONNX Runtime, without PyTorch or a GPU. It also needs Node.js, Rust and the MSVC build tools:

```powershell
python scripts/setup_mortal.py      # optional: without it, advice comes from DiscardNet
python scripts/export_onnx.py
cd app
npm install
npm run tauri dev
```

| Key | Action |
|---|---|
| F9 | Panel ↔ capsule |
| F6 | Auto-play on / off |

To build the installer yourself, see [Packaging](docs/ARCHITECTURE.md#打包).

### Choose the advisor

| `--advisor` | Advises on | Setup |
|---|---|---|
| `mortal` | Discards, riichi, calls, wins (4-player) | `python scripts/setup_mortal.py`; needs [Rust](https://rustup.rs) and the MSVC build tools |
| `discardnet` | Discards only | None: trained in this repo, weights included |
| `auto` (default) | Mortal if it is installed, otherwise DiscardNet | |
| `none` | Recognition only | |

### Make detection faster (optional)

PyTorch takes about 11 ms per frame on a GTX 1660 SUPER. TensorRT takes 4.6 ms:

```powershell
pip install tensorrt
python training/full_table/export.py
```

### Auto-play test mode

`--autoplay` (or the 自動打牌 mode of the desktop app) lets Mortal click for you, as an end-to-end test of the whole pipeline. It is off by default and meant for friend rooms against the CPU: by default it clicks only when the screen shows a friend room, and switches itself off in a ranked one. In the installed app this check is always on.

> **Before you use it:** real-time assistance and automation may break the game's terms of service and can get an account banned. This project is for research and for studying your own games. Do not use it in ranked matches.

## How it works

```mermaid
flowchart LR
    A[Screen capture<br/>1128×634] --> B[Scene classifier<br/>in play?]
    B --> C[YOLOv8n<br/>full-table detector]
    C --> D[Table parser<br/>hands · ponds · melds]
    D --> E[Rule-aware tracker<br/>game log]
    A --> F[Text reader<br/>scores · round · winds]
    F --> E
    E --> G[Mortal / DiscardNet]
    G --> H[UI / overlay]
```

A single frame is never fully trusted: discard animations, glowing tiles and hands moving over the table all cause errors. The tracker accepts a change only when it is legal under mahjong rules (no fifth copy of a tile, no impossible call) and the tiles on the table add up with the wall count shown on screen. Its output is an event log in mjai format, which is what Mortal takes as input.

The code structure, the core/UI protocol and where to change what are described in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (Traditional Chinese).

The project started as a single-tile classifier, grew into a hand reader and then a full-table detector, and ended as this app.

## Models

### 1. Full-table detector

YOLOv8n, one pass over the whole table, about 45 tiles per frame.

| Zone | Tiles | Correct | Wrong class | Missed | False positives |
|---|---|---|---|---|---|
| Hand | 3,426 | 99.62 % | 5 | 8 | 11 |
| Discard ponds | 6,920 | 99.39 % | 24 | 18 | 45 |
| Melds | 1,043 | 98.95 % | 9 | 2 | 10 |
| Dora indicators | 263 | 100 % | 0 | 0 | 1 |

I report per-tile outcomes at the app's own confidence threshold instead of mAP, because one misread tile is enough to spoil the advice. 187 of the 265 frames are read with no error at all.

What made the difference:

- **Splitting by blocks, not by image.** Neighboring captures are near-duplicates, so a random split leaks. Every sixth block of 10 consecutive frames goes to validation. An earlier mAP of 0.995 had been measured on training images and meant nothing.
- **Auditing labels with the model.** Listing every box where model and label disagree exposed systematic mistakes such as 2m labeled as 3m. Fixing them helped more than switching architectures did.
- **Class-agnostic NMS.** One tile was often boxed twice with two classes. Suppressing across classes cut false positives from 27 to 2 on the validation set of the time.
- **Copy-paste of real tiles.** Tiles are swapped only with crops from the same table region and of similar size, so perspective stays correct. Easily confused manzu tiles are oversampled.
- **Rectangular input.** 640×1120 instead of a square needs about 43 % less compute. Together with TensorRT FP16 and a thin wrapper, latency fell from 33 ms (five crops per frame) to under 5 ms.

### 2. Single-tile classifier

YOLOv8s-cls on 96×96 crops. I compared ten earlier checkpoints on real crops to pick the training recipe, then retrained with the script in this repo. The ResNet18 I started with reached 94.4 % on a near-identical set. Because the test set also guided that choice, 99.35 % is slightly optimistic.

![Sample crops from the test set](docs/images/tiles.png)

The app does not need this model, since the full-table detector already outputs classes. It is the lightweight option when you already have cropped tiles:

```powershell
python training/tile_classifier/evaluate.py --predict tile.png
```

### 3. Move suggestion

**DiscardNet** is my own model: a 1-D ResNet over the 34 tile types (128 channels × 8 blocks, 0.82 M parameters) with a policy head and a value head. It is trained by behavior cloning on 9.1 million discards from 18,000 high-rank Tenhou games.

**Mortal** is what I use in practice. DiscardNet leveled off at 68–69 %, and wider networks were too slow to train on a 6 GB GTX 1660 SUPER. On 50 unseen games, the public [Mortal-S42](https://huggingface.co/haor/Mortal-S42) weights matched the expert's discard 78.2 % of the time, against 68 % for DiscardNet, and Mortal also handles riichi and calls. So I put the effort into feeding it a correct game log: rebuilding the log from table states gave the same decision as the original log 99.76 % of the time (10,949 draws, 20 games).

### Supporting models

| Model | Purpose |
|---|---|
| `models/scene` | Tells play from result screens and lobby |
| `models/reader` | Reads scores, round and seat winds |
| `models/tile_backs` | Finds opponents' hidden tiles, to tell a drawn-tile discard from one out of the hand |

## Datasets

| Folder | Content |
|---|---|
| `dataset/full_table` | 1,542 real frames (1,277 train / 265 val), about 68,700 labeled tiles, YOLO format |
| `dataset/tiles` | 974 train / 230 val / 1,549 test color crops, one folder per class |

Classes are `1m`–`9m`, `1p`–`9p`, `1s`–`9s`, `east`, `south`, `west`, `north`, `white`, `green`, `red`. Player names in the full-table frames are masked. The frames are stored as WebP to keep the repo small; on the original PNGs the detector scores 99.49 %.

The Tenhou logs are not included. Get them from [tenhou-to-mjai](https://github.com/NikkeTryHard/tenhou-to-mjai).

## Train the models

**Full-table detector**

```powershell
python training/full_table/augment.py
python training/full_table/train.py --name v8n_1120
python training/full_table/evaluate.py runs/full_table/v8n_1120/weights/best.pt
```

Training starts from `synthetic_base.pt`, which I pre-trained on synthetic tables. To add your own data, collect frames with `capture.py`, label them with `label.py` (the current model drafts the boxes and is fine-tuned in the background as you go), then check them with `audit_labels.py`.

**Single-tile classifier**

```powershell
python training/tile_classifier/train.py
python training/tile_classifier/evaluate.py runs/tile_classifier/stage2/weights/best.pt
```

**DiscardNet**: put the logs in `dataset/tenhou/raw/<year>/`, then:

```powershell
python training/discard_net/build_dataset.py --years 2025 --limit 18000
python training/discard_net/train.py --epochs 40
```

Two notes for GTX 16xx cards: leave AMP off, because it was slower for training here, and lower `--batch` if you run out of the 6 GB.

## Project layout

```text
table_app.py    the full-window app (Tkinter)
core_service.py the core without a window, used by the desktop app
app/            desktop app: TypeScript UI, Rust (Tauri) shell
src/            capture, detection, parsing, tracking, advisors
models/         trained weights
dataset/        full-table frames and single-tile crops
training/       label, train, evaluate and export
scripts/        Mortal setup, ONNX export, installer build
packaging/      PyInstaller settings
docs/           architecture
```

## Known limitations

- Trained on one game client and its default layout. Other tile skins or layouts are untested.
- The remaining errors are mostly 6s↔9s and look-alike manzu, often during animations.
- Mortal advises on 4-player games only.
- DiscardNet's training data encoded red 5m and red 5s incorrectly, so the released weights ignore those two inputs. The data builder is fixed; the model has not been retrained.
- Training scripts for the supporting models are not included.

## AI assistance

This project was developed with the help of [Claude Code](https://claude.com/claude-code), an AI coding assistant. It was used for writing and refactoring code, testing, and documentation, and is credited as a co-author in the commit history.

## Credits

[Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) · [Mortal](https://github.com/Equim-chan/Mortal) and [Mortal-S42](https://huggingface.co/haor/Mortal-S42) (downloaded by the setup script, not part of this repo) · [tenhou-to-mjai](https://github.com/NikkeTryHard/tenhou-to-mjai)

## License

Copyright (C) 2026 ZhengChaoAn0119. The code, documentation and trained weights of this repository are licensed under [AGPL-3.0](LICENSE): you may use, change and share them, and whoever distributes a version or runs one as a network service must offer its source under the same license. Mortal and the other components keep their own licenses. The license does not cover the game images in the dataset and the screenshots.

This is an unofficial fan project, not affiliated with Mahjong Soul or its publishers. Game images belong to their respective owners.
