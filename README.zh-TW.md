# Mahjong YOLO Recognition

[English](README.md) | **繁體中文**

這是一個 Windows 桌面 App：看著雀魂的牌桌，用 YOLOv8 讀出桌上每一張牌，把對局重建成結構化的牌譜，並建議下一步怎麼打。從資料蒐集與標註、模型訓練、推論加速、牌局追蹤到介面，都由一個人獨立完成，開發過程[有使用 AI 協助](#ai-協助)。

![實際對局的兩次摸牌：App 先標出該打的牌，接著建議立直](docs/images/gameplay.gif)

*友人房對電腦的實際錄影，使用 Mortal 與自動打牌測試模式。依序是摸牌、標出該打的牌、建議跳過鳴牌、立直。錄影只會存下遊戲畫面，所以圖中的標記是依 App 當時的建議記錄重新畫上的。*

完整視窗會顯示 App 從牌桌讀到的所有資訊：

![App 畫面：左邊是即時偵測，右邊是重建後的牌桌與建議捨牌](docs/images/table_app.png)

| | 結果 | 測試資料 |
|---|---|---|
| 全桌偵測（34 類） | **99.43%** 的牌完全正確 | 265 張未參與訓練的畫面，11,652 張牌 |
| 偵測速度 | **4.6 ms**（218 FPS），含前後處理 | GTX 1660 SUPER，TensorRT FP16 |
| 單張牌分類 | top-1 **99.35%** | 1,549 張真實牌面，從未用於訓練 |
| 捨牌模型（DiscardNet） | 與高手選擇一致：top-1 **68.6%**、top-3 93.2% | 701,078 次未參與訓練的決策 |

## 使用 App

**[下載 Windows 安裝檔](https://github.com/ZhengChaoAn0119/Mahjong_yolo_recognition/releases/latest)**：不需要 Python 或顯示卡。安裝檔沒有數位簽章，Windows 可能會顯示警告。安裝的是[桌面版](#桌面版)；以下說明如何從原始碼執行。

需要 Windows、Python 3.12，建議有 NVIDIA 顯示卡。模型權重已放在 repo 裡。

```powershell
git clone https://github.com/ZhengChaoAn0119/Mahjong_yolo_recognition.git
cd Mahjong_yolo_recognition
pip install -r requirements.txt
```

不開遊戲也能試，用附帶的驗證畫面回放：

```powershell
python table_app.py --replay dataset/full_table/images/val
```

實際使用時，先用視窗或瀏覽器開啟雀魂並保持畫面可見，再執行：

```powershell
python table_app.py
```

App 會依視窗標題找到遊戲，局數、風位和分數也都從畫面讀取，不需要手動輸入。

| 按鍵 | 功能 |
|---|---|
| F9 | 切換顯示：完整視窗 → 迷你視窗 → 直接標在遊戲畫面上 |
| F8 | 暫停／繼續 |
| F7 | 錄下對局 |
| F10 | 儲存目前畫面，供標註使用 |
| F6 | 開關自動打牌（需加 `--autoplay`） |

### 桌面版

`app/` 是較新、較精簡的介面，使用 Tauri 和 TypeScript。它只顯示該打的牌，可以縮成浮在遊戲上的膠囊，並以 ONNX Runtime 執行，不需要 PyTorch 或顯示卡。另外需要 Node.js、Rust 和 MSVC 建置工具：

```powershell
python scripts/setup_mortal.py      # 選用：沒有安裝時改用 DiscardNet
python scripts/export_onnx.py
cd app
npm install
npm run tauri dev
```

| 按鍵 | 功能 |
|---|---|
| F9 | 切換面板與膠囊 |
| F6 | 開關自動打牌 |

想自己製作安裝檔，請看[打包說明](docs/ARCHITECTURE.md#打包)。

### 選擇建議模型

| `--advisor` | 建議內容 | 安裝 |
|---|---|---|
| `mortal` | 捨牌、立直、鳴牌、和牌（四麻） | `python scripts/setup_mortal.py`，需要 [Rust](https://rustup.rs) 和 MSVC 建置工具 |
| `discardnet` | 只建議捨牌 | 不需安裝，本專案自行訓練，已附權重 |
| `auto`（預設） | 有安裝 Mortal 就用 Mortal，否則用 DiscardNet | |
| `none` | 只辨識，不給建議 | |

### 加快偵測（選用）

在 GTX 1660 SUPER 上，PyTorch 每張約 11 ms，TensorRT 為 4.6 ms：

```powershell
pip install tensorrt
python training/full_table/export.py
```

### 自動打牌測試

加上 `--autoplay`（或在桌面版選「自動打牌」）後，可以讓 Mortal 代為點擊，用來測試整條流程。這個功能預設關閉，只供友人房對電腦使用：預設只有畫面顯示是友人房才會點擊，遇到段位場會自動關閉。安裝版的這項檢查固定開啟。

> **使用前請注意：** 即時輔助和自動操作可能違反遊戲服務條款，帳號有被停權的風險。本專案用於研究和檢討自己的對局，請勿用在段位場。

## 運作方式

```mermaid
flowchart LR
    A[螢幕截圖<br/>1128×634] --> B[畫面分類<br/>是否對局中]
    B --> C[YOLOv8n<br/>全桌偵測]
    C --> D[版面解析<br/>手牌・牌河・副露]
    D --> E[規則追蹤器<br/>重建牌譜]
    A --> F[文字讀取<br/>分數・局數・風位]
    F --> E
    E --> G[Mortal / DiscardNet]
    G --> H[介面／遊戲內標註]
```

系統不會完全相信單一畫面，因為出牌動畫、牌面閃光和伸過桌面的手都會造成誤判。變化要符合麻將規則（不會有第五張相同的牌，也不會有不合法的鳴牌），而且桌上的牌數要和畫面顯示的餘牌數對得上，追蹤器才會接受。輸出是 mjai 格式的牌譜，也就是 Mortal 的輸入格式。

程式架構、核心與介面的通訊格式，以及想改某個功能該從哪裡開始，請看 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

這個專案從單張牌分類開始，接著做到手牌辨識、全桌偵測，最後成為這個 App。

## 模型

### 1. 全桌偵測

使用 YOLOv8n，一次推論讀完整張牌桌，每張畫面平均約 45 張牌。

| 區域 | 牌數 | 正確率 | 認錯 | 漏抓 | 誤抓 |
|---|---|---|---|---|---|
| 手牌 | 3,426 | 99.62% | 5 | 8 | 11 |
| 牌河 | 6,920 | 99.39% | 24 | 18 | 45 |
| 副露 | 1,043 | 98.95% | 9 | 2 | 10 |
| 寶牌指示牌 | 263 | 100% | 0 | 0 | 1 |

這裡用 App 實際的信心門檻逐張計算，而不是 mAP，因為只要讀錯一張牌，建議就可能出錯。265 張畫面中有 187 張完全沒有錯誤。

真正有效的做法：

- **依區塊切分資料，而不是逐張隨機切。** 連續截圖幾乎一樣，隨機切分會讓驗證集洩漏。這裡每 10 張連續畫面為一組，每 6 組取 1 組做驗證。早期的 mAP 0.995 是在訓練資料上量的，沒有參考價值。
- **用模型檢查標註。** 列出模型與標註不一致的框，找出了系統性的標註錯誤，例如把二萬標成三萬。修正這些錯誤的幫助比更換模型架構更大。
- **不分類別的 NMS。** 同一張牌常被框兩次，而且類別不同。改成跨類別抑制後，在當時的驗證集上，誤抓從 27 個降到 2 個。
- **真實牌面的 copy-paste 增強。** 只用同一區域、大小相近的牌互換，透視才會正確，並提高容易混淆的萬子比例。
- **矩形輸入。** 用 640×1120 取代正方形，運算量少約 43%。再加上 TensorRT FP16 和精簡的推論程式，延遲從 33 ms（每張畫面裁成五塊各跑一次）降到 5 ms 以內。

### 2. 單張牌分類

使用 YOLOv8s-cls，輸入為 96×96 的牌面。我先用真實牌面比較了十個早期模型，選出訓練方法，再用本 repo 的程式重新訓練。最初使用的 ResNet18 在幾乎相同的測試集上是 94.4%。由於挑選訓練方法時也參考了這份測試集，99.35% 會略為樂觀。

![測試集中的牌面](docs/images/tiles.png)

全桌偵測已經會輸出類別，所以 App 不需要這個模型。如果手上已有裁好的牌面，它是較輕量的選擇：

```powershell
python training/tile_classifier/evaluate.py --predict tile.png
```

### 3. 打牌建議

**DiscardNet** 是我自己訓練的模型：在 34 種牌上做一維卷積的 ResNet（128 通道 × 8 個區塊，82 萬參數），同時輸出捨牌策略和局面價值。訓練方式是模仿學習，資料來自 18,000 場天鳳高段位對局的 910 萬次捨牌。

**Mortal** 是我實際使用的模型。DiscardNet 的準確率停在 68–69%，而更寬的網路在 6 GB 的 GTX 1660 SUPER 上訓練太慢。在 50 場未見過的對局中，公開的 [Mortal-S42](https://huggingface.co/haor/Mortal-S42) 權重與高手捨牌的一致率是 78.2%，DiscardNet 是 68%，而且 Mortal 還能判斷立直和鳴牌。因此我把力氣放在提供正確的牌譜：用牌桌狀態重建的牌譜，有 99.76% 的決策與使用原始牌譜時相同（20 場、10,949 次摸牌）。

### 輔助模型

| 模型 | 用途 |
|---|---|
| `models/scene` | 區分對局中、結算畫面和大廳 |
| `models/reader` | 讀取分數、局數和風位 |
| `models/tile_backs` | 找出別家蓋著的手牌，用來判斷摸切或手切 |

## 資料集

| 資料夾 | 內容 |
|---|---|
| `dataset/full_table` | 1,542 張真實畫面（訓練 1,277／驗證 265），約 68,700 個牌面標註，YOLO 格式 |
| `dataset/tiles` | 彩色牌面，訓練 974／驗證 230／測試 1,549，每類一個資料夾 |

類別為 `1m`–`9m`、`1p`–`9p`、`1s`–`9s`、`east`、`south`、`west`、`north`、`white`、`green`、`red`。全桌畫面中的玩家名稱已遮蔽。為了縮小 repo，畫面以 WebP 儲存；若用原始 PNG，偵測正確率是 99.49%。

天鳳牌譜沒有附上，請從 [tenhou-to-mjai](https://github.com/NikkeTryHard/tenhou-to-mjai) 取得。

## 訓練模型

**全桌偵測**

```powershell
python training/full_table/augment.py
python training/full_table/train.py --name v8n_1120
python training/full_table/evaluate.py runs/full_table/v8n_1120/weights/best.pt
```

訓練從 `synthetic_base.pt` 開始，這是我先用合成牌桌預訓練的權重。想加入自己的資料，可以用 `capture.py` 截圖、`label.py` 標註（由目前的模型先畫框，並在標註過程中於背景微調），最後用 `audit_labels.py` 檢查。

**單張牌分類**

```powershell
python training/tile_classifier/train.py
python training/tile_classifier/evaluate.py runs/tile_classifier/stage2/weights/best.pt
```

**DiscardNet**：先把牌譜放到 `dataset/tenhou/raw/<年份>/`，再執行：

```powershell
python training/discard_net/build_dataset.py --years 2025 --limit 18000
python training/discard_net/train.py --epochs 40
```

使用 GTX 16xx 的話有兩點要注意：不要開 AMP，在這張卡上訓練反而更慢；6 GB 記憶體不夠時，請調低 `--batch`。

## 專案結構

```text
table_app.py    完整視窗版 App（Tkinter）
core_service.py 沒有視窗的核心，供桌面版使用
app/            桌面版：TypeScript 介面、Rust（Tauri）外殼
src/            截圖、偵測、解析、追蹤、建議
models/         訓練好的權重
dataset/        全桌畫面與單張牌面
training/       標註、訓練、評估、匯出
scripts/        安裝 Mortal、匯出 ONNX、製作安裝檔
packaging/      PyInstaller 設定
docs/           技術架構
```

## 已知限制

- 只用一種遊戲客戶端和預設版面訓練，其他牌面造型或版面沒有測試過。
- 剩下的錯誤多半是 6 索與 9 索互認，以及相似的萬子，常發生在動畫期間。
- Mortal 只支援四人麻將。
- DiscardNet 的訓練資料沒有正確編碼赤五萬和赤五索，所以附上的權重會忽略這兩個輸入。資料產生程式已修正，但模型尚未重新訓練。
- 沒有附上輔助模型的訓練程式。

## AI 協助

本專案開發時使用 AI 程式助理 [Claude Code](https://claude.com/claude-code) 協助撰寫與重構程式、測試及撰寫文件，commit 紀錄中也將它列為共同作者。

## 致謝

[Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) · [Mortal](https://github.com/Equim-chan/Mortal) 與 [Mortal-S42](https://huggingface.co/haor/Mortal-S42)（由安裝程式下載，不包含在本 repo）· [tenhou-to-mjai](https://github.com/NikkeTryHard/tenhou-to-mjai)

## 授權

Copyright (C) 2026 ZhengChaoAn0119。本 repo 的程式碼、文件和訓練好的權重採用 [AGPL-3.0](LICENSE) 授權：可以自由使用、修改和分享，但散布或架成網路服務時，必須以相同授權提供原始碼。Mortal 和其他元件沿用各自的授權。資料集和截圖中的遊戲畫面不在授權範圍內。

本專案為非官方的愛好者作品，與雀魂及其發行商無關。遊戲畫面的權利屬於原權利人。
