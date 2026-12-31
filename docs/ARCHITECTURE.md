# 技術架構與流程

給第一次接觸這個專案的開發者。功能介紹、模型成績和訓練方法在 [README](../README.zh-TW.md)，這裡只說明程式怎麼運作、改東西要去哪裡改。

## 一句話說明

App 看雀魂的畫面，用 YOLO 讀出每張牌，依麻將規則重建成牌譜，再交給 Mortal 決定下一步。它只看畫面和操作滑鼠，不讀遊戲記憶體，也不碰網路封包。

## 整體架構

```mermaid
flowchart LR
    subgraph app["mahjong-assistant.exe"]
        UI["介面<br/>TypeScript（app/src）"]
        SH["外殼<br/>Rust + Tauri 2（app/src-tauri）"]
    end
    subgraph core["core.exe（core_service.py）"]
        P["辨識與追蹤<br/>src/"]
        W["Mortal 工作行程"]
    end
    G["雀魂視窗"]
    UI <-->|Tauri 事件／指令| SH
    SH <-->|stdin / stdout，一行一個 JSON| P
    P <--> W
    G -->|畫面| P
    P -.->|自動打牌時點擊| G
```

| 層 | 負責 | 不負責 |
|---|---|---|
| 介面 | 把核心送來的狀態畫出來、模式切換 | 任何牌局判斷 |
| 外殼 | 視窗與膠囊、F6／F9 快捷鍵、啟動和結束核心 | 任何牌局判斷 |
| 核心 | 擷取、辨識、追蹤、建議、自動打牌 | 任何畫面 |

核心是獨立行程，原因有兩個：介面當掉時 stdin 會關閉，核心就會停止自動打牌並結束，不會留在背景繼續點滑鼠；另外，換介面也不需要動核心。

`table_app.py` 是較早的 Tkinter 介面，直接使用 `src/`，會顯示偵測框和事件紀錄，適合除錯。

## 一張畫面的旅程

`src/table_pipeline.py` 的 `_detect_loop` 每秒最多跑 30 次：

| 順序 | 步驟 | 檔案 | 輸出 |
|---|---|---|---|
| 1 | 找到遊戲視窗並截圖，縮成 1128×634 | `screen_capture.py` | 影像 |
| 2 | 判斷是不是對局畫面，不是就跳過 3、4 | `scene_classifier.py` | `play` / `win` / `draw` / `score` / `end` / `other` |
| 3 | 偵測所有的牌 | `detector.py`、`infer.py` | 類別、信心、方框 |
| 4 | 分出手牌、牌河、副露、寶牌，並用顏色認赤牌 | `table_parser.py` | `TableSnapshot` |
| 5 | 讀局數、分數、風位、餘牌數 | `table_info.py` | 通過規則檢查的數值 |
| 6 | 比對前後畫面，更新牌局 | `table_tracker.py` | `TableState` 與動作紀錄 |
| 7 | 判斷別家是摸切還是手切 | `hand_lines.py`、`hand_motion.py` | 補進動作紀錄 |

牌局有變化時，另一條執行緒 `_advise_loop` 會拿一份狀態副本去問 Mortal。介面和自動打牌都只讀 `pipeline.latest()`，不會卡住偵測。

### 追蹤器：最重要也最複雜的部分

`TableSnapshot` 是「這張畫面看起來是什麼」，`TableState` 是「我們相信牌局是什麼」。單一畫面會因為動畫、反光或手擋住而讀錯，所以 `TableTracker` 要有證據才更新：

- **規則：** 同一種牌不會超過 4 張、同一家不會連打兩張、吃只能吃上家、副露必須是合法的組合。
- **數量：** 桌上的牌數要和畫面上的「餘 N」對得起來。
- **下一步：** 看不清楚的動作，等遊戲的下一個動作來證實。

原則是**用規則和證據判斷，不要用「停留幾秒」判斷**。只有讀不到餘牌數，或是三人麻將時，才會退回舊的等待時間規則。

追蹤器也會留下依序的動作紀錄（`actions`），這是重建牌譜的來源。

### 從牌局到建議

1. `mortal_advisor.py` 的 `build_events` 把 `actions` 轉成 mjai 事件。自己的起手牌沒有被記錄，所以從目前手牌反推。
2. 事件送到獨立行程裡的 `libriichi`（Rust），它呼叫 Mortal 的 ONNX 模型。獨立行程可避免卡住偵測；`libriichi` 遇到不合法的牌譜會讓整個行程中止，這時會自動重啟。
3. 結果包成 `Advice`，並帶著 `state_version`。版本和目前牌局不同的建議就是過期的，不會顯示，也不會點擊。
4. `view.py` 把目前狀態整理成給介面用的 JSON。

沒有安裝 Mortal 時會改用 `DiscardNet`，只建議捨牌，也不能自動打牌。

### 自動打牌

`autoplay.py` 的 `AutoPlayer` 是一條執行緒：

1. `plan()` 把最新建議變成要按的按鈕或牌。
2. 確認房間、確認畫面和牌局一致、確認按鈕真的出現。
3. 點擊前檢查遊戲視窗有沒有被擋住。使用者正在動滑鼠時會先等待。
4. 點擊後看畫面有沒有反應，沒有就重試，再失敗就放棄這一手。

**只限友人房。** 每次動作前都會檢查當下畫面，看到段位場就關閉，認不出是友人房就不點。介面和通訊協定都沒有關掉這個檢查的方法，安裝版也固定開啟。請保留這個設計：段位場的對手是不知情的真人。

## 核心與介面的通訊

每行一個 JSON。完整型別在 `app/src/protocol.ts`，說明在 `core_service.py` 開頭。

| 方向 | 訊息 | 意思 |
|---|---|---|
| 介面 → 核心 | `{"cmd":"suggest","on":true}` | 開關建議 |
| | `{"cmd":"auto","on":true}` | 開關自動打牌 |
| | `{"cmd":"stop"}` | 兩者都立刻關閉 |
| | `{"cmd":"quit"}` | 結束 |
| 核心 → 介面 | `{"type":"ready",...}` | 模型載入完成，`auto` 表示能不能自動打牌 |
| | `{"type":"view",...}` | 目前狀態，有變化才送 |
| | `{"type":"auto","on":false,"code":"ranked",...}` | 自動打牌開關了，`code` 是原因 |
| | `{"type":"error",...}` | 錯誤 |

牌用 mjai 寫法：`5m`、`5mr`（赤五萬）、`E S W N P F C`。

加欄位時要改三個地方：`src/view.py`、`app/src/protocol.ts`、`app/src/screen.ts`。

## 座位與牌的編號

- **座位**以自己為準：0 自家、1 下家、2 對家、3 上家。
- **牌**在程式內部是 0–33：萬 0–8、筒 9–17、索 18–26、東南西北 27–30、白發中 31–33。赤牌是同一個編號加上 `aka`。
- YOLO 的類別編號順序不同，一律用 `tile_codec.py` 轉換；mjai 字串用 `mjai_codec.py`。

## 設定檔

`dev_settings.json` 是選用的，不進 git，也不隨安裝檔提供。啟動時讀一次，值必須是 `true` 或 `false`，否則用預設值。

| 選項 | 預設 | 作用 |
|---|---|---|
| `record` | `false` | 每場自動錄影，並記錄點擊和出錯截圖 |
| `play_again` | `false` | 自動打牌在終局後按「再來一場」 |
| `room_guard` | `true` | 自動打牌只限友人房。安裝版固定為 `true`，不讀這一項 |
| `python` | `"python"` | 只有開發版的外殼會讀：用哪個 Python 啟動核心 |

| | 開發版 | 安裝版 |
|---|---|---|
| 設定檔 | 專案根目錄 | `%APPDATA%\io.github.zhengchaoan0119.mahjong-assistant\` |
| 錄影 | `recordings\` | 「影片」資料夾的 `majsoulY\` |

預設值在 `src/autoplay.py` 的 `DEV_DEFAULTS`，路徑在 `src/user_dir.py`。

## 開發環境

需要 Windows、Python 3.12、Node.js、Rust 和 MSVC 建置工具。Python 必須是 3.12，因為 `libriichi` 是為這個版本編譯的。

```powershell
pip install -r requirements.txt
python scripts/setup_mortal.py      # 下載並編譯 Mortal
python scripts/export_onnx.py       # 產生 .onnx（不進 git）

cd app
npm install
npm run tauri dev                   # 啟動完整 App
```

其他常用方式：

```powershell
# 只看介面，不需要遊戲和核心：開 http://localhost:1420/dev.html?p=0
npm run dev

# 不開遊戲，用存好的畫面跑核心
python core_service.py --replay <畫面資料夾> --replay-hold 0.12

# 除錯用的舊介面，會顯示偵測框
python table_app.py --replay dataset/full_table/images/val
```

`--replay` 的畫面要是**同一局的連續畫面**才會有建議。`images/val` 是零散的截圖，只能用來看辨識結果。

## 打包

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r packaging/requirements.txt
.venv/Scripts/python.exe scripts/build_app.py
```

流程是：PyInstaller 做出 `build/core/core.exe`（不含 PyTorch）→ 收集授權檔 → `check_core.py` 用錄影測試核心 → Tauri 做出安裝檔。測試沒過就不會產生安裝檔。成品在 `app/src-tauri/target/release/bundle/nsis/`。

散布安裝檔前請先處理授權：Mortal 的執行程式（`libriichi`）是 AGPL-3.0，需要一併提供對應的原始碼；Ultralytics 也採用 AGPL-3.0。

## 想改某個東西，從哪裡開始

| 想做的事 | 看這裡 |
|---|---|
| 牌認錯了 | `training/full_table/`（標註、訓練、評估），改完重跑 `export_onnx.py` |
| 牌認對了，但歸錯區域 | `src/table_parser.py` |
| 牌局紀錄錯了（漏鳴牌、多一張） | `src/table_tracker.py`，先用錄影重現 |
| 有牌局但沒有建議 | `src/mortal_advisor.py` 的 `build_events` |
| 局數或分數讀錯 | `src/table_info.py` |
| 自動打牌沒點或點錯 | `src/autoplay.py`，看錄影資料夾的 `clicks.jsonl` 和截圖 |
| 介面文字 | `app/src/screen.ts` |
| 視窗、膠囊、快捷鍵 | `app/src-tauri/src/` |

**除錯建議：** 設定 `"record": true` 打一場，錄影資料夾會有影片、每張畫面的時間、動作紀錄和每次建議，可以對照畫面找出第一個出錯的動作。

## 已知限制

- 只支援預設版面。局數、分數等文字的位置是固定的。
- 三人麻將只能辨識，沒有建議。
- 對局中途才啟動或重新啟動時，當局可能沒有建議，下一局會恢復。
