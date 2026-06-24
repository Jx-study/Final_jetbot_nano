# JetBot 期末專案：路牌辨識與道路跟隨整合

本專案以 **JetBot Nano** 作為自走車平台，整合 **ResNet18 道路跟隨模型** 與 **YOLO11n 路牌辨識模型**，使車輛能完成賽道行駛，並在偵測到指定交通標誌時執行對應動作（停止、減速、等待、停在牌前）。

所有即時推論與控制皆在 JetBot Nano **本地端**執行，不依賴網路進行決策。

---

## 目錄

- [一、系統目標與架構](#一系統目標與架構)
- [二、執行環境（Docker / 容器）](#二執行環境docker--容器)
- [三、模型選擇與相容性測試](#三模型選擇與相容性測試)
- [四、資料收集](#四資料收集)
- [五、資料標註與資料集結構](#五資料標註與資料集結構)
- [六、Colab 訓練流程](#六colab-訓練流程)
- [七、模型驗證](#七模型驗證)
- [八、模型匯出與 TensorRT 轉換](#八模型匯出與-tensorrt-轉換)
- [九、Road Following 基礎建置（Project 5）](#九road-following-基礎建置project-5)
- [十、Demo 整合流程](#十demo-整合流程)
- [十一、State Machine 設計](#十一state-machine-設計)
- [十二、防誤判機制](#十二防誤判機制)
- [十三、風險與解法](#十三風險與解法)
- [十四、最終設定建議](#十四最終設定建議)
- [十五、預期成果](#十五預期成果)

---

## 一、系統目標與架構

### 1.1 系統功能

1. 使用既有 ResNet18 Road Following 模型進行巡線。
2. 使用 YOLO11n 進行四類交通路牌辨識。
3. 以 State Machine 控制車輛行為。
4. 降低誤判與重複觸發。
5. 在 JetBot Nano 上進行本地端推論，不依賴網路進行即時決策。

### 1.2 整體架構

```text
Camera
  ↓
Frame
  ├── ResNet18 Road Following
  │       ↓
  │   Steering Prediction
  │
  └── YOLO11n Sign Detection
          ↓
      Sign Class + Confidence
          ↓
      State Machine
          ↓
      Motor Control
```

- **ResNet18**：負責預設巡線行為。
- **YOLO11n**：負責偵測交通路牌。
- **State Machine**：依據偵測結果決定是否覆蓋原本巡線行為。

---

## 二、執行環境（Docker / 容器）

JetBot 的所有執行環境（PyTorch 1.7.0、torch2trt、JupyterLab）都在 Docker 容器內：

```text
容器名稱：jetbot_jupyter
映像：jetbot/jetbot:jupyter-0.4.3-32.5.0
JetPack：4.5 / TensorRT 7.1
```

### 2.1 操作方式對應

| 工作類型 | 操作方式 |
| --- | --- |
| 需要硬體操作（資料收集、live demo） | 用 browser 開 JupyterLab |
| 純運算（訓練、TensorRT 轉換） | 進容器下指令，或直接在 JupyterLab 跑 |
| 編輯程式碼 | 本地 VSCode 透過 SFTP 套件掛載 `/home/jetbot/jetbot`，存檔自動同步 |

### 2.2 進入容器

```bash
sudo docker exec -it jetbot_jupyter bash
```

### 2.3 環境確認

確認容器有在跑：

```bash
sudo docker ps
# 應該看到 jetbot_jupyter 和 jetbot_display 兩個容器
```

確認環境完整：

```bash
sudo docker exec -it jetbot_jupyter bash
python3 -c "import torch; print(torch.__version__)"   # 應輸出 1.7.0
python3 -c "import torch2trt; print('ok')"            # 應輸出 ok
```

### 2.4 Road Following notebook

本專案的 Road Following 流程沿用 **NVIDIA 官方 JetBot 專案**[^jetbot] 提供的 notebook，位於：

```text
/home/jetbot/jetbot/notebooks/road_following/
├── data_collection.ipynb
├── train_model.ipynb
├── live_demo_build_trt.ipynb
└── live_demo_trt.ipynb
```

[^jetbot]: NVIDIA-AI-IOT, *JetBot — An educational AI robot based on NVIDIA Jetson Nano*. GitHub: <https://github.com/NVIDIA-AI-IOT/jetbot>（官方文件：<https://jetbot.org>，MIT License）。原始參考 notebook 見 [`ref/road_following/`](../ref/road_following/)，本專案的修改與授權說明見 [NOTICE.md](NOTICE.md)。

### 2.5 相機異常排除

若相機卡住或無法開啟，可重啟相機服務：

```bash
sudo systemctl restart nvargus-daemon
sudo pkill -f python
sudo pkill -f gst-launch
```

---

## 三、模型選擇與相容性測試

### 3.1 Road Following — ResNet18

使用 JetBot 原本的 ResNet18 Road Following 模型。

- **輸入大小**：224 × 224
- **用途**：預測車道中心點或轉向方向

### 3.2 Sign Detection — YOLO11n

使用 YOLO11n，原因：

1. YOLO11n 已確認可在目前 JetBot Nano 環境轉換並執行。
2. YOLO11n 比 YOLOv4-tiny 訓練流程更簡潔。
3. YOLO11n 屬於 nano 模型，較適合 JetBot Nano 的有限算力。
4. 本專案只有四類近距離路牌，不需要大型模型。

### 3.3 模型相容性測試記錄（JetPack 4.5 / TensorRT 7.1）

**測試流程：**

1. 在 Google Colab 以 Ultralytics export ONNX：

```python
from ultralytics import YOLO

model = YOLO("模型名稱.pt")
model.export(format="onnx", imgsz=320, opset=10, simplify=False, dynamic=False, nms=False)
```

2. 將 `.onnx` 傳至 JetBot，用 `trtexec` 嘗試轉換：

```bash
/usr/src/tensorrt/bin/trtexec \
  --onnx=onnx的路徑 \
  --saveEngine=要存的路徑 \
  --fp16 \
  --workspace=1024
```

> ⚠️ 若遇到寫入權限問題（`Cannot open engine file`），改用 `sudo` 執行，並確認 `--saveEngine` 路徑與 `--onnx` 不在同一位置。

**測試結果：**

| 模型 | 結果 | 原因 |
| --- | --- | --- |
| YOLO26n | ❌ 失敗 | TRT 7.1 不支援 `OneHot` op |
| YOLO11n | ✅ 成功 | 相容 TRT 7.1，成功轉換並部署 |

**YOLO26n 失敗原因**：採用 NMS-free 推論架構，使用了 `OneHot` op，而 TensorRT 7.1 不支援此運算子。要執行 YOLO26 至少需要 TRT 8.x（對應 JetPack 5.x），但 Jetson Nano 最高僅支援 JetPack 4.6.4。

**YOLO11n 注意事項**：第一次轉換失敗（`Cannot open engine file`），原因為儲存路徑權限不足。解決方法：改用 `sudo` 執行，並確認 `--saveEngine` 路徑與 `--onnx` 不在同一位置。最終產生 `yolo11n.trt`，`trtexec` 回報 `PASSED`。

---

## 四、資料收集

### 4.1 路牌類別

| Class ID | Class Name | 動作 |
| -------- | ---------- | --------- |
| 0 | stop | 停止 2 秒後繼續 |
| 1 | pedestrian | 減速後繼續 |
| 2 | rail | 停止 5 秒後繼續 |
| 3 | blocked | 停在牌前；目標移開後恢復巡線 |

### 4.2 拍攝解析度

YOLO11n 使用 **320 × 320** 作為輸入（`imgsz = 320`），JetBot 相機亦設定為 320 × 320。

理由：

1. 320 比 224 保留更多細節，對較小／較遠的路牌辨識較有利。
2. 與部署時相機輸入尺寸一致，避免額外縮放造成的失真。
3. 仍屬 nano 模型可負擔的範圍，JetBot Nano 即時推論可接受。

> 若推論 FPS 不足，可考慮降到 `imgsz=224` 換取速度，但需重新訓練與轉換。

### 4.3 拍攝角度

相機固定在 Demo 會使用的角度：**約 40°～45°**。

原因：

1. 需要同時看見前方道路與路牌。
2. 避免訓練資料與 Demo 視角不一致。
3. 降低 Road Following 與 Sign Detection 整合時的 domain shift。

### 4.4 每類資料數量

本專案實際收集約 **100 張**，四類大致平均分配：

| 類別 | 張數 |
| ---------- | ------- |
| stop | 約 25 |
| pedestrian | 約 25 |
| rail | 約 25 |
| blocked | 約 25 |

**總量：約 100 張**

> 由於資料量較少，更倚重資料多樣性（不同距離、角度、光線）與防誤判機制（conf 門檻、連續幀確認、cooldown）來維持辨識穩定度。若實測辨識率不足，再針對較弱的類別補拍。


---

## 五、資料標註與資料集結構

### 5.1 資料標註

使用 **LabelImg** 標註，格式為 **YOLO Format**。每張圖片對應一個同名 `.txt` 標註檔。

範例：

```text
0 0.512 0.438 0.231 0.304
```

格式意義：

```text
class_id x_center y_center width height
```

所有座標皆為 0～1 的相對比例。

### 5.2 資料集結構

整理成 Ultralytics YOLO 格式：

```text
sign_dataset/
  images/
    train/
    val/
  labels/
    train/
    val/
  sign.yaml
```

建議切分比例：`train : val = 8 : 2`

### 5.3 sign.yaml

```yaml
path: /content/drive/MyDrive/sign_dataset

train: images/train
val: images/val

names:
  0: stop
  1: pedestrian
  2: rail
  3: blocked
```

> 注意：`names` 的順序必須與 LabelImg 標註時的 class id 一致。

---

## 六、Colab 訓練流程

### 6.1 安裝套件

```python
!pip install -U ultralytics
```

### 6.2 掛載 Google Drive

```python
from google.colab import drive
drive.mount('/content/drive')
```

### 6.3 訓練 YOLO11n

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")

model.train(
    data="/content/drive/MyDrive/sign_dataset/sign.yaml",
    imgsz=320,
    epochs=50,
    batch=16,
    patience=15,
    device=0
)
```

### 6.4 訓練參數

| 參數 | 設定 |
| -------- | ---------- |
| model | yolo11n.pt |
| imgsz | 320 |
| epochs | 50 |
| batch | 16 |
| patience | 15 |
| device | 0 |

> 若訓練結果不穩，可提高到 `epochs = 80`。

---

## 七、模型驗證

### 7.1 驗證指標

觀察 `Precision`、`Recall`、`mAP50`、`Confusion Matrix`。

目標：

```text
Precision > 0.90
Recall    > 0.90
mAP50     > 0.90
```

> 但最終以 JetBot 實測結果為主。

### 7.2 實拍測試

額外拍攝 50～100 張未參與訓練的測試圖片，測試內容：

1. 四類路牌是否能辨識。
2. 無路牌背景是否不誤判。
3. 遠距離是否能偵測。
4. 側邊路牌是否能偵測。
5. 光線變化下是否穩定。

---

## 八、模型匯出與 TensorRT 轉換

### 8.1 取得最佳權重

訓練完成後取得：

```text
runs/detect/train/weights/best.pt
```

### 8.2 匯出 ONNX

```python
from ultralytics import YOLO

model = YOLO("runs/detect/train/weights/best.pt")

model.export(
    format="onnx",
    imgsz=320,
    opset=11,
    simplify=False,
    dynamic=False,
    nms=False
)
```

產生 `best.onnx`。

### 8.3 複製到 JetBot

```bash
scp best.onnx jetbot@<JETBOT_IP>:/home/jetbot/jetbot/notebooks/final/
```

### 8.4 TensorRT 轉換

使用 `trtexec` 轉換（需確認 `--saveEngine` 路徑有寫入權限，必要時加 `sudo`）：

```bash
/usr/src/tensorrt/bin/trtexec \
  --onnx=/home/jetbot/jetbot/notebooks/final/best.onnx \
  --saveEngine=/home/jetbot/jetbot/notebooks/final/yolo11n.trt \
  --fp16 \
  --workspace=1024
```

輸出 `yolo11n.trt`。

> 若 `trtexec` 回報 `&&&& PASSED`，代表模型可在 JetBot Nano 本地端推論。

---

## 九、Road Following 基礎建置（Project 5）

YOLO 整合前，先建立穩定的 Road Following 基礎。整體流程：

```text
Step 0 環境確認 → Step 1 硬體校正 → Step 2 資料收集 → Step 3 模型訓練 → Step 4 TensorRT 轉換 → Step 5 PID 整合與調參
```

### 9.1 硬體基礎校正（Steering Bias 測定）

**目的：** 在開 AI 之前先排除馬達公差，找出讓 JetBot 走直線所需的修正值。

1. 打開 `live_demo_trt.ipynb`，但**先不要** `camera.observe(execute)`。
2. 手動設定 `speed_gain = 0.2`、`steering = 0.0`，讓 JetBot 在直線上行駛。
3. 觀察實際軌跡：
   - 偏左 → `steering_bias` 調正值（往右補）
   - 偏右 → `steering_bias` 調負值（往左補）
4. 反覆微調直到肉眼看起來走直為止，**記錄最終 Bias 值**備用。

### 9.2 Road Following 資料收集

使用 `data_collection.ipynb`，在 **browser JupyterLab** 執行（需要 widget 和相機畫面）。以滑鼠在 live 影像上點擊放置目標點，座標（x, y）會寫入檔名存成資料集。

**輔助線**：在 live 預覽疊上輔助線（中央垂直線 + 畫面 45%／55% 高度兩條水平線 + 中心十字），協助把標記點對齊到一致的高度與車道中心。輔助線**僅用於顯示**，存檔時寫入相機原始影像（不含輔助線），避免污染訓練資料。

**場景規劃（累計約 290 張）：**

| 場景類型 | 操作說明 | 標記方式 | 張數（累計） |
|---|---|---|---|
| 直線段（中央） | 把 JetBot 放在道路中心直走 | 目標點標在畫面正前方中央 45~55% 高度 | 40 |
| 直線段（偏左） | 把 JetBot 故意放偏左側 | 目標點標回道路中心方向 | 25 (65) |
| 直線段（偏右） | 把 JetBot 故意放偏右側 | 目標點標回道路中心方向 | 25 (90) |
| 雙線段落（內道） | 把 JetBot 放在內道中心直走 | 目標點標在內道前方中央 | 25 (115) |
| 雙線段落（外道） | 把 JetBot 放在外道中心直走 | 目標點標在外道前方中央 | 25 (140) |
| 彎道入口 | JetBot 在進彎前，正常速度接近彎道 | 目標點標在彎道內側前方，引導開始轉向 | 25 (165) |
| 彎道中段 | JetBot 持續在彎道中行駛 | 目標點標在彎道弧線前方，保持轉向 | 25 (190) |
| 彎道出口 | JetBot 快出彎道回到直線 | 目標點逐漸標回正前方中央 | 25 (215) |
| 單線轉彎變雙線 | 從單線彎道出來進入雙線的銜接處，正常行駛 | 目標點標在車道自然延伸的前方 | 35 (250) |
| 雙線轉單線過渡 | 在外道直走到合併點才自然併入單線 | 目標點標在合併後單線中心方向 | 40 (290) |
| **總計** | | | **290** |

**標記原則：**

- 目標點放畫面 **45~55% 高度處**（從頂部算）。
- X 軸：車子需要往哪邊修正就往那邊偏。
- **全程走外道**，標記點永遠在外道中心延伸方向。
- 雙線轉單線過渡段**多走幾趟**，這段最重要。

```text
正確示範
  偏左時 → 目標點擺在車道中央偏右前方
  彎道時 → 目標點跟著彎道弧度延伸出去，不要直直往前
```

---

## 十、Demo 整合流程

### 10.1 主流程

```text
讀取 camera frame（camera.observe(update) 事件驅動）
↓
每 4 幀以背景執行緒跑一次 YOLO11n 偵測（DETECT_INTERVAL）
↓
nearest_sign() 取最近有效路牌 → confirm() 連續幀確認
↓
State Machine 判斷：
  blocked    → robot.stop()（停在牌前，return）
  pedestrian → 半速巡線（return）
  其餘       → ResNet 全速巡線
↓
stop / rail → 通過冷卻後以執行緒執行停車動作
↓
（無有效路牌或假路標 → 維持全速巡線）
```

實作上採用 Project 5 的事件驅動方式 `camera.observe(update)`：每次相機更新都呼叫 `update()`。YOLO 偵測以背景執行緒每 4 幀跑一次，主流程**先依確認後的路牌決定覆蓋行為，再決定巡線速度**，確保無路牌時車輛持續前進。

ResNet 巡線採 PD 控制（沿用 Project 5）：

```text
x, y  = model_trt(preprocess(image))
angle = arctan2(x, y)
pid   = angle * steering_gain + (angle - angle_last) * steering_dgain
steering = pid + steering_bias
left  = speed + steering
right = speed - steering
```

### 10.2 推論頻率

| 模型 | 頻率 |
| --- | --- |
| Road Following | 每一幀執行 |
| YOLO11n | 每 4 幀執行一次（`DETECT_INTERVAL = 4`，背景執行緒） |

原因：

1. 降低 JetBot Nano 負擔。
2. 避免 Road Following FPS 過低。
3. 路牌不需要每幀偵測。
4. 以背景執行緒偵測，避免阻塞巡線控制。

---

## 十一、State Machine 設計

實作上以「巡線為預設行為，路牌動作為覆蓋」的方式處理：平時持續 ResNet 巡線（等同 NORMAL）。每幀以 `nearest_sign()` 取出框最寬（最近）且通過 conf／框寬門檻的路牌，再經 `confirm()` 連續幀確認後，依類別執行對應動作。

動作分兩種型態：

- **觸發式（stop / rail）**：滿足冷卻條件後啟動一次性動作（原地停一段時間），動作期間 `busy=True`，巡線與偵測都讓位，完成後自動恢復巡線。
- **持續式（pedestrian / blocked）**：每幀判斷，看到就持續作用、目標移開（不再是最近牌）就自動恢復，不使用冷卻。

### 11.1 行為規則

| 路牌 | class id | 型態 | 動作 |
| --- | --- | --- | --- |
| stop | 0 | 觸發式 | 原地停止 2 秒後繼續 |
| pedestrian | 1 | 持續式 | 半速（speed_scale=0.5）巡線，移開即恢復全速 |
| rail | 2 | 觸發式 | 原地停止 5 秒後繼續 |
| blocked | 3 | 持續式 | 停在牌前；目標移開／不再是最近牌時恢復巡線 |

### 11.2 各狀態行為

**NORMAL（預設）**

ResNet PD 巡線。無有效路牌、假路標、或在 cooldown 內皆維持此行為。

**PEDESTRIAN** — 偵測到 `pedestrian`（持續式）：

```text
road_following(image, speed_scale=0.5)   # 半速巡線，方向每幀照常更新
目標移開 → 自動恢復全速巡線
```

**STOP** — 偵測到 `stop`（觸發式）：

```text
robot.stop()
time.sleep(2)
回到巡線
```

**RAIL** — 偵測到 `rail`（觸發式）：

```text
robot.stop()
time.sleep(5)
回到巡線
```

**BLOCKED** — 偵測到 `blocked`（持續式）：

```text
robot.stop()   # 停在牌前
目標移開／不再是最近牌 → 恢復巡線
```

---

## 十二、防誤判機制

| 機制 | 設定（變數） | 說明 |
| --- | --- | --- |
| Confidence Threshold | `CONF_THRESH = 0.6` | 低於門檻的偵測直接忽略 |
| 連續幀確認 | `CONFIRM_FRAMES = 2` | 同一類連續出現 2 幀才採信（`confirm()`） |
| 全域 Cooldown | `COOLDOWN_SEC = 1.5` | 任何觸發式動作後 1.5 秒內不再觸發任何牌 |
| per-class Cooldown | stop / rail 各 10 秒 | `PER_CLASS_COOLDOWN`，避免對同一個牌反覆停車 |
| 框寬門檻 | `MIN_BOX_WIDTH = 50` px | 框寬小於門檻代表太遠，先不反應 |

**框寬門檻說明**：太小代表路牌仍遠，提早反應會導致停止位置不準（尤其影響 `blocked` 不得超過號誌）。

> 註：pedestrian / blocked 為持續式（每幀判斷），不走觸發式，因此不使用冷卻。

### 無關假路牌處理

若 Demo 的假路牌為無關圖片，則不另外標成類別。處理方式：

```text
偵測結果不在四類有效路牌中（nearest_sign 回傳 None）
↓
不執行任何路牌動作
↓
ResNet 巡線持續運作，車輛照常前進
```

亦即假路標「不觸發動作，但車子仍自走」。並透過背景圖片、conf 門檻、連續幀確認共同降低誤判（評分標準：對假路標做動作一次扣 2 分）。

---

## 十三、風險與解法

| 問題 | 解法 |
| ---------------------- | --------------------------------- |
| 路牌太遠偵測不到 | 增加遠距離資料，使用 imgsz=320 |
| 假路牌誤判 | 提高 conf、加入背景圖、連續 2 幀確認 |
| Road Following 因相機角度失效 | 固定 45° 測試，必要時補拍 road following 資料 |
| JetBot FPS 太低 | YOLO 每 4 幀以背景執行緒跑一次 |
| 重複觸發同一路牌 | 加入 cooldown |
| 網路卡頓 | 即時推論與控制全部在 JetBot 本地執行 |

---

## 十四、最終設定（依 final.ipynb 實際參數）

```text
Road Following: ResNet18 TensorRT (torch2trt, best_steering_model_xy_trt.pth)
Sign Detection:  YOLO11n TensorRT (TRT_YOLO, "yolov11n", 320x320, 4 classes)
camera:          320 x 320 @ 15 fps
YOLO imgsz:      320
conf threshold:  0.6   (CONF_THRESH)
detect interval: 4 frames   (DETECT_INTERVAL)
min box width:   50 px   (MIN_BOX_WIDTH)
confirm frames:  same sign for 2 consecutive detections   (CONFIRM_FRAMES)
global cooldown: 1.5 s   (COOLDOWN_SEC，任何動作觸發後)
per-class cooldown: stop / rail 各 10 s   (PER_CLASS_COOLDOWN)
sign actions:
  stop       觸發式：原地停 2 秒後恢復巡線
  rail       觸發式：原地停 5 秒後恢復巡線
  pedestrian 持續式：偵測到時半速（speed_scale=0.5）巡線，移開即恢復全速
  blocked    持續式：停在牌前；目標移開／不再是最近牌時恢復巡線
```

> 巡線參數（slider 預設值）：steering gain 0.08、steering kd 0.0、steering bias 0.01、speed gain 0.0（demo 時手動調整）。

---

## 十五、預期成果

完成一套可於 JetBot Nano 本地端執行之自走車系統。車輛能在賽道中進行道路跟隨，並在偵測到指定交通標誌時執行停止、減速、等待或停在牌前等動作，達成期末專案所需之道路場景辨識與控制功能。
