# 基於 KNEO Pi 與 YOLOv7-tiny 之 AI 智慧停車場車位即時辨識系統

> Edge AI Parking Space Occupancy Detection Using **KNEO Pi (Kneron KL730 NPU)**, Fine-Tuned Single-Class **YOLOv7-tiny**, Ground-Plane Polygon ROI & Real-Time Multi-Lot Web Dashboard.

![System Architecture](report_figures/fig1_system_architecture.png)

## 專案亮點與實測成果

- **端到端邊緣 AI 部署**：於 **KNEO Pi（ARM Cortex-A55 4 核 1.1 GHz + Kneron KL730 NPU）** 實機部署 INT8 量化模型 `models_730.nef`（**6.75 MB**，較 FP32 ONNX 壓縮 3.4×，**276 / 276 節點 100% NPU 執行**）。
- **ARM 端 2.7× 推論優化**：透過 KL730 硬體 ISP `image` 模式（RGBA8888 + `KP_NORMALIZE_YOLO`）、Logit 空間預篩選、零轉置張量索引與 ROI AABB 快速排除，端到端推論由 `194.25 ms`（`5.15 FPS`）加速至 **`71.68 ms`（`13.95 FPS`）**，純 NPU 僅 **`30.47 ms`（`32.82 FPS`）**。
- **跨天候高精度與量化近乎零掉點**：於 3 座跨國實景停車場（信州松本機場 103 格、草津天狗山 14 格、波蘭 Lublin 5 格，共 **1,739 個獨立驗證車格**）實測，KNEO Pi KL730 INT8 達 **`95.00%` 整體準確率**、`84.92%` 召回率、`79.53%` F1-Score（與電腦 FP32 僅差 `-0.23%`）。
- **四重幾何防誤判**：車底 45% 接地框 ＋ 車底中心錨點 ＋ 雙向重疊比例 ＋ `1 車 → 最佳 1 格` 唯一指派 ＋ `TemporalSmoother(K=2)`，有效解決高俯視斜角高車頂遮擋後方空格與一車佔兩格問題。
- **即時多場地網頁看板**：KNEO Pi 內建零相依即時 Web Dashboard，支援一鍵切換 **波蘭 Lublin / 草津天狗山 / 信州松本機場** 即時直播串流與白天備援實景（均跑 KL730 NPU 實時推論）。

| 執行平台與推論模式 | 模型 / 精度 | 純模型 / NPU 延遲 | 端到端延遲 | 吞吐量 (FPS) | 獨立驗證準確率 (1,739 格) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Apple Silicon Mac (CPU) | PyTorch FP32 (`best.pt`) | 24.2 ms | 25.0 ms | 40.0 FPS | 95.23% |
| KNEO Pi KL730 (初版 `data` 模式) | NEF INT8 (6.75 MB) | 28.62 ms | 194.25 ms | 5.15 FPS | 95.00% |
| **KNEO Pi KL730 (優化 ISP 模式)** | **NEF INT8 (6.75 MB)** | **30.47 ms** | **71.68 ms** | **13.95 FPS (2.7×↑)** | **95.00%** |

![KNEO Pi Latency and INT8 Parity](report_figures/fig_kneo_pi_latency.png)

## 專案目錄結構

```text
.
├── collector.py                      # macOS launchd 24H 多場地自動收圖與深夜全黑濾波器
├── cameras.json                      # 停車場即時串流設定（tw.live / worldcam.live）
├── com.ncu.iot.parking-collector.plist # macOS 背景排程設定
├── roi_tool/                         # 本機網頁版 2D 透視投影（Homography）車格 ROI 標定工具
├── rois/                             # 3 座停車場共 122 格 ROI 定義 JSON
├── dataset_builder.py                # 跨時段抽樣、時間區塊防洩漏切分與強教師自動預標
├── label_tool/                       # 本機網頁版 YOLO 標註審核與紅外線補標工具
├── parking_detector.py               # 電腦端 YOLOv7-tiny + ROI 幾何判定與時序平滑引擎
├── make_demo_and_eval.py             # 獨立驗證集 1,739 格基準評測與縮時 Demo 產製
├── generate_72h_and_kneo_charts.py   # 68 小時佔用率趨勢與 KNEO Pi 效能圖表生成
├── kneo_pi_deploy/
│   ├── export_kneron_onnx.py         # 匯出 Kneron 純 4D Opset 12 ONNX（Conv+BN/IDetect 折疊）
│   ├── compile_nef_ktc.py            # Kneron Toolchain Docker INT8 量化編譯腳本
│   ├── nef_out_kl730/models_730.nef  # 已編譯完成之 KL730 INT8 模型（6.75 MB）
│   ├── kneo_pi_inference.py          # 零 PyTorch 相依之 KNEO Pi KL730 板端推論核心
│   ├── eval_kneo_pi_val.py           # KNEO Pi 實機 34 張獨立驗證集評測腳本
│   ├── kneo_pi_live_demo.py          # KNEO Pi 多場地即時直播網頁看板（MJPEG + Telemetry）
│   ├── start_demo.sh                 # KNEO Pi 一鍵啟動現場 Demo 腳本
│   └── README_KNEO_PI.md             # Kneron Toolchain 編譯與板端操作說明
├── report_figures/                   # 專題報告與簡報用視覺化圖表
├── build_report_docx.py              # 自動化 Word (.docx) 報告組裝腳本
└── 期末專題書面報告初稿.md             # 專題書面報告 Markdown 原稿
```

## KNEO Pi 快速執行指令

### 1. 啟動多場地即時直播網頁看板（現場 Demo 用）
```bash
# SSH 登入 KNEO Pi 後執行：
~/parking_ai/start_demo.sh
# 瀏覽器開啟終端機顯示之網址：http://<KNEO-PI-IP>:8080
```

### 2. 單張照片實機推論（KL730 NPU INT8）
```bash
python3 kneo_pi_deploy/kneo_pi_inference.py \
  --backend kneron \
  --kp-mode image \
  --nef kneo_pi_deploy/nef_out_kl730/models_730.nef \
  --roi rois/信州松本機場第二停車場.json \
  --source <image.jpg> \
  --out output.jpg
```

### 3. 34 張獨立驗證集實機精準度與 FPS 基準評測
```bash
python3 kneo_pi_deploy/eval_kneo_pi_val.py \
  --nef kneo_pi_deploy/nef_out_kl730/models_730.nef \
  --val-dir ~/parking_ai/dataset \
  --roi-dir rois \
  --kp-mode image
```

## Demo 展示影片
- [高清 64 秒三地實景縮時 Demo 影片（Google Drive）](https://drive.google.com/file/d/1_cmJEcdylda0i0rJezmpCacQ67GbglDD/view?usp=drivesdk)
