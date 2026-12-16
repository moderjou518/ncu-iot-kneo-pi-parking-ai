# KNEO Pi（Kneron NPU）模型轉換與板端部署指南

本目錄包含已驗證之 **Kneron Toolchain 相容 ONNX 模型**、**50 張跨日夜量化校正圖集**、**Docker `.nef` 編譯腳本** 與 **零 PyTorch 相依的 KNEO Pi 板端推論＋ROI 空滿判定程式**。

---

## 檔案清單

| 檔案／目錄 | 說明 |
|------------|------|
| `yolov7_tiny_parking_kneron.onnx` | 由微調 `best.pt` 匯出之純 4D 輸出 ONNX（Opset 12，輸入 `[1,3,640,640]`，輸出 3 層 `[1,18,80/40/20]`） |
| `yolov7_tiny_parking_kneron.meta.json` | 模型 Anchor、Stride、類別與驗證數值資訊（板端解碼器自動讀取） |
| `export_kneron_onnx.py` | 重現匯出 ONNX 與 PyTorch 數值對齊驗證腳本 |
| `calib_images/` | 50 張跨場地・跨日夜／紅外線／雨霧／雪景量化校正圖片 |
| `compile_nef_ktc.py` | 於 `kneron/toolchain` Docker 內將 `.onnx` 量化編譯為 `.nef` 之腳本（支援 KL730 / KL720 / KL520） |
| `kneo_pi_inference.py` | KNEO Pi 板端推論＋車底錨點 ROI 空滿判定＋時序平滑程式（支援 Kneron PLUS NPU 與 ONNXRuntime 雙後端） |

---

## 步驟一：在電腦（Docker）將 ONNX 編譯為 KNEO Pi `.nef`

請依你的 KNEO Pi 晶片型號（預設 `kl730`，若為 KL720／KL520 請修改 `--target`），在終端機執行：

```bash
docker run --rm -it \
  -v "/Users/moder/Documents/NCU/IOT/kneo_pi_deploy:/workspace" \
  kneron/toolchain:latest \
  python3 /workspace/compile_nef_ktc.py --target kl730 --bitwidth 8
```

編譯完成後會產出：
- `nef_out_kl730/models_730.nef`（或 `models_720.nef`／`models_520.nef`）

> 若發現 INT8 量化後夜間紅外線召回率略降，只需改用 `--bitwidth 16` 編譯為 16-bit 權重／激活即可大幅恢復精度。

---

## 步驟二：複製部署包到 KNEO Pi

將 `kneo_pi_deploy/` 與 `rois/` 複製到 KNEO Pi（例如 `scp -r`）：

```bash
scp -r /Users/moder/Documents/NCU/IOT/kneo_pi_deploy /Users/moder/Documents/NCU/IOT/rois pi@<KNEO_PI_IP>:~/parking_ai/
```

確認 KNEO Pi 上已安裝 `opencv-python`、`numpy` 與官方 **Kneron PLUS (`kp`)** Python 套件。

---

## 步驟三：在 KNEO Pi 執行推論與量測 FPS（填入期末報告表 4-3）

### A. 圖片資料夾壓測（取得準確的板端平均延遲 ms 與 FPS）
```bash
python3 ~/parking_ai/kneo_pi_deploy/kneo_pi_inference.py \
  --backend kneron \
  --target kl730 \
  --nef ~/parking_ai/kneo_pi_deploy/nef_out_kl730/models_730.nef \
  --roi ~/parking_ai/rois/信州松本機場第二停車場.json \
  --source ~/parking_ai/kneo_pi_deploy/calib_images \
  --benchmark
```

### B. 單張實測並輸出視覺化結果圖
```bash
python3 ~/parking_ai/kneo_pi_deploy/kneo_pi_inference.py \
  --backend kneron \
  --target kl730 \
  --nef ~/parking_ai/kneo_pi_deploy/nef_out_kl730/models_730.nef \
  --roi ~/parking_ai/rois/信州松本機場第二停車場.json \
  --source ~/parking_ai/kneo_pi_deploy/calib_images/matsumoto_20261215_095148.jpg \
  --out result_kneo_pi.jpg
```

### C. 接 USB 鏡頭或 RTSP 即時串流推論
```bash
python3 ~/parking_ai/kneo_pi_deploy/kneo_pi_inference.py \
  --backend kneron \
  --target kl730 \
  --nef ~/parking_ai/kneo_pi_deploy/nef_out_kl730/models_730.nef \
  --roi ~/parking_ai/rois/信州松本機場第二停車場.json \
  --source 0 --confirm-frames 3
```
