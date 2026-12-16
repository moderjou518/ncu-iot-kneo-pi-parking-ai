#!/Users/moder/Documents/NCU/IOT/.venv_yolo/bin/python
"""
1) Held-out Spot-Level Occupancy Accuracy & FPS Benchmark (Pretrained vs Fine-Tuned YOLOv7-tiny)
   Evaluates across all 34 fixed-lot validation images in dataset/val/ (~1,739 stall instances).

2) 1080p H.264 Demo Video Generator
   Produces per-lot MP4 clips + 1 combined highlight reel (parking_ai_demo_full.mp4) with
   clean translucent dashboard HUD, occupancy progress bar, and temporal smoothing.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mpl_parking"))

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))
import parking_detector as pd

DATASET_DIR = BASE_DIR / "dataset"
ROI_DIR = BASE_DIR / "rois"
IMG_ROOT = BASE_DIR / "停車場"
DEMO_DIR = BASE_DIR / "demo"
PRETRAINED_W = BASE_DIR / "yolov7/yolov7-tiny.pt"
FINETUNED_W = BASE_DIR / "runs_train/yolov7_tiny_parking_v1/weights/best.pt"
FFMPEG = "/opt/homebrew/bin/ffmpeg"
FFPROBE = "/opt/homebrew/bin/ffprobe"

FIXED_LOTS = [
    ("信州松本機場第二停車場", "matsumoto"),
    ("草津天狗山停車場一號", "tenguyama"),
    ("Lublin賣場停車場", "lublin"),
]


def load_gt_boxes(label_path: Path, w: int, h: int) -> list[dict]:
    if not label_path.exists():
        return []
    out = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cx, cy, bw, bh = [float(x) for x in parts[1:5]]
        x1 = (cx - bw * 0.5) * w
        y1 = (cy - bh * 0.5) * h
        x2 = (cx + bw * 0.5) * w
        y2 = (cy + bh * 0.5) * h
        out.append({"bbox": [x1, y1, x2, y2], "conf": 1.0, "class_id": 0, "class": "vehicle"})
    return out


def compute_binary_metrics(tp: int, tn: int, fp: int, fn: int) -> dict:
    total = tp + tn + fp + fn
    acc = (tp + tn) / total if total else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {
        "total_stalls": total,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": round(acc * 100, 2),
        "precision": round(prec * 100, 2),
        "recall": round(rec * 100, 2),
        "f1": round(f1 * 100, 2),
    }


def run_heldout_eval(conf_thres: float = 0.30, device: str = "cpu") -> dict:
    manifest = json.loads((DATASET_DIR / "manifest.json").read_text(encoding="utf-8"))
    val_items = [
        it for it in manifest["items"]
        if it["split"] == "val" and any(it["lot"] == lot for lot, _ in FIXED_LOTS)
    ]

    rois = {}
    for lot, _ in FIXED_LOTS:
        rois[lot] = json.loads((ROI_DIR / f"{lot}.json").read_text(encoding="utf-8"))["spots"]

    models = {
        "pretrained_yolov7_tiny": PRETRAINED_W,
        "finetuned_yolov7_tiny": FINETUNED_W,
    }
    report = {
        "eval_images": len(val_items),
        "conf_thres": conf_thres,
        "device": device,
        "models": {},
    }

    for model_key, w_path in models.items():
        det = pd.Yolov7Detector(w_path, img_size=640, conf_thres=conf_thres, device=device)
        overall = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
        by_lot = {}
        by_light = {}
        times_ms = []

        for it in val_items:
            lot = it["lot"]
            light = it["lighting"]
            img_p = DATASET_DIR / it["image_rel"]
            lbl_p = DATASET_DIR / it["label_rel"]
            img_bgr = cv2.imdecode(np.fromfile(str(img_p), dtype=np.uint8), cv2.IMREAD_COLOR)
            h, w = img_bgr.shape[:2]

            gt_vehs = load_gt_boxes(lbl_p, w, h)
            pred_vehs, ms = det.detect_vehicles(img_bgr)
            times_ms.append(ms)

            spots = rois[lot]
            gt_res = pd.match_vehicles_to_rois(spots, gt_vehs, w, h)
            pred_res = pd.match_vehicles_to_rois(spots, pred_vehs, w, h)

            l_acc = by_lot.setdefault(lot, {"images": 0, "tp": 0, "tn": 0, "fp": 0, "fn": 0})
            l_acc["images"] += 1
            lt_key = f"{lot}_{light}"
            lt_acc = by_light.setdefault(lt_key, {"images": 0, "tp": 0, "tn": 0, "fp": 0, "fn": 0})
            lt_acc["images"] += 1

            for g, p in zip(gt_res, pred_res):
                g_occ, p_occ = g["occupied"], p["occupied"]
                if g_occ and p_occ:
                    k = "tp"
                elif (not g_occ) and (not p_occ):
                    k = "tn"
                elif (not g_occ) and p_occ:
                    k = "fp"
                else:
                    k = "fn"
                overall[k] += 1
                l_acc[k] += 1
                lt_acc[k] += 1

        avg_ms = sum(times_ms) / len(times_ms) if times_ms else 0.0
        report["models"][model_key] = {
            "weights": str(w_path.name),
            "avg_infer_ms": round(avg_ms, 2),
            "fps": round(1000.0 / avg_ms, 1) if avg_ms > 0 else 0.0,
            "overall": compute_binary_metrics(**overall),
            "by_lot": {
                lot: {"images": v["images"], **compute_binary_metrics(v["tp"], v["tn"], v["fp"], v["fn"])}
                for lot, v in by_lot.items()
            },
            "by_lighting": {
                k: {"images": v["images"], **compute_binary_metrics(v["tp"], v["tn"], v["fp"], v["fn"])}
                for k, v in by_light.items()
            },
        }
    return report


def render_demo_frame(
    img_bgr: np.ndarray,
    lot_name: str,
    subtitle: str,
    timestamp_str: str,
    spot_results: list[dict],
    vehicles: list[dict],
    infer_ms: float,
    out_size: tuple[int, int] = (1920, 1080),
) -> np.ndarray:
    # Resize source frame cleanly to 1920x1080 preserving geometry (all 3 lots are 16:9!)
    src_h, src_w = img_bgr.shape[:2]
    out_w, out_h = out_size
    if (src_w, src_h) != (out_w, out_h):
        scale_x = out_w / src_w
        scale_y = out_h / src_h
        frame = cv2.resize(img_bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)
    else:
        scale_x = scale_y = 1.0
        frame = img_bgr.copy()

    overlay = frame.copy()
    dense = len(spot_results) > 30

    # 1. Semi-transparent stall polygons
    for sr in spot_results:
        pts = np.array([[p[0] * scale_x, p[1] * scale_y] for p in sr["poly"]], dtype=np.int32).reshape((-1, 1, 2))
        color = (45, 55, 240) if sr["occupied"] else (55, 210, 75)  # Red / Green
        cv2.fillPoly(overlay, [pts], color)

    vis = cv2.addWeighted(overlay, 0.28, frame, 0.72, 0)

    # 2. Crisp polygon borders & non-cluttered IDs
    for sr in spot_results:
        pts = np.array([[p[0] * scale_x, p[1] * scale_y] for p in sr["poly"]], dtype=np.int32).reshape((-1, 1, 2))
        border_color = (60, 70, 255) if sr["occupied"] else (70, 245, 95)
        cv2.polylines(vis, [pts], isClosed=True, color=border_color, thickness=1 if dense else 2, lineType=cv2.LINE_AA)

        if not dense:
            cx = int(sum(p[0] * scale_x for p in sr["poly"]) / len(sr["poly"]))
            cy = int(sum(p[1] * scale_y for p in sr["poly"]) / len(sr["poly"]))
            lbl = sr["id"]
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(vis, (cx - tw // 2 - 4, cy - th // 2 - 4), (cx + tw // 2 + 4, cy + th // 2 + 4), (10, 14, 20), -1)
            cv2.putText(vis, lbl, (cx - tw // 2, cy + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    # 3. Vehicle boxes + ground anchor dot
    for v in vehicles:
        x1 = int(round(v["bbox"][0] * scale_x))
        y1 = int(round(v["bbox"][1] * scale_y))
        x2 = int(round(v["bbox"][2] * scale_x))
        y2 = int(round(v["bbox"][3] * scale_y))
        cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 215, 50), 2 if not dense else 1, cv2.LINE_AA)
        ax = int(round(0.5 * (x1 + x2)))
        ay = int(round(y1 + 0.78 * (y2 - y1)))
        cv2.circle(vis, (ax, ay), 4 if not dense else 3, (0, 235, 255), -1, cv2.LINE_AA)

    # 4. Modern translucent top HUD bar + occupancy progress bar (Pillow for crisp CJK)
    total = len(spot_results)
    occ = sum(1 for s in spot_results if s["occupied"])
    free = total - occ
    pct = (occ / total * 100.0) if total else 0.0

    pil_img = Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img, "RGBA")

    bar_h = 74
    draw.rectangle([(0, 0), (out_w, bar_h)], fill=(12, 17, 26, 218))
    draw.line([(0, bar_h), (out_w, bar_h)], fill=(59, 130, 246, 200), width=2)

    f_title = pd.load_font(28)
    f_stat = pd.load_font(24)
    f_sub = pd.load_font(18)

    draw.text((22, 10), f"AI 智慧停車位辨識  |  {lot_name}", fill=(248, 250, 252, 255), font=f_title)
    draw.text((22, 44), f"{subtitle}  ·  YOLOv7-tiny (640×640, 單類別 vehicle)  ·  推論 {infer_ms:.0f} ms ({1000.0/max(infer_ms,1):.0f} FPS)", fill=(148, 163, 184, 255), font=f_sub)

    # Right-side KPI badges
    rx = 1160
    draw.rounded_rectangle([(rx, 12), (rx + 175, 62)], radius=8, fill=(20, 83, 45, 235), outline=(34, 197, 94, 255), width=2)
    draw.text((rx + 16, 22), f"空位  {free:3d}", fill=(187, 247, 208, 255), font=f_stat)

    rx2 = rx + 190
    draw.rounded_rectangle([(rx2, 12), (rx2 + 175, 62)], radius=8, fill=(127, 29, 29, 235), outline=(239, 68, 68, 255), width=2)
    draw.text((rx2 + 16, 22), f"已停  {occ:3d}", fill=(254, 202, 202, 255), font=f_stat)

    # Occupancy bar + time
    rx3 = rx2 + 195
    draw.text((rx3, 12), f"使用率 {pct:4.0f}% ({occ}/{total})   {timestamp_str}", fill=(226, 232, 240, 255), font=f_sub)
    bar_x1, bar_y1, bar_x2, bar_y2 = rx3, 42, out_w - 24, 58
    draw.rounded_rectangle([(bar_x1, bar_y1), (bar_x2, bar_y2)], radius=6, fill=(30, 41, 59, 240))
    fill_w = int((bar_x2 - bar_x1) * (occ / max(total, 1)))
    if fill_w > 4:
        bar_col = (239, 68, 68, 255) if pct >= 80 else ((245, 158, 11, 255) if pct >= 50 else (34, 197, 94, 255))
        draw.rounded_rectangle([(bar_x1, bar_y1), (bar_x1 + fill_w, bar_y2)], radius=6, fill=bar_col)

    # Bottom-left legend pill
    draw.rounded_rectangle([(18, out_h - 46), (485, out_h - 12)], radius=8, fill=(12, 17, 26, 200))
    draw.rectangle([(30, out_h - 36), (48, out_h - 22)], fill=(55, 210, 75, 220))
    draw.text((56, out_h - 40), "空位 ROI", fill=(226, 232, 240, 255), font=f_sub)
    draw.rectangle([(155, out_h - 36), (173, out_h - 22)], fill=(240, 55, 45, 220))
    draw.text((181, out_h - 40), "已佔用 ROI", fill=(226, 232, 240, 255), font=f_sub)
    draw.rectangle([(295, out_h - 36), (313, out_h - 22)], outline=(50, 215, 255, 255), width=2)
    draw.text((321, out_h - 40), "偵測車輛與車底錨點", fill=(226, 232, 240, 255), font=f_sub)

    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def make_title_card(title: str, line1: str, line2: str, out_size=(1920, 1080)) -> np.ndarray:
    w, h = out_size
    img = Image.new("RGB", (w, h), (13, 17, 26))
    draw = ImageDraw.Draw(img)
    # Accent lines
    draw.rectangle([(140, 380), (150, 680)], fill=(59, 130, 246))
    f_big = pd.load_font(56)
    f_med = pd.load_font(32)
    f_sm = pd.load_font(26)
    draw.text((190, 395), title, fill=(248, 250, 252), font=f_big)
    draw.text((190, 495), line1, fill=(147, 197, 253), font=f_med)
    draw.text((190, 565), line2, fill=(148, 163, 184), font=f_sm)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def format_ts(stem: str) -> str:
    # YYYYMMDD_HHMMSS -> YYYY-MM-DD HH:MM
    try:
        d, t = stem.split("_")
        return f"{d[:4]}-{d[4:6]}-{d[6:8]} {t[:2]}:{t[2:4]}"
    except Exception:
        return stem


def encode_frames_to_mp4(frames: list[np.ndarray], out_mp4: Path, fps: int = 4) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    cmd = [
        FFMPEG, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "fast",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for fr in frames:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed encoding {out_mp4}")


def build_demo_videos(conf_thres: float = 0.30, fps: int = 4) -> dict:
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    det = pd.Yolov7Detector(FINETUNED_W, img_size=640, conf_thres=conf_thres, device="cpu")

    scenes = [
        {
            "lot": "信州松本機場第二停車場",
            "slug": "matsumoto_103spots",
            "subtitle": "103 格 ROI · 白天多車至夜間紅外線全天候實測",
            "card_l1": "場地一：信州松本機場第二停車場（103 個標準車格 ROI）",
            "card_l2": "測試情境：2026-12-15 晨曦 → 白天尖峰 → 黃昏 → 夜間黑白紅外線",
            "img_glob_dir": IMG_ROOT / "信州松本機場第二停車場/2026-12-15",
            "max_frames": 96,
            "confirm_frames": 2,
        },
        {
            "lot": "草津天狗山停車場一號",
            "slug": "tenguyama_14spots",
            "subtitle": "14 格 ROI · 白天多車型至傍晚雨霧夜反光實測",
            "card_l1": "場地二：草津天狗山停車場一號（14 個開闊俯視車格 ROI）",
            "card_l2": "測試情境：2026-12-15 白天轎車／廂型車／貨車 → 傍晚雨霧濕地反光",
            "img_glob_dir": IMG_ROOT / "草津天狗山停車場一號/2026-12-15",
            "max_frames": 80,
            "confirm_frames": 2,
        },
        {
            "lot": "Lublin賣場停車場",
            "slug": "lublin_5spots",
            "subtitle": "5 格 ROI · 歐洲積雪大晴天長陰影與夜間實測",
            "card_l1": "場地三：波蘭 Lublin 賣場停車場（5 個車格 ROI · 2K 畫面）",
            "card_l2": "測試情境：2026-12-15 積雪、晴天強烈斜射陰影與夜間照明",
            "img_glob_dir": IMG_ROOT / "Lublin賣場停車場/2026-12-15",
            "max_frames": 48,
            "confirm_frames": 2,
        },
    ]

    full_frames = []
    # Intro title card (2.5s = 10 frames @ 4fps)
    intro = make_title_card(
        "AI 智慧停車場車位辨識系統 Demo",
        "YOLOv7-tiny（單類別微調）＋ 地上車格多邊形 ROI ＋ 時序平滑",
        "跨 3 座真實停車場 · 涵蓋白天／紅外線夜視／雨霧反光／積雪強陰影"
    )
    full_frames.extend([intro] * (fps * 2))

    video_meta = []
    for sc in scenes:
        roi_doc = json.loads((ROI_DIR / f"{sc['lot']}.json").read_text(encoding="utf-8"))
        spots = roi_doc["spots"]
        all_imgs = sorted(sc["img_glob_dir"].glob("*.jpg"))
        if len(all_imgs) > sc["max_frames"]:
            step = (len(all_imgs) - 1) / (sc["max_frames"] - 1)
            chosen = [all_imgs[round(i * step)] for i in range(sc["max_frames"])]
        else:
            chosen = all_imgs

        smoother = pd.TemporalSmoother(confirm_frames=sc["confirm_frames"])
        clip_frames = []
        print(f"\nRendering demo clip: {sc['lot']} ({len(chosen)} frames)...")
        for img_p in tqdm(chosen, desc=sc["slug"], ncols=80):
            img_bgr = cv2.imdecode(np.fromfile(str(img_p), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img_bgr is None:
                continue
            h, w = img_bgr.shape[:2]
            vehs, ms = det.detect_vehicles(img_bgr)
            raw_res = pd.match_vehicles_to_rois(spots, vehs, w, h)
            sm_res = smoother.update(raw_res)
            fr = render_demo_frame(img_bgr, sc["lot"], sc["subtitle"], format_ts(img_p.stem), sm_res, vehs, ms)
            clip_frames.append(fr)

        clip_path = DEMO_DIR / f"demo_{sc['slug']}.mp4"
        encode_frames_to_mp4(clip_frames, clip_path, fps=fps)
        # Save 1 crisp mid-clip poster frame for quick visual verification
        poster = DEMO_DIR / f"poster_{sc['slug']}.jpg"
        cv2.imwrite(str(poster), clip_frames[len(clip_frames) // 2])

        # Append title card + clip to combined highlight reel
        card = make_title_card(sc["lot"], sc["card_l1"], sc["card_l2"])
        full_frames.extend([card] * (fps * 2))
        full_frames.extend(clip_frames)

        video_meta.append({
            "lot": sc["lot"],
            "clip_path": str(clip_path),
            "poster_path": str(poster),
            "frames": len(clip_frames),
            "duration_sec": round(len(clip_frames) / fps, 1),
            "size_mb": round(clip_path.stat().st_size / 1024 / 1024, 2),
        })

    full_path = DEMO_DIR / "parking_ai_demo_full.mp4"
    encode_frames_to_mp4(full_frames, full_path, fps=fps)
    return {
        "full_video": {
            "path": str(full_path),
            "frames": len(full_frames),
            "fps": fps,
            "duration_sec": round(len(full_frames) / fps, 1),
            "size_mb": round(full_path.stat().st_size / 1024 / 1024, 2),
        },
        "clips": video_meta,
    }


def write_markdown_report(eval_rep: dict, video_rep: dict) -> Path:
    pre = eval_rep["models"]["pretrained_yolov7_tiny"]
    ft = eval_rep["models"]["finetuned_yolov7_tiny"]

    lines = [
        "# 成果評測數據與 Demo 影片報告",
        "",
        "## 1. 獨立驗證集車位層級（Spot-Level）空／滿位判定準確率對比",
        "",
        f"- **測試基準**：使用未參與訓練之獨立時間區塊驗證集（3 座固定機位停車場，共 **{eval_rep['eval_images']} 張**、合計 **{ft['overall']['total_stalls']} 個車格實例**）",
        f"- **模型輸入**：`640 × 640`（`conf = {eval_rep['conf_thres']}`，符合 KNEO Pi 邊緣推論規格）",
        "",
        "### 整體表現（微調前 vs 微調後）",
        "",
        "| 評估指標 | 預訓練 `yolov7-tiny.pt`（微調前） | **微調後專屬 `best.pt`** | 提升幅度 |",
        "|----------|------------------------------------|--------------------------|----------|",
        f"| **車位空滿準確率 (Accuracy)** | {pre['overall']['accuracy']:.2f}% | **{ft['overall']['accuracy']:.2f}%** | **{ft['overall']['accuracy'] - pre['overall']['accuracy']:+.2f}%** |",
        f"| **佔用偵測精確率 (Precision)** | {pre['overall']['precision']:.2f}% | **{ft['overall']['precision']:.2f}%** | **{ft['overall']['precision'] - pre['overall']['precision']:+.2f}%** |",
        f"| **佔用偵測召回率 (Recall)** | {pre['overall']['recall']:.2f}% | **{ft['overall']['recall']:.2f}%** | **{ft['overall']['recall'] - pre['overall']['recall']:+.2f}%** |",
        f"| **車位判定 F1-Score** | {pre['overall']['f1']:.2f}% | **{ft['overall']['f1']:.2f}%** | **{ft['overall']['f1'] - pre['overall']['f1']:+.2f}%** |",
        f"| **單張推論延遲（Mac CPU）** | {pre['avg_infer_ms']} ms ({pre['fps']} FPS) | **{ft['avg_infer_ms']} ms ({ft['fps']} FPS)** | 維持 ~40+ FPS |",
        "",
        "### 各停車場細項對比",
        "",
        "| 停車場 | 測試車格實例 | 微調前 Accuracy / Recall / F1 | **微調後 Accuracy / Recall / F1** |",
        "|--------|--------------|-------------------------------|-----------------------------------|",
    ]
    for lot, _ in FIXED_LOTS:
        p_l = pre["by_lot"][lot]
        f_l = ft["by_lot"][lot]
        lines.append(
            f"| **{lot}** | {f_l['total_stalls']} 格（{f_l['images']} 張） | "
            f"{p_l['accuracy']:.1f}% / {p_l['recall']:.1f}% / {p_l['f1']:.1f}% | "
            f"**{f_l['accuracy']:.1f}% / {f_l['recall']:.1f}% / {f_l['f1']:.1f}%** |"
        )

    lines += [
        "",
        "### 各日夜／天氣情境對比",
        "",
        "| 測試情境 | 車格數 | 微調前 Accuracy / Recall | **微調後 Accuracy / Recall** |",
        "|----------|--------|--------------------------|------------------------------|",
    ]
    for k in sorted(ft["by_lighting"].keys()):
        p_k = pre["by_lighting"][k]
        f_k = ft["by_lighting"][k]
        lines.append(
            f"| `{k}` | {f_k['total_stalls']} | "
            f"{p_k['accuracy']:.1f}% / {p_k['recall']:.1f}% | "
            f"**{f_k['accuracy']:.1f}% / {f_k['recall']:.1f}%** |"
        )

    fv = video_rep["full_video"]
    lines += [
        "",
        "## 2. 1080p Demo 展示影片清單",
        "",
        f"- **完整整合版 Demo 影片**：`{Path(fv['path']).name}`（`1920×1080` H.264、{fv['duration_sec']} 秒、{fv['size_mb']} MB）",
    ]
    for c in video_rep["clips"]:
        lines.append(
            f"- **{c['lot']} 獨立片段**：`{Path(c['clip_path']).name}`（{c['frames']} 幀、{c['duration_sec']} 秒、{c['size_mb']} MB）"
        )

    out_md = DEMO_DIR / "evaluation_report.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_md


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--fps", type=int, default=4)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--video-only", action="store_true")
    args = parser.parse_args()

    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    eval_rep = None
    video_rep = None

    if not args.video_only:
        print("=== Running Held-out Spot-Level Evaluation (Pretrained vs Fine-Tuned) ===")
        eval_rep = run_heldout_eval(conf_thres=args.conf)
        (DEMO_DIR / "evaluation_metrics.json").write_text(json.dumps(eval_rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(eval_rep, ensure_ascii=False, indent=2))

    if not args.eval_only:
        print("\n=== Building 1080p Demo Videos ===")
        video_rep = build_demo_videos(conf_thres=args.conf, fps=args.fps)
        (DEMO_DIR / "demo_videos.json").write_text(json.dumps(video_rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(video_rep, ensure_ascii=False, indent=2))

    if eval_rep and video_rep:
        md_p = write_markdown_report(eval_rep, video_rep)
        print(f"\nWrote markdown evaluation report: {md_p}")


if __name__ == "__main__":
    main()
