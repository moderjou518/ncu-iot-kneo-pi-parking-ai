#!/usr/bin/env python3
"""
Held-out Spot-Level Accuracy + Real KL730 NPU Latency Benchmark on KNEO Pi.
Runs on the exact same 34 held-out val images (1,739 stalls) as Mac PyTorch eval!
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
import kneo_pi_inference as ki

FIXED_LOTS = ["信州松本機場第二停車場", "草津天狗山停車場一號", "Lublin賣場停車場"]


def load_gt_boxes(label_path: Path, w: int, h: int) -> list[dict]:
    if not label_path.exists():
        return []
    out = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cx, cy, bw, bh = [float(x) for x in parts[1:5]]
        out.append({
            "bbox": [(cx - bw * 0.5) * w, (cy - bh * 0.5) * h, (cx + bw * 0.5) * w, (cy + bh * 0.5) * h],
            "conf": 1.0, "class_id": 0, "class": "vehicle",
        })
    return out


def compute_metrics(tp: int, tn: int, fp: int, fn: int) -> dict:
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nef", type=Path, required=True)
    ap.add_argument("--meta", type=Path, default=THIS_DIR / "yolov7_tiny_parking_kneron.meta.json")
    ap.add_argument("--val-dir", type=Path, required=True)
    ap.add_argument("--roi-dir", type=Path, required=True)
    ap.add_argument("--kp-mode", choices=["data", "image"], default="data")
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--save-vis-dir", type=Path, default=None)
    args = ap.parse_args()

    meta = json.loads(args.meta.read_text(encoding="utf-8"))
    img_size = int(meta.get("img_size", 640))
    strides = meta["strides"]
    anchors_px = meta["anchors_px"]
    nc = int(meta.get("nc", 1))

    manifest = json.loads((args.val_dir / "manifest.json").read_text(encoding="utf-8"))
    val_items = [
        it for it in manifest["items"]
        if it["split"] == "val" and it["lot"] in FIXED_LOTS
    ]
    rois = {
        lot: json.loads((args.roi_dir / f"{lot}.json").read_text(encoding="utf-8"))["spots"]
        for lot in FIXED_LOTS
    }

    backend = ki.KneronPlusBackend(args.nef, target="kl730", img_size=img_size, kp_mode=args.kp_mode)
    try:
        # Preload images so disk I/O doesn't pollute NPU benchmark
        loaded = []
        for it in val_items:
            img_p = args.val_dir / it["image_rel"]
            lbl_p = args.val_dir / it["label_rel"]
            img_bgr = cv2.imdecode(np.fromfile(str(img_p), dtype=np.uint8), cv2.IMREAD_COLOR)
            loaded.append((it, img_bgr, lbl_p))

        # Warmup 3 frames
        for _, img_bgr, _ in loaded[:3]:
            padded, _, _ = ki.letterbox_bgr(img_bgr, img_size)
            backend.infer_raw(padded)

        overall = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
        by_lot = {}
        by_lot_light = {}
        pre_t, pack_t, npu_t, post_t, tot_t = [], [], [], [], []
        saved_tags = set()

        for it, img_bgr, lbl_p in loaded:
            lot = it["lot"]
            light = it["lighting"]
            h, w = img_bgr.shape[:2]
            spots = rois[lot]

            t0 = time.perf_counter()
            padded, ratio, pad = ki.letterbox_bgr(img_bgr, img_size)
            pre_ms = (time.perf_counter() - t0) * 1000.0

            raw_outs, pack_ms, npu_ms = backend.infer_raw(padded)

            t1 = time.perf_counter()
            pred_vehs = ki.decode_yolov7_raw_outputs(
                raw_outs, strides, anchors_px, (h, w), ratio, pad,
                nc=nc, conf_thres=args.conf, iou_thres=args.iou,
            )
            pred_res = ki.match_vehicles_to_rois(spots, pred_vehs, w, h)
            post_ms = (time.perf_counter() - t1) * 1000.0

            pre_t.append(pre_ms)
            pack_t.append(pack_ms)
            npu_t.append(npu_ms)
            post_t.append(post_ms)
            tot_t.append(pre_ms + pack_ms + npu_ms + post_ms)

            gt_vehs = load_gt_boxes(lbl_p, w, h)
            gt_res = ki.match_vehicles_to_rois(spots, gt_vehs, w, h)

            by_lot.setdefault(lot, {"tp": 0, "tn": 0, "fp": 0, "fn": 0})
            lk = f"{lot} ({light})"
            by_lot_light.setdefault(lk, {"tp": 0, "tn": 0, "fp": 0, "fn": 0})

            for g, p in zip(gt_res, pred_res):
                go, po = g["occupied"], p["occupied"]
                key = "tp" if (go and po) else ("tn" if (not go and not po) else ("fp" if po else "fn"))
                overall[key] += 1
                by_lot[lot][key] += 1
                by_lot_light[lk][key] += 1

            if args.save_vis_dir is not None:
                tag = f"{lot}_{light}"
                if tag not in saved_tags:
                    saved_tags.add(tag)
                    args.save_vis_dir.mkdir(parents=True, exist_ok=True)
                    vis = ki.draw_overlay(img_bgr, pred_res, pred_vehs, pre_ms + pack_ms + npu_ms + post_ms)
                    safe_name = f"kneo_pi_{args.kp_mode}_{Path(it['image_rel']).stem}.jpg"
                    ok, enc = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                    if ok:
                        (args.save_vis_dir / safe_name).write_bytes(enc.tobytes())

        n = len(npu_t)
        avg_pre, avg_pack = sum(pre_t) / n, sum(pack_t) / n
        avg_npu, avg_post = sum(npu_t) / n, sum(post_t) / n
        avg_tot = sum(tot_t) / n
        result = {
            "nef": str(args.nef),
            "kp_mode": args.kp_mode,
            "eval_images": n,
            "conf_thres": args.conf,
            "timing": {
                "avg_pre_ms": round(avg_pre, 2),
                "avg_pack_ms": round(avg_pack, 2),
                "avg_npu_ms": round(avg_npu, 2),
                "avg_post_ms": round(avg_post, 2),
                "avg_total_ms": round(avg_tot, 2),
                "npu_fps": round(1000.0 / max(avg_npu, 0.1), 2),
                "e2e_fps": round(1000.0 / max(avg_tot, 0.1), 2),
            },
            "overall": compute_metrics(**overall),
            "by_lot": {k: compute_metrics(**v) for k, v in by_lot.items()},
            "by_lot_light": {k: compute_metrics(**v) for k, v in by_lot_light.items()},
        }
        args.out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        backend.close()


if __name__ == "__main__":
    main()
