#!/Users/moder/Documents/NCU/IOT/.venv_yolo/bin/python
"""
Stratified Parking Lot Dataset Builder + High-Res YOLOv7 Teacher Auto Pre-Labeler.

Builds a clean single-class (`0: vehicle`) YOLOv7 training/validation dataset at:
    /Users/moder/Documents/NCU/IOT/dataset/
      ├── data.yaml
      ├── classes.txt
      ├── manifest.json
      ├── images/{train,val}/
      └── labels/{train,val}/

Key engineering features:
- Stratified sampling across all 4 parking lots AND lighting regimes (Day / Dusk / Night / IR / Snow)
- Visual diversity filtering so consecutive near-identical frames are skipped
- Chronological block train/val split (80/20) to prevent temporal data leakage
- ASCII-safe filenames (safe for YOLOv7 train.py & Kneron Toolchain)
- High-resolution (1280x1280) YOLOv7 teacher model auto pre-labeling with class-agnostic vehicle NMS
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mpl_parking"))

import cv2
import numpy as np
import torch
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent
IMG_ROOT = BASE_DIR / "停車場"
DATASET_DIR = BASE_DIR / "dataset"
YOLOV7_DIR = BASE_DIR / "yolov7"
TEACHER_WEIGHTS = YOLOV7_DIR / "yolov7.pt"
FALLBACK_WEIGHTS = YOLOV7_DIR / "yolov7-tiny.pt"

VEHICLE_CLASSES = {2, 3, 5, 7}  # COCO: car, motorcycle, bus, truck

# Lot sampling plan: ASCII prefix, target count, daytime/nighttime split preference
LOT_PLAN = [
    {
        "folder": "信州松本機場第二停車場",
        "prefix": "matsumoto",
        "target_day": 45,
        "target_night": 30,  # Infrared night scenes (critical for fine-tuning!)
        "day_hours": set(range(6, 17)),  # Taiwan time 06:00-16:59 = JST 07:00-17:59
    },
    {
        "folder": "草津天狗山停車場一號",
        "prefix": "tenguyama",
        "target_day": 40,
        "target_night": 15,  # Dawn / dusk / rain-fog lit evening scenes
        "day_hours": set(range(6, 16)),
    },
    {
        "folder": "Lublin賣場停車場",
        "prefix": "lublin",
        "target_day": 25,
        "target_night": 15,
        "day_hours": set(range(15, 22)),  # Taiwan time 15:00-21:59 = CET 08:00-14:59
    },
    {
        "folder": "舊輕井澤町營停車場",
        "prefix": "kyukaruizawa",
        "target_day": 20,
        "target_night": 10,
        "day_hours": set(range(6, 17)),
    },
]


def parse_hour(img_path: Path) -> int:
    # Filename format: YYYYMMDD_HHMMSS.jpg
    stem = img_path.stem
    try:
        return int(stem.split("_")[1][:2])
    except Exception:
        return 12


def quick_thumb(img_path: Path) -> np.ndarray | None:
    data = np.fromfile(str(img_path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    return cv2.resize(img, (96, 54), interpolation=cv2.INTER_AREA)


def select_diverse_chronological(paths: list[Path], target: int, min_mad: float = 2.0) -> list[Path]:
    """
    Select up to `target` chronologically spread images while preferring visually distinct frames.
    """
    if not paths or target <= 0:
        return []
    paths = sorted(paths)
    if len(paths) <= target:
        return paths

    # First pass: deduplicate near-identical consecutive frames
    filtered = []
    last_thumb = None
    for p in paths:
        th = quick_thumb(p)
        if th is None:
            continue
        if last_thumb is None:
            filtered.append(p)
            last_thumb = th
        else:
            mad = float(np.mean(np.abs(th.astype(np.float32) - last_thumb.astype(np.float32))))
            if mad >= min_mad:
                filtered.append(p)
                last_thumb = th

    pool = filtered if len(filtered) >= target else paths
    if len(pool) <= target:
        return pool

    # Evenly sample across chronological timeline
    step = (len(pool) - 1) / (target - 1)
    chosen = []
    seen = set()
    for i in range(target):
        idx = round(i * step)
        p = pool[idx]
        if p not in seen:
            chosen.append(p)
            seen.add(p)
    return chosen


def split_time_blocks(paths: list[Path], val_ratio: float = 0.20) -> tuple[list[Path], list[Path]]:
    """
    Chronological tail split inside each bucket so validation comes from a separate time window
    (avoids adjacent-frame leakage between train and val).
    """
    n = len(paths)
    if n <= 2:
        return paths, []
    n_val = max(1, round(n * val_ratio))
    n_train = n - n_val
    return paths[:n_train], paths[n_train:]


class TeacherDetector:
    def __init__(self, weights_path: Path, img_size: int = 1280, conf_thres: float = 0.22, iou_thres: float = 0.45):
        if str(YOLOV7_DIR) not in sys.path:
            sys.path.insert(0, str(YOLOV7_DIR))

        from utils.datasets import letterbox
        from utils.general import check_img_size, non_max_suppression, scale_coords

        self.letterbox = letterbox
        self.non_max_suppression = non_max_suppression
        self.scale_coords = scale_coords
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres

        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
        model = ckpt["ema" if ckpt.get("ema") else "model"].float().fuse().eval()
        for m in model.modules():
            if hasattr(m, "recompute_scale_factor"):
                m.recompute_scale_factor = None

        self.model = model.to(self.device)
        self.stride = int(self.model.stride.max())
        self.img_size = check_img_size(img_size, s=self.stride)

        # Warmup with graceful CPU fallback if MPS hits unsupported op
        try:
            dummy = torch.zeros(1, 3, self.img_size, self.img_size, device=self.device)
            with torch.no_grad():
                self.model(dummy)
        except Exception as e:
            if self.device.type != "cpu":
                print(f"[INFO] MPS fallback to CPU: {e}")
                self.device = torch.device("cpu")
                self.model = self.model.to(self.device)
                dummy = torch.zeros(1, 3, self.img_size, self.img_size, device=self.device)
                with torch.no_grad():
                    self.model(dummy)
            else:
                raise

    def predict_yolo_boxes(self, img_path: Path) -> tuple[list[tuple[int, float, float, float, float, float]], int, int]:
        """Return list of (cls=0, cx, cy, bw, bh, conf) normalized to [0, 1]."""
        img_bgr = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img_bgr is None:
            return [], 0, 0
        h, w = img_bgr.shape[:2]

        img = self.letterbox(img_bgr, self.img_size, stride=self.stride)[0]
        img = img[:, :, ::-1].transpose(2, 0, 1)
        img = np.ascontiguousarray(img)
        tensor = torch.from_numpy(img).to(self.device).float() / 255.0
        if tensor.ndimension() == 3:
            tensor = tensor.unsqueeze(0)

        with torch.no_grad():
            pred = self.model(tensor, augment=False)[0]
            pred = self.non_max_suppression(
                pred, self.conf_thres, self.iou_thres,
                classes=list(VEHICLE_CLASSES),
                agnostic=True,
            )

        det = pred[0]
        boxes = []
        if det is not None and len(det):
            det[:, :4] = self.scale_coords(tensor.shape[2:], det[:, :4], img_bgr.shape).round()
            for *xyxy, conf, _cls_id in det.cpu().tolist():
                x1, y1, x2, y2 = xyxy
                x1 = max(0.0, min(float(w), x1))
                x2 = max(0.0, min(float(w), x2))
                y1 = max(0.0, min(float(h), y1))
                y2 = max(0.0, min(float(h), y2))
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h
                if bw < 0.004 or bh < 0.004:
                    continue
                cx = ((x1 + x2) * 0.5) / w
                cy = ((y1 + y2) * 0.5) / h
                boxes.append((0, cx, cy, bw, bh, float(conf)))
        return boxes, w, h


def main():
    parser = argparse.ArgumentParser(description="Build stratified YOLOv7 parking dataset with auto pre-labels")
    parser.add_argument("--weights", type=Path, default=TEACHER_WEIGHTS if TEACHER_WEIGHTS.exists() else FALLBACK_WEIGHTS)
    parser.add_argument("--img-size", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.22)
    parser.add_argument("--overwrite", action="store_true", help="Rebuild dataset directory from scratch")
    args = parser.parse_args()

    if DATASET_DIR.exists() and any((DATASET_DIR / "images").rglob("*.jpg")) and not args.overwrite:
        print(f"Dataset already exists at {DATASET_DIR}. Pass --overwrite to rebuild.")
        return

    if args.overwrite and DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)

    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (DATASET_DIR / sub).mkdir(parents=True, exist_ok=True)

    print(f"Loading teacher model: {args.weights.name} (img_size={args.img_size}, conf={args.conf})")
    teacher = TeacherDetector(args.weights, img_size=args.img_size, conf_thres=args.conf)
    print(f"Teacher ready on device={teacher.device}")

    manifest_items = []
    stats = {"train": 0, "val": 0, "total_boxes": 0, "by_lot": {}}

    t0 = time.perf_counter()
    for spec in LOT_PLAN:
        lot_dir = IMG_ROOT / spec["folder"]
        if not lot_dir.exists():
            print(f"[WARN] Missing lot dir: {lot_dir}")
            continue
        all_imgs = sorted(lot_dir.rglob("*.jpg"))
        day_imgs = [p for p in all_imgs if parse_hour(p) in spec["day_hours"]]
        night_imgs = [p for p in all_imgs if parse_hour(p) not in spec["day_hours"]]

        sel_day = select_diverse_chronological(day_imgs, spec["target_day"])
        sel_night = select_diverse_chronological(night_imgs, spec["target_night"])

        day_tr, day_va = split_time_blocks(sel_day, 0.20)
        night_tr, night_va = split_time_blocks(sel_night, 0.20)

        bucket_list = (
            [(p, "train", "day") for p in day_tr]
            + [(p, "val", "day") for p in day_va]
            + [(p, "train", "night") for p in night_tr]
            + [(p, "val", "night") for p in night_va]
        )

        lot_stat = {"train": 0, "val": 0, "day": len(sel_day), "night": len(sel_night), "boxes": 0, "zero_box_imgs": 0}
        print(f"\n[{spec['folder']}] selected {len(bucket_list)} imgs (day={len(sel_day)}, night={len(sel_night)})")

        for src_p, split, lighting in tqdm(bucket_list, desc=spec["prefix"], ncols=80):
            dst_stem = f"{spec['prefix']}_{src_p.stem}"
            dst_img = DATASET_DIR / "images" / split / f"{dst_stem}.jpg"
            dst_lbl = DATASET_DIR / "labels" / split / f"{dst_stem}.txt"

            shutil.copy2(src_p, dst_img)
            boxes, w, h = teacher.predict_yolo_boxes(dst_img)

            lines = [f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for cls, cx, cy, bw, bh, _ in boxes]
            dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

            lot_stat[split] += 1
            lot_stat["boxes"] += len(boxes)
            if len(boxes) == 0:
                lot_stat["zero_box_imgs"] += 1

            stats[split] += 1
            stats["total_boxes"] += len(boxes)

            manifest_items.append({
                "id": dst_stem,
                "split": split,
                "lot": spec["folder"],
                "prefix": spec["prefix"],
                "lighting": lighting,
                "image_rel": f"images/{split}/{dst_stem}.jpg",
                "label_rel": f"labels/{split}/{dst_stem}.txt",
                "source_image": str(src_p.relative_to(BASE_DIR)),
                "width": w,
                "height": h,
                "initial_boxes": len(boxes),
                "reviewed": False,
            })

        stats["by_lot"][spec["folder"]] = lot_stat

    # Write classes.txt (LabelImg compatible)
    (DATASET_DIR / "classes.txt").write_text("vehicle\n", encoding="utf-8")

    # Write data.yaml (YOLOv7 train.py compatible)
    data_yaml = (
        f"# Parking Lot Vehicle Detection Dataset (Single-class for KNEO Pi / YOLOv7-tiny)\n"
        f"train: {DATASET_DIR / 'images/train'}\n"
        f"val: {DATASET_DIR / 'images/val'}\n"
        f"\n"
        f"nc: 1\n"
        f"names: ['vehicle']\n"
    )
    (DATASET_DIR / "data.yaml").write_text(data_yaml, encoding="utf-8")

    # Write manifest.json
    manifest = {
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "teacher_weights": args.weights.name,
        "teacher_img_size": args.img_size,
        "teacher_conf": args.conf,
        "stats": stats,
        "items": manifest_items,
    }
    (DATASET_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    elapsed = time.perf_counter() - t0
    print("\n=== DATASET BUILD COMPLETE ===")
    print(f"Time: {elapsed:.1f}s | Train: {stats['train']} | Val: {stats['val']} | Total Boxes: {stats['total_boxes']}")
    for lot, ls in stats["by_lot"].items():
        print(f"  - {lot}: train={ls['train']}, val={ls['val']}, day={ls['day']}, night={ls['night']}, boxes={ls['boxes']}, empty_labels={ls['zero_box_imgs']}")
    print(f"Config: {DATASET_DIR / 'data.yaml'}")


if __name__ == "__main__":
    main()
