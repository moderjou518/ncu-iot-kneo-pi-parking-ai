#!/Users/moder/Documents/NCU/IOT/.venv_yolo/bin/python
"""
YOLOv7-tiny + Ground-Plane ROI Parking Space Occupancy Detector.

Designed for Mac local baseline evaluation & tuning before deploying YOLOv7-tiny to KNEO Pi (NPU).

Usage:
    # Run multi-weather baseline across all fixed lots with saved ROIs:
    /Users/moder/Documents/NCU/IOT/.venv_yolo/bin/python /Users/moder/Documents/NCU/IOT/parking_detector.py --baseline

    # Run on a single image:
    /Users/moder/Documents/NCU/IOT/.venv_yolo/bin/python /Users/moder/Documents/NCU/IOT/parking_detector.py \
        --roi "/Users/moder/Documents/NCU/IOT/rois/信州松本機場第二停車場.json" \
        --image "/Users/moder/Documents/NCU/IOT/停車場/信州松本機場第二停車場/2026-12-15/20261215_095148.jpg" \
        --out "/Users/moder/Documents/NCU/IOT/baseline_results/test.jpg"
"""

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mpl_parking"))

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path(__file__).resolve().parent
YOLOV7_DIR = BASE_DIR / "yolov7"
ROI_DIR = BASE_DIR / "rois"
IMG_DIR = BASE_DIR / "停車場"
DEFAULT_WEIGHTS = YOLOV7_DIR / "yolov7-tiny.pt"
DEFAULT_OUT_DIR = BASE_DIR / "baseline_results"

# COCO vehicle classes
VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

FONT_CANDIDATES = [
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
]


def load_font(size: int = 24):
    for fp in FONT_CANDIDATES:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


# --- Geometry helpers (pure Python/NumPy, portable directly to KNEO Pi) ---

def polygon_area(poly: list[tuple[float, float]]) -> float:
    if len(poly) < 3:
        return 0.0
    area = 0.0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


def point_in_polygon(px: float, py: float, poly: list[tuple[float, float]]) -> bool:
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def clip_polygon_to_rect(
    poly: list[tuple[float, float]], rx1: float, ry1: float, rx2: float, ry2: float
) -> list[tuple[float, float]]:
    """Sutherland-Hodgman polygon clipping against an axis-aligned rectangle."""
    def clip_edge(pts, inside_fn, intersect_fn):
        if not pts:
            return []
        out = []
        prev = pts[-1]
        prev_in = inside_fn(prev)
        for curr in pts:
            curr_in = inside_fn(curr)
            if curr_in:
                if not prev_in:
                    out.append(intersect_fn(prev, curr))
                out.append(curr)
            elif prev_in:
                out.append(intersect_fn(prev, curr))
            prev, prev_in = curr, curr_in
        return out

    def ix_x(a, b, x_val):
        dx = b[0] - a[0]
        t = (x_val - a[0]) / dx if abs(dx) > 1e-12 else 0.0
        return (x_val, a[1] + t * (b[1] - a[1]))

    def ix_y(a, b, y_val):
        dy = b[1] - a[1]
        t = (y_val - a[1]) / dy if abs(dy) > 1e-12 else 0.0
        return (a[0] + t * (b[0] - a[0]), y_val)

    pts = list(poly)
    pts = clip_edge(pts, lambda p: p[0] >= rx1, lambda a, b: ix_x(a, b, rx1))
    pts = clip_edge(pts, lambda p: p[0] <= rx2, lambda a, b: ix_x(a, b, rx2))
    pts = clip_edge(pts, lambda p: p[1] >= ry1, lambda a, b: ix_y(a, b, ry1))
    pts = clip_edge(pts, lambda p: p[1] <= ry2, lambda a, b: ix_y(a, b, ry2))
    return pts


def match_vehicles_to_rois(
    spots: list[dict],
    vehicles: list[dict],
    img_w: int,
    img_h: int,
    ground_top_frac: float = 0.55,
    anchor_y_frac: float = 0.78,
    min_anchor_roi_ov: float = 0.15,
    overlap_roi_thresh: float = 0.30,
    overlap_veh_thresh: float = 0.35,
    double_park_roi_thresh: float = 0.45,
) -> list[dict]:
    """
    Vehicle-centric ground-plane ROI occupancy matching.

    Improvements over naive stall-by-stall overlap:
    1. Uses lower ground-contact box (bottom 45%) + ground anchor point (cx, y1 + 0.78*h)
       so elevated roofs in oblique views do not trigger stalls behind them.
    2. Requires bidirectional overlap (ov_roi + ov_veh) when anchor is outside the stall,
       preventing passing trucks/aisle vehicles grazing a corner from triggering empty stalls.
    3. Requires minimal ov_roi (>= 0.15) even when anchor is inside, preventing tiny background
       cars behind a row from triggering large foreground stalls.
    4. Assigns each vehicle to its single best-matching stall first (1-vehicle -> 1-stall),
       eliminating adjacent narrow-stall spillovers (e.g. one parked car lighting up two stalls),
       while still allowing genuine straddle/double-parking if a 2nd stall has very high overlap.
    """
    # Prepare polygons
    polys = []
    areas = []
    for sp in spots:
        if sp.get("points_norm"):
            poly = [(p[0] * img_w, p[1] * img_h) for p in sp["points_norm"]]
        else:
            poly = [(float(p[0]), float(p[1])) for p in sp["points"]]
        polys.append(poly)
        areas.append(max(polygon_area(poly), 1.0))

    # Map stall index -> best assigned vehicle match
    stall_matches: dict[int, tuple[float, dict]] = {}

    for v in vehicles:
        x1, y1, x2, y2 = v["bbox"]
        vh = y2 - y1
        gx1, gy1, gx2, gy2 = x1, y1 + ground_top_frac * vh, x2, y2
        g_area = max((gx2 - gx1) * (gy2 - gy1), 1.0)
        ax = 0.5 * (x1 + x2)
        ay = y1 + anchor_y_frac * vh

        candidates = []
        for s_idx, (poly, roi_area) in enumerate(zip(polys, areas)):
            anchor_in = point_in_polygon(ax, ay, poly)
            clipped = clip_polygon_to_rect(poly, gx1, gy1, gx2, gy2)
            inter_area = polygon_area(clipped)
            ov_roi = inter_area / roi_area
            ov_veh = inter_area / g_area

            rule_anchor = anchor_in and (ov_roi >= min_anchor_roi_ov)
            rule_overlap = (ov_roi >= overlap_roi_thresh) and (ov_veh >= overlap_veh_thresh)
            if rule_anchor or rule_overlap:
                score = (1.0 if anchor_in else 0.0) + ov_roi + 0.5 * ov_veh
                candidates.append((score, s_idx, ov_roi, ov_veh, anchor_in))

        if not candidates:
            continue

        # Sort highest-confidence stall first
        candidates.sort(key=lambda item: item[0], reverse=True)

        # Primary stall assignment (always assign best 1 stall)
        assigned = [candidates[0]]
        # Secondary stall ONLY if vehicle is genuinely straddling across the line
        for cand in candidates[1:]:
            _, _, ov_roi, ov_veh, _ = cand
            if ov_roi >= double_park_roi_thresh and ov_veh >= overlap_veh_thresh:
                assigned.append(cand)

        for score, s_idx, ov_roi, ov_veh, anchor_in in assigned:
            match_info = {
                "class": v["class"],
                "conf": round(v["conf"], 3),
                "ov_roi": round(ov_roi, 3),
                "ov_veh": round(ov_veh, 3),
                "anchor_in": anchor_in,
            }
            prev = stall_matches.get(s_idx)
            if prev is None or score > prev[0]:
                stall_matches[s_idx] = (score, match_info)

    results = []
    for s_idx, sp in enumerate(spots):
        match_entry = stall_matches.get(s_idx)
        results.append({
            "id": sp["id"],
            "occupied": match_entry is not None,
            "poly": polys[s_idx],
            "match": match_entry[1] if match_entry else None,
        })
    return results


class TemporalSmoother:
    """
    Hysteresis / consecutive-frame state smoother for live video or sequential frames.
    Prevents 1-frame flickers from cars driving through the aisle or brief occlusions.
    """
    def __init__(self, confirm_frames: int = 2):
        self.confirm_frames = max(1, int(confirm_frames))
        self.confirmed: dict[str, bool] = {}
        self.pending: dict[str, tuple[bool, int]] = {}

    def update(self, spot_results: list[dict]) -> list[dict]:
        out = []
        for sr in spot_results:
            sid = sr["id"]
            raw_occ = bool(sr["occupied"])
            if sid not in self.confirmed:
                self.confirmed[sid] = raw_occ
                self.pending.pop(sid, None)
            elif raw_occ == self.confirmed[sid]:
                self.pending.pop(sid, None)
            else:
                prev_val, streak = self.pending.get(sid, (raw_occ, 0))
                streak = (streak + 1) if prev_val == raw_occ else 1
                if streak >= self.confirm_frames:
                    self.confirmed[sid] = raw_occ
                    self.pending.pop(sid, None)
                else:
                    self.pending[sid] = (raw_occ, streak)
            item = dict(sr)
            item["raw_occupied"] = raw_occ
            item["occupied"] = self.confirmed[sid]
            out.append(item)
        return out


# --- YOLOv7-tiny wrapper ---

class Yolov7Detector:
    def __init__(self, weights_path: Path, img_size: int = 640, conf_thres: float = 0.25, iou_thres: float = 0.45, device: str = "cpu"):
        if str(YOLOV7_DIR) not in sys.path:
            sys.path.insert(0, str(YOLOV7_DIR))

        from utils.datasets import letterbox
        from utils.general import check_img_size, non_max_suppression, scale_coords

        self.letterbox = letterbox
        self.non_max_suppression = non_max_suppression
        self.scale_coords = scale_coords
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres

        if device == "auto":
            self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Load official YOLOv7 checkpoint (PyTorch 2.6+ requires weights_only=False)
        ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
        model = ckpt["ema" if ckpt.get("ema") else "model"].float().fuse().eval()
        # Compatibility fix for newer PyTorch nn.Upsample / Conv attributes
        for m in model.modules():
            if hasattr(m, "recompute_scale_factor"):
                m.recompute_scale_factor = None

        self.model = model.to(self.device)
        self.stride = int(self.model.stride.max())
        self.img_size = check_img_size(img_size, s=self.stride)

        # Auto-detect single-class fine-tuned model (nc=1: vehicle) vs COCO 80-class pretrained model
        model_names = getattr(self.model, "names", None) or []
        if len(model_names) == 1:
            self.target_classes = [0]
            self.class_names = {0: str(model_names[0])}
        else:
            self.target_classes = list(VEHICLE_CLASSES.keys())
            self.class_names = dict(VEHICLE_CLASSES)

        # Warmup (and fallback to CPU if MPS hits unsupported op)
        try:
            dummy = torch.zeros(1, 3, self.img_size, self.img_size, device=self.device)
            with torch.no_grad():
                self.model(dummy)
        except Exception as e:
            if self.device.type != "cpu":
                print(f"[INFO] MPS warmup fallback to CPU: {e}")
                self.device = torch.device("cpu")
                self.model = self.model.to(self.device)
                dummy = torch.zeros(1, 3, self.img_size, self.img_size, device=self.device)
                with torch.no_grad():
                    self.model(dummy)
            else:
                raise

    def detect_vehicles(self, img_bgr: np.ndarray) -> tuple[list[dict], float]:
        t0 = time.perf_counter()
        img = self.letterbox(img_bgr, self.img_size, stride=self.stride)[0]
        img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR -> RGB, HWC -> CHW
        img = np.ascontiguousarray(img)

        tensor = torch.from_numpy(img).to(self.device).float() / 255.0
        if tensor.ndimension() == 3:
            tensor = tensor.unsqueeze(0)

        with torch.no_grad():
            pred = self.model(tensor, augment=False)[0]
            # Class-agnostic NMS across vehicle classes prevents duplicate car+bus/truck boxes
            pred = self.non_max_suppression(
                pred, self.conf_thres, self.iou_thres,
                classes=self.target_classes,
                agnostic=True,
            )

        det = pred[0]
        vehicles = []
        if det is not None and len(det):
            det[:, :4] = self.scale_coords(tensor.shape[2:], det[:, :4], img_bgr.shape).round()
            for *xyxy, conf, cls_id in det.cpu().tolist():
                cid = int(cls_id)
                vehicles.append({
                    "bbox": [float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])],
                    "conf": float(conf),
                    "class_id": cid,
                    "class": self.class_names.get(cid, str(cid)),
                })

        ms = (time.perf_counter() - t0) * 1000.0
        return vehicles, ms


def draw_visualization(
    img_bgr: np.ndarray,
    lot_name: str,
    timestamp_label: str,
    spot_results: list[dict],
    vehicles: list[dict],
    infer_ms: float,
    anchor_y_frac: float = 0.78,
) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    overlay = img_bgr.copy()

    # 1. Filled ROI polygons
    for sr in spot_results:
        pts = np.array(sr["poly"], dtype=np.int32).reshape((-1, 1, 2))
        color = (40, 40, 235) if sr["occupied"] else (45, 200, 65)  # BGR: Red / Green
        cv2.fillPoly(overlay, [pts], color)

    vis = cv2.addWeighted(overlay, 0.30, img_bgr, 0.70, 0)

    # 2. Polygon outlines & IDs
    lw = max(2, int(round(w / 960)))
    font_scale = max(0.45, w / 2800.0)
    for sr in spot_results:
        pts = np.array(sr["poly"], dtype=np.int32).reshape((-1, 1, 2))
        border_color = (50, 50, 255) if sr["occupied"] else (60, 240, 80)
        cv2.polylines(vis, [pts], isClosed=True, color=border_color, thickness=lw)

        cx = int(sum(p[0] for p in sr["poly"]) / len(sr["poly"]))
        cy = int(sum(p[1] for p in sr["poly"]) / len(sr["poly"]))
        label = sr["id"]
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        cv2.rectangle(vis, (cx - tw // 2 - 3, cy - th // 2 - 3), (cx + tw // 2 + 3, cy + th // 2 + 3), (0, 0, 0), -1)
        cv2.putText(vis, label, (cx - tw // 2, cy + th // 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA)

    # 3. Vehicle bounding boxes + ground-contact anchor dots
    for v in vehicles:
        x1, y1, x2, y2 = [int(round(c)) for c in v["bbox"]]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 210, 40), max(1, lw))
        ax = int(round(0.5 * (x1 + x2)))
        ay = int(round(y1 + anchor_y_frac * (y2 - y1)))
        cv2.circle(vis, (ax, ay), max(4, lw + 2), (0, 235, 255), -1)
        cv2.circle(vis, (ax, ay), max(4, lw + 2), (0, 0, 0), 1)
        vtxt = f"{v['class']} {v['conf']:.2f}"
        cv2.putText(vis, vtxt, (x1, max(18, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.9, (255, 230, 80), 1, cv2.LINE_AA)

    # 4. Top HUD banner rendered with Pillow (supports Traditional Chinese cleanly)
    total = len(spot_results)
    occ = sum(1 for s in spot_results if s["occupied"])
    free = total - occ
    pct = (occ / total * 100.0) if total else 0.0

    banner_h = max(44, int(round(h * 0.045)))
    pil_img = Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img, "RGBA")
    draw.rectangle([(0, 0), (w, banner_h)], fill=(15, 20, 28, 205))
    font = load_font(max(18, int(round(banner_h * 0.56))))
    hud_text = (
        f"{lot_name}  |  空位: {free} / {total}  |  已停: {occ} ({pct:.0f}%)  |  "
        f"偵測車輛: {len(vehicles)}  |  YOLOv7-tiny: {infer_ms:.0f}ms  |  {timestamp_label}"
    )
    draw.text((14, max(4, (banner_h - font.size) // 2 - 2)), hud_text, fill=(240, 246, 252, 255), font=font)
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def run_single(detector: Yolov7Detector, roi_path: Path, image_path: Path, out_path: Path, overlap_thresh: float) -> dict:
    roi_doc = json.loads(roi_path.read_text(encoding="utf-8"))
    lot_name = roi_doc.get("lot_name", roi_path.stem)
    spots = roi_doc.get("spots", [])

    # Handle Unicode file paths safely on all platforms via np.fromfile
    img_bytes = np.fromfile(str(image_path), dtype=np.uint8)
    img_bgr = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise RuntimeError(f"Failed to read image: {image_path}")

    h, w = img_bgr.shape[:2]
    vehicles, infer_ms = detector.detect_vehicles(img_bgr)
    spot_results = match_vehicles_to_rois(spots, vehicles, w, h, overlap_roi_thresh=overlap_thresh)

    vis = draw_visualization(img_bgr, lot_name, image_path.stem, spot_results, vehicles, infer_ms)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok, enc = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if ok:
        out_path.write_bytes(enc.tobytes())

    total = len(spot_results)
    occ = sum(1 for s in spot_results if s["occupied"])
    return {
        "lot_name": lot_name,
        "image": str(image_path),
        "output": str(out_path),
        "resolution": f"{w}x{h}",
        "infer_ms": round(infer_ms, 1),
        "vehicles_detected": len(vehicles),
        "total_spots": total,
        "occupied_spots": occ,
        "free_spots": total - occ,
        "occupied_ids": [s["id"] for s in spot_results if s["occupied"]],
    }


def pick_baseline_samples() -> list[tuple[str, str, Path]]:
    """Pick representative multi-weather/multi-time frames across the 3 fixed lots."""
    candidates = [
        # 信州松本機場第二停車場: Daytime (Day1 + Day2) & Infrared Night
        ("信州松本機場第二停車場", "day_1215_morning", IMG_DIR / "信州松本機場第二停車場/2026-12-15/20261215_095148.jpg"),
        ("信州松本機場第二停車場", "day_1214_noon", IMG_DIR / "信州松本機場第二停車場/2026-12-14/20261214_110536.jpg"),
        ("信州松本機場第二停車場", "night_ir_1214", IMG_DIR / "信州松本機場第二停車場/2026-12-14/20261214_220517.jpg"),
        # 草津天狗山停車場一號: Daytime (multi-vehicle) & Rain-Fog Night
        ("草津天狗山停車場一號", "day_1214_noon", IMG_DIR / "草津天狗山停車場一號/2026-12-14/20261214_115730.jpg"),
        ("草津天狗山停車場一號", "day_1215_noon", IMG_DIR / "草津天狗山停車場一號/2026-12-15/20261215_121441.jpg"),
        ("草津天狗山停車場一號", "rain_fog_night_1215", IMG_DIR / "草津天狗山停車場一號/2026-12-15/20261215_192338.jpg"),
        # Lublin賣場停車場: Sunny snow shadows & Night snow
        ("Lublin賣場停車場", "sunny_snow_1215", IMG_DIR / "Lublin賣場停車場/2026-12-15/20261215_193148.jpg"),
        ("Lublin賣場停車場", "overcast_snow_1214", IMG_DIR / "Lublin賣場停車場/2026-12-14/20261214_180448.jpg"),
        ("Lublin賣場停車場", "night_snow_1213", IMG_DIR / "Lublin賣場停車場/2026-12-13/20261213_233442.jpg"),
    ]
    valid = []
    for lot, tag, img_p in candidates:
        roi_p = ROI_DIR / f"{lot}.json"
        if roi_p.exists() and img_p.exists():
            valid.append((lot, tag, img_p))
    return valid


def main():
    parser = argparse.ArgumentParser(description="YOLOv7-tiny + ROI Parking Space Detector")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--overlap", type=float, default=0.30, help="Min ROI overlap when ground anchor is outside")
    parser.add_argument("--device", default="auto", help="auto, cpu, or mps")
    parser.add_argument("--baseline", action="store_true", help="Run multi-weather baseline across all 3 fixed lots")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output dir for --baseline mode")
    parser.add_argument("--sequence", type=Path, help="Run temporal-smoothed evaluation on a directory of images")
    parser.add_argument("--confirm-frames", type=int, default=2, help="Consecutive frames required to flip state in --sequence mode")
    parser.add_argument("--roi", type=Path, help="Single-image or --sequence ROI JSON path")
    parser.add_argument("--image", type=Path, help="Single-image path")
    parser.add_argument("--out", type=Path, help="Output image/dir path")
    args = parser.parse_args()

    detector = Yolov7Detector(
        weights_path=args.weights,
        img_size=args.img_size,
        conf_thres=args.conf,
        iou_thres=args.iou,
        device=args.device,
    )
    print(f"Loaded YOLOv7-tiny on device={detector.device} (img_size={detector.img_size}, conf={args.conf})")

    if args.baseline:
        samples = pick_baseline_samples()
        summaries = []
        out_dir = args.out_dir
        for lot, tag, img_p in samples:
            roi_p = ROI_DIR / f"{lot}.json"
            out_p = out_dir / f"{lot}_{tag}.jpg"
            res = run_single(detector, roi_p, img_p, out_p, overlap_thresh=args.overlap)
            res["tag"] = tag
            summaries.append(res)
            print(
                f"[{lot} / {tag}] vehicles={res['vehicles_detected']:2d} | "
                f"occupied={res['occupied_spots']:2d}/{res['total_spots']:2d} (free={res['free_spots']:2d}) | "
                f"{res['infer_ms']:.1f}ms -> {out_p.name}"
            )
        summary_path = out_dir / "baseline_summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved summary to {summary_path}")
        return

    if args.sequence:
        if not args.roi:
            parser.error("--sequence requires --roi")
        roi_doc = json.loads(args.roi.read_text(encoding="utf-8"))
        lot_name = roi_doc.get("lot_name", args.roi.stem)
        spots = roi_doc.get("spots", [])
        imgs = sorted(args.sequence.glob("*.jpg"))
        smoother = TemporalSmoother(confirm_frames=args.confirm_frames)
        out_dir = args.out or (DEFAULT_OUT_DIR / f"seq_{lot_name}")
        out_dir.mkdir(parents=True, exist_ok=True)
        records = []
        for idx, img_p in enumerate(imgs):
            img_bgr = cv2.imdecode(np.fromfile(str(img_p), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img_bgr is None:
                continue
            h, w = img_bgr.shape[:2]
            vehicles, infer_ms = detector.detect_vehicles(img_bgr)
            raw_res = match_vehicles_to_rois(spots, vehicles, w, h, overlap_roi_thresh=args.overlap)
            smooth_res = smoother.update(raw_res)
            raw_occ = sum(1 for s in raw_res if s["occupied"])
            sm_occ = sum(1 for s in smooth_res if s["occupied"])
            records.append({
                "image": img_p.name,
                "vehicles": len(vehicles),
                "raw_occupied": raw_occ,
                "smoothed_occupied": sm_occ,
                "free": len(spots) - sm_occ,
                "occupied_ids": [s["id"] for s in smooth_res if s["occupied"]],
            })
        rep = out_dir / "sequence_summary.json"
        rep.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        flips_raw = sum(abs(records[i]["raw_occupied"] - records[i - 1]["raw_occupied"]) for i in range(1, len(records)))
        flips_sm = sum(abs(records[i]["smoothed_occupied"] - records[i - 1]["smoothed_occupied"]) for i in range(1, len(records)))
        print(f"[{lot_name}] processed {len(records)} frames | raw transitions={flips_raw}, smoothed({args.confirm_frames}f) transitions={flips_sm} -> {rep}")
        return

    if not args.roi or not args.image:
        parser.error("Provide --baseline OR both --roi and --image")

    out_p = args.out or (DEFAULT_OUT_DIR / f"{args.roi.stem}_{args.image.stem}.jpg")
    res = run_single(detector, args.roi, args.image, out_p, overlap_thresh=args.overlap)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
