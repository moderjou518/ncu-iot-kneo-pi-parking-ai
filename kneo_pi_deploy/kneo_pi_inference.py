#!/usr/bin/env python3
"""
Standalone KNEO Pi Edge Inference + Ground-Plane ROI Parking Occupancy Detector.

ZERO PyTorch dependency! Requires only:
  - numpy
  - opencv-python (or opencv-python-headless on KNEO Pi)
  - On KNEO Pi NPU: `kp` (Kneron PLUS Python SDK) with compiled `.nef` model
  - For Mac/PC/CPU testing: `onnxruntime` with `yolov7_tiny_parking_kneron.onnx`

Usage Examples:
  # 1) Test on Mac / PC using ONNXRuntime (exact same pure-NumPy decoder as KNEO Pi!):
  python3 kneo_pi_inference.py --backend onnx \
      --onnx yolov7_tiny_parking_kneron.onnx \
      --roi ../rois/信州松本機場第二停車場.json \
      --source ../停車場/信州松本機場第二停車場/2026-12-15/20261215_095148.jpg \
      --out test_onnx_out.jpg

  # 2) Run on KNEO Pi with Kneron PLUS NPU (.nef) on a folder to benchmark exact FPS:
  python3 kneo_pi_inference.py --backend kneron \
      --nef nef_out_kl730/models_730.nef \
      --roi rois/信州松本機場第二停車場.json \
      --source test_images/ \
      --benchmark

  # 3) Run on KNEO Pi with live USB webcam or RTSP stream:
  python3 kneo_pi_inference.py --backend kneron \
      --nef nef_out_kl730/models_730.nef \
      --roi rois/信州松本機場第二停車場.json \
      --source 0 --confirm-frames 3
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

DEPLOY_DIR = Path(__file__).resolve().parent
DEFAULT_ONNX = DEPLOY_DIR / "yolov7_tiny_parking_kneron.onnx"
DEFAULT_META = DEPLOY_DIR / "yolov7_tiny_parking_kneron.meta.json"

# Fallback YOLOv7-tiny default anchors & strides (overridden automatically if .meta.json exists)
DEFAULT_STRIDES = [8, 16, 32]
DEFAULT_ANCHORS_PX = [
    [[10.0, 13.0], [16.0, 30.0], [33.0, 23.0]],
    [[30.0, 61.0], [62.0, 45.0], [59.0, 119.0]],
    [[116.0, 90.0], [156.0, 198.0], [373.0, 326.0]],
]


# ==============================================================================
# 1. Pure-NumPy YOLOv7-tiny Preprocessing, 3-Head Decoding & Class-Agnostic NMS
# ==============================================================================

def letterbox_bgr(img_bgr: np.ndarray, img_size: int = 640) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize with aspect ratio preserved + gray (114) padding -> returns (padded_bgr, ratio, (pad_left, pad_top))."""
    h, w = img_bgr.shape[:2]
    r = min(img_size / h, img_size / w)
    new_w, new_h = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    dw = (img_size - new_w) / 2.0
    dh = (img_size - new_h) / 2.0
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return padded, r, (left, top)


def sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thres: float = 0.45) -> list[int]:
    """Fast pure-NumPy class-agnostic NMS on xyxy boxes."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(areas[i] + areas[order[1:]] - inter, 1e-9)
        order = order[np.where(iou <= iou_thres)[0] + 1]
    return keep


def decode_yolov7_raw_outputs(
    raw_heads: list[np.ndarray],
    strides: list[int],
    anchors_px: list[list[list[float]]],
    orig_shape: tuple[int, int],
    ratio: float,
    pad: tuple[int, int],
    nc: int = 1,
    conf_thres: float = 0.30,
    iou_thres: float = 0.45,
) -> list[dict]:
    """
    Decode raw 4D NCHW outputs [1, 3*(5+nc), H, W] from Kneron NPU or ONNXRuntime
    using exact YOLOv7 anchor equations:
        xy = (sigmoid(tx,ty) * 2 - 0.5 + grid) * stride
        wh = (sigmoid(tw,th) * 2)^2 * anchor_px
    """
    no = 5 + nc
    all_boxes = []
    all_scores = []
    all_cids = []

    for head_idx, feat in enumerate(raw_heads):
        # Support both NCHW [1, C, H, W] and NHWC [1, H, W, C] if Kneron node layout differs
        arr = np.asarray(feat, dtype=np.float32)
        if arr.ndim == 4 and arr.shape[1] != 3 * no and arr.shape[-1] == 3 * no:
            arr = np.transpose(arr, (0, 3, 1, 2))
        _, _, gh, gw = arr.shape
        stride = strides[head_idx]
        anchors = np.asarray(anchors_px[head_idx], dtype=np.float32)  # [3, 2]

        # [1, 3, no, gh, gw] -> [3, no, gh, gw] (zero-copy C-contiguous planes!)
        pred = arr.reshape(3, no, gh, gw)

        # Fast logit-space pre-filter BEFORE sigmoid on contiguous objectness plane:
        # Eliminates >99% of exp() calls AND avoids strided transpose on ARM CPU!
        obj_logit_thres = float(np.log(max(conf_thres, 1e-6) / max(1.0 - conf_thres, 1e-6)))
        cand_mask = pred[:, 4] >= obj_logit_thres
        if not np.any(cand_mask):
            continue

        a_idx, gy, gx = np.where(cand_mask)
        sel = pred[a_idx, :, gy, gx]  # shape (K, no)

        obj = sigmoid(sel[:, 4])
        cls_probs = sigmoid(sel[:, 5:])
        cls_ids = np.argmax(cls_probs, axis=-1)
        cls_conf = np.max(cls_probs, axis=-1)
        scores = obj * cls_conf

        keep_mask = scores >= conf_thres
        if not np.any(keep_mask):
            continue

        a_idx = a_idx[keep_mask]
        gy = gy[keep_mask]
        gx = gx[keep_mask]
        sel = sel[keep_mask]
        sel_scores = scores[keep_mask]
        sel_cids = cls_ids[keep_mask]

        xy = (sigmoid(sel[:, 0:2]) * 2.0 - 0.5 + np.stack([gx, gy], axis=-1)) * stride
        wh = ((sigmoid(sel[:, 2:4]) * 2.0) ** 2) * anchors[a_idx]

        x1 = xy[:, 0] - wh[:, 0] * 0.5
        y1 = xy[:, 1] - wh[:, 1] * 0.5
        x2 = xy[:, 0] + wh[:, 0] * 0.5
        y2 = xy[:, 1] + wh[:, 1] * 0.5

        all_boxes.append(np.stack([x1, y1, x2, y2], axis=-1))
        all_scores.append(sel_scores)
        all_cids.append(sel_cids)

    if not all_boxes:
        return []

    boxes = np.concatenate(all_boxes, axis=0)
    scores = np.concatenate(all_scores, axis=0)
    cids = np.concatenate(all_cids, axis=0)

    keep = nms_boxes(boxes, scores, iou_thres=iou_thres)
    orig_h, orig_w = orig_shape
    pad_l, pad_t = pad

    vehicles = []
    for i in keep:
        x1 = float(np.clip((boxes[i, 0] - pad_l) / ratio, 0.0, orig_w))
        y1 = float(np.clip((boxes[i, 1] - pad_t) / ratio, 0.0, orig_h))
        x2 = float(np.clip((boxes[i, 2] - pad_l) / ratio, 0.0, orig_w))
        y2 = float(np.clip((boxes[i, 3] - pad_t) / ratio, 0.0, orig_h))
        vehicles.append({
            "bbox": [x1, y1, x2, y2],
            "conf": float(scores[i]),
            "class_id": int(cids[i]),
            "class": "vehicle",
        })
    return vehicles


# ==============================================================================
# 2. Pure-Python Ground-Plane ROI Matching + TemporalSmoother (Portable to Edge)
# ==============================================================================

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


def clip_polygon_to_rect(poly, rx1, ry1, rx2, ry2):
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

    def ix_x(a, b, xv):
        dx = b[0] - a[0]
        t = (xv - a[0]) / dx if abs(dx) > 1e-12 else 0.0
        return (xv, a[1] + t * (b[1] - a[1]))

    def ix_y(a, b, yv):
        dy = b[1] - a[1]
        t = (yv - a[1]) / dy if abs(dy) > 1e-12 else 0.0
        return (a[0] + t * (b[0] - a[0]), yv)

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
    polys = [
        [(p[0] * img_w, p[1] * img_h) for p in sp["points_norm"]]
        if sp.get("points_norm")
        else [(float(p[0]), float(p[1])) for p in sp["points"]]
        for sp in spots
    ]
    areas = [max(polygon_area(p), 1.0) for p in polys]
    poly_bboxes = [
        (min(pt[0] for pt in p), min(pt[1] for pt in p), max(pt[0] for pt in p), max(pt[1] for pt in p))
        for p in polys
    ]
    stall_matches = {}

    for v in vehicles:
        x1, y1, x2, y2 = v["bbox"]
        vh = y2 - y1
        gx1, gy1, gx2, gy2 = x1, y1 + ground_top_frac * vh, x2, y2
        g_area = max((gx2 - gx1) * (gy2 - gy1), 1.0)
        ax, ay = 0.5 * (x1 + x2), y1 + anchor_y_frac * vh

        cands = []
        for s_idx, (poly, roi_area, (px1, py1, px2, py2)) in enumerate(zip(polys, areas, poly_bboxes)):
            # Fast AABB rejection skips ~97% of polygon clips on ARM CPU
            if gx2 < px1 or gx1 > px2 or gy2 < py1 or gy1 > py2:
                continue
            anchor_in = point_in_polygon(ax, ay, poly)
            inter = polygon_area(clip_polygon_to_rect(poly, gx1, gy1, gx2, gy2))
            ov_roi = inter / roi_area
            ov_veh = inter / g_area
            if (anchor_in and ov_roi >= min_anchor_roi_ov) or (ov_roi >= overlap_roi_thresh and ov_veh >= overlap_veh_thresh):
                score = (1.0 if anchor_in else 0.0) + ov_roi + 0.5 * ov_veh
                cands.append((score, s_idx, ov_roi, ov_veh, anchor_in))

        if not cands:
            continue
        cands.sort(key=lambda t: t[0], reverse=True)
        assigned = [cands[0]]
        for c in cands[1:]:
            if c[2] >= double_park_roi_thresh and c[3] >= overlap_veh_thresh:
                assigned.append(c)

        for score, s_idx, ov_roi, ov_veh, anchor_in in assigned:
            info = {"conf": round(v["conf"], 3), "ov_roi": round(ov_roi, 3), "ov_veh": round(ov_veh, 3), "anchor_in": anchor_in}
            prev = stall_matches.get(s_idx)
            if prev is None or score > prev[0]:
                stall_matches[s_idx] = (score, info)

    return [
        {
            "id": sp["id"],
            "occupied": s_idx in stall_matches,
            "poly": polys[s_idx],
            "match": stall_matches[s_idx][1] if s_idx in stall_matches else None,
        }
        for s_idx, sp in enumerate(spots)
    ]


class TemporalSmoother:
    def __init__(self, confirm_frames: int = 2):
        self.confirm_frames = max(1, int(confirm_frames))
        self.confirmed = {}
        self.pending = {}

    def update(self, spot_results: list[dict]) -> list[dict]:
        out = []
        for sr in spot_results:
            sid = sr["id"]
            raw = bool(sr["occupied"])
            if sid not in self.confirmed:
                self.confirmed[sid] = raw
                self.pending.pop(sid, None)
            elif raw == self.confirmed[sid]:
                self.pending.pop(sid, None)
            else:
                prev_val, streak = self.pending.get(sid, (raw, 0))
                streak = (streak + 1) if prev_val == raw else 1
                if streak >= self.confirm_frames:
                    self.confirmed[sid] = raw
                    self.pending.pop(sid, None)
                else:
                    self.pending[sid] = (raw, streak)
            item = dict(sr)
            item["occupied"] = self.confirmed[sid]
            out.append(item)
        return out


# ==============================================================================
# 3. Inference Backends: Kneron PLUS NPU (`kp`) + ONNXRuntime (`onnxruntime`)
# ==============================================================================

class OnnxBackend:
    """Runs ONNX via onnxruntime if installed, otherwise falls back seamlessly to OpenCV DNN."""
    def __init__(self, onnx_path: Path, img_size: int = 640):
        self.img_size = img_size
        try:
            import onnxruntime as ort
            self.mode = "onnxruntime"
            self.sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            self.input_name = self.sess.get_inputs()[0].name
        except ImportError:
            self.mode = "opencv_dnn"
            self.net = cv2.dnn.readNetFromONNX(str(onnx_path))

    def infer_raw(self, padded_bgr: np.ndarray) -> tuple[list[np.ndarray], float, float]:
        t0 = time.perf_counter()
        rgb = cv2.cvtColor(padded_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        nchw = np.ascontiguousarray(rgb.transpose(2, 0, 1)[np.newaxis, ...])
        pack_ms = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        if self.mode == "onnxruntime":
            outs = self.sess.run(None, {self.input_name: nchw})
        else:
            self.net.setInput(nchw)
            outs = list(self.net.forward(["p3", "p4", "p5"]))
        ms = (time.perf_counter() - t1) * 1000.0
        return outs, pack_ms, ms

    def close(self):
        pass


class _NpuInputConverter:
    """Fast vectorized uint8 RGB HWC -> KL730 quantized NPU layout buffer using 256-entry LUT."""
    def __init__(self, kp, tensor_descriptor):
        L = kp.ModelTensorDataLayout
        layout = tensor_descriptor.data_layout
        self.layout = layout
        if layout in (
            L.KP_MODEL_TENSOR_DATA_LAYOUT_4W4C8B,
            L.KP_MODEL_TENSOR_DATA_LAYOUT_1W16C8B,
            L.KP_MODEL_TENSOR_DATA_LAYOUT_16W1C8B,
            L.KP_MODEL_TENSOR_DATA_LAYOUT_RAW_8B,
        ):
            self.dtype, self.mask16 = np.int8, False
        elif layout in (
            L.KP_MODEL_TENSOR_DATA_LAYOUT_8W1C16B,
            L.KP_MODEL_TENSOR_DATA_LAYOUT_RAW_16B,
        ):
            self.dtype, self.mask16 = np.int16, True
        else:
            raise NotImplementedError(f"Unsupported NPU input layout: {layout}")

        info = tensor_descriptor.tensor_shape_info
        shape = np.array(info.v2.shape, dtype=np.int64)
        stride_onnx = np.array(info.v2.stride_onnx, dtype=np.int64)
        stride_npu = np.array(info.v2.stride_npu, dtype=np.int64)
        self.shape = tuple(int(s) for s in shape)  # (1, C, H, W)
        self.stride_npu = tuple(int(s) for s in stride_npu)
        self.npu_len = int(max(shape * stride_npu))

        q = tensor_descriptor.quantization_parameters.v1
        radix = np.array([d.radix for d in q.quantized_fixed_point_descriptor_list], dtype=np.float32)
        scale = np.array([d.scale.value for d in q.quantized_fixed_point_descriptor_list], dtype=np.float32)
        factor = np.power(2.0, radix) * scale
        iinfo = np.iinfo(self.dtype)
        self.lo, self.hi = iinfo.min, iinfo.max

        # Build 256-entry uint8 -> quantized int8/int16 lookup table (zero float32 math per frame!)
        self.per_channel_lut = None
        if factor.size == 1:
            lut = np.clip(np.rint(np.arange(256, dtype=np.float32) * (float(factor[0]) / 255.0)), self.lo, self.hi).astype(self.dtype)
            if self.mask16:
                lut = (lut.view(np.uint16) & 0xFFFE).view(np.int16)
            self.scalar_lut = lut
        else:
            self.scalar_lut = None
            luts = []
            for f in factor.ravel():
                lut = np.clip(np.rint(np.arange(256, dtype=np.float32) * (float(f) / 255.0)), self.lo, self.hi).astype(self.dtype)
                if self.mask16:
                    lut = (lut.view(np.uint16) & 0xFFFE).view(np.int16)
                luts.append(lut)
            self.per_channel_lut = luts

        # Detect fast direct-slice layout (no 1.2M fancy-index scatter needed!)
        # For NCHW shape (1, C, H, W), check if stride_npu matches padded HWC or padded CHW
        _, c, h, w = self.shape
        _, sc, sh, sw = self.stride_npu
        self.fast_mode = None
        if sc == 1 and sw > 0 and sh == sw * w and self.npu_len >= h * sh:
            # Padded HWC layout (e.g. 4W4C8B / 1W16C8B where C is padded to stride sw, e.g. 4 or 16)
            self.fast_mode = "hwc_pad"
            self.pad_c = sw
            self.buf_hwc = np.zeros((h, w, self.pad_c), dtype=self.dtype)
        elif sw == 1 and sh >= w and sc == sh * h and self.npu_len >= c * sc:
            # Padded CHW layout (e.g. 16W1C8B where W is padded to multiple of 16)
            self.fast_mode = "chw_pad"
            self.pad_w = sh
            self.buf_chw = np.zeros((c, h, self.pad_w), dtype=self.dtype)
        else:
            idx = np.indices(tuple(shape)).reshape(len(shape), -1).T
            self.onnx_off = idx @ stride_onnx
            self.npu_off = idx @ stride_npu
            self.buf = np.zeros(self.npu_len, dtype=self.dtype)

        print(f"[NPU Input] layout={layout}, shape={self.shape}, stride_npu={self.stride_npu}, fast_mode={self.fast_mode}")

    def pack_bgr(self, padded_bgr: np.ndarray) -> bytes:
        rgb = cv2.cvtColor(padded_bgr, cv2.COLOR_BGR2RGB)
        if self.scalar_lut is not None:
            q_hwc = self.scalar_lut[rgb]
        else:
            q_hwc = np.empty_like(rgb, dtype=self.dtype)
            for ch in range(rgb.shape[2]):
                q_hwc[:, :, ch] = self.per_channel_lut[ch][rgb[:, :, ch]]

        if self.fast_mode == "hwc_pad":
            self.buf_hwc[:, :, : q_hwc.shape[2]] = q_hwc
            return self.buf_hwc.tobytes()
        if self.fast_mode == "chw_pad":
            self.buf_chw[:, :, : q_hwc.shape[1]] = q_hwc.transpose(2, 0, 1)
            return self.buf_chw.tobytes()
        q_chw = np.ascontiguousarray(q_hwc.transpose(2, 0, 1))
        self.buf.fill(0)
        self.buf[self.npu_off] = q_chw.ravel()[self.onnx_off]
        return self.buf.tobytes()


class KneronPlusBackend:
    """
    KNEO Pi KL730 NPU Backend using official Kneron PLUS Python SDK (`kp`).
    Supports both:
      - kp_mode="image": hardware ISP RGBA8888 + KP_NORMALIZE_YOLO (lowest ARM CPU load)
      - kp_mode="data":  256-entry LUT + direct NPU layout packing (bit-exact float match)
    """
    def __init__(
        self,
        nef_path: Path,
        target: str = "kl730",
        img_size: int = 640,
        model_id: int | None = None,
        firmware_path: Path | None = None,
        kp_mode: str = "data",
    ):
        import kp
        self.kp = kp
        self.img_size = img_size
        self.kp_mode = kp_mode

        devices = kp.core.scan_devices()
        target_pid = {
            "kl730": kp.ProductId.KP_DEVICE_KL730.value,
            "kl720": kp.ProductId.KP_DEVICE_KL720.value,
            "kl520": kp.ProductId.KP_DEVICE_KL520.value,
        }[target]
        matched = [d for d in devices.device_descriptor_list if d.product_id == target_pid]
        if not matched:
            raise RuntimeError(f"No {target.upper()} device found via kp.core.scan_devices()")
        dev = matched[0]
        print(f"[Kneron PLUS] Connecting to {target.upper()} (usb_port_id={dev.usb_port_id}, fw='{dev.firmware}')...")
        self.device_group = kp.core.connect_devices(usb_port_ids=[dev.usb_port_id])
        kp.core.set_timeout(device_group=self.device_group, milliseconds=5000)

        # Auto-detect firmware if not passed; always upload firmware to cleanly reset KL730 model slot
        if firmware_path is None:
            default_fw = Path("/home/alarm/kneo-roi-line-alert/models/kp_firmware.tar")
            if default_fw.is_file():
                firmware_path = default_fw

        if firmware_path is not None and firmware_path.is_file():
            print(f"[Kneron PLUS] Uploading firmware: {firmware_path}")
            kp.core.load_firmware_from_file(
                device_group=self.device_group,
                scpu_fw_path=str(firmware_path),
                ncpu_fw_path="",
            )

        print(f"[Kneron PLUS] Loading NEF: {nef_path}")
        self.model_nef_desc = kp.core.load_model_from_file(
            device_group=self.device_group,
            file_path=str(nef_path),
        )
        m_desc = self.model_nef_desc.models[0]
        self.model_id = model_id if model_id is not None else m_desc.id
        self.converter = _NpuInputConverter(kp, m_desc.input_nodes[0]) if kp_mode == "data" else None
        print(f"[Kneron PLUS] Ready! model_id={self.model_id}, kp_mode={kp_mode}")

    def infer_raw(self, padded_bgr: np.ndarray) -> tuple[list[np.ndarray], float, float]:
        """Returns (raw_outputs_ordered_P3_P4_P5, pack_ms, npu_ms)."""
        kp = self.kp
        t_pack0 = time.perf_counter()
        if self.kp_mode == "image":
            img_rgba = cv2.cvtColor(padded_bgr, cv2.COLOR_BGR2RGBA)
            generic_desc = kp.GenericImageInferenceDescriptor(
                model_id=self.model_id,
                inference_number=0,
                input_node_image_list=[
                    kp.GenericInputNodeImage(
                        image=img_rgba,
                        image_format=kp.ImageFormat.KP_IMAGE_FORMAT_RGBA8888,
                        resize_mode=kp.ResizeMode.KP_RESIZE_DISABLE,
                        padding_mode=kp.PaddingMode.KP_PADDING_DISABLE,
                        normalize_mode=kp.NormalizeMode.KP_NORMALIZE_YOLO,
                    )
                ],
            )
            pack_ms = (time.perf_counter() - t_pack0) * 1000.0
            t_npu0 = time.perf_counter()
            kp.inference.generic_image_inference_send(device_group=self.device_group, generic_inference_input_descriptor=generic_desc)
            raw_result = kp.inference.generic_image_inference_receive(device_group=self.device_group)
        else:
            npu_buf = self.converter.pack_bgr(padded_bgr)
            generic_desc = kp.GenericDataInferenceDescriptor(
                model_id=self.model_id,
                inference_number=0,
                input_node_data_list=[kp.GenericInputNodeData(buffer=npu_buf)],
            )
            pack_ms = (time.perf_counter() - t_pack0) * 1000.0
            t_npu0 = time.perf_counter()
            kp.inference.generic_data_inference_send(device_group=self.device_group, generic_inference_input_descriptor=generic_desc)
            raw_result = kp.inference.generic_data_inference_receive(device_group=self.device_group)

        num_nodes = raw_result.header.num_output_node
        outputs = []
        for idx in range(num_nodes):
            node = kp.inference.generic_inference_retrieve_float_node(
                node_idx=idx,
                generic_raw_result=raw_result,
                channels_ordering=kp.ChannelOrdering.KP_CHANNEL_ORDERING_DEFAULT,
            )
            arr = np.asarray(node.ndarray, dtype=np.float32)
            # Normalize to NCHW if needed
            if arr.ndim == 4 and arr.shape[1] != 18 and arr.shape[-1] == 18:
                arr = np.transpose(arr, (0, 3, 1, 2))
            outputs.append(arr)

        # Ensure outputs ordered [P3 (80x80), P4 (40x40), P5 (20x20)] by descending spatial height
        outputs.sort(key=lambda a: a.shape[2], reverse=True)
        npu_ms = (time.perf_counter() - t_npu0) * 1000.0
        return outputs, pack_ms, npu_ms

    def close(self):
        try:
            self.kp.core.disconnect_devices(device_group=self.device_group)
        except Exception:
            pass


# ==============================================================================
# 4. Visualization & CLI Entry Point
# ==============================================================================

def draw_overlay(img_bgr: np.ndarray, spot_results: list[dict], vehicles: list[dict], infer_ms: float) -> np.ndarray:
    vis = img_bgr.copy()
    overlay = img_bgr.copy()
    for sr in spot_results:
        pts = np.array(sr["poly"], dtype=np.int32).reshape((-1, 1, 2))
        col = (45, 55, 240) if sr["occupied"] else (55, 210, 75)
        cv2.fillPoly(overlay, [pts], col)
    vis = cv2.addWeighted(overlay, 0.28, img_bgr, 0.72, 0)
    for sr in spot_results:
        pts = np.array(sr["poly"], dtype=np.int32).reshape((-1, 1, 2))
        col = (60, 70, 255) if sr["occupied"] else (70, 245, 95)
        cv2.polylines(vis, [pts], True, col, 2 if len(spot_results) <= 30 else 1, cv2.LINE_AA)
    for v in vehicles:
        x1, y1, x2, y2 = [int(round(c)) for c in v["bbox"]]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 215, 50), 2)
        ax, ay = int(round(0.5 * (x1 + x2))), int(round(y1 + 0.78 * (y2 - y1)))
        cv2.circle(vis, (ax, ay), 4, (0, 235, 255), -1)

    total = len(spot_results)
    occ = sum(1 for s in spot_results if s["occupied"])
    free = total - occ
    txt = f"FREE: {free}/{total} | OCC: {occ} | VEH: {len(vehicles)} | {infer_ms:.1f}ms ({1000/max(infer_ms,0.1):.1f} FPS)"
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 42), (15, 20, 28), -1)
    cv2.putText(vis, txt, (14, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240, 246, 252), 2, cv2.LINE_AA)
    return vis


def main():
    parser = argparse.ArgumentParser(description="KNEO Pi Edge Parking Space Occupancy Detector")
    parser.add_argument("--backend", choices=["kneron", "onnx"], default="onnx")
    parser.add_argument("--nef", type=Path, help="Compiled Kneron .nef model (required for --backend kneron)")
    parser.add_argument("--firmware", type=Path, help="KL730 kp_firmware.tar path (auto-detected if omitted)")
    parser.add_argument("--kp-mode", choices=["image", "data"], default="image", help="Kneron PLUS input API mode (image=HW ISP fastest)")
    parser.add_argument("--target", choices=["kl730", "kl720", "kl520"], default="kl730")
    parser.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
    parser.add_argument("--meta", type=Path, default=DEFAULT_META)
    parser.add_argument("--roi", type=Path, required=True, help="ROI JSON path")
    parser.add_argument("--source", required=True, help="Image path, folder of images, video/RTSP URL, or webcam index (0)")
    parser.add_argument("--out", type=Path, help="Optional output image path (single image) or JSON report path")
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--confirm-frames", type=int, default=2)
    parser.add_argument("--benchmark", action="store_true", help="Benchmark latency/FPS across images without GUI")
    args = parser.parse_args()

    meta = json.loads(args.meta.read_text(encoding="utf-8")) if args.meta.exists() else {}
    img_size = int(meta.get("img_size", 640))
    strides = meta.get("strides", DEFAULT_STRIDES)
    anchors_px = meta.get("anchors_px", DEFAULT_ANCHORS_PX)
    nc = int(meta.get("nc", 1))

    roi_doc = json.loads(args.roi.read_text(encoding="utf-8"))
    spots = roi_doc["spots"]
    lot_name = roi_doc.get("lot_name", args.roi.stem)

    if args.backend == "kneron":
        if not args.nef or not args.nef.exists():
            parser.error("--backend kneron requires a valid --nef model file")
        backend = KneronPlusBackend(
            args.nef,
            target=args.target,
            img_size=img_size,
            firmware_path=args.firmware,
            kp_mode=args.kp_mode,
        )
    else:
        backend = OnnxBackend(args.onnx, img_size=img_size)

    def run_frame(img_bgr: np.ndarray, smoother: TemporalSmoother | None = None):
        h, w = img_bgr.shape[:2]
        t_pre0 = time.perf_counter()
        padded, ratio, pad = letterbox_bgr(img_bgr, img_size)
        pre_ms = (time.perf_counter() - t_pre0) * 1000.0
        raw_outs, pack_ms, npu_ms = backend.infer_raw(padded)
        t_post = time.perf_counter()
        vehs = decode_yolov7_raw_outputs(
            raw_outs, strides, anchors_px, (h, w), ratio, pad,
            nc=nc, conf_thres=args.conf, iou_thres=args.iou,
        )
        res = match_vehicles_to_rois(spots, vehs, w, h)
        if smoother is not None:
            res = smoother.update(res)
        post_ms = (time.perf_counter() - t_post) * 1000.0
        return vehs, res, pre_ms, pack_ms, npu_ms, post_ms

    try:
        src_path = Path(args.source)
        # Case 1: Single image
        if src_path.is_file() and src_path.suffix.lower() in (".jpg", ".jpeg", ".png"):
            img_bgr = cv2.imdecode(np.fromfile(str(src_path), dtype=np.uint8), cv2.IMREAD_COLOR)
            vehs, res, pre_ms, pack_ms, npu_ms, post_ms = run_frame(img_bgr)
            tot_ms = pre_ms + pack_ms + npu_ms + post_ms
            occ = sum(1 for s in res if s["occupied"])
            summary = {
                "lot_name": lot_name,
                "backend": f"{args.backend}:{args.kp_mode}" if args.backend == "kneron" else args.backend,
                "image": str(src_path),
                "pre_ms": round(pre_ms, 2),
                "pack_ms": round(pack_ms, 2),
                "npu_ms": round(npu_ms, 2),
                "post_ms": round(post_ms, 2),
                "total_ms": round(tot_ms, 2),
                "npu_fps": round(1000.0 / max(npu_ms, 0.1), 1),
                "e2e_fps": round(1000.0 / max(tot_ms, 0.1), 1),
                "vehicles_detected": len(vehs),
                "total_spots": len(res),
                "occupied_spots": occ,
                "free_spots": len(res) - occ,
                "occupied_ids": [s["id"] for s in res if s["occupied"]],
            }
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            if args.out and args.out.suffix.lower() in (".jpg", ".png"):
                vis = draw_overlay(img_bgr, res, vehs, tot_ms)
                ok, enc = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                if ok:
                    args.out.parent.mkdir(parents=True, exist_ok=True)
                    args.out.write_bytes(enc.tobytes())
            return

        # Case 2: Folder benchmark / batch
        if src_path.is_dir():
            imgs = sorted(src_path.glob("*.jpg"))
            loaded = []
            for p in imgs:
                im = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
                if im is not None:
                    loaded.append((p, im))
            # Warmup 3 frames
            for _, im in loaded[: min(3, len(loaded))]:
                run_frame(im)
            smoother = TemporalSmoother(args.confirm_frames)
            pre_t, pack_t, npu_t, post_t, tot_t = [], [], [], [], []
            last_occ = 0
            for _, img_bgr in loaded:
                vehs, res, pre_ms, pack_ms, npu_ms, post_ms = run_frame(img_bgr, smoother=smoother)
                pre_t.append(pre_ms)
                pack_t.append(pack_ms)
                npu_t.append(npu_ms)
                post_t.append(post_ms)
                tot_t.append(pre_ms + pack_ms + npu_ms + post_ms)
                last_occ = sum(1 for s in res if s["occupied"])
            n = max(len(npu_t), 1)
            avg_pre, avg_pack = sum(pre_t) / n, sum(pack_t) / n
            avg_npu, avg_post = sum(npu_t) / n, sum(post_t) / n
            avg_tot = sum(tot_t) / n
            bench = {
                "lot_name": lot_name,
                "backend": f"{args.backend}:{args.kp_mode}" if args.backend == "kneron" else args.backend,
                "frames": len(npu_t),
                "avg_pre_ms": round(avg_pre, 2),
                "avg_pack_ms": round(avg_pack, 2),
                "avg_npu_ms": round(avg_npu, 2),
                "avg_post_ms": round(avg_post, 2),
                "avg_total_ms": round(avg_tot, 2),
                "npu_fps": round(1000.0 / max(avg_npu, 0.1), 1),
                "e2e_fps": round(1000.0 / max(avg_tot, 0.1), 1),
                "last_occupied": f"{last_occ}/{len(spots)}",
            }
            print(json.dumps(bench, ensure_ascii=False, indent=2))
            return

        # Case 3: Live webcam index or RTSP/MP4 stream
        cap_src = int(args.source) if args.source.isdigit() else args.source
        cap = cv2.VideoCapture(cap_src)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video source: {args.source}")
        smoother = TemporalSmoother(args.confirm_frames)
        frame_idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                vehs, res, pre_ms, pack_ms, npu_ms, post_ms = run_frame(frame, smoother=smoother)
                tot_ms = pre_ms + pack_ms + npu_ms + post_ms
                occ = sum(1 for s in res if s["occupied"])
                free = len(res) - occ
                frame_idx += 1
                if frame_idx % 10 == 0 or args.benchmark:
                    print(
                        f"[{lot_name}] frame={frame_idx} | free={free}/{len(res)} | "
                        f"npu={npu_ms:.1f}ms | e2e={tot_ms:.1f}ms ({1000/max(tot_ms,0.1):.1f} FPS)"
                    )
                if not args.benchmark:
                    vis = draw_overlay(frame, res, vehs, tot_ms)
                    cv2.imshow(f"KNEO Pi Parking AI - {lot_name}", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        finally:
            cap.release()
            cv2.destroyAllWindows()
    finally:
        backend.close()


if __name__ == "__main__":
    main()
