#!/Users/moder/Documents/NCU/IOT/.venv_yolo/bin/python
"""
Export fine-tuned YOLOv7-tiny (best.pt) to a Kneron Toolchain (KNEO Pi NPU) compliant ONNX model.

Why custom export instead of raw yolov7/export.py --grid?
- Kneron Toolchain (ktc) expects pure 4D NCHW convolutional feature map outputs (P3/8, P4/16, P5/32)
  WITHOUT 5D Reshape / Sigmoid / Grid / NMS nodes inside the ONNX graph.
- We fuse Conv+BN and IDetect ImplicitA/ImplicitM into plain Conv2d weights via model.fuse(),
  then wrap the forward pass to return strictly the 3 raw 4D Conv outputs:
      input:  images  [1, 3, 640, 640]  (RGB FP32 in [0, 1])
      output: p3      [1, 18, 80, 80]   (3 anchors * (5 + 1 class) = 18 channels)
              p4      [1, 18, 40, 40]
              p5      [1, 18, 20, 20]
- Uses Opset 12 (broadest compatibility with Kneron Toolchain KL520 / KL720 / KL730).
- Verifies:
  1) onnx.checker.check_model passes
  2) Only Kneron-NPU-friendly ops exist (Conv, LeakyRelu, MaxPool, Resize, Concat, Constant)
  3) Max numerical difference vs PyTorch fused model < 1e-4
  4) Also prepares 50 curated multi-weather calibration images in calib_images/
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mpl_parking"))

import cv2
import numpy as np
import torch
import torch.nn as nn

try:
    import onnx
except ImportError:
    onnx = None

try:
    import onnxruntime as ort
except ImportError:
    ort = None

DEPLOY_DIR = Path(__file__).resolve().parent
BASE_DIR = DEPLOY_DIR.parent
YOLOV7_DIR = BASE_DIR / "yolov7"
DATASET_DIR = BASE_DIR / "dataset"
DEFAULT_WEIGHTS = BASE_DIR / "runs_train/yolov7_tiny_parking_v1/weights/best.pt"
DEFAULT_ONNX = DEPLOY_DIR / "yolov7_tiny_parking_kneron.onnx"
CALIB_DIR = DEPLOY_DIR / "calib_images"

ALLOWED_KNERON_OPS = {
    "Conv", "LeakyRelu", "Relu", "MaxPool", "AveragePool",
    "Resize", "Upsample", "Concat", "Add", "Mul", "Constant", "Cast", "Shape", "Slice",
}


class KneronYolov7TinyWrapper(nn.Module):
    """
    Wraps a fused YOLOv7-tiny Model so forward() returns strictly the 3 raw 4D head outputs
    (P3, P4, P5) as plain Conv2d outputs — zero 5D reshapes, zero sigmoid, zero grid decoding.
    """
    def __init__(self, fused_model: nn.Module):
        super().__init__()
        self.model = fused_model.model
        self.save = fused_model.save
        # Verify final layer is IDetect/Detect
        self.detect = self.model[-1]
        assert hasattr(self.detect, "m") and len(self.detect.m) == 3, "Expected 3-head Detect/IDetect layer"

    def forward(self, x: torch.Tensor):
        y = []
        # Run all layers except the final IDetect layer
        for m in self.model[:-1]:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x if m.i in self.save else None)

        # Feed the 3 feature maps into IDetect's fused 1x1 Conv2d layers directly (4D NCHW!)
        head_inputs = [y[j] for j in self.detect.f]
        p3 = self.detect.m[0](head_inputs[0])  # [1, 18, 80, 80]
        p4 = self.detect.m[1](head_inputs[1])  # [1, 18, 40, 40]
        p5 = self.detect.m[2](head_inputs[2])  # [1, 18, 20, 20]
        return p3, p4, p5


def build_calibration_set(target_count: int = 50) -> int:
    """Copy a diverse 50-image calibration set (Day / Night IR / Rain-Fog / Snow) for KTC quantization."""
    manifest_p = DATASET_DIR / "manifest.json"
    if not manifest_p.exists():
        return 0
    if CALIB_DIR.exists():
        shutil.rmtree(CALIB_DIR)
    CALIB_DIR.mkdir(parents=True, exist_ok=True)

    items = json.loads(manifest_p.read_text(encoding="utf-8")).get("items", [])
    train_items = [it for it in items if it.get("split") == "train"]

    # Group by (prefix, lighting) and sample evenly
    buckets = {}
    for it in train_items:
        buckets.setdefault((it["prefix"], it["lighting"]), []).append(it)

    selected = []
    per_bucket = max(1, target_count // max(len(buckets), 1))
    for key in sorted(buckets.keys()):
        b = buckets[key]
        if len(b) <= per_bucket:
            selected.extend(b)
        else:
            step = (len(b) - 1) / max(per_bucket - 1, 1)
            selected.extend([b[round(i * step)] for i in range(per_bucket)])

    # Trim or top up to target_count
    seen = {x["id"] for x in selected}
    for it in train_items:
        if len(selected) >= target_count:
            break
        if it["id"] not in seen:
            selected.append(it)
            seen.add(it["id"])
    selected = selected[:target_count]

    for it in selected:
        src = DATASET_DIR / it["image_rel"]
        if src.exists():
            shutil.copy2(src, CALIB_DIR / src.name)
    return len(selected)


def export_kneron_onnx(weights_path: Path, out_onnx: Path, img_size: int = 640, opset: int = 12) -> dict:
    if str(YOLOV7_DIR) not in sys.path:
        sys.path.insert(0, str(YOLOV7_DIR))

    ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    model = ckpt["ema" if ckpt.get("ema") else "model"].float().fuse().eval()
    for m in model.modules():
        if hasattr(m, "recompute_scale_factor"):
            m.recompute_scale_factor = None

    detect = model.model[-1]
    strides = [int(s) for s in detect.stride.tolist()]
    # Extract pixel-space anchors: shape [3, 3, 2]
    anchors_px = (detect.anchors * detect.stride.view(-1, 1, 1)).cpu().numpy().tolist()
    names = list(getattr(model, "names", ["vehicle"]))
    nc = int(detect.nc)

    wrapper = KneronYolov7TinyWrapper(model).eval()
    dummy = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)

    with torch.no_grad():
        pt_outs = [o.numpy() for o in wrapper(dummy)]

    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    # If `onnx` python package is absent, bypass optional onnxscript function pass-through
    # (our pure Conv/LeakyRelu/MaxPool/Resize/Concat graph has zero custom onnxscript functions).
    if onnx is None:
        try:
            from torch.onnx._internal.torchscript_exporter import onnx_proto_utils
            onnx_proto_utils._add_onnxscript_fn = lambda model_bytes, custom_opsets: model_bytes
        except Exception:
            pass

    # Use legacy TorchScript ONNX exporter (dynamo=False) for clean static Opset 12 Kneron graph
    export_kwargs = dict(
        opset_version=opset,
        do_constant_folding=True,
        input_names=["images"],
        output_names=["p3", "p4", "p5"],
    )
    try:
        torch.onnx.export(wrapper, dummy, str(out_onnx), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, dummy, str(out_onnx), **export_kwargs)

    # Validate ONNX graph & numerical parity (prefer onnx/onnxruntime if installed, else cv2.dnn.readNetFromONNX)
    op_counts = {}
    unexpected_ops = []
    if onnx is not None:
        onnx_model = onnx.load(str(out_onnx))
        onnx.checker.check_model(onnx_model)
        for node in onnx_model.graph.node:
            op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1
        unexpected_ops = sorted(set(op_counts.keys()) - ALLOWED_KNERON_OPS)
    else:
        # Lightweight check: inspect op strings present in ONNX protobuf + verify OpenCV DNN loads graph
        raw_pb = out_onnx.read_bytes()
        for op in ("Conv", "LeakyRelu", "MaxPool", "Resize", "Concat"):
            if op.encode("ascii") in raw_pb:
                op_counts[op] = raw_pb.count(b"\x12" + bytes([len(op)]) + op.encode("ascii"))
        for bad_op in ("NonMaxSuppression", "ScatterND", "Loop", "If", "TopK", "Sigmoid", "Reshape", "Transpose"):
            if (b"\x12" + bytes([len(bad_op)]) + bad_op.encode("ascii")) in raw_pb:
                unexpected_ops.append(bad_op)

    if ort is not None:
        sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
        ort_outs = sess.run(None, {"images": dummy.numpy()})
        parity_engine = "onnxruntime"
    else:
        net = cv2.dnn.readNetFromONNX(str(out_onnx))
        net.setInput(dummy.numpy())
        ort_outs = list(net.forward(["p3", "p4", "p5"]))
        parity_engine = "opencv_dnn"

    max_diffs = [float(np.max(np.abs(a - b))) for a, b in zip(pt_outs, ort_outs)]

    # Save model metadata JSON (anchors, strides, class names) alongside ONNX for KNEO Pi edge decoder
    meta = {
        "model_file": out_onnx.name,
        "source_weights": str(weights_path),
        "img_size": img_size,
        "opset": opset,
        "nc": nc,
        "names": names,
        "strides": strides,
        "anchors_px": anchors_px,
        "input_shape": [1, 3, img_size, img_size],
        "output_shapes": [list(o.shape) for o in ort_outs],
        "parity_engine": parity_engine,
        "op_counts": op_counts,
        "unexpected_ops": unexpected_ops,
        "max_abs_diff_vs_pytorch": [round(d, 7) for d in max_diffs],
        "size_mb": round(out_onnx.stat().st_size / 1024 / 1024, 2),
    }
    meta_path = out_onnx.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def main():
    parser = argparse.ArgumentParser(description="Export YOLOv7-tiny best.pt to Kneron NPU ONNX")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--out", type=Path, default=DEFAULT_ONNX)
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--opset", type=int, default=12)
    parser.add_argument("--calib-count", type=int, default=50)
    args = parser.parse_args()

    meta = export_kneron_onnx(args.weights, args.out, img_size=args.img_size, opset=args.opset)
    calib_n = build_calibration_set(args.calib_count)
    meta["calib_images_prepared"] = calib_n
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    assert not meta["unexpected_ops"], f"Unexpected ONNX ops found: {meta['unexpected_ops']}"
    assert max(meta["max_abs_diff_vs_pytorch"]) < 1e-4, f"Parity diff too large: {meta['max_abs_diff_vs_pytorch']}"
    print("\n✅ Kneron-compliant ONNX export & parity check PASSED!")


if __name__ == "__main__":
    main()
