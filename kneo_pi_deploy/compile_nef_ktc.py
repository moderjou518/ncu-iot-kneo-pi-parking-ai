#!/usr/bin/env python3
"""
Kneron Toolchain (ktc) Compiler Script: ONNX -> Quantized BIE -> KNEO Pi NEF.

Run inside the official Kneron Toolchain Docker container (mount to /data, NOT /workspace!):
    docker run --rm --platform linux/amd64 \
        -v "/Users/moder/Documents/NCU/IOT/kneo_pi_deploy:/data" \
        kneron/toolchain:v0.33.1 bash -c \
        "export PATH=/workspace/miniconda/envs/onnx1.13/bin:\$PATH && python /data/compile_nef_ktc.py --target kl730"

Supported targets:
    kl730 (default, KNEO Pi KL730) | kl720 | kl520

Outputs:
    /data/nef_out_<target>/models_<target_num>.nef
"""

import argparse
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

# ktc is pre-installed inside the kneron/toolchain Docker image
import ktc
import onnx


def preprocess_letterbox_rgb(img_path: Path, img_size: int = 640) -> np.ndarray:
    """Match YOLOv7 letterbox preprocessing (RGB, [0, 1], NCHW float32)."""
    img = Image.open(str(img_path)).convert("RGB")
    w, h = img.size
    r = min(img_size / h, img_size / w)
    new_w, new_h = int(round(w * r)), int(round(h * r))
    resized = img.resize((new_w, new_h), Image.BILINEAR)

    pad_w = (img_size - new_w) / 2.0
    pad_h = (img_size - new_h) / 2.0
    top = int(round(pad_h - 0.1))
    left = int(round(pad_w - 0.1))
    canvas = Image.new("RGB", (img_size, img_size), (114, 114, 114))
    canvas.paste(resized, (left, top))

    rgb = np.asarray(canvas, dtype=np.float32) / 255.0
    nchw = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...]  # [1, 3, 640, 640]
    return np.ascontiguousarray(nchw, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description="Compile YOLOv7-tiny ONNX to Kneron NEF via ktc")
    parser.add_argument("--onnx", type=Path, default=Path("/data/yolov7_tiny_parking_kneron.onnx"))
    parser.add_argument("--calib-dir", type=Path, default=Path("/data/calib_images"))
    parser.add_argument("--target", choices=["kl730", "kl720", "kl520"], default="kl730")
    parser.add_argument("--model-id", type=int, default=32769, help="Custom Kneron model ID (e.g. 32769)")
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--bitwidth", choices=[8, 16], type=int, default=8, help="Quantization bitwidth (8 or 16)")
    args = parser.parse_args()

    target_num = {"kl730": "730", "kl720": "720", "kl520": "520"}[args.target]
    suffix = "" if args.bitwidth == 8 else f"_int{args.bitwidth}"
    out_dir = args.onnx.parent / f"nef_out_{args.target}{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Optimizing ONNX for Kneron {args.target.upper()}...", flush=True)
    m = onnx.load(str(args.onnx))
    m_opt = ktc.onnx_optimizer.onnx2onnx_flow(m, eliminate_tail=False)
    opt_onnx_path = out_dir / f"opt_{args.onnx.name}"
    onnx.save(m_opt, str(opt_onnx_path))
    in_name = m_opt.graph.input[0].name
    print(f"      Optimized ONNX saved: {opt_onnx_path} (input={in_name})", flush=True)

    print(f"[2/4] Loading calibration images from {args.calib_dir}...", flush=True)
    calib_files = sorted(args.calib_dir.glob("*.jpg"))
    assert calib_files, f"No .jpg images found in {args.calib_dir}"
    calib_data = [preprocess_letterbox_rgb(p, args.img_size) for p in calib_files]
    print(f"      Loaded {len(calib_data)} calibration tensors of shape {calib_data[0].shape}", flush=True)

    print(f"[3/4] Running {args.bitwidth}-bit quantization analysis...", flush=True)
    km = ktc.ModelConfig(args.model_id, "0001", target_num, onnx_path=str(opt_onnx_path))
    eval_result = km.evaluate()
    print("      NPU Evaluation:", eval_result, flush=True)

    if args.bitwidth == 16:
        bie_path = km.analysis(
            {in_name: calib_data},
            output_dir=str(out_dir / "analysis"),
            threads=args.threads,
            datapath_bitwidth_mode="int16",
            weight_bitwidth_mode="int16",
        )
    else:
        bie_path = km.analysis(
            {in_name: calib_data},
            output_dir=str(out_dir / "analysis"),
            threads=args.threads,
        )
    print(f"      Generated BIE: {bie_path}", flush=True)

    print(f"[4/4] Compiling NEF for {args.target.upper()}...", flush=True)
    nef_path = ktc.compile([km], output_dir=str(out_dir / "compile"))
    final_nef = out_dir / f"models_{target_num}.nef"
    if Path(nef_path).resolve() != final_nef.resolve():
        shutil.copy2(nef_path, final_nef)
    print(f"\n✅ Compiled KNEO Pi NEF successfully: {final_nef} ({final_nef.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
