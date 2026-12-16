#!/Users/moder/Documents/NCU/IOT/.venv_yolo/bin/python
"""
Generate two publication-grade report figures:
  1) fig_occupancy_72h.png: 72-hour (12/14 ~ 12/16) multi-lot occupancy rate & free-stall time series
     using our fine-tuned YOLOv7-tiny (best.pt) + ground-plane ROI matching + TemporalSmoother.
  2) fig_kneo_pi_latency.png: Real KNEO Pi KL730 hardware profiling & optimization breakdown
     (Before vs After ARM/ISP optimization + FP32 vs KL730 INT8 accuracy parity).
"""
import json
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mpl_parking"))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

BASE = Path("/Users/moder/Documents/NCU/IOT")
sys.path.insert(0, str(BASE))
import parking_detector as pd

FIG_DIR = BASE / "report_figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
WEIGHTS = BASE / "runs_train/yolov7_tiny_parking_v1/weights/best.pt"
IMG_ROOT = BASE / "停車場"
ROI_DIR = BASE / "rois"

# Configure Traditional Chinese font on macOS
plt.rcParams["font.sans-serif"] = ["PingFang TC", "Heiti TC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

LOTS = [
    ("信州松本機場第二停車場", "信州松本機場第二停車場（103 格，UTC+9）", "#2563EB"),
    ("草津天狗山停車場一號", "草津天狗山停車場一號（14 格，UTC+9）", "#059669"),
    ("Lublin賣場停車場", "Lublin 賣場停車場（5 格，UTC+1）", "#D97706"),
]
DATES = ["2026-12-14", "2026-12-15", "2026-12-16"]


def parse_ts(path: Path) -> datetime:
    # Filename format: YYYYMMDD_HHMMSS.jpg (local Taiwan time UTC+8)
    s = path.stem[:15]
    return datetime.strptime(s, "%Y%m%d_%H%M%S")


def build_72h_timeseries():
    import torch
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"[72h] Loading fine-tuned YOLOv7-tiny on {device}...", flush=True)
    det = pd.Yolov7Detector(WEIGHTS, img_size=640, conf_thres=0.30, device=device)

    all_series = {}
    for lot_name, label, color in LOTS:
        spots = json.loads((ROI_DIR / f"{lot_name}.json").read_text(encoding="utf-8"))["spots"]
        total_spots = len(spots)
        imgs = []
        for d in DATES:
            d_dir = IMG_ROOT / lot_name / d
            if d_dir.is_dir():
                imgs.extend(sorted(d_dir.glob("*.jpg")))

        # Subsample to >= 9-min intervals for clean uniform 10-min timeline
        selected = []
        last_t = None
        for p in imgs:
            t = parse_ts(p)
            if last_t is None or (t - last_t).total_seconds() >= 540:
                selected.append((t, p))
                last_t = t

        print(f"  [{lot_name}] Running {len(selected)} frames across {DATES[0]}~{DATES[-1]}...", flush=True)
        smoother = pd.TemporalSmoother(confirm_frames=2)
        times, occ_counts, occ_pcts, veh_counts = [], [], [], []
        for t, p in selected:
            img_bgr = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img_bgr is None:
                continue
            h, w = img_bgr.shape[:2]
            vehs, _ = det.detect_vehicles(img_bgr)
            res = pd.match_vehicles_to_rois(spots, vehs, w, h)
            res = smoother.update(res)
            occ = sum(1 for r in res if r["occupied"])
            times.append(t)
            occ_counts.append(occ)
            occ_pcts.append(100.0 * occ / max(total_spots, 1))
            veh_counts.append(len(vehs))

        all_series[lot_name] = {
            "label": label,
            "color": color,
            "total_spots": total_spots,
            "frames": len(times),
            "times": [t.isoformat() for t in times],
            "occ_counts": occ_counts,
            "occ_pcts": [round(x, 1) for x in occ_pcts],
            "peak_occ": max(occ_counts) if occ_counts else 0,
            "peak_pct": round(max(occ_pcts), 1) if occ_pcts else 0.0,
            "peak_time": times[int(np.argmax(occ_counts))].strftime("%m/%d %H:%M") if occ_counts else "-",
            "avg_pct": round(float(np.mean(occ_pcts)), 1) if occ_pcts else 0.0,
            "_dt": times,
        }
        print(
            f"    -> {len(times)} frames | peak={all_series[lot_name]['peak_occ']}/{total_spots} "
            f"({all_series[lot_name]['peak_pct']}%) at {all_series[lot_name]['peak_time']}",
            flush=True,
        )

    # Save raw JSON summary
    json_out = {
        k: {kk: vv for kk, vv in v.items() if kk != "_dt"}
        for k, v in all_series.items()
    }
    (BASE / "demo/occupancy_72h_summary.json").write_text(
        json.dumps(json_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Plot 3-row publication-grade time series chart
    fig, axes = plt.subplots(3, 1, figsize=(11.5, 7.6), sharex=True, dpi=220)
    fig.patch.set_facecolor("white")

    # Shade 12/16 as "Out-of-Time Unseen Day (未見跨日實測)"
    unseen_start = datetime(2026, 12, 16, 0, 0, 0)
    unseen_end = datetime(2026, 12, 16, 20, 0, 0)

    for ax, (lot_name, label, color) in zip(axes, LOTS):
        s = all_series[lot_name]
        dts = s["_dt"]
        pcts = s["occ_pcts"]
        counts = s["occ_counts"]
        tot = s["total_spots"]

        ax.axvspan(unseen_start, unseen_end, color="#FEF3C7", alpha=0.55, zorder=0)
        ax.plot(dts, pcts, color=color, linewidth=1.8, zorder=3)
        ax.fill_between(dts, pcts, 0, color=color, alpha=0.16, zorder=2)

        # Annotate peak
        if counts:
            pi = int(np.argmax(counts))
            ax.scatter([dts[pi]], [pcts[pi]], color="#DC2626", s=38, zorder=5)
            ax.annotate(
                f"尖峰 {counts[pi]}/{tot} 格 ({pcts[pi]:.0f}%)\n{dts[pi].strftime('%m/%d %H:%M')}",
                xy=(dts[pi], pcts[pi]),
                xytext=(12, -10 if pcts[pi] > 65 else 10),
                textcoords="offset points",
                fontsize=8.5,
                fontweight="bold",
                color="#991B1B",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#FCA5A5", alpha=0.92),
            )

        ax.set_title(
            f"{label}  —  共分析 {s['frames']} 張（平均佔用率 {s['avg_pct']}%）",
            fontsize=10.5,
            fontweight="bold",
            loc="left",
            pad=5,
            color="#0F172A",
        )
        ax.set_ylabel("佔用率 (%)", fontsize=9.5, color="#334155")
        ax.set_ylim(-4, max(108, max(pcts, default=50) * 1.15) if max(pcts, default=0) > 45 else 55)
        ax.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].text(
        datetime(2026, 12, 16, 10, 0),
        axes[0].get_ylim()[1] * 0.86,
        "12/16 跨日未見資料\n(Out-of-Time Test)",
        ha="center",
        va="top",
        fontsize=8.5,
        fontweight="bold",
        color="#92400E",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFFBEB", ec="#F59E0B", alpha=0.9),
    )

    axes[-1].xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 6, 12, 18]))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m/%d\n%H:%M"))
    axes[-1].set_xlabel("收圖時間（台灣時間 UTC+8，每 10 分鐘自動取樣）", fontsize=10, labelpad=6, color="#1E293B")
    fig.suptitle(
        "三大跨國停車場連續 68 小時車位佔用率自動追蹤趨勢（2026/12/14 ～ 12/16）",
        fontsize=13,
        fontweight="bold",
        y=0.985,
        color="#0F172A",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_p = FIG_DIR / "fig_occupancy_72h.png"
    fig.savefig(out_p, dpi=220)
    plt.close(fig)
    print(f"✅ Saved {out_p}", flush=True)


def build_kneo_pi_latency_chart():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=220, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("white")

    # Left panel: Stacked horizontal bar of KNEO Pi KL730 before vs after optimization
    labels = [
        "初版部署\n(CPU data 封包\n+ 全網格 sigmoid)",
        "優化後部署\n(KL730 硬體 ISP\n+ Logit 預篩選)",
    ]
    pre = np.array([5.33, 8.04])
    pack = np.array([65.94, 4.69])
    npu = np.array([28.62, 30.47])
    post = np.array([94.37, 28.48])
    totals = pre + pack + npu + post
    fps = 1000.0 / totals

    y = np.arange(len(labels))
    h = 0.48
    p1 = ax1.barh(y, pre, height=h, color="#64748B", label="前處理 Letterbox (CPU)")
    p2 = ax1.barh(y, pack, left=pre, height=h, color="#F59E0B", label="輸入封包／格式轉檔")
    p3 = ax1.barh(y, npu, left=pre + pack, height=h, color="#2563EB", label="KL730 NPU 推論")
    p4 = ax1.barh(y, post, left=pre + pack + npu, height=h, color="#10B981", label="解碼＋ROI 判定 (CPU)")

    for i in range(len(labels)):
        ax1.text(
            totals[i] + 3.5, y[i],
            f"{totals[i]:.1f} ms\n({fps[i]:.2f} FPS)",
            va="center", ha="left", fontsize=9.5, fontweight="bold", color="#0F172A",
        )
        # Segment labels inside bars if wide enough
        segs = [(pre[i], 0), (pack[i], pre[i]), (npu[i], pre[i] + pack[i]), (post[i], pre[i] + pack[i] + npu[i])]
        for val, left in segs:
            if val >= 22:
                ax1.text(left + val / 2, y[i], f"{val:.1f}ms", va="center", ha="center", color="white", fontsize=8.5, fontweight="bold")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.5, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0, 245)
    ax1.set_xlabel("單幀端到端延遲（ms，越短越快）", fontsize=9.5)
    ax1.set_title("KNEO Pi (KL730) 板端推論瓶頸剖析與 2.7× 優化", fontsize=11, fontweight="bold", pad=10)
    ax1.legend(loc="lower right", fontsize=8.2, framealpha=0.95)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right panel: FP32 (Mac PyTorch) vs INT8 (KNEO Pi KL730) accuracy parity
    metrics = ["整體準確率\n(Accuracy)", "有車召回率\n(Recall)", "精確率\n(Precision)", "F1-Score"]
    fp32 = [95.23, 84.42, 76.36, 80.19]
    int8 = [95.00, 84.92, 74.78, 79.53]
    x = np.arange(len(metrics))
    w = 0.36
    b1 = ax2.bar(x - w / 2 - 0.02, fp32, width=w, color="#6366F1", label="Mac PyTorch (FP32)")
    b2 = ax2.bar(x + w / 2 + 0.02, int8, width=w, color="#0EA5E9", label="KNEO Pi KL730 (INT8)")

    for bars, dx in ((b1, -0.03), (b2, 0.03)):
        for bar in bars:
            v = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2 + dx, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics, fontsize=8.8)
    ax2.set_ylim(60, 104)
    ax2.set_ylabel("百分比 (%)", fontsize=9.5)
    ax2.set_title("FP32 vs KL730 INT8 量化精度無損驗證（1,739 車位）", fontsize=11, fontweight="bold", pad=10)
    ax2.legend(loc="lower right", fontsize=8.5, framealpha=0.95)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    out_p = FIG_DIR / "fig_kneo_pi_latency.png"
    fig.savefig(out_p, dpi=220)
    plt.close(fig)
    print(f"✅ Saved {out_p}", flush=True)


if __name__ == "__main__":
    build_kneo_pi_latency_chart()
    build_72h_timeseries()
