#!/usr/bin/env python3
"""
KNEO Pi (KL730 NPU) Multi-Lot Live Web Dashboard for Real-Time Parking Occupancy Detection.

Features:
- 3 switchable parking lots in fixed order:
    1. 波蘭 Lublin 賣場停車場 (5 stalls, WorldCam Live HLS + daytime backup video)
    2. 草津天狗山停車場一號 (14 stalls, YouTube Live via tw.live + daytime backup video)
    3. 信州松本機場第二停車場 (103 stalls, YouTube Live via tw.live + daytime backup video)
- Top-first layout: Real-time occupancy KPIs & lot switcher at the very top,
  large full-width live video in the center, compact KL730 NPU telemetry & controls at the bottom.
- Toggleable vehicle detection blue boxes + ground-plane anchor dots (OFF by default for clean ROI view).
- 1-click LIVE <-> Local Daytime Backup Video toggle per lot (both run real KL730 NPU inference!).
- 100% offline-friendly UI (zero external CDNs).
"""

from __future__ import annotations

import argparse
import base64
import http.server
import json
import re
import shutil
import signal
import socketserver
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from kneo_pi_inference import (  # noqa: E402
    DEFAULT_ANCHORS_PX,
    DEFAULT_META,
    DEFAULT_STRIDES,
    KneronPlusBackend,
    TemporalSmoother,
    decode_yolov7_raw_outputs,
    letterbox_bgr,
    match_vehicles_to_rois,
)

DEFAULT_NEF = SCRIPT_DIR / "nef_out_kl730" / "models_730.nef"
DEFAULT_ROI_DIR = SCRIPT_DIR.parent / "rois"

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "zh-TW,zh;q=0.9,en;q=0.8",
}

# Fixed display order requested by user: Poland -> Kusatsu Tenguyama -> Shinshu Matsumoto
LOT_CONFIGS = [
    {
        "key": "lublin",
        "label": "波蘭 Lublin 賣場",
        "full_name": "波蘭 Lublin 賣場停車場",
        "timezone": "UTC+1",
        "live_url": "https://worldcam.live/pl/webcam/lublin",
        "fallback_yt_id": None,
        "roi_file": "Lublin賣場停車場.json",
        "backup_file": "lublin_daytime_backup.mp4",
    },
    {
        "key": "tenguyama",
        "label": "草津天狗山",
        "full_name": "草津天狗山停車場一號",
        "timezone": "UTC+9",
        "live_url": "https://tw.live/cam/?id=tenguyamaparking1",
        "fallback_yt_id": "VnRb8aFDK2M",
        "roi_file": "草津天狗山停車場一號.json",
        "backup_file": "tenguyama_daytime_backup.mp4",
    },
    {
        "key": "matsumoto",
        "label": "信州松本機場",
        "full_name": "信州松本機場第二停車場",
        "timezone": "UTC+9",
        "live_url": "https://tw.live/cam/?id=matsumotoairportparking",
        "fallback_yt_id": "0J6BZnQs9iY",
        "roi_file": "信州松本機場第二停車場.json",
        "backup_file": "matsumoto_daytime_backup.mp4",
    },
]


def find_yt_dlp() -> list[str]:
    for cand in (SCRIPT_DIR.parent / "yt-dlp", SCRIPT_DIR / "yt-dlp"):
        if cand.is_file():
            return [sys.executable, str(cand)]
    sys_bin = shutil.which("yt-dlp")
    if sys_bin:
        return [sys_bin]
    raise RuntimeError("yt-dlp not found! Place yt-dlp in ~/parking_ai/yt-dlp or install it.")


def resolve_live_stream(lot: dict) -> tuple[str, dict[str, str], str]:
    """
    Resolve a parking lot's live page URL into (media_url, extra_headers, source_desc).
    Supports worldcam.live (base64 HLS) and tw.live / YouTube Live (via yt-dlp).
    """
    url = lot["live_url"]
    host = urllib.parse.urlparse(url).netloc.lower()

    # 1. WorldCam Live (Poland Lublin)
    if "worldcam.live" in host:
        req = urllib.request.Request(url, headers=HTTP_HEADERS)
        with urllib.request.urlopen(req, timeout=15) as resp:
            html = resp.read().decode("utf-8", errors="replace")
        m = re.search(r"playerSettings\s*=\s*(\{.*?\});", html)
        if not m:
            raise RuntimeError(f"Could not find playerSettings on {url}")
        ps = json.loads(m.group(1))
        b64 = ps.get("source", "")
        if not b64:
            raise RuntimeError(f"Empty source in worldcam playerSettings: {url}")
        pad = "=" * ((4 - len(b64) % 4) % 4)
        hls_url = base64.b64decode(b64 + pad).decode("utf-8").strip()
        return hls_url, {"Referer": "https://worldcam.live/"}, url

    # 2. tw.live -> YouTube Live
    yt_url = url
    fallback_yt_id = lot.get("fallback_yt_id")
    if "tw.live" in host:
        try:
            req = urllib.request.Request(url, headers=HTTP_HEADERS)
            with urllib.request.urlopen(req, timeout=12) as resp:
                html = resp.read().decode("utf-8", errors="replace")
            ym = re.search(r"youtube(?:-nocookie)?\.com/embed/([A-Za-z0-9_-]{11})", html)
            if ym:
                yt_url = f"https://www.youtube.com/watch?v={ym.group(1)}"
            else:
                m3u8_m = re.search(r'(https?://[^"\'\s<>]+\.m3u8[^"\'\s<>]*)', html)
                if m3u8_m:
                    return m3u8_m.group(1).replace("&amp;", "&"), {}, url
                if fallback_yt_id:
                    yt_url = f"https://www.youtube.com/watch?v={fallback_yt_id}"
        except Exception as exc:
            print(f"[LiveResolver] tw.live fetch error ({exc}); using fallback YT ID {fallback_yt_id}")
            if fallback_yt_id:
                yt_url = f"https://www.youtube.com/watch?v={fallback_yt_id}"
            else:
                raise

    yt_cmd = find_yt_dlp()
    attempts = [
        yt_cmd + ["--no-warnings", "-f", "95/94/93/best[height<=720]/bestvideo[height<=720]/best", "-g", yt_url],
        yt_cmd + ["--no-warnings", "--extractor-args", "youtube:player_client=android,web", "-f", "best[height<=720]/best", "-g", yt_url],
        yt_cmd + ["--no-warnings", "-g", yt_url],
    ]
    last_err = ""
    for cmd in attempts:
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if res.returncode == 0 and res.stdout.strip():
                media_url = res.stdout.strip().splitlines()[0].strip()
                return media_url, {}, yt_url
            last_err = res.stderr.strip()[:300]
        except Exception as exc:
            last_err = str(exc)
    raise RuntimeError(f"yt-dlp failed for {yt_url}: {last_err}")


class MultiLotFrameGrabber:
    """
    Background ffmpeg worker that grabs the newest 720p BGR frame for the active lot & mode.
    Every frame is tagged with (lot_key, active_mode) so ROI overlays never mismatch across switches.
    """

    def __init__(
        self,
        lots_by_key: dict[str, dict],
        initial_lot: str = "matsumoto",
        initial_mode: str = "live",
        width: int = 1280,
        height: int = 720,
        target_fps: float = 8.0,
    ):
        self.lots_by_key = lots_by_key
        self.width = width
        self.height = height
        self.target_fps = target_fps
        self.frame_bytes = width * height * 3

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._proc_lock = threading.Lock()

        self.requested_lot = initial_lot
        self.requested_mode = initial_mode
        self.active_lot = initial_lot
        self.active_mode = initial_mode
        self.status_msg = "初始化串流中..."
        self.last_error = ""
        self.latest_frame: np.ndarray | None = None
        self.latest_frame_lot = initial_lot
        self.latest_frame_mode = initial_mode
        self.latest_frame_id = 0
        self._generation = 0

        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="MultiLotGrabber")
        self._thread.start()

    def switch(self, lot_key: str | None = None, mode: str | None = None) -> None:
        with self._lock:
            if lot_key is not None and lot_key in self.lots_by_key:
                self.requested_lot = lot_key
            if mode is not None and mode in ("live", "backup"):
                self.requested_mode = mode
            self._generation += 1
            lot_name = self.lots_by_key[self.requested_lot]["label"]
            mode_txt = "LIVE 即時直播" if self.requested_mode == "live" else "白天備援實景"
            self.status_msg = f"正在切換至 {lot_name}（{mode_txt}）..."
        self._kill_proc()

    def get_latest(self) -> tuple[np.ndarray | None, int, str, str]:
        with self._lock:
            if self.latest_frame is None:
                return None, self.latest_frame_id, self.latest_frame_lot, self.latest_frame_mode
            return self.latest_frame.copy(), self.latest_frame_id, self.latest_frame_lot, self.latest_frame_mode

    def get_state(self) -> dict:
        with self._lock:
            lot = self.lots_by_key[self.requested_lot]
            return {
                "requested_lot": self.requested_lot,
                "active_lot": self.active_lot,
                "requested_mode": self.requested_mode,
                "active_mode": self.active_mode,
                "status_msg": self.status_msg,
                "last_error": self.last_error,
                "has_backup": bool(lot["backup_path"] and lot["backup_path"].is_file()),
            }

    def stop(self) -> None:
        self._stop_event.set()
        self._kill_proc()

    def _kill_proc(self) -> None:
        with self._proc_lock:
            p = self._proc
            self._proc = None
        if p is not None:
            try:
                p.terminate()
                p.wait(timeout=2)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass

    def _start_ffmpeg(self, lot_key: str, mode: str) -> subprocess.Popen | None:
        ffmpeg = shutil.which("ffmpeg") or "/usr/bin/ffmpeg"
        lot = self.lots_by_key[lot_key]

        if mode == "live":
            with self._lock:
                self.status_msg = f"解析 {lot['label']} 即時串流中..."
            try:
                media_url, extra_headers, _ = resolve_live_stream(lot)
                with self._lock:
                    self.active_lot = lot_key
                    self.active_mode = "live"
                    self.last_error = ""
                    self.status_msg = f"{lot['label']} LIVE 連線中..."
                cmd = [
                    ffmpeg,
                    "-loglevel", "error",
                    "-fflags", "nobuffer",
                    "-flags", "low_delay",
                    "-analyzeduration", "1000000",
                    "-probesize", "1000000",
                    "-live_start_index", "-1",
                    "-rw_timeout", "30000000",
                    "-reconnect", "1",
                    "-reconnect_streamed", "1",
                    "-reconnect_delay_max", "3",
                ]
                hdr_lines = [f"User-Agent: {HTTP_HEADERS['User-Agent']}"]
                for k, v in extra_headers.items():
                    hdr_lines.append(f"{k}: {v}")
                cmd += [
                    "-headers", "\r\n".join(hdr_lines) + "\r\n",
                    "-i", media_url,
                    "-vf", f"scale={self.width}:{self.height},fps={self.target_fps}",
                    "-f", "rawvideo",
                    "-pix_fmt", "bgr24",
                    "pipe:1",
                ]
            except Exception as exc:
                print(f"[Grabber] Live resolve failed for {lot_key}: {exc}")
                with self._lock:
                    self.last_error = str(exc)
                return None
        else:
            bp: Path | None = lot.get("backup_path")
            if not bp or not bp.is_file():
                with self._lock:
                    self.last_error = f"Backup video missing: {bp}"
                    self.status_msg = f"{lot['label']} 找不到備援影片"
                return None
            with self._lock:
                self.active_lot = lot_key
                self.active_mode = "backup"
                self.last_error = ""
                self.status_msg = f"{lot['label']} 備援白天實景（KL730 NPU 即時推論）"
            cmd = [
                ffmpeg,
                "-loglevel", "error",
                "-re",
                "-stream_loop", "-1",
                "-i", str(bp),
                "-vf", f"scale={self.width}:{self.height}",
                "-f", "rawvideo",
                "-pix_fmt", "bgr24",
                "pipe:1",
            ]

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=self.frame_bytes * 2,
        )
        with self._proc_lock:
            self._proc = proc
        return proc

    def _run_loop(self) -> None:
        fail_streak = 0
        while not self._stop_event.is_set():
            with self._lock:
                lot_key = self.requested_lot
                mode = self.requested_mode
                gen = self._generation

            proc = self._start_ffmpeg(lot_key, mode)
            if proc is None:
                if mode == "live":
                    fail_streak += 1
                    lot = self.lots_by_key[lot_key]
                    if fail_streak >= 2 and lot["backup_path"] and lot["backup_path"].is_file():
                        print(f"[Grabber] {lot_key} live failed twice, auto-falling back to backup video.")
                        with self._lock:
                            if self._generation == gen:
                                self.requested_mode = "backup"
                                self.status_msg = f"{lot['label']} 直播異常，已自動切換白天備援實景"
                        fail_streak = 0
                        continue
                time.sleep(1.5)
                continue

            got_any = False
            lot = self.lots_by_key[lot_key]
            try:
                assert proc.stdout is not None
                while not self._stop_event.is_set():
                    raw = proc.stdout.read(self.frame_bytes)
                    if len(raw) != self.frame_bytes:
                        break
                    frame = np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width, 3))
                    got_any = True
                    fail_streak = 0
                    with self._lock:
                        if self._generation != gen:
                            break
                        self.latest_frame = frame
                        self.latest_frame_lot = lot_key
                        self.latest_frame_mode = mode
                        self.latest_frame_id += 1
                        if mode == "live":
                            self.status_msg = f"LIVE 即時連線中（{lot['full_name']}）"
                        else:
                            self.status_msg = f"備援白天實景（{lot['full_name']}｜KL730 NPU 即時推論）"
            except Exception as exc:
                print(f"[Grabber] Stream read exception: {exc}")
            finally:
                self._kill_proc()

            if self._stop_event.is_set():
                break

            with self._lock:
                same_gen = (self._generation == gen)
                still_live = (self.requested_mode == "live")
            if same_gen and still_live and not got_any:
                fail_streak += 1
                if fail_streak >= 2 and lot["backup_path"] and lot["backup_path"].is_file():
                    with self._lock:
                        self.requested_mode = "backup"
                        self.status_msg = f"{lot['label']} 串流中斷，已自動切換白天備援實景"
                    fail_streak = 0
                else:
                    time.sleep(1.5)


def draw_live_frame(
    img_bgr: np.ndarray,
    spot_results: list[dict],
    vehicles: list[dict],
    npu_ms: float,
    e2e_ms: float,
    mode: str,
    lot_key: str,
    show_boxes: bool = False,
) -> np.ndarray:
    """Crisp real-time OpenCV overlay. Blue vehicle boxes + anchors are toggleable (OFF by default)."""
    overlay = img_bgr.copy()
    for sr in spot_results:
        pts = np.array(sr["poly"], dtype=np.int32).reshape((-1, 1, 2))
        col = (45, 55, 240) if sr["occupied"] else (55, 210, 75)
        cv2.fillPoly(overlay, [pts], col)
    vis = cv2.addWeighted(overlay, 0.28, img_bgr, 0.72, 0)

    small_lot = len(spot_results) <= 30
    thick = 2 if small_lot else 1
    for sr in spot_results:
        pts = np.array(sr["poly"], dtype=np.int32).reshape((-1, 1, 2))
        col = (70, 80, 255) if sr["occupied"] else (85, 245, 110)
        cv2.polylines(vis, [pts], True, col, thick, cv2.LINE_AA)
        if small_lot:
            cx = int(round(np.mean(pts[:, 0, 0])))
            cy = int(round(np.mean(pts[:, 0, 1])))
            cv2.putText(
                vis, sr["id"], (cx - 18, cy + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (15, 20, 28), 3, cv2.LINE_AA
            )
            cv2.putText(
                vis, sr["id"], (cx - 18, cy + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA
            )

    if show_boxes:
        for v in vehicles:
            x1, y1, x2, y2 = [int(round(c)) for c in v["bbox"]]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 215, 50), 2)
            ax, ay = int(round(0.5 * (x1 + x2))), int(round(y1 + 0.78 * (y2 - y1)))
            cv2.circle(vis, (ax, ay), 4, (0, 235, 255), -1)

    total = len(spot_results)
    occ = sum(1 for s in spot_results if s["occupied"])
    free = total - occ
    tag = "LIVE" if mode == "live" else "BACKUP-NPU"
    box_tag = "BOX:ON" if show_boxes else "ROI-ONLY"
    hud = (
        f"[{tag} | {lot_key.upper()} | {box_tag}] KL730 INT8  "
        f"FREE {free}/{total}  |  OCC {occ}  |  NPU {npu_ms:.1f}ms  |  E2E {e2e_ms:.1f}ms ({1000.0/max(e2e_ms,0.1):.1f} FPS)"
    )
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 34), (10, 15, 24), -1)
    dot_col = (60, 220, 100) if mode == "live" else (50, 185, 255)
    cv2.circle(vis, (16, 17), 6, dot_col, -1)
    cv2.putText(vis, hud, (30, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 246, 252), 2, cv2.LINE_AA)
    return vis


class LiveInferenceEngine:
    """Runs continuous KL730 NPU inference on the newest grabbed frame from any selected lot."""

    def __init__(
        self,
        backend: KneronPlusBackend,
        grabber: MultiLotFrameGrabber,
        lots_by_key: dict[str, dict],
        img_size: int = 640,
        strides: list[int] = DEFAULT_STRIDES,
        anchors_px: list[list[list[float]]] = DEFAULT_ANCHORS_PX,
        nc: int = 1,
        conf: float = 0.30,
        iou: float = 0.45,
        confirm_frames: int = 2,
        jpeg_quality: int = 82,
        show_boxes: bool = False,
    ):
        self.backend = backend
        self.grabber = grabber
        self.lots_by_key = lots_by_key
        self.img_size = img_size
        self.strides = strides
        self.anchors_px = anchors_px
        self.nc = nc
        self.conf = conf
        self.iou = iou
        self.confirm_frames = confirm_frames
        self.jpeg_quality = jpeg_quality
        self.show_boxes = show_boxes

        self.smoother = TemporalSmoother(confirm_frames)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop_event = threading.Event()

        self.latest_jpeg: bytes | None = None
        self.latest_seq = 0
        init_lot = lots_by_key[grabber.requested_lot]
        self.telemetry: dict = {
            "lot_key": init_lot["key"],
            "lot_label": init_lot["label"],
            "lot_name": init_lot["full_name"],
            "total_spots": len(init_lot["spots"]),
            "free_spots": len(init_lot["spots"]),
            "occupied_spots": 0,
            "occupancy_pct": 0.0,
            "vehicles_detected": 0,
            "npu_ms": 0.0,
            "e2e_ms": 0.0,
            "npu_fps": 0.0,
            "e2e_fps": 0.0,
            "stream_fps": 0.0,
            "conf": self.conf,
            "show_boxes": self.show_boxes,
            "kp_mode": backend.kp_mode,
            "frames_processed": 0,
            "updated_at": "",
        }
        self._last_lot_mode = None
        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="KL730Engine")
        self._thread.start()

    def set_options(self, conf: float | None = None, show_boxes: bool | None = None) -> None:
        with self._lock:
            if conf is not None:
                self.conf = max(0.10, min(0.85, float(conf)))
            if show_boxes is not None:
                self.show_boxes = bool(show_boxes)

    def get_telemetry(self) -> dict:
        with self._lock:
            data = dict(self.telemetry)
            data["conf"] = round(self.conf, 2)
            data["show_boxes"] = self.show_boxes
        data.update(self.grabber.get_state())
        data["lots"] = [
            {
                "key": cfg["key"],
                "label": cfg["label"],
                "full_name": cfg["full_name"],
                "spots": len(self.lots_by_key[cfg["key"]]["spots"]),
                "timezone": cfg["timezone"],
            }
            for cfg in LOT_CONFIGS
        ]
        return data

    def get_latest_jpeg(self, last_seq: int = -1, timeout: float = 2.0) -> tuple[bytes | None, int]:
        with self._cond:
            if self.latest_seq == last_seq:
                self._cond.wait(timeout=timeout)
            return self.latest_jpeg, self.latest_seq

    def stop(self) -> None:
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()

    def _run_loop(self) -> None:
        last_frame_id = -1
        fps_ts = []
        frames_processed = 0

        while not self._stop_event.is_set():
            frame, fid, lot_key, mode = self.grabber.get_latest()
            if frame is None or fid == last_frame_id:
                time.sleep(0.015)
                continue
            last_frame_id = fid

            if (lot_key, mode) != self._last_lot_mode:
                self.smoother = TemporalSmoother(self.confirm_frames)
                self._last_lot_mode = (lot_key, mode)
                fps_ts.clear()

            lot = self.lots_by_key[lot_key]
            spots = lot["spots"]

            with self._lock:
                conf = self.conf
                show_boxes = self.show_boxes

            h, w = frame.shape[:2]
            t0 = time.perf_counter()
            padded, ratio, pad = letterbox_bgr(frame, self.img_size)
            pre_ms = (time.perf_counter() - t0) * 1000.0

            raw_outs, pack_ms, npu_ms = self.backend.infer_raw(padded)

            t_post = time.perf_counter()
            vehs = decode_yolov7_raw_outputs(
                raw_outs,
                self.strides,
                self.anchors_px,
                (h, w),
                ratio,
                pad,
                nc=self.nc,
                conf_thres=conf,
                iou_thres=self.iou,
            )
            res = match_vehicles_to_rois(spots, vehs, w, h)
            res = self.smoother.update(res)
            post_ms = (time.perf_counter() - t_post) * 1000.0
            e2e_ms = pre_ms + pack_ms + npu_ms + post_ms

            vis = draw_live_frame(frame, res, vehs, npu_ms, e2e_ms, mode, lot_key, show_boxes=show_boxes)
            ok, enc = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
            if not ok:
                continue
            jpg = enc.tobytes()

            now = time.time()
            fps_ts.append(now)
            fps_ts = [t for t in fps_ts if now - t <= 3.0]
            stream_fps = (len(fps_ts) - 1) / max(fps_ts[-1] - fps_ts[0], 0.1) if len(fps_ts) >= 2 else 0.0

            frames_processed += 1
            total = len(res)
            occ = sum(1 for s in res if s["occupied"])
            free = total - occ

            with self._cond:
                self.latest_jpeg = jpg
                self.latest_seq += 1
                self.telemetry = {
                    "lot_key": lot_key,
                    "lot_label": lot["label"],
                    "lot_name": lot["full_name"],
                    "total_spots": total,
                    "free_spots": free,
                    "occupied_spots": occ,
                    "occupancy_pct": round(100.0 * occ / max(total, 1), 1),
                    "vehicles_detected": len(vehs),
                    "pre_ms": round(pre_ms, 1),
                    "pack_ms": round(pack_ms, 1),
                    "npu_ms": round(npu_ms, 1),
                    "post_ms": round(post_ms, 1),
                    "e2e_ms": round(e2e_ms, 1),
                    "npu_fps": round(1000.0 / max(npu_ms, 0.1), 1),
                    "e2e_fps": round(1000.0 / max(e2e_ms, 0.1), 1),
                    "stream_fps": round(stream_fps, 1),
                    "conf": round(conf, 2),
                    "show_boxes": show_boxes,
                    "kp_mode": self.backend.kp_mode,
                    "frames_processed": frames_processed,
                    "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                }
                self._cond.notify_all()


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>KNEO Pi KL730 AI 智慧停車場即時辨識看板</title>
<style>
  :root {
    --bg: #080f1d;
    --card: #111b2e;
    --card2: #0d1526;
    --border: #233350;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --green: #22c55e;
    --red: #ef4444;
    --blue: #38bdf8;
    --amber: #f59e0b;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "PingFang TC", "Microsoft JhengHei", sans-serif;
    min-height: 100vh;
    padding: 12px 18px 16px;
  }
  .wrap { max-width: 1460px; margin: 0 auto; display: flex; flex-direction: column; gap: 10px; }

  /* === TOP SECTION: REAL-TIME OCCUPANCY KPIs + LOT SWITCHER === */
  .top-panel {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 12px 16px;
    display: flex;
    flex-direction: column;
    gap: 10px;
    box-shadow: 0 6px 24px rgba(0,0,0,0.35);
  }
  .stats-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }
  .lot-heading {
    display: flex; flex-direction: column; gap: 2px; min-width: 240px;
  }
  .lot-heading .eyebrow {
    font-size: 11px; color: var(--blue); font-weight: 700; letter-spacing: 0.6px; text-transform: uppercase;
  }
  .lot-heading h1 { font-size: 22px; font-weight: 800; line-height: 1.2; }
  .kpi-strip {
    display: flex; flex-wrap: wrap; align-items: stretch; gap: 10px; flex: 1; justify-content: center;
  }
  .kpi-box {
    background: var(--card2);
    border: 1px solid #1f2f4d;
    border-radius: 12px;
    padding: 8px 18px;
    min-width: 122px;
    text-align: center;
    display: flex; flex-direction: column; justify-content: center;
  }
  .kpi-box .lbl { font-size: 12px; color: var(--muted); font-weight: 600; }
  .kpi-box .num { font-size: 32px; font-weight: 800; line-height: 1.1; margin-top: 2px; font-variant-numeric: tabular-nums; }
  .kpi-box.free { border-color: rgba(34,197,94,0.45); background: rgba(20,83,45,0.22); }
  .kpi-box.free .num { color: var(--green); }
  .kpi-box.occ { border-color: rgba(239,68,68,0.45); background: rgba(127,29,29,0.22); }
  .kpi-box.occ .num { color: var(--red); }
  .kpi-box.total .num { color: #e2e8f0; }
  .kpi-box.rate { min-width: 185px; text-align: left; }
  .rate-top { display: flex; justify-content: space-between; align-items: baseline; }
  .rate-top .num { font-size: 24px; color: var(--amber); margin-top: 0; }
  .bar-bg { height: 9px; background: #070d18; border-radius: 999px; overflow: hidden; margin-top: 6px; border: 1px solid #1e2d47; }
  .bar-fill { height: 100%; width: 0%; background: linear-gradient(90deg, #22c55e, #f59e0b, #ef4444); transition: width 0.35s ease; }

  .nav-row {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px; padding-top: 8px; border-top: 1px solid #1c2a44;
  }
  .lot-tabs { display: flex; flex-wrap: wrap; gap: 8px; }
  .lot-tab {
    padding: 8px 16px; border-radius: 10px; border: 1px solid var(--border);
    background: var(--card2); color: #cbd5e1; font-size: 14px; font-weight: 700;
    cursor: pointer; transition: all 0.15s ease; display: inline-flex; align-items: center; gap: 7px;
  }
  .lot-tab:hover { background: #1a2944; border-color: #3b5582; color: #fff; }
  .lot-tab.active {
    background: linear-gradient(135deg, #1d4ed8, #0284c7);
    border-color: #60a5fa; color: #ffffff;
    box-shadow: 0 0 14px rgba(56,189,248,0.3);
  }
  .lot-tab .cnt {
    font-size: 12px; padding: 1px 7px; border-radius: 999px; background: rgba(255,255,255,0.14);
  }
  .status-pill {
    display: inline-flex; align-items: center; gap: 8px;
    padding: 6px 14px; border-radius: 999px; font-size: 13px; font-weight: 600;
    background: var(--card2); border: 1px solid var(--border);
  }
  .dot { width: 10px; height: 10px; border-radius: 50%; background: var(--green); box-shadow: 0 0 8px var(--green); }
  .dot.backup { background: var(--blue); box-shadow: 0 0 8px var(--blue); }

  /* === CENTER SECTION: FULL-WIDTH HERO LIVE VIDEO === */
  .video-card {
    background: #04070e;
    border: 1px solid var(--border);
    border-radius: 14px;
    overflow: hidden;
    box-shadow: 0 12px 32px rgba(0,0,0,0.45);
  }
  .video-card img {
    width: 100%;
    max-height: 67vh;
    display: block;
    object-fit: contain;
    background: #03060c;
    margin: 0 auto;
  }

  /* === BOTTOM SECTION: COMPACT KL730 TELEMETRY + CONTROLS === */
  .bottom-bar {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 10px 16px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }
  .metrics-inline {
    display: flex; flex-wrap: wrap; align-items: center; gap: 14px; font-size: 13px;
  }
  .m-chip {
    display: inline-flex; align-items: center; gap: 6px;
    background: var(--card2); border: 1px solid #1e2e4a; border-radius: 8px; padding: 5px 10px;
  }
  .m-chip .k { color: var(--muted); }
  .m-chip .v { font-weight: 700; color: #f8fafc; font-variant-numeric: tabular-nums; }
  .m-chip .v.hl { color: var(--blue); }

  .controls-inline {
    display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
  }
  .ctrl-btn {
    padding: 7px 13px; border-radius: 9px; border: 1px solid var(--border);
    background: var(--card2); color: var(--text); font-size: 13px; font-weight: 600;
    cursor: pointer; transition: all 0.15s ease;
  }
  .ctrl-btn:hover { background: #1c2c49; }
  .ctrl-btn.live-on { background: #14532d; border-color: #22c55e; color: #dcfce7; }
  .ctrl-btn.backup-on { background: #0c4a6e; border-color: #38bdf8; color: #e0f2fe; }
  .ctrl-btn.box-on { background: #713f12; border-color: #f59e0b; color: #fef3c7; }

  .conf-wrap {
    display: inline-flex; align-items: center; gap: 6px; font-size: 12px; color: var(--muted);
    background: var(--card2); border: 1px solid #1e2e4a; border-radius: 9px; padding: 5px 10px;
  }
  .conf-wrap input { width: 80px; }
  .legend-inline {
    display: flex; flex-wrap: wrap; gap: 12px; font-size: 12px; color: var(--muted); width: 100%;
    padding-top: 6px; border-top: 1px dashed #1d2b45; align-items: center;
  }
  .lg-sq { display: inline-block; width: 10px; height: 10px; border-radius: 2px; vertical-align: -1px; margin-right: 4px; }
</style>
</head>
<body>
<div class="wrap">

  <!-- TOP: REAL-TIME OCCUPANCY STATS + LOT SWITCHER -->
  <section class="top-panel">
    <div class="stats-row">
      <div class="lot-heading">
        <div class="eyebrow">KNEO Pi · KL730 NPU INT8 即時辨識系統</div>
        <h1 id="lot-title">信州松本機場第二停車場</h1>
      </div>

      <div class="kpi-strip">
        <div class="kpi-box free">
          <div class="lbl">目前空位</div>
          <div class="num" id="free-val">--</div>
        </div>
        <div class="kpi-box occ">
          <div class="lbl">已停車位</div>
          <div class="num" id="occ-val">--</div>
        </div>
        <div class="kpi-box total">
          <div class="lbl">總車格數</div>
          <div class="num" id="total-val">--</div>
        </div>
        <div class="kpi-box rate">
          <div class="rate-top">
            <span class="lbl">場地使用率</span>
            <span class="num" id="pct-val">0.0%</span>
          </div>
          <div class="bar-bg"><div class="bar-fill" id="pct-bar"></div></div>
        </div>
      </div>
    </div>

    <div class="nav-row">
      <div class="lot-tabs" id="lot-tabs">
        <button class="lot-tab" data-lot="lublin" onclick="selectLot('lublin')">波蘭 Lublin 賣場 <span class="cnt">5 格</span></button>
        <button class="lot-tab" data-lot="tenguyama" onclick="selectLot('tenguyama')">草津天狗山 <span class="cnt">14 格</span></button>
        <button class="lot-tab" data-lot="matsumoto" onclick="selectLot('matsumoto')">信州松本機場 <span class="cnt">103 格</span></button>
      </div>
      <div class="status-pill">
        <span class="dot" id="status-dot"></span>
        <span id="status-text">連線中...</span>
      </div>
    </div>
  </section>

  <!-- CENTER: LARGE LIVE VIDEO -->
  <section class="video-card">
    <img id="stream-img" src="/stream.mjpg" alt="KNEO Pi Live Stream">
  </section>

  <!-- BOTTOM: COMPACT KL730 TELEMETRY & CONTROLS -->
  <section class="bottom-bar">
    <div class="metrics-inline">
      <div class="m-chip"><span class="k">KL730 NPU</span><span class="v hl" id="npu-ms">-- ms</span></div>
      <div class="m-chip"><span class="k">端到端推論</span><span class="v hl" id="e2e-ms">-- ms</span></div>
      <div class="m-chip"><span class="k">畫面更新</span><span class="v" id="stream-fps">-- FPS</span></div>
      <div class="m-chip"><span class="k">偵測車輛</span><span class="v" id="veh-cnt">-- 台</span></div>
    </div>

    <div class="controls-inline">
      <button class="ctrl-btn" id="btn-live" onclick="switchMode('live')">📡 LIVE 即時直播</button>
      <button class="ctrl-btn" id="btn-backup" onclick="switchMode('backup')">🎬 白天實景備援 (NPU)</button>
      <button class="ctrl-btn" id="btn-boxes" onclick="toggleBoxes()">🔍 偵測藍框＋錨點：關</button>
      <div class="conf-wrap">
        <span>Conf</span>
        <input type="range" id="conf-slider" min="0.15" max="0.65" step="0.05" value="0.30" oninput="onConfInput(this.value)" onchange="applyConf(this.value)">
        <strong id="conf-label" style="color:#f8fafc">0.30</strong>
      </div>
    </div>

    <div class="legend-inline">
      <span><span class="lg-sq" style="background:#37d24b"></span>綠色：空位 ROI</span>
      <span><span class="lg-sq" style="background:#f0372d"></span>紅色：已佔用 ROI</span>
      <span><span class="lg-sq" style="background:#32d7ff"></span>淺藍框＋黃點（選開）：YOLOv7-tiny 偵測車輛與車底接地錨點</span>
      <span style="margin-left:auto" id="updated-at">更新時間：--</span>
    </div>
  </section>

</div>

<script>
let currentShowBoxes = false;

async function selectLot(lotKey) {
  await fetch('/api/switch', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({lot: lotKey})
  });
  pollStatus();
}

async function switchMode(mode) {
  await fetch('/api/switch', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({mode})
  });
  pollStatus();
}

async function toggleBoxes() {
  currentShowBoxes = !currentShowBoxes;
  await fetch('/api/options', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({show_boxes: currentShowBoxes})
  });
  pollStatus();
}

function onConfInput(v) {
  document.getElementById('conf-label').textContent = parseFloat(v).toFixed(2);
}

async function applyConf(v) {
  await fetch('/api/options', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({conf: parseFloat(v)})
  });
}

async function pollStatus() {
  try {
    const r = await fetch('/api/status', {cache: 'no-store'});
    const d = await r.json();
    document.getElementById('lot-title').textContent = d.lot_name;
    document.getElementById('free-val').textContent = d.free_spots;
    document.getElementById('occ-val').textContent = d.occupied_spots;
    document.getElementById('total-val').textContent = d.total_spots;
    document.getElementById('pct-val').textContent = `${d.occupancy_pct}%`;
    document.getElementById('pct-bar').style.width = `${Math.min(100, d.occupancy_pct)}%`;

    document.getElementById('npu-ms').textContent = `${d.npu_ms} ms (${d.npu_fps} FPS)`;
    document.getElementById('e2e-ms').textContent = `${d.e2e_ms} ms (${d.e2e_fps} FPS)`;
    document.getElementById('stream-fps').textContent = `${d.stream_fps} FPS`;
    document.getElementById('veh-cnt').textContent = `${d.vehicles_detected} 台`;
    document.getElementById('status-text').textContent = d.status_msg;
    document.getElementById('updated-at').textContent = `模型：models_730.nef (6.75 MB)｜累計幀數：${d.frames_processed}｜更新：${d.updated_at || '--'}`;

    document.querySelectorAll('.lot-tab').forEach(btn => {
      btn.classList.toggle('active', btn.dataset.lot === d.requested_lot);
    });

    const dot = document.getElementById('status-dot');
    const bLive = document.getElementById('btn-live');
    const bBack = document.getElementById('btn-backup');
    if (d.active_mode === 'live') {
      dot.className = 'dot';
      bLive.className = 'ctrl-btn live-on';
      bBack.className = 'ctrl-btn';
    } else {
      dot.className = 'dot backup';
      bLive.className = 'ctrl-btn';
      bBack.className = 'ctrl-btn backup-on';
    }
    bBack.style.display = d.has_backup ? 'inline-block' : 'none';

    currentShowBoxes = !!d.show_boxes;
    const bBox = document.getElementById('btn-boxes');
    bBox.textContent = currentShowBoxes ? '🔍 偵測藍框＋錨點：開' : '🔍 偵測藍框＋錨點：關';
    bBox.className = currentShowBoxes ? 'ctrl-btn box-on' : 'ctrl-btn';
  } catch (e) {}
}

setInterval(pollStatus, 550);
pollStatus();
</script>
</body>
</html>
"""


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_handler(engine: LiveInferenceEngine, grabber: MultiLotFrameGrabber):
    class DemoHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                body = DASHBOARD_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/api/status":
                body = json.dumps(engine.get_telemetry(), ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/snapshot.jpg":
                jpg, _ = engine.get_latest_jpeg(timeout=3.0)
                if not jpg:
                    self.send_error(503, "No frame available yet")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
                return

            if path == "/stream.mjpg":
                self.send_response(200)
                self.send_header("Age", "0")
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
                self.end_headers()
                last_seq = -1
                try:
                    while True:
                        jpg, seq = engine.get_latest_jpeg(last_seq=last_seq, timeout=2.0)
                        if jpg is None:
                            continue
                        last_seq = seq
                        self.wfile.write(b"--FRAME\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii"))
                        self.wfile.write(jpg)
                        self.wfile.write(b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    return
                return

            self.send_error(404)

        def do_POST(self):
            path = self.path.split("?")[0]
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
            except Exception:
                payload = {}

            if path in ("/api/switch", "/api/mode"):
                lot = payload.get("lot")
                mode = payload.get("mode")
                grabber.switch(lot_key=lot, mode=mode)
                body = json.dumps({"ok": True, "lot": lot, "mode": mode}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path in ("/api/options", "/api/conf"):
                conf = payload.get("conf")
                show_boxes = payload.get("show_boxes")
                engine.set_options(conf=conf, show_boxes=show_boxes)
                body = json.dumps({"ok": True, "conf": engine.conf, "show_boxes": engine.show_boxes}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            self.send_error(404)

    return DemoHandler


def main():
    parser = argparse.ArgumentParser(description="KNEO Pi KL730 Multi-Lot Live Parking AI Dashboard")
    parser.add_argument("--nef", type=Path, default=DEFAULT_NEF)
    parser.add_argument("--roi-dir", type=Path, default=DEFAULT_ROI_DIR)
    parser.add_argument("--meta", type=Path, default=DEFAULT_META)
    parser.add_argument("--lot", choices=["lublin", "tenguyama", "matsumoto"], default="matsumoto")
    parser.add_argument("--mode", choices=["live", "backup"], default="live")
    parser.add_argument("--kp-mode", choices=["image", "data"], default="image")
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--show-boxes", action="store_true", help="Show blue vehicle boxes on startup (default: off)")
    parser.add_argument("--fps", type=float, default=8.0, help="Target decode FPS for live streams")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    meta = json.loads(args.meta.read_text(encoding="utf-8")) if args.meta.exists() else {}

    lots_by_key: dict[str, dict] = {}
    for cfg in LOT_CONFIGS:
        roi_path = args.roi_dir / cfg["roi_file"]
        roi_doc = json.loads(roi_path.read_text(encoding="utf-8"))
        backup_path = SCRIPT_DIR / cfg["backup_file"]
        lots_by_key[cfg["key"]] = {
            **cfg,
            "spots": roi_doc["spots"],
            "backup_path": backup_path if backup_path.exists() else None,
        }
        print(
            f"[Init] Lot '{cfg['key']}': {cfg['full_name']} "
            f"({len(roi_doc['spots'])} spots, backup={'YES' if backup_path.exists() else 'NO'})"
        )

    backend = KneronPlusBackend(
        args.nef,
        target="kl730",
        img_size=int(meta.get("img_size", 640)),
        kp_mode=args.kp_mode,
    )
    grabber = MultiLotFrameGrabber(
        lots_by_key=lots_by_key,
        initial_lot=args.lot,
        initial_mode=args.mode,
        target_fps=args.fps,
    )
    engine = LiveInferenceEngine(
        backend=backend,
        grabber=grabber,
        lots_by_key=lots_by_key,
        img_size=int(meta.get("img_size", 640)),
        strides=meta.get("strides", DEFAULT_STRIDES),
        anchors_px=meta.get("anchors_px", DEFAULT_ANCHORS_PX),
        nc=int(meta.get("nc", 1)),
        conf=args.conf,
        show_boxes=args.show_boxes,
    )

    server = ThreadedHTTPServer((args.host, args.port), make_handler(engine, grabber))
    print(f"\n🚀 KNEO Pi Multi-Lot Live Dashboard running at: http://<KNEO-PI-IP>:{args.port}/")
    print(f"   Default lot: {args.lot} ({args.mode}) | show_boxes={args.show_boxes}\n", flush=True)

    def shutdown_handler(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, shutdown_handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Shutdown] Stopping live dashboard...")
    finally:
        server.server_close()
        engine.stop()
        grabber.stop()
        backend.close()


if __name__ == "__main__":
    main()
