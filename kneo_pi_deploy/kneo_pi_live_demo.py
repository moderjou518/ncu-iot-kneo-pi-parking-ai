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
import os
import re
import select
import shutil
import signal
import socketserver
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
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
DEFAULT_STATS_DB = SCRIPT_DIR.parent / "parking_stats.db"
DEFAULT_LINE_CONFIG = SCRIPT_DIR.parent / "line_config.env"
LINE_PUSH_URL = "https://api.line.me/v2/bot/message/push"
LINE_COOLDOWN_SEC = 10.0
LINE_TIMEOUT_SEC = 10.0
TAIPEI_TZ = timezone(timedelta(hours=8))
SCHEDULED_CONF_THRES = 0.30
LOT_TIMEOUT_SEC = {"lublin": 45.0, "tenguyama": 30.0, "matsumoto": 30.0}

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
    for d in (SCRIPT_DIR.parent / "yt_dlp_dir", SCRIPT_DIR / "yt_dlp_dir"):
        if d.is_dir() and (d / "__main__.py").is_file():
            return [sys.executable, str(d)]
    for cand in (SCRIPT_DIR.parent / "yt-dlp", SCRIPT_DIR / "yt-dlp"):
        if cand.is_file():
            return [sys.executable, str(cand)]
    sys_bin = shutil.which("yt-dlp")
    if sys_bin:
        return [sys_bin]
    raise RuntimeError("yt-dlp not found! Place yt-dlp in ~/parking_ai/yt-dlp or install it.")


def _terminate_proc_group(proc: subprocess.Popen | None) -> None:
    """Ensure a subprocess and any child processes in its session are completely terminated."""
    if proc is None:
        return
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        proc.wait(timeout=1.5)
        return
    except Exception:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    try:
        proc.wait(timeout=1.0)
    except Exception:
        pass


def _run_cmd_clean(cmd: list[str], timeout: float) -> subprocess.CompletedProcess:
    """Run a command in a dedicated process group and clean up the entire group on timeout."""
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)
    except subprocess.TimeoutExpired as exc:
        _terminate_proc_group(proc)
        try:
            proc.communicate(timeout=1.0)
        except Exception:
            pass
        raise TimeoutError(f"Command timed out after {timeout:.1f}s") from exc


def resolve_live_stream(lot: dict, deadline: float | None = None) -> tuple[str, dict[str, str], str]:
    """
    Resolve a parking lot's live page URL into (media_url, extra_headers, source_desc).
    Supports worldcam.live (base64 HLS) and tw.live / YouTube Live (via yt-dlp).
    When deadline is set, enforces strict total wall-clock budget and kills timed-out subprocess groups.
    """
    url = lot["live_url"]
    host = urllib.parse.urlparse(url).netloc.lower()

    def _rem_timeout(cap: float) -> float:
        if deadline is None:
            return cap
        rem = deadline - time.monotonic()
        if rem <= 0.8:
            raise TimeoutError(f"Resolve deadline exceeded for {lot['key']}")
        return max(0.8, min(cap, rem))

    # 1. WorldCam Live (Poland Lublin)
    if "worldcam.live" in host:
        req = urllib.request.Request(url, headers=HTTP_HEADERS)
        with urllib.request.urlopen(req, timeout=_rem_timeout(15.0)) as resp:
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
            with urllib.request.urlopen(req, timeout=_rem_timeout(10.0)) as resp:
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
        except TimeoutError:
            raise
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
            res = _run_cmd_clean(cmd, timeout=_rem_timeout(22.0 if deadline is not None else 30.0))
            if res.returncode == 0 and res.stdout.strip():
                media_url = res.stdout.strip().splitlines()[0].strip()
                return media_url, {}, yt_url
            last_err = (res.stderr or "").strip()[:300]
        except TimeoutError as exc:
            last_err = str(exc)
            if deadline is not None and (deadline - time.monotonic()) <= 2.0:
                break
        except Exception as exc:
            last_err = str(exc)
    raise RuntimeError(f"yt-dlp failed for {yt_url}: {last_err}")


class NpuArbiter:
    """
    Serializes KL730 NPU access across live dashboard and scheduled background inference.
    Live dashboard frames always get priority so background stats never stall live FPS.
    """

    def __init__(self, backend: KneronPlusBackend):
        self.backend = backend
        self._lock = threading.Lock()
        self._live_waiting = 0
        self._live_wait_lock = threading.Lock()

    def infer(self, padded: np.ndarray, is_live: bool = False):
        if is_live:
            with self._live_wait_lock:
                self._live_waiting += 1
            try:
                with self._lock:
                    return self.backend.infer_raw(padded)
            finally:
                with self._live_wait_lock:
                    self._live_waiting -= 1

        wait_until = time.monotonic() + 2.0
        while time.monotonic() < wait_until:
            with self._live_wait_lock:
                if self._live_waiting == 0:
                    break
            time.sleep(0.01)
        with self._lock:
            return self.backend.infer_raw(padded)


def is_dark_frame(frame_bgr: np.ndarray) -> tuple[bool, float, float]:
    """
    Dual-metric pitch-black frame filter matching collector.py:
    downscale to 160x90 grayscale, ignore top ~15% rows (OSD banner),
    flag dark if body_mean < 35 and body_p95 < 45.
    """
    gray = cv2.resize(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), (160, 90), interpolation=cv2.INTER_AREA)
    body = gray[14:, :].ravel()
    body_mean = float(np.mean(body))
    body_p95 = float(np.sort(body)[int(len(body) * 0.95)])
    return (body_mean < 35.0 and body_p95 < 45.0), round(body_mean, 2), round(body_p95, 1)


def _read_exact_with_deadline(pipe, size: int, deadline: float) -> bytes | None:
    """Read exact byte count from pipe before deadline; returns None on EOF or timeout."""
    chunks = []
    remaining = size
    fd = pipe.fileno()
    while remaining > 0:
        left = deadline - time.monotonic()
        if left <= 0:
            return None
        rlist, _, _ = select.select([fd], [], [], min(1.0, left))
        if not rlist:
            continue
        chunk = os.read(fd, remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def capture_scheduled_frames(
    lot: dict,
    width: int = 1280,
    height: int = 720,
    count: int = 3,
    deadline: float = 0.0,
) -> list[np.ndarray]:
    """
    Capture up to `count` frames spaced ~1s apart from the lot's REAL live stream only.
    Enforces strict per-lot deadline and terminates the ffmpeg process group cleanly.
    """
    media_url, extra_headers, _ = resolve_live_stream(lot, deadline=deadline)
    rem = deadline - time.monotonic()
    if rem <= 2.5:
        raise TimeoutError(f"Insufficient time remaining after stream resolve ({rem:.1f}s)")

    ffmpeg = shutil.which("ffmpeg") or "/usr/bin/ffmpeg"
    rw_timeout_us = int(max(3_000_000, rem * 1_000_000))
    live_start_idx = "-2" if "Referer" in extra_headers else "-1"
    cmd = [
        ffmpeg,
        "-loglevel", "error",
        "-threads", "2",
        "-fflags", "nobuffer",
        "-flags", "low_delay",
        "-analyzeduration", "500000",
        "-probesize", "500000",
        "-live_start_index", live_start_idx,
        "-rw_timeout", str(rw_timeout_us),
    ]
    hdr_lines = [f"User-Agent: {HTTP_HEADERS['User-Agent']}"]
    for k, v in extra_headers.items():
        hdr_lines.append(f"{k}: {v}")
    cmd += [
        "-headers", "\r\n".join(hdr_lines) + "\r\n",
        "-i", media_url,
        "-vf", f"fps=1,scale={width}:{height}",
        "-frames:v", str(count),
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "pipe:1",
    ]

    frame_bytes = width * height * 3
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
        bufsize=frame_bytes * 2,
    )
    watchdog = threading.Timer(max(0.5, deadline - time.monotonic()), _terminate_proc_group, args=(proc,))
    watchdog.daemon = True
    watchdog.start()

    frames: list[np.ndarray] = []
    stderr_tail = ""
    try:
        assert proc.stdout is not None
        while len(frames) < count:
            raw = _read_exact_with_deadline(proc.stdout, frame_bytes, deadline)
            if raw is None or len(raw) != frame_bytes:
                break
            frames.append(np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)).copy())
        if len(frames) < count and proc.stderr is not None:
            try:
                _terminate_proc_group(proc)
                stderr_tail = proc.stderr.read().decode("utf-8", errors="replace").strip()[:250]
            except Exception:
                pass
    finally:
        watchdog.cancel()
        _terminate_proc_group(proc)
        for p in (proc.stdout, proc.stderr):
            if p is not None:
                try:
                    p.close()
                except Exception:
                    pass

    if not frames:
        if time.monotonic() >= deadline:
            raise TimeoutError(f"ffmpeg timed out for {lot['key']}")
        raise RuntimeError(f"ffmpeg returned 0 frames for {lot['key']}: {stderr_tail or 'EOF'}")
    return frames


class ScheduledStatsWorker:
    """
    Sequentially captures & evaluates all 3 parking lots every 10 minutes on real live streams.
    Persists latest stats in SQLite so counts survive reboots cleanly.
    """

    def __init__(
        self,
        npu_arbiter: NpuArbiter,
        lots_by_key: dict[str, dict],
        db_path: Path = DEFAULT_STATS_DB,
        img_size: int = 640,
        strides: list[int] = DEFAULT_STRIDES,
        anchors_px: list[list[list[float]]] = DEFAULT_ANCHORS_PX,
        nc: int = 1,
        iou: float = 0.45,
        interval_sec: float = 600.0,
        init_delay_sec: float = 60.0,
        on_lot_result=None,
    ):
        self.npu_arbiter = npu_arbiter
        self.lots_by_key = lots_by_key
        self.db_path = db_path
        self.img_size = img_size
        self.strides = strides
        self.anchors_px = anchors_px
        self.nc = nc
        self.iou = iou
        self.interval_sec = float(interval_sec)
        self.init_delay_sec = float(init_delay_sec)
        self.on_lot_result = on_lot_result

        self._lock = threading.Lock()
        self._db_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._stats_by_lot: dict[str, dict] = {}

        self._init_db()
        self._load_initial_stats()

        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="ScheduledStatsWorker")
        self._thread.start()

    def _connect_db(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._db_lock:
            conn = self._connect_db()
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS lot_latest_stats (
                        lot_key TEXT PRIMARY KEY,
                        lot_name TEXT NOT NULL,
                        fetched_at TEXT,
                        fetched_ts REAL,
                        checked_at TEXT,
                        checked_ts REAL,
                        free_spots INTEGER,
                        occupied_spots INTEGER,
                        total_spots INTEGER NOT NULL,
                        vehicles_detected INTEGER,
                        status TEXT NOT NULL,
                        error_msg TEXT NOT NULL DEFAULT ''
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS lot_stats_history (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        lot_key TEXT NOT NULL,
                        checked_at TEXT NOT NULL,
                        checked_ts REAL NOT NULL,
                        fetched_at TEXT,
                        free_spots INTEGER,
                        occupied_spots INTEGER,
                        total_spots INTEGER NOT NULL,
                        vehicles_detected INTEGER,
                        frames_ok INTEGER NOT NULL DEFAULT 0,
                        frames_dark INTEGER NOT NULL DEFAULT 0,
                        duration_ms INTEGER NOT NULL DEFAULT 0,
                        status TEXT NOT NULL,
                        error_msg TEXT NOT NULL DEFAULT ''
                    )
                    """
                )
                conn.commit()
            finally:
                conn.close()

    def _load_initial_stats(self) -> None:
        loaded: dict[str, dict] = {}
        with self._db_lock:
            conn = self._connect_db()
            try:
                rows = conn.execute("SELECT * FROM lot_latest_stats").fetchall()
                for row in rows:
                    loaded[row["lot_key"]] = dict(row)
            finally:
                conn.close()

        with self._lock:
            for cfg in LOT_CONFIGS:
                key = cfg["key"]
                total = len(self.lots_by_key[key]["spots"])
                row = loaded.get(key)
                if row is not None:
                    self._stats_by_lot[key] = {
                        "lot_key": key,
                        "lot_label": cfg["label"],
                        "lot_name": cfg["full_name"],
                        "fetched_at": row["fetched_at"],
                        "fetched_ts": row["fetched_ts"],
                        "checked_at": row["checked_at"],
                        "checked_ts": row["checked_ts"],
                        "free_spots": row["free_spots"],
                        "occupied_spots": row["occupied_spots"],
                        "total_spots": total,
                        "vehicles_detected": row["vehicles_detected"],
                        "status": row["status"],
                        "error_msg": row["error_msg"] or "",
                    }
                else:
                    self._stats_by_lot[key] = {
                        "lot_key": key,
                        "lot_label": cfg["label"],
                        "lot_name": cfg["full_name"],
                        "fetched_at": None,
                        "fetched_ts": None,
                        "checked_at": None,
                        "checked_ts": None,
                        "free_spots": None,
                        "occupied_spots": None,
                        "total_spots": total,
                        "vehicles_detected": None,
                        "status": "尚無資料",
                        "error_msg": "",
                    }

    def _save_lot_record(self, rec: dict, frames_ok: int, frames_dark: int, duration_ms: int) -> None:
        with self._db_lock:
            conn = self._connect_db()
            try:
                conn.execute(
                    """
                    INSERT INTO lot_latest_stats (
                        lot_key, lot_name, fetched_at, fetched_ts, checked_at, checked_ts,
                        free_spots, occupied_spots, total_spots, vehicles_detected, status, error_msg
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(lot_key) DO UPDATE SET
                        lot_name=excluded.lot_name,
                        fetched_at=excluded.fetched_at,
                        fetched_ts=excluded.fetched_ts,
                        checked_at=excluded.checked_at,
                        checked_ts=excluded.checked_ts,
                        free_spots=excluded.free_spots,
                        occupied_spots=excluded.occupied_spots,
                        total_spots=excluded.total_spots,
                        vehicles_detected=excluded.vehicles_detected,
                        status=excluded.status,
                        error_msg=excluded.error_msg
                    """,
                    (
                        rec["lot_key"],
                        rec["lot_name"],
                        rec["fetched_at"],
                        rec["fetched_ts"],
                        rec["checked_at"],
                        rec["checked_ts"],
                        rec["free_spots"],
                        rec["occupied_spots"],
                        rec["total_spots"],
                        rec["vehicles_detected"],
                        rec["status"],
                        rec["error_msg"],
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO lot_stats_history (
                        lot_key, checked_at, checked_ts, fetched_at,
                        free_spots, occupied_spots, total_spots, vehicles_detected,
                        frames_ok, frames_dark, duration_ms, status, error_msg
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec["lot_key"],
                        rec["checked_at"],
                        rec["checked_ts"],
                        rec["fetched_at"],
                        rec["free_spots"],
                        rec["occupied_spots"],
                        rec["total_spots"],
                        rec["vehicles_detected"],
                        frames_ok,
                        frames_dark,
                        duration_ms,
                        rec["status"],
                        rec["error_msg"],
                    ),
                )
                conn.commit()
            finally:
                conn.close()

    def get_snapshot(self) -> list[dict]:
        now_ts = time.time()
        with self._lock:
            out = []
            for cfg in LOT_CONFIGS:
                rec = dict(self._stats_by_lot[cfg["key"]])
                fts = rec.get("fetched_ts")
                if fts is not None:
                    age_min = max(0, int((now_ts - float(fts)) // 60))
                    is_stale = (now_ts - float(fts)) > 1200.0
                else:
                    age_min = None
                    is_stale = False
                rec["age_minutes"] = age_min
                rec["is_stale"] = is_stale
                out.append(rec)
            return out

    def stop(self) -> None:
        self._stop_event.set()

    def _run_loop(self) -> None:
        if self.init_delay_sec > 0:
            if self._stop_event.wait(self.init_delay_sec):
                return
        while not self._stop_event.is_set():
            round_t0 = time.monotonic()
            for cfg in LOT_CONFIGS:
                if self._stop_event.is_set():
                    break
                try:
                    self._process_single_lot(cfg["key"])
                except Exception as exc:
                    print(f"[ScheduledStats] Unexpected error on {cfg['key']}: {exc}", flush=True)
            elapsed = time.monotonic() - round_t0
            wait_sec = max(5.0, self.interval_sec - elapsed)
            if self._stop_event.wait(wait_sec):
                break

    def _process_single_lot(self, lot_key: str) -> None:
        lot = self.lots_by_key[lot_key]
        spots = lot["spots"]
        total_spots = len(spots)
        timeout_sec = LOT_TIMEOUT_SEC.get(lot_key, 30.0)
        t0 = time.monotonic()
        deadline = t0 + timeout_sec

        with self._lock:
            prev = dict(self._stats_by_lot[lot_key])

        now_epoch = time.time()
        checked_at = datetime.fromtimestamp(now_epoch, TAIPEI_TZ).strftime("%Y-%m-%d %H:%M:%S")
        frames_ok = 0
        frames_dark = 0

        try:
            frames = capture_scheduled_frames(lot, width=1280, height=720, count=3, deadline=deadline)
            bright_frames: list[np.ndarray] = []
            dark_stats: list[tuple[float, float]] = []
            for f in frames:
                dark, b_mean, b_p95 = is_dark_frame(f)
                if dark:
                    frames_dark += 1
                    dark_stats.append((b_mean, b_p95))
                else:
                    bright_frames.append(f)
            frames_ok = len(bright_frames)

            if not bright_frames or frames_dark > frames_ok:
                err_detail = (
                    f"dark frames {frames_dark}/{len(frames)} "
                    f"(mean/p95={dark_stats[-1][0]}/{dark_stats[-1][1]})"
                    if dark_stats
                    else "dark frames"
                )
                rec = {
                    **prev,
                    "checked_at": checked_at,
                    "checked_ts": now_epoch,
                    "total_spots": total_spots,
                    "status": "畫面過暗，無法判斷",
                    "error_msg": err_detail,
                }
                dur_ms = int((time.monotonic() - t0) * 1000)
                with self._lock:
                    self._stats_by_lot[lot_key] = rec
                self._save_lot_record(rec, frames_ok, frames_dark, dur_ms)
                print(
                    f"[ScheduledStats] {lot_key}: 畫面過暗，無法判斷 ({err_detail}, {dur_ms}ms)",
                    flush=True,
                )
                if self.on_lot_result is not None:
                    self.on_lot_result(lot_key, "dark", rec)
                return

            per_frame_res: list[list[dict]] = []
            veh_counts: list[int] = []
            for f in bright_frames:
                h, w = f.shape[:2]
                padded, ratio, pad = letterbox_bgr(f, self.img_size)
                raw_outs, _, _ = self.npu_arbiter.infer(padded, is_live=False)
                vehs = decode_yolov7_raw_outputs(
                    raw_outs,
                    self.strides,
                    self.anchors_px,
                    (h, w),
                    ratio,
                    pad,
                    nc=self.nc,
                    conf_thres=SCHEDULED_CONF_THRES,
                    iou_thres=self.iou,
                )
                sr = match_vehicles_to_rois(spots, vehs, w, h)
                per_frame_res.append(sr)
                veh_counts.append(len(vehs))

            n_valid = len(per_frame_res)
            occ_spots = 0
            for idx in range(total_spots):
                occ_votes = sum(1 for sr in per_frame_res if sr[idx]["occupied"])
                if occ_votes * 2 > n_valid:
                    occ_spots += 1
            free_spots = total_spots - occ_spots
            avg_vehs = int(round(sum(veh_counts) / max(len(veh_counts), 1)))

            done_epoch = time.time()
            done_at = datetime.fromtimestamp(done_epoch, TAIPEI_TZ).strftime("%Y-%m-%d %H:%M:%S")
            rec = {
                "lot_key": lot_key,
                "lot_label": lot["label"],
                "lot_name": lot["full_name"],
                "fetched_at": done_at,
                "fetched_ts": done_epoch,
                "checked_at": done_at,
                "checked_ts": done_epoch,
                "free_spots": free_spots,
                "occupied_spots": occ_spots,
                "total_spots": total_spots,
                "vehicles_detected": avg_vehs,
                "status": "正常",
                "error_msg": "",
            }
            dur_ms = int((time.monotonic() - t0) * 1000)
            with self._lock:
                self._stats_by_lot[lot_key] = rec
            self._save_lot_record(rec, frames_ok, frames_dark, dur_ms)
            print(
                f"[ScheduledStats] {lot_key}: free={free_spots}/{total_spots} "
                f"occ={occ_spots} veh={avg_vehs} frames={n_valid} ({dur_ms}ms)",
                flush=True,
            )
            if self.on_lot_result is not None:
                self.on_lot_result(lot_key, "ok", rec)

        except Exception as exc:
            has_prev = prev.get("free_spots") is not None and prev.get("fetched_at") is not None
            status_txt = "連線失敗，顯示上次結果" if has_prev else "尚無資料"
            err_msg = str(exc)[:240]
            rec = {
                **prev,
                "checked_at": checked_at,
                "checked_ts": now_epoch,
                "total_spots": total_spots,
                "status": status_txt,
                "error_msg": err_msg,
            }
            dur_ms = int((time.monotonic() - t0) * 1000)
            with self._lock:
                self._stats_by_lot[lot_key] = rec
            self._save_lot_record(rec, frames_ok, frames_dark, dur_ms)
            print(f"[ScheduledStats] {lot_key}: {status_txt} ({err_msg}, {dur_ms}ms)", flush=True)
            if self.on_lot_result is not None:
                self.on_lot_result(lot_key, "fail", rec)


class LinePushClient:
    """
    Outbound-only LINE Messaging API push client.
    Reads LINE_CHANNEL_ACCESS_TOKEN and LINE_TO from a chmod-600 env file;
    never exposes tokens or recipient IDs in web responses, API outputs, or logs.
    """

    def __init__(self, config_path: Path = DEFAULT_LINE_CONFIG, cooldown_sec: float = LINE_COOLDOWN_SEC):
        self.config_path = config_path
        self.cooldown_sec = float(cooldown_sec)
        self._lock = threading.Lock()
        self._token = ""
        self._recipients: list[str] = []
        self._last_mtime: float | None = None

        self._in_flight = False
        self._last_trigger_ts = 0.0
        self._state = "idle"  # idle | sending | sent | error
        self._message = ""
        self._last_sent_at = ""
        self._reload_if_changed()

    def _reload_if_changed(self) -> None:
        try:
            st = self.config_path.stat()
            mtime = st.st_mtime
        except OSError:
            with self._lock:
                self._token = ""
                self._recipients = []
                self._last_mtime = None
            return

        with self._lock:
            if self._last_mtime == mtime:
                return

        token = ""
        recipients: list[str] = []
        try:
            for raw_line in self.config_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip()
                if len(v) >= 2 and ((v[0] == v[-1] == '"') or (v[0] == v[-1] == "'")):
                    v = v[1:-1].strip()
                if k == "LINE_CHANNEL_ACCESS_TOKEN":
                    token = v
                elif k == "LINE_TO":
                    recipients = [x.strip() for x in v.split(",") if x.strip()]
        except Exception:
            token = ""
            recipients = []

        with self._lock:
            self._token = token
            self._recipients = recipients
            self._last_mtime = mtime

    def is_configured(self) -> bool:
        self._reload_if_changed()
        with self._lock:
            return bool(self._token and self._recipients)

    def get_status(self) -> dict:
        self._reload_if_changed()
        now = time.time()
        with self._lock:
            configured = bool(self._token and self._recipients)
            cd_rem = max(0.0, self.cooldown_sec - (now - self._last_trigger_ts)) if self._last_trigger_ts > 0 else 0.0
            return {
                "configured": configured,
                "recipient_count": len(self._recipients) if configured else 0,
                "state": self._state if configured else "unconfigured",
                "message": self._message if configured else "尚未設定 LINE",
                "cooldown_remaining": int(cd_rem + 0.999) if cd_rem > 0 else 0,
                "last_sent_at": self._last_sent_at,
            }

    @staticmethod
    def format_live_message(telemetry: dict) -> str:
        lot_name = telemetry["lot_name"]
        free = int(telemetry["free_spots"])
        total = int(telemetry["total_spots"])
        occ = int(telemetry["occupied_spots"])
        pct = int(round(100.0 * occ / max(total, 1)))
        source = "LIVE 即時直播" if telemetry.get("frame_mode") == "live" else "備援影片（非即時）"
        ts_str = datetime.now(TAIPEI_TZ).strftime("%Y/%m/%d %H:%M")
        return (
            f"🅿️ {lot_name}\n"
            f"空位 {free} / {total}（使用率 {pct}%）\n"
            f"資料來源：{source}\n"
            f"時間：{ts_str}（台灣時間）"
        )

    def push_text(self, text: str) -> tuple[bool, str]:
        """Synchronously send push message to all configured recipients (timeout 10s, no retry)."""
        self._reload_if_changed()
        with self._lock:
            token = self._token
            recipients = list(self._recipients)
        if not token or not recipients:
            return False, "尚未設定 LINE"

        for to_id in recipients:
            payload = json.dumps(
                {"to": to_id, "messages": [{"type": "text", "text": text}]},
                ensure_ascii=False,
            ).encode("utf-8")
            req = urllib.request.Request(
                LINE_PUSH_URL,
                data=payload,
                method="POST",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {token}",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=LINE_TIMEOUT_SEC) as resp:
                    if 200 <= resp.status < 300:
                        continue
                    return False, f"LINE API 錯誤（HTTP {resp.status}）"
            except urllib.error.HTTPError as exc:
                code = exc.code
                if code == 401:
                    return False, "token 錯誤（HTTP 401）"
                if code == 400:
                    return False, "收件人錯誤（HTTP 400）"
                if code == 429:
                    return False, "額度或頻率超限（HTTP 429）"
                return False, f"LINE API 錯誤（HTTP {code}）"
            except (urllib.error.URLError, TimeoutError, OSError):
                return False, "無法連線（網路中斷或逾時）"
            except Exception:
                return False, "傳送發生未預期錯誤"
        return True, "已送出"

    def send_current_async(self, telemetry: dict) -> dict:
        self._reload_if_changed()
        now = time.time()
        with self._lock:
            if not (self._token and self._recipients):
                return {"ok": False, "state": "unconfigured", "message": "尚未設定 LINE"}
            if self._in_flight:
                return {"ok": False, "state": "sending", "message": "傳送中，請稍候"}
            cd_rem = self.cooldown_sec - (now - self._last_trigger_ts) if self._last_trigger_ts > 0 else 0.0
            if cd_rem > 0:
                sec = int(cd_rem + 0.999)
                return {"ok": False, "state": "cooldown", "message": f"冷卻中，請於 {sec} 秒後再試"}

            if (
                telemetry.get("frames_processed", 0) <= 0
                or telemetry.get("is_switching", True)
                or telemetry.get("frame_mode") not in ("live", "backup")
            ):
                self._state = "error"
                self._message = "尚無有效畫面，無法傳送"
                return {"ok": False, "state": "error", "message": "尚無有效畫面，無法傳送"}

            msg_text = self.format_live_message(telemetry)
            lot_key = telemetry.get("lot_key", "")
            mode = telemetry.get("frame_mode", "")
            self._in_flight = True
            self._last_trigger_ts = now
            self._state = "sending"
            self._message = "傳送中..."

        def _worker():
            ok, reason = self.push_text(msg_text)
            ts_hhmmss = datetime.now(TAIPEI_TZ).strftime("%H:%M:%S")
            with self._lock:
                self._in_flight = False
                if ok:
                    self._state = "sent"
                    self._message = f"已送出（{ts_hhmmss}）"
                    self._last_sent_at = ts_hhmmss
                    print(f"[LINE] Push sent: lot={lot_key} mode={mode}", flush=True)
                else:
                    self._state = "error"
                    self._message = f"傳送失敗：{reason}"
                    print(f"[LINE] Push failed: lot={lot_key} mode={mode} reason={reason}", flush=True)

        threading.Thread(target=_worker, daemon=True, name="LinePushThread").start()
        return {"ok": True, "state": "sending", "message": "傳送中..."}


class AutoAlertManager:
    """
    Stage 3 state-change auto LINE alert manager (OFF by default; enabled via --enable-line-alerts).
    Driven by ScheduledStatsWorker results:
      - nearly_full: free ratio <= alert_full_pct (default 10%)
      - recover: from nearly_full back to free ratio >= alert_recover_pct (default 20%)
      - offline: consecutive fetch failures >= alert_fail_streak (default 3)
      - online: connection recovers after offline
    Dark frames & fallback results NEVER trigger nearly_full/recover alerts.
    First result per lot after startup only establishes/aligns baseline without sending.
    Alert states, per-type cooldown timestamps, and daily counts persist in SQLite across reboots.
    """

    def __init__(
        self,
        db_path: Path,
        line_client: LinePushClient | None,
        enabled: bool = False,
        full_pct: float = 10.0,
        recover_pct: float = 20.0,
        fail_streak: int = 3,
        cooldown_min: float = 30.0,
        daily_limit: int = 5,
    ):
        self.db_path = db_path
        self.line_client = line_client
        self.enabled = bool(enabled)
        self.full_pct = float(full_pct)
        self.recover_pct = float(recover_pct)
        self.fail_streak = max(1, int(fail_streak))
        self.cooldown_sec = max(0.0, float(cooldown_min) * 60.0)
        self.daily_limit = max(0, int(daily_limit))

        self._lock = threading.Lock()
        self._seen_first_round: set[str] = set()
        self._init_db()

    def _connect_db(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock:
            conn = self._connect_db()
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS alert_state (
                        lot_key TEXT PRIMARY KEY,
                        occ_state TEXT NOT NULL DEFAULT 'normal',
                        conn_state TEXT NOT NULL DEFAULT 'online',
                        consec_failures INTEGER NOT NULL DEFAULT 0,
                        last_alert_full_ts REAL,
                        last_alert_recover_ts REAL,
                        last_alert_offline_ts REAL,
                        last_alert_online_ts REAL,
                        updated_at TEXT
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS alert_daily_usage (
                        date_tw TEXT PRIMARY KEY,
                        sent_count INTEGER NOT NULL DEFAULT 0
                    )
                    """
                )
                conn.commit()
            finally:
                conn.close()

    def _load_lot_state(self, conn: sqlite3.Connection, lot_key: str) -> dict:
        row = conn.execute("SELECT * FROM alert_state WHERE lot_key = ?", (lot_key,)).fetchone()
        if row is not None:
            return dict(row)
        return {
            "lot_key": lot_key,
            "occ_state": "normal",
            "conn_state": "online",
            "consec_failures": 0,
            "last_alert_full_ts": None,
            "last_alert_recover_ts": None,
            "last_alert_offline_ts": None,
            "last_alert_online_ts": None,
            "updated_at": None,
        }

    def _save_lot_state(self, conn: sqlite3.Connection, st: dict) -> None:
        conn.execute(
            """
            INSERT INTO alert_state (
                lot_key, occ_state, conn_state, consec_failures,
                last_alert_full_ts, last_alert_recover_ts,
                last_alert_offline_ts, last_alert_online_ts, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(lot_key) DO UPDATE SET
                occ_state=excluded.occ_state,
                conn_state=excluded.conn_state,
                consec_failures=excluded.consec_failures,
                last_alert_full_ts=excluded.last_alert_full_ts,
                last_alert_recover_ts=excluded.last_alert_recover_ts,
                last_alert_offline_ts=excluded.last_alert_offline_ts,
                last_alert_online_ts=excluded.last_alert_online_ts,
                updated_at=excluded.updated_at
            """,
            (
                st["lot_key"],
                st["occ_state"],
                st["conn_state"],
                st["consec_failures"],
                st["last_alert_full_ts"],
                st["last_alert_recover_ts"],
                st["last_alert_offline_ts"],
                st["last_alert_online_ts"],
                st["updated_at"],
            ),
        )

    def _get_daily_sent(self, conn: sqlite3.Connection, date_tw: str) -> int:
        row = conn.execute("SELECT sent_count FROM alert_daily_usage WHERE date_tw = ?", (date_tw,)).fetchone()
        return int(row["sent_count"]) if row is not None else 0

    def _inc_daily_sent(self, conn: sqlite3.Connection, date_tw: str, delta: int = 1) -> None:
        conn.execute(
            """
            INSERT INTO alert_daily_usage (date_tw, sent_count) VALUES (?, ?)
            ON CONFLICT(date_tw) DO UPDATE SET sent_count = sent_count + ?
            """,
            (date_tw, delta, delta),
        )

    def _format_alert_message(self, alert_type: str, rec: dict, now_dt: datetime) -> str:
        lot_name = rec.get("lot_name") or rec.get("lot_key", "")
        ts_str = now_dt.strftime("%Y/%m/%d %H:%M")
        free = rec.get("free_spots")
        total = rec.get("total_spots", 0)
        if alert_type == "full":
            occ = int(rec.get("occupied_spots", 0))
            pct = int(round(100.0 * occ / max(int(total), 1)))
            return (
                f"⚠️【車位快滿通知】\n"
                f"🅿️ {lot_name}\n"
                f"空位 {free} / {total}（使用率 {pct}%）\n"
                f"資料來源：定時統計（LIVE 即時直播）\n"
                f"時間：{ts_str}（台灣時間）"
            )
        if alert_type == "recover":
            occ = int(rec.get("occupied_spots", 0))
            pct = int(round(100.0 * occ / max(int(total), 1)))
            return (
                f"✅【空位恢復通知】\n"
                f"🅿️ {lot_name}\n"
                f"空位 {free} / {total}（使用率 {pct}%）\n"
                f"資料來源：定時統計（LIVE 即時直播）\n"
                f"時間：{ts_str}（台灣時間）"
            )
        if alert_type == "offline":
            return (
                f"🚨【連線異常通知】\n"
                f"🅿️ {lot_name}\n"
                f"已連續 {self.fail_streak} 次無法取得即時直播畫面。\n"
                f"時間：{ts_str}（台灣時間）"
            )
        return (
            f"✅【連線恢復通知】\n"
            f"🅿️ {lot_name}\n"
            f"即時直播串流已恢復連線（目前狀態：{rec.get('status', '正常')}）。\n"
            f"時間：{ts_str}（台灣時間）"
        )

    def evaluate_lot_result(
        self,
        lot_key: str,
        outcome_type: str,
        rec: dict,
        now_ts: float | None = None,
        dispatch_fn=None,
    ) -> list[dict]:
        """
        Evaluate a scheduled stats result and dispatch state-change alerts when enabled.
        Returns a list of triggered alert dicts (for logging & deterministic unit testing).
        """
        if now_ts is None:
            now_ts = time.time()
        now_dt = datetime.fromtimestamp(now_ts, TAIPEI_TZ)
        date_tw = now_dt.strftime("%Y-%m-%d")
        now_str = now_dt.strftime("%Y-%m-%d %H:%M:%S")

        to_dispatch: list[dict] = []
        with self._lock:
            conn = self._connect_db()
            try:
                st = self._load_lot_state(conn, lot_key)
                is_first = lot_key not in self._seen_first_round
                if is_first:
                    self._seen_first_round.add(lot_key)

                candidates: list[str] = []

                if is_first:
                    # First result after startup ONLY establishes/aligns baseline; NEVER sends.
                    if outcome_type == "ok" and rec.get("free_spots") is not None and rec.get("total_spots"):
                        free_pct = 100.0 * float(rec["free_spots"]) / max(float(rec["total_spots"]), 1.0)
                        if free_pct <= self.full_pct:
                            st["occ_state"] = "nearly_full"
                        elif free_pct >= self.recover_pct:
                            st["occ_state"] = "normal"
                        st["consec_failures"] = 0
                        st["conn_state"] = "online"
                    elif outcome_type == "dark":
                        st["consec_failures"] = 0
                        st["conn_state"] = "online"
                    elif outcome_type == "fail":
                        st["consec_failures"] = int(st["consec_failures"]) + 1
                        if st["consec_failures"] >= self.fail_streak:
                            st["conn_state"] = "offline"
                else:
                    if outcome_type == "fail":
                        st["consec_failures"] = int(st["consec_failures"]) + 1
                        if st["conn_state"] != "offline" and st["consec_failures"] >= self.fail_streak:
                            st["conn_state"] = "offline"
                            candidates.append("offline")
                    elif outcome_type == "dark":
                        # Dark frames NEVER trigger nearly_full / recover; they DO confirm stream connectivity.
                        st["consec_failures"] = 0
                        if st["conn_state"] == "offline":
                            st["conn_state"] = "online"
                            candidates.append("online")
                    elif outcome_type == "ok":
                        st["consec_failures"] = 0
                        if st["conn_state"] == "offline":
                            st["conn_state"] = "online"
                            candidates.append("online")
                        if rec.get("free_spots") is not None and rec.get("total_spots"):
                            free_pct = 100.0 * float(rec["free_spots"]) / max(float(rec["total_spots"]), 1.0)
                            if st["occ_state"] == "normal" and free_pct <= self.full_pct:
                                st["occ_state"] = "nearly_full"
                                candidates.append("full")
                            elif st["occ_state"] == "nearly_full" and free_pct >= self.recover_pct:
                                st["occ_state"] = "normal"
                                candidates.append("recover")

                col_map = {
                    "full": "last_alert_full_ts",
                    "recover": "last_alert_recover_ts",
                    "offline": "last_alert_offline_ts",
                    "online": "last_alert_online_ts",
                }
                daily_sent = self._get_daily_sent(conn, date_tw)
                for alert_type in candidates:
                    if not self.enabled:
                        continue
                    last_ts = st.get(col_map[alert_type])
                    if last_ts is not None and (now_ts - float(last_ts)) < self.cooldown_sec:
                        print(f"[AutoAlert] Suppressed {lot_key}:{alert_type} (cooldown)", flush=True)
                        continue
                    if daily_sent >= self.daily_limit:
                        print(f"[AutoAlert] Suppressed {lot_key}:{alert_type} (daily limit {self.daily_limit})", flush=True)
                        continue
                    if dispatch_fn is None and (self.line_client is None or not self.line_client.is_configured()):
                        print(f"[AutoAlert] Skipped {lot_key}:{alert_type} (LINE not configured)", flush=True)
                        continue

                    msg = self._format_alert_message(alert_type, rec, now_dt)
                    st[col_map[alert_type]] = now_ts
                    daily_sent += 1
                    self._inc_daily_sent(conn, date_tw, 1)
                    to_dispatch.append({"lot_key": lot_key, "type": alert_type, "message": msg})

                st["updated_at"] = now_str
                self._save_lot_state(conn, st)
                conn.commit()
            finally:
                conn.close()

        for item in to_dispatch:
            if dispatch_fn is not None:
                dispatch_fn(item)
            elif self.line_client is not None:
                def _send_bg(it=item):
                    ok, reason = self.line_client.push_text(it["message"])
                    print(
                        f"[AutoAlert] Dispatched {it['lot_key']}:{it['type']} ok={ok} reason={reason}",
                        flush=True,
                    )
                threading.Thread(target=_send_bg, daemon=True, name="AutoAlertPush").start()

        return to_dispatch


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
        init_dates = list(lots_by_key[initial_lot].get("backup_videos", {}).keys())
        self.requested_backup_date = init_dates[0] if init_dates else ""
        self.active_lot = initial_lot
        self.active_mode = initial_mode
        self.active_backup_date = self.requested_backup_date
        self.status_msg = "初始化串流中..."
        self.last_error = ""
        self.latest_frame: np.ndarray | None = None
        self.latest_frame_lot = initial_lot
        self.latest_frame_mode = initial_mode
        self.latest_frame_backup_date = ""
        self.latest_frame_id = 0
        self._generation = 0

        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="MultiLotGrabber")
        self._thread.start()

    def _resolve_backup(self, lot: dict, backup_date: str) -> tuple[Path | None, str]:
        bmap: dict[str, Path] = lot.get("backup_videos") or {}
        if backup_date and backup_date in bmap and bmap[backup_date].is_file():
            return bmap[backup_date], backup_date
        for d, p in bmap.items():
            if p.is_file():
                return p, d
        bp: Path | None = lot.get("backup_path")
        if bp and bp.is_file():
            return bp, ""
        return None, ""

    def switch(self, lot_key: str | None = None, mode: str | None = None, backup_date: str | None = None) -> None:
        with self._lock:
            if lot_key is not None and lot_key in self.lots_by_key:
                self.requested_lot = lot_key
            lot = self.lots_by_key[self.requested_lot]
            avail_dates = list((lot.get("backup_videos") or {}).keys())
            if backup_date is not None:
                if backup_date in avail_dates:
                    self.requested_backup_date = backup_date
                if mode is None:
                    mode = "backup"
            elif self.requested_backup_date not in avail_dates:
                self.requested_backup_date = avail_dates[0] if avail_dates else ""
            if mode is not None and mode in ("live", "backup"):
                self.requested_mode = mode
            self._generation += 1
            lot_name = lot["label"]
            if self.requested_mode == "live":
                mode_txt = "LIVE 即時直播"
            else:
                mode_txt = f"白天備援 {self.requested_backup_date}" if self.requested_backup_date else "白天備援實景"
            self.status_msg = f"正在切換至 {lot_name}（{mode_txt}）..."
        self._kill_proc()

    def get_latest(self) -> tuple[np.ndarray | None, int, str, str, str]:
        with self._lock:
            if self.latest_frame is None:
                return None, self.latest_frame_id, self.latest_frame_lot, self.latest_frame_mode, self.latest_frame_backup_date
            return (
                self.latest_frame.copy(),
                self.latest_frame_id,
                self.latest_frame_lot,
                self.latest_frame_mode,
                self.latest_frame_backup_date,
            )

    def get_state(self) -> dict:
        with self._lock:
            lot = self.lots_by_key[self.requested_lot]
            avail_dates = list((lot.get("backup_videos") or {}).keys())
            bp, _ = self._resolve_backup(lot, self.requested_backup_date)
            return {
                "requested_lot": self.requested_lot,
                "active_lot": self.active_lot,
                "requested_mode": self.requested_mode,
                "active_mode": self.active_mode,
                "requested_backup_date": self.requested_backup_date,
                "active_backup_date": self.active_backup_date,
                "backup_dates": avail_dates,
                "status_msg": self.status_msg,
                "last_error": self.last_error,
                "has_backup": bp is not None,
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

    def _start_ffmpeg(self, lot_key: str, mode: str, backup_date: str = "") -> tuple[subprocess.Popen | None, str]:
        ffmpeg = shutil.which("ffmpeg") or "/usr/bin/ffmpeg"
        lot = self.lots_by_key[lot_key]
        eff_date = ""

        if mode == "live":
            with self._lock:
                self.status_msg = f"解析 {lot['label']} 即時串流中..."
            try:
                media_url, extra_headers, _ = resolve_live_stream(lot)
                with self._lock:
                    self.active_lot = lot_key
                    self.active_mode = "live"
                    self.active_backup_date = ""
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
                return None, ""
        else:
            bp, eff_date = self._resolve_backup(lot, backup_date)
            if not bp or not bp.is_file():
                with self._lock:
                    self.last_error = f"Backup video missing: {bp}"
                    self.status_msg = f"{lot['label']} 找不到備援影片"
                return None, ""
            with self._lock:
                self.active_lot = lot_key
                self.active_mode = "backup"
                self.active_backup_date = eff_date
                self.last_error = ""
                d_tag = f" {eff_date}" if eff_date else ""
                self.status_msg = f"{lot['label']} 備援白天實景{d_tag}（KL730 NPU 即時推論）"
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
        return proc, eff_date

    def _run_loop(self) -> None:
        fail_streak = 0
        while not self._stop_event.is_set():
            with self._lock:
                lot_key = self.requested_lot
                mode = self.requested_mode
                req_bdate = self.requested_backup_date
                gen = self._generation

            proc, eff_bdate = self._start_ffmpeg(lot_key, mode, req_bdate)
            if proc is None:
                if mode == "live":
                    fail_streak += 1
                    lot = self.lots_by_key[lot_key]
                    bp_chk, _ = self._resolve_backup(lot, req_bdate)
                    if fail_streak >= 2 and bp_chk is not None:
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
                        self.latest_frame_backup_date = eff_bdate if mode == "backup" else ""
                        self.latest_frame_id += 1
                        if mode == "live":
                            self.status_msg = f"LIVE 即時連線中（{lot['label']}）"
                        else:
                            d_tag = f" {eff_bdate}" if eff_bdate else ""
                            self.status_msg = f"備援白天實景{d_tag}（NPU）"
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
                bp_chk, _ = self._resolve_backup(lot, req_bdate)
                if fail_streak >= 2 and bp_chk is not None:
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
        npu_arbiter: NpuArbiter | None = None,
        stats_worker: ScheduledStatsWorker | None = None,
        line_client: LinePushClient | None = None,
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
        self.npu_arbiter = npu_arbiter or NpuArbiter(backend)
        self.stats_worker = stats_worker
        self.line_client = line_client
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
            "frame_mode": "",
            "frame_backup_date": "",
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
        data["is_switching"] = (
            data.get("frames_processed", 0) == 0
            or data.get("lot_key") != data.get("requested_lot")
            or data.get("frame_mode") != data.get("requested_mode")
            or (
                data.get("requested_mode") == "backup"
                and bool(data.get("requested_backup_date"))
                and data.get("frame_backup_date") != data.get("requested_backup_date")
            )
        )
        data["scheduled_stats_enabled"] = self.stats_worker is not None
        data["scheduled_stats"] = self.stats_worker.get_snapshot() if self.stats_worker is not None else []
        data["line"] = (
            self.line_client.get_status()
            if self.line_client is not None
            else {"configured": False, "recipient_count": 0, "state": "unconfigured", "message": "尚未設定 LINE", "cooldown_remaining": 0, "last_sent_at": ""}
        )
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
            frame, fid, lot_key, mode, bdate = self.grabber.get_latest()
            if frame is None or fid == last_frame_id:
                time.sleep(0.015)
                continue
            last_frame_id = fid

            if (lot_key, mode, bdate) != self._last_lot_mode:
                self.smoother = TemporalSmoother(self.confirm_frames)
                self._last_lot_mode = (lot_key, mode, bdate)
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

            raw_outs, pack_ms, npu_ms = self.npu_arbiter.infer(padded, is_live=True)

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
                    "frame_mode": mode,
                    "frame_backup_date": bdate if mode == "backup" else "",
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
  html, body {
    height: 100vh;
    overflow: hidden;
  }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "PingFang TC", "Microsoft JhengHei", sans-serif;
    padding: 6px 12px;
  }
  .wrap {
    height: 100%;
    max-width: 1680px;
    margin: 0 auto;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }

  /* === TOP SECTION: REAL-TIME OCCUPANCY KPIs + LOT SWITCHER === */
  .top-panel {
    flex: 0 0 auto;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 7px 12px;
    display: flex;
    flex-direction: column;
    gap: 6px;
    box-shadow: 0 4px 18px rgba(0,0,0,0.35);
  }
  .stats-row {
    display: flex;
    flex-wrap: nowrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }
  .lot-heading {
    flex: 0 0 auto;
    display: flex; flex-direction: column; gap: 1px;
  }
  .lot-heading .eyebrow {
    font-size: 10px; color: var(--blue); font-weight: 700; letter-spacing: 0.5px; text-transform: uppercase;
  }
  .lot-heading h1 { font-size: 18px; font-weight: 800; line-height: 1.15; }
  .kpi-strip {
    flex: 0 0 auto;
    display: flex; flex-wrap: nowrap; align-items: stretch; gap: 8px; justify-content: center;
  }
  .kpi-box {
    background: var(--card2);
    border: 1px solid #1f2f4d;
    border-radius: 10px;
    padding: 4px 14px;
    min-width: 104px;
    text-align: center;
    display: flex; flex-direction: column; justify-content: center;
  }
  .kpi-box .lbl { font-size: 11px; color: var(--muted); font-weight: 600; }
  .kpi-box .num { font-size: 24px; font-weight: 800; line-height: 1.05; margin-top: 1px; font-variant-numeric: tabular-nums; }
  .kpi-box.free { border-color: rgba(34,197,94,0.45); background: rgba(20,83,45,0.22); }
  .kpi-box.free .num { color: var(--green); }
  .kpi-box.occ { border-color: rgba(239,68,68,0.45); background: rgba(127,29,29,0.22); }
  .kpi-box.occ .num { color: var(--red); }
  .kpi-box.total .num { color: #e2e8f0; }
  .kpi-box.rate { min-width: 165px; text-align: left; }
  .rate-top { display: flex; justify-content: space-between; align-items: baseline; }
  .rate-top .num { font-size: 20px; color: var(--amber); margin-top: 0; }
  .bar-bg { height: 7px; background: #070d18; border-radius: 999px; overflow: hidden; margin-top: 4px; border: 1px solid #1e2d47; }
  .bar-fill { height: 100%; width: 0%; background: linear-gradient(90deg, #22c55e, #f59e0b, #ef4444); transition: width 0.35s ease; }

  .nav-row {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 8px; padding-top: 5px; border-top: 1px solid #1c2a44;
  }
  .lot-tabs { display: flex; flex-wrap: wrap; gap: 6px; }
  .lot-tab {
    padding: 5px 12px; border-radius: 8px; border: 1px solid var(--border);
    background: var(--card2); color: #cbd5e1; font-size: 13px; font-weight: 700;
    cursor: pointer; transition: all 0.15s ease; display: inline-flex; align-items: center; gap: 6px;
  }
  .lot-tab:hover { background: #1a2944; border-color: #3b5582; color: #fff; }
  .lot-tab.active {
    background: linear-gradient(135deg, #1d4ed8, #0284c7);
    border-color: #60a5fa; color: #ffffff;
    box-shadow: 0 0 12px rgba(56,189,248,0.28);
  }
  .lot-tab .cnt {
    font-size: 11px; padding: 1px 6px; border-radius: 999px; background: rgba(255,255,255,0.14);
  }
  .status-pill {
    flex: 0 1 auto;
    min-width: 0;
    max-width: 240px;
    display: inline-flex; align-items: center; gap: 7px;
    padding: 5px 11px; border-radius: 999px; font-size: 12px; font-weight: 600;
    background: var(--card2); border: 1px solid var(--border);
  }
  .status-pill .dot { flex: 0 0 auto; }
  #status-text {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .dot { width: 9px; height: 9px; border-radius: 50%; background: var(--green); box-shadow: 0 0 8px var(--green); }
  .dot.backup { background: var(--blue); box-shadow: 0 0 8px var(--blue); }

  /* === SCHEDULED STATS STRIP (DISTINCT FROM TOP LIVE KPI) === */
  .sched-strip {
    display: flex;
    flex-wrap: nowrap;
    align-items: center;
    gap: 6px;
    padding-top: 4px;
    border-top: 1px dashed #1c2a44;
  }
  .sched-head {
    font-size: 11px;
    font-weight: 700;
    color: var(--blue);
    background: rgba(56,189,248,0.12);
    border: 1px solid rgba(56,189,248,0.3);
    border-radius: 6px;
    padding: 2px 7px;
    white-space: nowrap;
  }
  .sched-list {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 6px;
    flex: 1;
  }
  .sched-card {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    background: var(--card2);
    border: 1px solid #1e2e4a;
    border-radius: 8px;
    padding: 3px 8px;
    font-size: 11px;
    min-width: 0;
  }
  .sched-card.stale {
    border-color: rgba(245,158,11,0.45);
    background: rgba(120,53,15,0.16);
  }
  .sched-card.stale .sched-main,
  .sched-card.stale .sched-meta {
    color: #cbd5e1;
  }
  .sched-card.nodata {
    border-color: #27344d;
    opacity: 0.85;
  }
  .sched-left {
    display: flex;
    align-items: baseline;
    gap: 6px;
    min-width: 0;
    white-space: nowrap;
  }
  .sched-lot { font-weight: 700; color: #e2e8f0; }
  .sched-main { font-weight: 800; color: var(--green); font-variant-numeric: tabular-nums; }
  .sched-card.nodata .sched-main { color: var(--muted); }
  .sched-right {
    display: flex;
    align-items: center;
    gap: 6px;
    min-width: 0;
    white-space: nowrap;
  }
  .sched-meta { color: var(--muted); font-size: 11px; font-variant-numeric: tabular-nums; }
  .sched-badge {
    font-size: 11px;
    font-weight: 700;
    padding: 1px 6px;
    border-radius: 999px;
    background: rgba(34,197,94,0.16);
    color: #86efac;
    border: 1px solid rgba(34,197,94,0.3);
    overflow: hidden;
    text-overflow: ellipsis;
    max-width: 155px;
  }
  .sched-badge.warn {
    background: rgba(245,158,11,0.18);
    color: #fcd34d;
    border-color: rgba(245,158,11,0.38);
  }
  .sched-badge.dark {
    background: rgba(100,116,139,0.25);
    color: #cbd5e1;
    border-color: rgba(148,163,184,0.35);
  }
  .sched-badge.muted {
    background: rgba(51,65,85,0.45);
    color: #94a3b8;
    border-color: rgba(71,85,105,0.5);
  }

  /* === MAIN 3-COLUMN WORKSPACE: LEFT METRICS | CENTER HERO VIDEO | RIGHT CONTROLS === */
  .main-grid {
    flex: 1 1 0;
    min-height: 0;
    display: grid;
    grid-template-columns: 215px minmax(0, 1fr) 225px;
    gap: 8px;
  }
  .side-panel {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 10px;
    display: flex;
    flex-direction: column;
    gap: 8px;
    overflow-y: auto;
    min-height: 0;
  }
  .side-title {
    font-size: 11px;
    font-weight: 800;
    color: var(--blue);
    letter-spacing: 0.5px;
    text-transform: uppercase;
    padding-bottom: 5px;
    border-bottom: 1px solid #1c2a44;
  }
  .side-sub {
    font-size: 11px;
    font-weight: 700;
    color: var(--muted);
    padding-top: 6px;
    border-top: 1px dashed #1c2a44;
  }
  .video-card {
    position: relative;
    height: 100%;
    min-height: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    background: #04070e;
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
    box-shadow: 0 10px 28px rgba(0,0,0,0.45);
  }
  .video-card img {
    width: 100%;
    height: 100%;
    display: block;
    object-fit: contain;
    background: #03060c;
  }
  .video-card:fullscreen,
  .video-card:-webkit-full-screen {
    width: 100vw;
    height: 100vh;
    border: none;
    border-radius: 0;
    background: #000;
  }
  .fs-hud {
    position: absolute;
    top: 16px;
    left: 16px;
    z-index: 12;
    display: none;
    align-items: center;
    gap: 12px;
    padding: 10px 16px;
    border-radius: 12px;
    background: rgba(8, 15, 29, 0.78);
    border: 1px solid rgba(56, 189, 248, 0.35);
    backdrop-filter: blur(6px);
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.5);
  }
  .video-card:fullscreen .fs-hud,
  .video-card:-webkit-full-screen .fs-hud {
    display: flex;
  }
  .fs-hud-lot {
    font-size: 16px;
    font-weight: 800;
    color: #f8fafc;
    padding-right: 10px;
    border-right: 1px solid rgba(148, 163, 184, 0.3);
  }
  .fs-hud-item {
    display: flex;
    align-items: baseline;
    gap: 6px;
  }
  .fs-hud-item .lbl { font-size: 12px; color: var(--muted); font-weight: 700; }
  .fs-hud-item .num { font-size: 28px; font-weight: 900; line-height: 1; font-variant-numeric: tabular-nums; }
  .fs-hud-item.free .num { color: var(--green); }
  .fs-hud-item.occ .num { color: var(--red); }
  .fs-hud-meta { font-size: 13px; color: var(--amber); font-weight: 700; font-variant-numeric: tabular-nums; }
  .pause-badge {
    position: absolute;
    top: 12px;
    right: 12px;
    z-index: 12;
    display: none;
    align-items: center;
    gap: 6px;
    padding: 5px 12px;
    border-radius: 999px;
    background: rgba(120, 53, 15, 0.88);
    border: 1px solid rgba(245, 158, 11, 0.7);
    color: #fef3c7;
    font-size: 12px;
    font-weight: 700;
    backdrop-filter: blur(4px);
  }
  .pause-badge.show { display: inline-flex; }
  .video-actions {
    position: absolute;
    right: 12px;
    bottom: 12px;
    z-index: 12;
    display: inline-flex;
    align-items: center;
    gap: 8px;
  }
  .fs-btn {
    width: 38px;
    height: 38px;
    border-radius: 9px;
    border: 1px solid rgba(148, 163, 184, 0.35);
    background: rgba(8, 15, 29, 0.74);
    color: #f8fafc;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    backdrop-filter: blur(4px);
    transition: all 0.15s ease;
    opacity: 0.88;
  }
  .fs-btn:hover {
    opacity: 1;
    background: rgba(14, 116, 144, 0.90);
    border-color: var(--blue);
    transform: scale(1.05);
  }
  .fs-btn.paused {
    background: rgba(180, 83, 9, 0.90);
    border-color: var(--amber);
  }
  .fs-btn svg { width: 20px; height: 20px; fill: none; stroke: currentColor; stroke-width: 2.2; stroke-linecap: round; stroke-linejoin: round; }
  .video-loading {
    position: absolute;
    inset: 0;
    display: none;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 12px;
    background: rgba(5, 11, 22, 0.80);
    backdrop-filter: blur(4px);
    z-index: 10;
    padding: 20px;
    text-align: center;
  }
  .video-loading.show { display: flex; }
  .spinner {
    width: 46px;
    height: 46px;
    border: 4px solid rgba(56, 189, 248, 0.22);
    border-top-color: var(--blue);
    border-radius: 50%;
    animation: spin 0.85s linear infinite;
  }
  @keyframes spin { to { transform: rotate(360deg); } }
  .loading-title { font-size: 18px; font-weight: 800; color: #f8fafc; }
  .loading-sub { font-size: 14px; color: var(--blue); font-weight: 600; max-width: 560px; }
  .loading-elapsed { font-size: 12px; color: var(--muted); font-variant-numeric: tabular-nums; }

  /* === SIDEBAR METRICS & CONTROLS === */
  .metrics-col {
    display: flex; flex-direction: column; gap: 6px; font-size: 12px;
  }
  .m-chip {
    display: flex; flex-direction: column; gap: 2px;
    background: var(--card2); border: 1px solid #1e2e4a; border-radius: 9px; padding: 6px 10px;
  }
  .m-chip .k { color: var(--muted); font-size: 11px; }
  .m-chip .v { font-weight: 800; font-size: 13.5px; color: #f8fafc; font-variant-numeric: tabular-nums; white-space: nowrap; }
  .m-chip .v.hl { color: var(--blue); }

  .controls-col {
    display: flex; flex-direction: column; gap: 7px;
  }
  .ctrl-btn {
    width: 100%; text-align: left;
    padding: 8px 11px; border-radius: 9px; border: 1px solid var(--border);
    background: var(--card2); color: var(--text); font-size: 12px; font-weight: 700;
    cursor: pointer; transition: all 0.15s ease;
  }
  .ctrl-btn:hover:not(:disabled) { background: #1c2c49; }
  .ctrl-btn.live-on { background: #14532d; border-color: #22c55e; color: #dcfce7; }
  .ctrl-btn.backup-on { background: #0c4a6e; border-color: #38bdf8; color: #e0f2fe; }
  .ctrl-btn.box-on { background: #713f12; border-color: #f59e0b; color: #fef3c7; }
  .ctrl-btn.line-btn { background: #064e3b; border-color: #10b981; color: #d1fae5; }
  .ctrl-btn.line-btn:hover:not(:disabled) { background: #065f46; }
  .ctrl-btn:disabled { opacity: 0.52; cursor: not-allowed; }
  .ctrl-select {
    width: 100%;
    padding: 7px 10px; border-radius: 9px; border: 1px solid var(--border);
    background: var(--card2); color: var(--text); font-size: 12px; font-weight: 700;
    cursor: pointer; outline: none;
  }
  .ctrl-select:hover { border-color: var(--blue); }
  .ctrl-select.active { border-color: #38bdf8; background: #0c4a6e; color: #e0f2fe; }
  .line-status {
    font-size: 11px;
    font-weight: 600;
    color: var(--muted);
    line-height: 1.35;
    word-break: break-word;
    min-height: 16px;
  }
  .line-status.ok { color: #86efac; }
  .line-status.err { color: #fca5a5; }
  .line-status.busy { color: var(--blue); }

  .conf-wrap {
    display: flex; flex-direction: column; gap: 5px; font-size: 12px; color: var(--muted);
    background: var(--card2); border: 1px solid #1e2e4a; border-radius: 9px; padding: 7px 10px;
  }
  .conf-top { display: flex; justify-content: space-between; align-items: center; }
  .conf-wrap input { width: 100%; }
  .legend-col {
    display: flex; flex-direction: column; gap: 5px; font-size: 11px; color: var(--muted);
    padding-top: 6px; border-top: 1px dashed #1d2b45; line-height: 1.35;
  }
  .meta-foot {
    margin-top: auto;
    font-size: 11px;
    color: #64748b;
    line-height: 1.5;
    padding-top: 6px;
    border-top: 1px dashed #1d2b45;
    white-space: pre-line;
    word-break: break-word;
  }
  .lg-sq { display: inline-block; width: 9px; height: 9px; border-radius: 2px; vertical-align: -1px; margin-right: 5px; }
  .roi-link-btn {
    margin-top: auto;
    display: block;
    width: 100%;
    text-align: center;
    text-decoration: none;
    padding: 8px 10px;
    border-radius: 9px;
    border: 1px solid rgba(56, 189, 248, 0.4);
    background: rgba(14, 116, 144, 0.22);
    color: #7dd3fc;
    font-size: 12px;
    font-weight: 700;
    transition: all 0.15s ease;
  }
  .roi-link-btn:hover {
    background: rgba(14, 116, 144, 0.45);
    border-color: var(--blue);
    color: #fff;
  }

  @media (max-width: 1280px) {
    .main-grid { grid-template-columns: 178px minmax(0, 1fr) 190px; gap: 6px; }
    .side-panel { padding: 8px; gap: 6px; }
    .lot-heading { min-width: 170px; }
    .lot-heading h1 { font-size: 16px; }
    .kpi-box { padding: 3px 10px; min-width: 86px; }
    .kpi-box .num { font-size: 21px; }
    .kpi-box.rate { min-width: 140px; }
    .sched-card { padding: 2px 6px; font-size: 10.5px; gap: 4px; }
    .sched-meta { font-size: 10px; }
    .sched-badge { font-size: 10px; max-width: 110px; }
  }
  @media (max-width: 760px) {
    html, body { height: auto; overflow-y: auto; }
    .wrap { height: auto; }
    .main-grid { grid-template-columns: 1fr; }
    .video-card { order: -1; min-height: 260px; height: auto; }
    .video-card img { height: auto; max-height: 55vh; }
    .sched-strip { flex-wrap: wrap; }
    .sched-list { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
<div class="wrap">

  <!-- TOP: SINGLE-ROW LOT SWITCHER + REAL-TIME KPIs + STATUS -->
  <section class="top-panel">
    <div class="stats-row">
      <div class="lot-heading">
        <div class="eyebrow">KNEO Pi · KL730 NPU INT8 即時辨識系統</div>
        <div class="lot-tabs" id="lot-tabs" style="margin-top:3px">
          <button class="lot-tab" data-lot="lublin" onclick="selectLot('lublin')">波蘭 Lublin 賣場</button>
          <button class="lot-tab" data-lot="tenguyama" onclick="selectLot('tenguyama')">草津天狗山</button>
          <button class="lot-tab" data-lot="matsumoto" onclick="selectLot('matsumoto')">信州松本機場</button>
        </div>
      </div>

      <div class="kpi-strip" style="justify-content:center">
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
      </div>

      <div class="status-pill">
        <span class="dot" id="status-dot"></span>
        <span id="status-text">連線中...</span>
      </div>
    </div>
  </section>

  <!-- MAIN 3-COLUMN WORKSPACE: LEFT TELEMETRY | CENTER HERO VIDEO | RIGHT CONTROLS -->
  <main class="main-grid">
    <!-- LEFT SIDEBAR: KL730 METRICS + LEGEND -->
    <aside class="side-panel">
      <div class="side-title">KL730 推論監控</div>
      <div class="metrics-col">
        <div class="m-chip"><span class="k">KL730 NPU</span><span class="v hl" id="npu-ms">-- ms</span></div>
        <div class="m-chip"><span class="k">端到端推論</span><span class="v hl" id="e2e-ms">-- ms</span></div>
        <div class="m-chip"><span class="k">畫面更新</span><span class="v" id="stream-fps">-- FPS</span></div>
        <div class="m-chip"><span class="k">偵測車輛</span><span class="v" id="veh-cnt">-- 台</span></div>
      </div>

      <div class="side-sub">偵測參數</div>
      <div class="controls-col">
        <button class="ctrl-btn" id="btn-boxes" onclick="toggleBoxes()">🔍 偵測藍框＋錨點：關</button>
        <div class="conf-wrap">
          <div class="conf-top"><span>信心門檻 Conf</span><strong id="conf-label" style="color:#f8fafc">0.30</strong></div>
          <input type="range" id="conf-slider" min="0.15" max="0.65" step="0.05" value="0.30" oninput="onConfInput(this.value)" onchange="applyConf(this.value)">
        </div>
      </div>

      <div class="meta-foot" id="updated-at">更新時間：--</div>
    </aside>

    <!-- CENTER: LARGE HERO LIVE VIDEO -->
    <section class="video-card" id="video-card">
      <img id="stream-img" src="/stream.mjpg" alt="KNEO Pi Live Stream" ondblclick="toggleFullscreen()">
      <div class="fs-hud" id="fs-hud">
        <span class="fs-hud-lot" id="fs-lot-name">信州松本機場第二停車場</span>
        <div class="fs-hud-item free"><span class="lbl">目前空位</span><span class="num" id="fs-free">--</span></div>
        <div class="fs-hud-item occ"><span class="lbl">已停車位</span><span class="num" id="fs-occ">--</span></div>
        <span class="fs-hud-meta" id="fs-rate">--</span>
      </div>
      <div class="pause-badge" id="pause-badge">⏸ 畫面已暫停（點擊 ▶ 或空白鍵繼續）</div>
      <div class="video-actions">
        <button class="fs-btn" id="btn-pause" onclick="togglePause()" title="暫停／繼續畫面（空白鍵）" aria-label="暫停或繼續畫面">
          <svg id="icon-pause" viewBox="0 0 24 24"><rect x="6" y="4" width="4" height="16" rx="1"/><rect x="14" y="4" width="4" height="16" rx="1"/></svg>
          <svg id="icon-play" viewBox="0 0 24 24" style="display:none"><polygon points="6,4 20,12 6,20"/></svg>
        </button>
        <button class="fs-btn" id="btn-fullscreen" onclick="toggleFullscreen()" title="全螢幕顯示（按 ESC 還原）" aria-label="全螢幕切換">
          <svg id="fs-icon-expand" viewBox="0 0 24 24"><path d="M8 3H5a2 2 0 0 0-2 2v3m18 0V5a2 2 0 0 0-2-2h-3m0 18h3a2 2 0 0 0 2-2v-3M3 16v3a2 2 0 0 0 2 2h3"/></svg>
          <svg id="fs-icon-exit" viewBox="0 0 24 24" style="display:none"><path d="M4 14h6v6m10-10h-6V4m0 6 7-7M3 21l7-7"/></svg>
        </button>
      </div>
      <div class="video-loading" id="video-loading">
        <div class="spinner"></div>
        <div class="loading-title" id="loading-title">正在切換影像來源...</div>
        <div class="loading-sub" id="loading-sub">連線與解析串流中，請稍候</div>
        <div class="loading-elapsed" id="loading-elapsed">已等待 0 秒</div>
      </div>
    </section>

    <!-- RIGHT SIDEBAR: INTERACTIVE CONTROLS & LINE PUSH -->
    <aside class="side-panel">
      <div class="side-title">影像來源與控制</div>
      <div class="controls-col">
        <button class="ctrl-btn" id="btn-live" onclick="switchMode('live')">📡 LIVE 即時直播</button>
        <button class="ctrl-btn" id="btn-backup" onclick="switchMode('backup')">🎬 白天實景備援 (NPU)</button>
        <select class="ctrl-select" id="backup-date-select" onchange="selectBackupDate(this.value)" title="選擇備援影片日期" style="display:none"></select>
      </div>

      <div class="side-sub">LINE 即時推播</div>
      <div class="controls-col">
        <button class="ctrl-btn line-btn" id="btn-line-send" onclick="sendToLine()" disabled>📩 尚未設定 LINE</button>
        <div class="line-status" id="line-status-msg"></div>
      </div>

      <div class="legend-col">
        <span><span class="lg-sq" style="background:#37d24b"></span>綠色：空位 ROI</span>
        <span><span class="lg-sq" style="background:#f0372d"></span>紅色：已佔用 ROI</span>
        <span><span class="lg-sq" style="background:#32d7ff"></span>淺藍框＋黃點（選開）：偵測車輛與車底接地錨點</span>
      </div>

      <a class="roi-link-btn" href="/roi" target="_blank" rel="noopener" title="開啟 2D 透視 ROI 車格標定畫面（新分頁）">📐 ROI 車格設定畫面 ↗</a>
    </aside>
  </main>

</div>

<script>
let currentShowBoxes = false;
let isPaused = false;
let switchStartedAt = 0;
let pendingSwitch = false;
let elapsedTimer = null;
const LOT_NAMES = {
  lublin: '波蘭 Lublin 賣場停車場',
  tenguyama: '草津天狗山停車場一號',
  matsumoto: '信州松本機場第二停車場'
};

function showLoading(title, sub) {
  const el = document.getElementById('video-loading');
  if (!switchStartedAt) switchStartedAt = Date.now();
  if (title) document.getElementById('loading-title').textContent = title;
  if (sub) document.getElementById('loading-sub').textContent = sub;
  updateElapsedText();
  el.classList.add('show');
  if (!elapsedTimer) {
    elapsedTimer = setInterval(updateElapsedText, 500);
  }
}

function hideLoading() {
  pendingSwitch = false;
  switchStartedAt = 0;
  document.getElementById('video-loading').classList.remove('show');
  if (elapsedTimer) {
    clearInterval(elapsedTimer);
    elapsedTimer = null;
  }
}

function updateElapsedText() {
  if (!switchStartedAt) return;
  const sec = Math.max(0, Math.floor((Date.now() - switchStartedAt) / 1000));
  document.getElementById('loading-elapsed').textContent = `已等待 ${sec} 秒（解析直播串流與首幀推論通常需 5～25 秒）`;
}

function resumeVideo() {
  if (!isPaused) return;
  isPaused = false;
  document.getElementById('stream-img').src = '/stream.mjpg?t=' + Date.now();
  document.getElementById('pause-badge').classList.remove('show');
  document.getElementById('icon-pause').style.display = 'block';
  document.getElementById('icon-play').style.display = 'none';
  document.getElementById('btn-pause').classList.remove('paused');
}

function togglePause() {
  if (isPaused) {
    resumeVideo();
  } else {
    isPaused = true;
    document.getElementById('stream-img').src = '/snapshot.jpg?t=' + Date.now();
    document.getElementById('pause-badge').classList.add('show');
    document.getElementById('icon-pause').style.display = 'none';
    document.getElementById('icon-play').style.display = 'block';
    document.getElementById('btn-pause').classList.add('paused');
  }
}

document.addEventListener('keydown', (e) => {
  if (e.code === 'Space' && !['INPUT', 'SELECT', 'TEXTAREA', 'BUTTON'].includes(document.activeElement?.tagName)) {
    e.preventDefault();
    togglePause();
  }
});

async function selectLot(lotKey) {
  resumeVideo();
  pendingSwitch = true;
  switchStartedAt = Date.now();
  showLoading(`正在切換至 ${LOT_NAMES[lotKey] || lotKey}...`, '正在解析即時串流與啟動解碼，請稍候');
  await fetch('/api/switch', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({lot: lotKey})
  });
  pollStatus();
}

async function switchMode(mode) {
  resumeVideo();
  pendingSwitch = true;
  switchStartedAt = Date.now();
  const modeLabel = mode === 'live' ? 'LIVE 即時直播' : '白天實景備援 (NPU)';
  showLoading(`正在切換至 ${modeLabel}...`, '正在重新連線並等待首張畫面');
  const sel = document.getElementById('backup-date-select');
  const body = mode === 'backup' && sel && sel.value ? {mode, backup_date: sel.value} : {mode};
  await fetch('/api/switch', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body)
  });
  pollStatus();
}

async function selectBackupDate(dateStr) {
  if (!dateStr) return;
  resumeVideo();
  pendingSwitch = true;
  switchStartedAt = Date.now();
  showLoading(`正在載入 ${dateStr} 白天實景備援...`, '正在切換備援影片並等待首張畫面');
  await fetch('/api/switch', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({mode: 'backup', backup_date: dateStr})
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

async function sendToLine() {
  const btn = document.getElementById('btn-line-send');
  const st = document.getElementById('line-status-msg');
  if (btn.disabled) return;
  btn.disabled = true;
  st.className = 'line-status busy';
  st.textContent = '傳送中...';
  try {
    const r = await fetch('/api/line/send', {method: 'POST'});
    const res = await r.json();
    if (!res.ok) {
      st.className = 'line-status err';
      st.textContent = res.message || '傳送失敗';
    }
  } catch (e) {
    st.className = 'line-status err';
    st.textContent = '傳送失敗：無法連線至看板後端';
  }
  pollStatus();
}

function renderLineStatus(d) {
  const btn = document.getElementById('btn-line-send');
  const st = document.getElementById('line-status-msg');
  const line = d.line || {configured: false, state: 'unconfigured', message: '尚未設定 LINE', cooldown_remaining: 0};
  if (!line.configured) {
    btn.disabled = true;
    btn.textContent = '📩 尚未設定 LINE';
    st.className = 'line-status';
    st.textContent = '';
    return;
  }
  const cd = Number(line.cooldown_remaining || 0);
  if (line.state === 'sending') {
    btn.disabled = true;
    btn.textContent = '⏳ 傳送中...';
    st.className = 'line-status busy';
    st.textContent = line.message || '傳送中...';
  } else {
    btn.disabled = cd > 0;
    btn.textContent = cd > 0 ? `📩 傳送車位到 LINE (${cd}s)` : '📩 傳送目前車位到 LINE';
    if (line.state === 'sent') {
      st.className = 'line-status ok';
      st.textContent = `✅ ${line.message}`;
    } else if (line.state === 'error') {
      st.className = 'line-status err';
      st.textContent = `❌ ${line.message}`;
    } else {
      st.className = 'line-status';
      st.textContent = '';
    }
    st.title = line.message || '';
  }
}

async function pollStatus() {
  try {
    const r = await fetch('/api/status', {cache: 'no-store'});
    const d = await r.json();
    if (!isPaused) {
      document.getElementById('free-val').textContent = d.free_spots;
      document.getElementById('occ-val').textContent = d.occupied_spots;
      document.getElementById('total-val').textContent = d.total_spots;
      document.getElementById('fs-lot-name').textContent = d.lot_name;
      document.getElementById('fs-free').textContent = d.free_spots;
      document.getElementById('fs-occ').textContent = d.occupied_spots;
      document.getElementById('fs-rate').textContent = `/ ${d.total_spots} 格 (${d.occupancy_pct}%)`;

      document.getElementById('npu-ms').textContent = `${Math.round(d.npu_ms)} ms (${Math.round(d.npu_fps)} FPS)`;
      document.getElementById('e2e-ms').textContent = `${Math.round(d.e2e_ms)} ms (${Math.round(d.e2e_fps)} FPS)`;
      document.getElementById('stream-fps').textContent = `${Math.round(d.stream_fps)} FPS`;
      document.getElementById('veh-cnt').textContent = `${d.vehicles_detected} 台`;
      document.getElementById('updated-at').textContent = `模型：models_730.nef (6.75 MB)\n累計幀數：${d.frames_processed}\n更新：${d.updated_at || '--'}`;
    }
    const stEl = document.getElementById('status-text');
    stEl.textContent = d.status_msg;
    stEl.title = d.status_msg || '';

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

    const bSel = document.getElementById('backup-date-select');
    const dates = Array.isArray(d.backup_dates) ? d.backup_dates : [];
    if (dates.length > 0) {
      const sig = dates.join(',');
      if (bSel.dataset.sig !== sig) {
        bSel.dataset.sig = sig;
        bSel.innerHTML = '';
        for (const dt of dates) {
          const opt = document.createElement('option');
          opt.value = dt;
          opt.textContent = dt.slice(5).replace('-', '/') + ' 備援';
          bSel.appendChild(opt);
        }
      }
      if (d.requested_backup_date && bSel.value !== d.requested_backup_date) {
        bSel.value = d.requested_backup_date;
      }
      bSel.style.display = 'inline-block';
      bSel.className = d.active_mode === 'backup' ? 'ctrl-select active' : 'ctrl-select';
    } else {
      bSel.style.display = 'none';
    }

    currentShowBoxes = !!d.show_boxes;
    const bBox = document.getElementById('btn-boxes');
    bBox.textContent = currentShowBoxes ? '🔍 偵測藍框＋錨點：開' : '🔍 偵測藍框＋錨點：關';
    bBox.className = currentShowBoxes ? 'ctrl-btn box-on' : 'ctrl-btn';

    if (d.is_switching) {
      const targetName = LOT_NAMES[d.requested_lot] || d.requested_lot;
      const modeTxt = d.requested_mode === 'live' ? 'LIVE 即時直播' : '白天實景備援';
      showLoading(`正在載入 ${targetName}（${modeTxt}）`, d.status_msg || '解析與連線中...');
    } else if (!pendingSwitch || (d.lot_key === d.requested_lot && d.frame_mode === d.requested_mode)) {
      hideLoading();
    }

    renderLineStatus(d);
  } catch (e) {}
}

function renderScheduledStats(d) {
  const strip = document.getElementById('sched-strip');
  const listEl = document.getElementById('sched-list');
  if (!d.scheduled_stats_enabled || !Array.isArray(d.scheduled_stats) || d.scheduled_stats.length === 0) {
    strip.style.display = 'none';
    return;
  }
  strip.style.display = 'flex';
  listEl.innerHTML = '';
  for (const s of d.scheduled_stats) {
    const card = document.createElement('div');
    const noData = (s.free_spots === null || s.free_spots === undefined);
    const stale = !!s.is_stale;
    card.className = 'sched-card' + (stale ? ' stale' : '') + (noData ? ' nodata' : '');

    const left = document.createElement('div');
    left.className = 'sched-left';
    const lotSpan = document.createElement('span');
    lotSpan.className = 'sched-lot';
    lotSpan.textContent = s.lot_label;
    const mainSpan = document.createElement('span');
    mainSpan.className = 'sched-main';
    mainSpan.textContent = noData ? `尚無 / ${s.total_spots}` : `空位 ${s.free_spots}/${s.total_spots}`;
    left.appendChild(lotSpan);
    left.appendChild(mainSpan);

    const right = document.createElement('div');
    right.className = 'sched-right';
    const metaSpan = document.createElement('span');
    metaSpan.className = 'sched-meta';
    if (s.fetched_at) {
      const hhmm = s.fetched_at.slice(11, 16);
      const ageTxt = (s.age_minutes !== null && s.age_minutes !== undefined) ? `${s.age_minutes}分前` : '';
      metaSpan.textContent = `${hhmm}${ageTxt ? ' (' + ageTxt + ')' : ''}`;
      metaSpan.title = `台灣時間：${s.fetched_at}`;
    } else {
      metaSpan.textContent = '--';
    }

    const badge = document.createElement('span');
    let bCls = 'sched-badge';
    if (s.status === '連線失敗，顯示上次結果') bCls += ' warn';
    else if (s.status === '畫面過暗，無法判斷') bCls += ' dark';
    else if (s.status === '尚無資料') bCls += ' muted';
    else if (stale) bCls += ' warn';
    badge.className = bCls;
    badge.textContent = s.status || '尚無資料';
    if (s.error_msg) badge.title = s.error_msg;

    right.appendChild(metaSpan);
    right.appendChild(badge);
    card.appendChild(left);
    card.appendChild(right);
    listEl.appendChild(card);
  }
}

function toggleFullscreen() {
  const card = document.getElementById('video-card');
  const fsEl = document.fullscreenElement || document.webkitFullscreenElement;
  if (!fsEl) {
    if (card.requestFullscreen) card.requestFullscreen();
    else if (card.webkitRequestFullscreen) card.webkitRequestFullscreen();
  } else {
    if (document.exitFullscreen) document.exitFullscreen();
    else if (document.webkitExitFullscreen) document.webkitExitFullscreen();
  }
}

function updateFullscreenIcon() {
  const isFs = !!(document.fullscreenElement || document.webkitFullscreenElement);
  const exp = document.getElementById('fs-icon-expand');
  const ext = document.getElementById('fs-icon-exit');
  const btn = document.getElementById('btn-fullscreen');
  if (exp && ext) {
    exp.style.display = isFs ? 'none' : 'block';
    ext.style.display = isFs ? 'block' : 'none';
  }
  if (btn) {
    btn.title = isFs ? '退出全螢幕（按 ESC 還原）' : '全螢幕顯示（按 ESC 還原）';
  }
}
document.addEventListener('fullscreenchange', updateFullscreenIcon);
document.addEventListener('webkitfullscreenchange', updateFullscreenIcon);

setInterval(pollStatus, 550);
pollStatus();
</script>
</body>
</html>
"""


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_handler(
    engine: LiveInferenceEngine,
    grabber: MultiLotFrameGrabber,
    roi_dir: Path = DEFAULT_ROI_DIR,
):
    roi_tool_html = SCRIPT_DIR.parent / "roi_tool" / "index.html"
    roi_samples_dir = SCRIPT_DIR.parent / "roi_samples"
    if not roi_samples_dir.is_dir():
        roi_samples_dir = SCRIPT_DIR.parent / "停車場"

    def _safe_roi_path(lot_name: str) -> Path | None:
        clean = Path(lot_name).name
        if not clean or clean in (".", ".."):
            return None
        return roi_dir / f"{clean}.json"

    def _safe_sample_img(rel_path: str) -> Path | None:
        try:
            cand = (roi_samples_dir / rel_path).resolve()
            if roi_samples_dir.resolve() in cand.parents and cand.is_file():
                return cand
        except Exception:
            pass
        return None

    def _list_roi_lots() -> list[dict]:
        lots = []
        if not roi_samples_dir.is_dir():
            return lots
        for lot_dir in sorted(roi_samples_dir.iterdir()):
            if not lot_dir.is_dir():
                continue
            imgs = sorted(lot_dir.rglob("*.jpg"))
            if not imgs:
                continue
            rel_samples = [str(p.relative_to(roi_samples_dir)) for p in imgs[:30]]
            default_rel = rel_samples[0]
            roi_file = roi_dir / f"{lot_dir.name}.json"
            saved_spots = 0
            if roi_file.is_file():
                try:
                    saved_spots = len(json.loads(roi_file.read_text(encoding="utf-8")).get("spots", []))
                except Exception:
                    pass
            lots.append({
                "name": lot_dir.name,
                "total_images": len(imgs),
                "default_image": default_rel,
                "samples": rel_samples,
                "saved_spots": saved_spots,
            })
        return lots

    class DemoHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, obj, status: int = 200) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path in ("/", "/index.html"):
                body = DASHBOARD_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path in ("/roi", "/roi/"):
                if not roi_tool_html.is_file():
                    self.send_error(404, "ROI tool HTML not found on board")
                    return
                body = roi_tool_html.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/api/lots":
                self._send_json({"lots": _list_roi_lots(), "roi_dir": str(roi_dir)})
                return

            if path == "/api/image":
                rel = qs.get("path", [""])[0]
                img_p = _safe_sample_img(rel)
                if not img_p:
                    self._send_json({"error": "Image not found"}, status=404)
                    return
                data = img_p.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if path == "/api/roi":
                lot_name = qs.get("lot", [""])[0]
                roi_path = _safe_roi_path(lot_name)
                if not roi_path:
                    self._send_json({"error": "Invalid lot name"}, status=400)
                    return
                if not roi_path.is_file():
                    self._send_json({"lot_name": lot_name, "spots": []})
                    return
                try:
                    self._send_json(json.loads(roi_path.read_text(encoding="utf-8")))
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=500)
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
                backup_date = payload.get("backup_date")
                grabber.switch(lot_key=lot, mode=mode, backup_date=backup_date)
                body = json.dumps({"ok": True, "lot": lot, "mode": mode, "backup_date": backup_date}).encode("utf-8")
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

            if path == "/api/roi":
                lot_name = payload.get("lot_name", "")
                roi_path = _safe_roi_path(lot_name)
                if not roi_path:
                    self._send_json({"error": "Invalid lot_name"}, status=400)
                    return
                w = int(payload.get("image_width") or 0)
                h = int(payload.get("image_height") or 0)
                ref_img = payload.get("reference_image", "")
                if (w <= 0 or h <= 0) and ref_img:
                    p = _safe_sample_img(ref_img)
                    if p:
                        im = cv2.imread(str(p))
                        if im is not None:
                            h, w = im.shape[:2]
                spots_out = []
                for idx, sp in enumerate(payload.get("spots", []), start=1):
                    pts = [[round(float(x), 1), round(float(y), 1)] for x, y in sp.get("points", [])]
                    if len(pts) < 3:
                        continue
                    pts_norm = [[round(x / w, 6), round(y / h, 6)] for x, y in pts] if (w > 0 and h > 0) else []
                    spots_out.append({
                        "id": sp.get("id") or f"S{idx:03d}",
                        "points": pts,
                        "points_norm": pts_norm,
                    })
                out_doc = {
                    "lot_name": lot_name,
                    "reference_image": ref_img,
                    "image_width": w,
                    "image_height": h,
                    "spot_count": len(spots_out),
                    "updated_at": datetime.now(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M:%S"),
                    "spots": spots_out,
                }
                roi_dir.mkdir(parents=True, exist_ok=True)
                bak = roi_path.with_suffix(".json.bak")
                if roi_path.is_file() and not bak.exists():
                    shutil.copy2(roi_path, bak)
                tmp = roi_path.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(out_doc, ensure_ascii=False, indent=2), encoding="utf-8")
                os.replace(tmp, roi_path)
                # Hot-reload ROI spots in live inference engine immediately
                for lot_cfg in engine.lots_by_key.values():
                    if lot_cfg.get("roi_file") == roi_path.name:
                        lot_cfg["spots"] = spots_out
                        print(f"[ROI] Hot-reloaded {roi_path.name} ({len(spots_out)} spots)", flush=True)
                self._send_json({
                    "ok": True,
                    "saved_path": str(roi_path),
                    "spot_count": len(spots_out),
                    "updated_at": out_doc["updated_at"],
                })
                return

            if path == "/api/line/send":
                if engine.line_client is None:
                    res = {"ok": False, "state": "unconfigured", "message": "尚未設定 LINE"}
                else:
                    res = engine.line_client.send_current_async(engine.get_telemetry())
                body = json.dumps(res, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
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
    parser.add_argument("--no-scheduled-stats", action="store_true", help="Disable background scheduled 3-lot stats (also disables auto LINE alerts)")
    parser.add_argument("--enable-line-alerts", action="store_true", help="Enable state-change auto LINE alerts (default: off)")
    parser.add_argument("--alert-full-pct", type=float, default=10.0, help="Nearly-full free ratio threshold %% (default: 10)")
    parser.add_argument("--alert-recover-pct", type=float, default=20.0, help="Recovery free ratio threshold %% (default: 20)")
    parser.add_argument("--alert-fail-streak", type=int, default=3, help="Consecutive fetch failures before offline alert (default: 3)")
    parser.add_argument("--alert-cooldown-min", type=float, default=30.0, help="Per-lot same-type alert cooldown in minutes (default: 30)")
    parser.add_argument("--alert-daily-limit", type=int, default=5, help="Max auto LINE alerts per day (default: 5)")
    parser.add_argument("--stats-db", type=Path, default=DEFAULT_STATS_DB, help="SQLite path for scheduled stats")
    parser.add_argument("--stats-interval", type=float, default=600.0, help="Scheduled stats interval seconds (default: 600)")
    parser.add_argument("--stats-init-delay", type=float, default=60.0, help="Initial delay before first scheduled round (default: 60)")
    parser.add_argument("--line-config", type=Path, default=DEFAULT_LINE_CONFIG, help="Path to chmod-600 line_config.env")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    meta = json.loads(args.meta.read_text(encoding="utf-8")) if args.meta.exists() else {}

    lots_by_key: dict[str, dict] = {}
    backup_dir = SCRIPT_DIR / "backup_videos"
    for cfg in LOT_CONFIGS:
        roi_path = args.roi_dir / cfg["roi_file"]
        roi_doc = json.loads(roi_path.read_text(encoding="utf-8"))
        backup_path = SCRIPT_DIR / cfg["backup_file"]
        backup_videos: dict[str, Path] = {}
        if backup_dir.is_dir():
            prefix = f"{cfg['key']}_"
            for mp4 in sorted(backup_dir.glob(f"{prefix}*.mp4"), reverse=True):
                d_str = mp4.stem[len(prefix):]
                if d_str:
                    backup_videos[d_str] = mp4
        lots_by_key[cfg["key"]] = {
            **cfg,
            "spots": roi_doc["spots"],
            "backup_path": backup_path if backup_path.exists() else None,
            "backup_videos": backup_videos,
        }
        print(
            f"[Init] Lot '{cfg['key']}': {cfg['full_name']} "
            f"({len(roi_doc['spots'])} spots, backup={'YES' if (backup_path.exists() or backup_videos) else 'NO'}, "
            f"dated_backups={list(backup_videos.keys())})"
        )

    line_client = LinePushClient(config_path=args.line_config)
    print(
        f"[Init] LINE push client: configured={'YES' if line_client.is_configured() else 'NO'} "
        f"(config={args.line_config})"
    )

    backend = KneronPlusBackend(
        args.nef,
        target="kl730",
        img_size=int(meta.get("img_size", 640)),
        kp_mode=args.kp_mode,
    )
    npu_arbiter = NpuArbiter(backend)
    stats_worker = None
    alert_manager = None
    if not args.no_scheduled_stats:
        alerts_enabled = bool(args.enable_line_alerts)
        alert_manager = AutoAlertManager(
            db_path=args.stats_db,
            line_client=line_client,
            enabled=alerts_enabled,
            full_pct=args.alert_full_pct,
            recover_pct=args.alert_recover_pct,
            fail_streak=args.alert_fail_streak,
            cooldown_min=args.alert_cooldown_min,
            daily_limit=args.alert_daily_limit,
        )
        print(
            f"[Init] AutoAlertManager: enabled={'YES' if alerts_enabled else 'NO (default off)'} "
            f"full<={args.alert_full_pct}% recover>={args.alert_recover_pct}% "
            f"fail_streak={args.alert_fail_streak} cooldown={args.alert_cooldown_min}m "
            f"daily_limit={args.alert_daily_limit}"
        )
        stats_worker = ScheduledStatsWorker(
            npu_arbiter=npu_arbiter,
            lots_by_key=lots_by_key,
            db_path=args.stats_db,
            img_size=int(meta.get("img_size", 640)),
            strides=meta.get("strides", DEFAULT_STRIDES),
            anchors_px=meta.get("anchors_px", DEFAULT_ANCHORS_PX),
            nc=int(meta.get("nc", 1)),
            interval_sec=args.stats_interval,
            init_delay_sec=args.stats_init_delay,
            on_lot_result=alert_manager.evaluate_lot_result,
        )
        print(
            f"[Init] ScheduledStatsWorker enabled: db={args.stats_db} "
            f"init_delay={args.stats_init_delay}s interval={args.stats_interval}s"
        )
    else:
        print("[Init] ScheduledStatsWorker & AutoAlertManager disabled (--no-scheduled-stats)")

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
        npu_arbiter=npu_arbiter,
        stats_worker=stats_worker,
        line_client=line_client,
        img_size=int(meta.get("img_size", 640)),
        strides=meta.get("strides", DEFAULT_STRIDES),
        anchors_px=meta.get("anchors_px", DEFAULT_ANCHORS_PX),
        nc=int(meta.get("nc", 1)),
        conf=args.conf,
        show_boxes=args.show_boxes,
    )

    server = ThreadedHTTPServer((args.host, args.port), make_handler(engine, grabber, roi_dir=args.roi_dir))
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
        if stats_worker is not None:
            stats_worker.stop()
        engine.stop()
        grabber.stop()
        backend.close()


if __name__ == "__main__":
    main()
