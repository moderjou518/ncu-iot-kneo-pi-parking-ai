#!/opt/homebrew/bin/python3
"""
24/7 Parking Lot Live Image Collector for macOS (launchd).

Features:
- Config-driven multi-camera support (per-camera interval_minutes, enabled, filters)
- Resolves tw.live camera pages dynamically (YouTube Live, HLS .m3u8, MJPEG, HTTP JPEG)
  as well as direct YouTube / RTSP / HLS / HTTP snapshot URLs
- Preserves original resolution, saves as:
    <output_base_dir>/<停車場名稱>/<YYYY-MM-DD>/<YYYYMMDD_HHMMSS>.jpg
- Skips identical/frozen frames (exact file SHA-256 or identical decoded frame)
- Optionally skips pitch-black unlit frames (calibrated to preserve IR night vision)
- Atomic writes + file locking so launchd runs never overlap or corrupt files
"""

import argparse
import base64
import fcntl
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "cameras.json"
STATE_PATH = BASE_DIR / ".collector_state.json"
LOCK_PATH = BASE_DIR / ".collector.lock"
LOG_DIR = BASE_DIR / "logs"
LOG_PATH = LOG_DIR / "collector.log"

FFMPEG = "/opt/homebrew/bin/ffmpeg"
FFPROBE = "/opt/homebrew/bin/ffprobe"
YT_DLP = "/opt/homebrew/bin/yt-dlp"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "zh-TW,zh;q=0.9,en;q=0.8",
}

# Re-resolve tw.live page every 6 hours (or immediately on capture failure)
RESOLVE_TTL_SECONDS = 6 * 3600
# Identical decoded frame threshold on 160x90 grayscale (0..255).
# Truly frozen frames have MAD ~= 0.0; live scenes with noise have MAD >= 0.4.
IDENTICAL_MAD_THRESHOLD = 0.15


def setup_logging(verbose: bool = False) -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("parking_collector")
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = RotatingFileHandler(LOG_PATH, maxBytes=5 * 1024 * 1024, backupCount=5, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    if verbose or sys.stdout.isatty():
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        logger.addHandler(sh)
    return logger


def load_json(path: Path, default: dict) -> dict:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def save_json_atomic(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def resolve_source(url: str) -> dict:
    """Resolve a camera URL into a concrete stream descriptor."""
    parsed = urllib.parse.urlparse(url)
    host = parsed.netloc.lower()

    # Direct YouTube URL
    if "youtube.com" in host or "youtu.be" in host:
        return {"kind": "youtube", "stream_url": url}

    # Direct RTSP / HLS
    if parsed.scheme in ("rtsp", "rtsps") or ".m3u8" in url.lower():
        return {"kind": "ffmpeg", "stream_url": url}

    # worldcam.live camera page (base64-encoded tokenized HLS stream in playerSettings)
    if "worldcam.live" in host:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=20) as resp:
            html = resp.read().decode("utf-8", errors="replace")
        m = re.search(r"playerSettings\s*=\s*(\{.*?\});", html)
        if not m:
            raise RuntimeError(f"Could not extract playerSettings from worldcam.live page: {url}")
        ps = json.loads(m.group(1))
        b64 = ps.get("source", "")
        if not b64:
            raise RuntimeError(f"Empty source in worldcam.live playerSettings: {url}")
        pad = "=" * ((4 - len(b64) % 4) % 4)
        stream_url = base64.b64decode(b64 + pad).decode("utf-8")
        return {
            "kind": "ffmpeg",
            "stream_url": stream_url,
            "referer": "https://worldcam.live/",
            "always_resolve": True,
        }

    # tw.live camera page
    if "tw.live" in host:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=20) as resp:
            html = resp.read().decode("utf-8", errors="replace")

        yt_m = re.search(r"youtube(?:-nocookie)?\.com/embed/([A-Za-z0-9_-]{11})", html)
        if yt_m:
            return {
                "kind": "youtube",
                "stream_url": f"https://www.youtube.com/watch?v={yt_m.group(1)}",
                "youtube_id": yt_m.group(1),
            }

        m3u8_m = re.search(r'(https?://[^"\'\s<>]+\.m3u8[^"\'\s<>]*)', html)
        if m3u8_m:
            return {"kind": "ffmpeg", "stream_url": m3u8_m.group(1).replace("&amp;", "&")}

        orig_m = re.search(r'data-original-src="([^"]+)"', html)
        if orig_m:
            src = orig_m.group(1).replace("&amp;", "&")
            cam_type_m = re.search(r'data-cam-type="([^"]+)"', html)
            cam_type = cam_type_m.group(1) if cam_type_m else ""
            kind = "ffmpeg" if cam_type in ("hls", "mjpeg", "video", "rtsp") else "http_image"
            return {"kind": kind, "stream_url": src}

        img_m = re.search(r'data-cam-img="([^"]+)"', html)
        if img_m:
            return {"kind": "http_image", "stream_url": img_m.group(1).replace("&amp;", "&")}

        raise RuntimeError(f"Could not extract stream source from tw.live page: {url}")

    # Default: direct HTTP image snapshot
    return {"kind": "http_image", "stream_url": url}


def capture_to_file(resolved: dict, out_path: Path, jpeg_quality: int = 2) -> None:
    """Capture a single original-resolution JPEG frame to out_path."""
    kind = resolved["kind"]
    stream_url = resolved["stream_url"]

    if kind == "youtube":
        yt_res = subprocess.run(
            [YT_DLP, "-f", "bestvideo/best", "-g", stream_url],
            capture_output=True,
            text=True,
            timeout=35,
        )
        if yt_res.returncode != 0 or not yt_res.stdout.strip():
            raise RuntimeError(f"yt-dlp failed: {yt_res.stderr.strip()[:250]}")
        media_url = yt_res.stdout.strip().splitlines()[0]
        ff_res = subprocess.run(
            [
                FFMPEG, "-y", "-loglevel", "error",
                "-i", media_url,
                "-frames:v", "1", "-q:v", str(jpeg_quality),
                str(out_path),
            ],
            capture_output=True,
            text=True,
            timeout=35,
        )
        if ff_res.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
            raise RuntimeError(f"ffmpeg capture failed: {ff_res.stderr.strip()[:250]}")
        return

    if kind == "ffmpeg":
        cmd = [FFMPEG, "-y", "-loglevel", "error"]
        if stream_url.startswith("http"):
            hdr = f"User-Agent: {HEADERS['User-Agent']}\r\n"
            if resolved.get("referer"):
                hdr += f"Referer: {resolved['referer']}\r\n"
            cmd += ["-headers", hdr]
        elif stream_url.startswith("rtsp"):
            cmd += ["-rtsp_transport", "tcp"]
        cmd += ["-i", stream_url, "-frames:v", "1", "-q:v", str(jpeg_quality), str(out_path)]
        ff_res = subprocess.run(cmd, capture_output=True, text=True, timeout=35)
        if ff_res.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
            raise RuntimeError(f"ffmpeg capture failed: {ff_res.stderr.strip()[:250]}")
        return

    # Direct HTTP snapshot
    req = urllib.request.Request(stream_url, headers={**HEADERS, "Referer": "https://tw.live/"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        raw = resp.read()
    if not raw:
        raise RuntimeError("Empty HTTP image response")
    # Ensure JPEG output preserving original resolution
    tmp_raw = out_path.with_suffix(".raw")
    tmp_raw.write_bytes(raw)
    try:
        if raw[:2] == b"\xff\xd8":
            os.replace(tmp_raw, out_path)
        else:
            ff_res = subprocess.run(
                [FFMPEG, "-y", "-loglevel", "error", "-i", str(tmp_raw), "-q:v", str(jpeg_quality), str(out_path)],
                capture_output=True, text=True, timeout=20,
            )
            if ff_res.returncode != 0:
                raise RuntimeError(f"Image conversion failed: {ff_res.stderr.strip()[:200]}")
    finally:
        if tmp_raw.exists():
            tmp_raw.unlink()


def analyze_frame(img_path: Path) -> dict:
    """Compute SHA-256, downscaled grayscale signature (160x90), and body brightness stats."""
    raw_bytes = img_path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()

    # Decode to 160x90 grayscale for both brightness & frozen-frame detection
    w, h = 160, 90
    gray = subprocess.check_output(
        [FFMPEG, "-v", "error", "-i", str(img_path), "-vf", f"scale={w}:{h},format=gray", "-f", "rawvideo", "-"],
        timeout=15,
    )
    if len(gray) != w * h:
        raise RuntimeError(f"Unexpected gray frame buffer size: {len(gray)}")

    # Ignore top 15% rows (camera banner / timestamp overlays) for brightness check
    body = gray[w * 14 :]
    body_mean = sum(body) / len(body)
    body_sorted = sorted(body)
    body_p95 = body_sorted[int(len(body_sorted) * 0.95)]

    return {
        "sha256": sha256,
        "bytes": len(raw_bytes),
        "gray_b64": base64.b64encode(gray).decode("ascii"),
        "gray_bytes": gray,
        "body_mean": round(body_mean, 2),
        "body_p95": int(body_p95),
    }


def frame_mad(gray_a: bytes, gray_b_b64: str) -> float:
    try:
        gray_b = base64.b64decode(gray_b_b64)
        if len(gray_a) != len(gray_b):
            return 255.0
        total = sum(abs(a - b) for a, b in zip(gray_a, gray_b))
        return total / len(gray_a)
    except Exception:
        return 255.0


def process_camera(cam: dict, cfg: dict, cam_state: dict, now_ts: float, force: bool, logger: logging.Logger) -> dict:
    defaults = cfg.get("defaults", {})
    cam_id = cam["id"]
    cam_name = cam["name"]
    interval_min = float(cam.get("interval_minutes", defaults.get("interval_minutes", 5)))
    skip_identical = bool(cam.get("skip_identical", defaults.get("skip_identical", True)))
    skip_black = bool(cam.get("skip_black", defaults.get("skip_black", True)))
    min_mean = float(cam.get("min_brightness_mean", defaults.get("min_brightness_mean", 35.0)))
    min_p95 = int(cam.get("min_brightness_p95", defaults.get("min_brightness_p95", 45)))
    jpeg_quality = int(cfg.get("jpeg_quality", 2))
    output_base = Path(cfg["output_base_dir"])

    last_attempt = float(cam_state.get("last_attempt_ts", 0))
    if not force and (now_ts - last_attempt) < (interval_min * 60 - 10):
        return cam_state

    new_state = dict(cam_state)
    new_state["name"] = cam_name
    new_state["last_attempt_ts"] = now_ts
    new_state["last_attempt_iso"] = datetime.fromtimestamp(now_ts).strftime("%Y-%m-%d %H:%M:%S")

    # Resolve stream source (with TTL cache, re-resolve automatically on failure or tokenized sources)
    resolved = new_state.get("resolved")
    resolved_ts = float(new_state.get("resolved_ts", 0))
    need_resolve = (
        not resolved
        or bool(resolved.get("always_resolve"))
        or (now_ts - resolved_ts) > RESOLVE_TTL_SECONDS
    )

    tmp_fd, tmp_name = tempfile.mkstemp(prefix=f"park_{cam_id}_", suffix=".jpg", dir=str(LOG_DIR))
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)

    try:
        last_err = None
        for attempt in range(2):
            try:
                if need_resolve or attempt > 0:
                    resolved = resolve_source(cam["url"])
                    new_state["resolved"] = resolved
                    new_state["resolved_ts"] = now_ts
                    need_resolve = False
                capture_to_file(resolved, tmp_path, jpeg_quality=jpeg_quality)
                last_err = None
                break
            except Exception as e:
                last_err = e
                logger.warning(f"[{cam_name}] capture attempt {attempt + 1} failed: {e}")
                need_resolve = True
                time.sleep(2)

        if last_err is not None:
            new_state["last_status"] = "error"
            new_state["last_error"] = str(last_err)
            new_state["consecutive_errors"] = int(new_state.get("consecutive_errors", 0)) + 1
            logger.error(f"[{cam_name}] failed after retries: {last_err}")
            return new_state

        metrics = analyze_frame(tmp_path)
        new_state["consecutive_errors"] = 0
        new_state["last_error"] = None
        new_state["last_brightness"] = {"body_mean": metrics["body_mean"], "body_p95": metrics["body_p95"]}

        # 1. Pitch-black filter
        if skip_black and metrics["body_mean"] < min_mean and metrics["body_p95"] < min_p95:
            new_state["last_status"] = "skipped_black"
            new_state["skipped_black_count"] = int(new_state.get("skipped_black_count", 0)) + 1
            logger.info(
                f"[{cam_name}] SKIP (black frame: body_mean={metrics['body_mean']}, "
                f"body_p95={metrics['body_p95']} < {min_mean}/{min_p95})"
            )
            return new_state

        # 2. Identical/frozen frame filter
        if skip_identical and new_state.get("last_sha256"):
            is_exact = metrics["sha256"] == new_state.get("last_sha256")
            mad = frame_mad(metrics["gray_bytes"], new_state.get("last_gray_b64", ""))
            if is_exact or mad <= IDENTICAL_MAD_THRESHOLD:
                new_state["last_status"] = "skipped_identical"
                new_state["skipped_identical_count"] = int(new_state.get("skipped_identical_count", 0)) + 1
                logger.info(f"[{cam_name}] SKIP (identical frame: exact={is_exact}, mad={mad:.4f})")
                return new_state

        # 3. Save to <output_base>/<停車場名稱>/<YYYY-MM-DD>/<YYYYMMDD_HHMMSS>.jpg
        dt = datetime.now()
        date_dir = output_base / cam_name / dt.strftime("%Y-%m-%d")
        date_dir.mkdir(parents=True, exist_ok=True)
        dest = date_dir / f"{dt.strftime('%Y%m%d_%H%M%S')}.jpg"
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, dest)

        new_state["last_status"] = "saved"
        new_state["last_saved_ts"] = now_ts
        new_state["last_saved_iso"] = dt.strftime("%Y-%m-%d %H:%M:%S")
        new_state["last_saved_path"] = str(dest)
        new_state["last_sha256"] = metrics["sha256"]
        new_state["last_gray_b64"] = metrics["gray_b64"]
        new_state["saved_count"] = int(new_state.get("saved_count", 0)) + 1
        logger.info(
            f"[{cam_name}] SAVED -> {dest.relative_to(output_base)} "
            f"({metrics['bytes'] // 1024} KB, mean={metrics['body_mean']}, p95={metrics['body_p95']})"
        )
        return new_state

    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass


def print_status(cfg: dict, state: dict) -> None:
    cams = cfg.get("cameras", [])
    print(f"Output Base: {cfg.get('output_base_dir')}")
    print(f"Total Configured Cameras: {len(cams)}\n")
    for cam in cams:
        cid = cam["id"]
        st = state.get("cameras", {}).get(cid, {})
        print(f"- {cam['name']} ({cid}) | enabled={cam.get('enabled', True)} | every {cam.get('interval_minutes')} min")
        print(
            f"  status={st.get('last_status', 'never')} | saved={st.get('saved_count', 0)} "
            f"| skip_black={st.get('skipped_black_count', 0)} | skip_dup={st.get('skipped_identical_count', 0)}"
        )
        if st.get("last_attempt_iso"):
            print(f"  last_attempt={st.get('last_attempt_iso')} | brightness={st.get('last_brightness')}")
        if st.get("last_saved_path"):
            print(f"  last_saved={st.get('last_saved_iso')} -> {st.get('last_saved_path')}")
        if st.get("last_error"):
            print(f"  last_error={st.get('last_error')}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Parking Lot Image Collector")
    parser.add_argument("--force", action="store_true", help="Ignore interval timers and capture all enabled cameras now")
    parser.add_argument("--status", action="store_true", help="Print current collector status and exit")
    parser.add_argument("--verbose", action="store_true", help="Also log to stdout")
    args = parser.parse_args()

    cfg = load_json(CONFIG_PATH, {})
    if not cfg:
        print(f"Config not found or invalid: {CONFIG_PATH}", file=sys.stderr)
        return 1

    if args.status:
        state = load_json(STATE_PATH, {"cameras": {}})
        print_status(cfg, state)
        return 0

    logger = setup_logging(verbose=args.verbose)

    # Non-blocking exclusive lock to prevent overlapping launchd invocations
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    lock_file = open(LOCK_PATH, "w")
    try:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        logger.debug("Another collector instance is running; exiting.")
        return 0

    try:
        state = load_json(STATE_PATH, {"cameras": {}})
        cam_states = state.setdefault("cameras", {})
        enabled_cams = [c for c in cfg.get("cameras", []) if c.get("enabled", True)]
        now_ts = time.time()

        due_cams = []
        for cam in enabled_cams:
            st = cam_states.get(cam["id"], {})
            interval_min = float(cam.get("interval_minutes", cfg.get("defaults", {}).get("interval_minutes", 5)))
            if args.force or (now_ts - float(st.get("last_attempt_ts", 0))) >= (interval_min * 60 - 10):
                due_cams.append(cam)

        if not due_cams:
            return 0

        with ThreadPoolExecutor(max_workers=min(4, len(due_cams))) as ex:
            futures = {
                ex.submit(process_camera, cam, cfg, cam_states.get(cam["id"], {}), now_ts, args.force, logger): cam["id"]
                for cam in due_cams
            }
            for fut in as_completed(futures):
                cid = futures[fut]
                try:
                    cam_states[cid] = fut.result()
                except Exception as e:
                    logger.exception(f"[{cid}] unexpected worker error: {e}")

        state["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        save_json_atomic(STATE_PATH, state)
        return 0
    finally:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        lock_file.close()


if __name__ == "__main__":
    raise SystemExit(main())
