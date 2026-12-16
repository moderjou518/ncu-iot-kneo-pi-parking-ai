#!/opt/homebrew/bin/python3
"""
Local Web-based ROI Parking Space Annotation Server (zero external dependencies).

Usage:
    /opt/homebrew/bin/python3 /Users/moder/Documents/NCU/IOT/roi_tool/server.py [--port 8765] [--no-open]

Saves ROI definitions to:
    /Users/moder/Documents/NCU/IOT/rois/<停車場名稱>.json
"""

import argparse
import json
import mimetypes
import os
import subprocess
import urllib.parse
import webbrowser
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

TOOL_DIR = Path(__file__).resolve().parent
BASE_DIR = TOOL_DIR.parent
IMG_BASE_DIR = BASE_DIR / "停車場"
ROI_DIR = BASE_DIR / "rois"
FFPROBE = "/opt/homebrew/bin/ffprobe"


def get_image_dimensions(img_path: Path) -> tuple[int, int]:
    try:
        out = subprocess.check_output(
            [
                FFPROBE, "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=width,height", "-of", "csv=p=0",
                str(img_path),
            ],
            text=True,
            timeout=5,
        ).strip()
        w, h = out.split(",")
        return int(w), int(h)
    except Exception:
        return 0, 0


def list_lots() -> list[dict]:
    """List parking lots under 停車場/ with representative sample images."""
    lots = []
    if not IMG_BASE_DIR.exists():
        return lots

    for lot_dir in sorted(IMG_BASE_DIR.iterdir()):
        if not lot_dir.is_dir():
            continue
        all_imgs = sorted(lot_dir.rglob("*.jpg"))
        if not all_imgs:
            continue

        # Pick curated sample images spread across the timeline (e.g. up to 24 evenly spaced)
        # Preferring midday frames as default first choice
        n = len(all_imgs)
        max_samples = 30
        if n <= max_samples:
            chosen = all_imgs
        else:
            step = (n - 1) / (max_samples - 1)
            chosen = [all_imgs[round(i * step)] for i in range(max_samples)]

        # Pick a good bright default image: prefer ~11:00-14:00 for Asia or largest file (bright/detailed)
        default_img = max(chosen, key=lambda p: p.stat().st_size)
        for p in chosen:
            # Prefer daytime hours 11:00-18:30 with good file size
            name = p.name
            if len(name) >= 15 and ("_11" in name or "_12" in name or "_13" in name or "_18" in name):
                if p.stat().st_size >= default_img.stat().st_size * 0.7:
                    default_img = p
                    break

        rel_samples = [str(p.relative_to(IMG_BASE_DIR)) for p in chosen]
        default_rel = str(default_img.relative_to(IMG_BASE_DIR))

        roi_file = ROI_DIR / f"{lot_dir.name}.json"
        saved_spots = 0
        if roi_file.exists():
            try:
                saved_spots = len(json.loads(roi_file.read_text(encoding="utf-8")).get("spots", []))
            except Exception:
                pass

        lots.append({
            "name": lot_dir.name,
            "total_images": n,
            "default_image": default_rel,
            "samples": rel_samples,
            "saved_spots": saved_spots,
        })
    return lots


def safe_image_path(rel_path: str) -> Path | None:
    try:
        candidate = (IMG_BASE_DIR / rel_path).resolve()
        if IMG_BASE_DIR.resolve() in candidate.parents and candidate.is_file():
            return candidate
    except Exception:
        pass
    return None


def safe_roi_path(lot_name: str) -> Path | None:
    clean = Path(lot_name).name
    if not clean or clean in (".", ".."):
        return None
    return ROI_DIR / f"{clean}.json"


class RoiHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # Quiet normal request logs; keep errors visible
        pass

    def _send_json(self, obj, status=HTTPStatus.OK):
        data = json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _send_file(self, path: Path, content_type: str | None = None):
        data = path.read_bytes()
        ctype = content_type or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path == "/" or path == "/index.html":
            return self._send_file(TOOL_DIR / "index.html", "text/html; charset=utf-8")

        if path == "/api/lots":
            return self._send_json({"lots": list_lots(), "roi_dir": str(ROI_DIR)})

        if path == "/api/image":
            rel = qs.get("path", [""])[0]
            img = safe_image_path(rel)
            if not img:
                return self._send_json({"error": "Image not found"}, HTTPStatus.NOT_FOUND)
            return self._send_file(img, "image/jpeg")

        if path == "/api/roi":
            lot = qs.get("lot", [""])[0]
            roi_path = safe_roi_path(lot)
            if not roi_path:
                return self._send_json({"error": "Invalid lot name"}, HTTPStatus.BAD_REQUEST)
            if not roi_path.exists():
                return self._send_json({"lot_name": lot, "spots": []})
            try:
                data = json.loads(roi_path.read_text(encoding="utf-8"))
                return self._send_json(data)
            except Exception as e:
                return self._send_json({"error": str(e)}, HTTPStatus.INTERNAL_SERVER_ERROR)

        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/api/roi":
            return self.send_error(HTTPStatus.NOT_FOUND)

        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception as e:
            return self._send_json({"error": f"Invalid JSON: {e}"}, HTTPStatus.BAD_REQUEST)

        lot_name = payload.get("lot_name", "")
        roi_path = safe_roi_path(lot_name)
        if not roi_path:
            return self._send_json({"error": "Invalid lot_name"}, HTTPStatus.BAD_REQUEST)

        w = int(payload.get("image_width") or 0)
        h = int(payload.get("image_height") or 0)
        ref_img = payload.get("reference_image", "")
        if (w <= 0 or h <= 0) and ref_img:
            p = safe_image_path(ref_img)
            if p:
                w, h = get_image_dimensions(p)

        spots_out = []
        for idx, sp in enumerate(payload.get("spots", []), start=1):
            pts = [[round(float(x), 1), round(float(y), 1)] for x, y in sp.get("points", [])]
            if len(pts) < 3:
                continue
            pts_norm = (
                [[round(x / w, 6), round(y / h, 6)] for x, y in pts]
                if w > 0 and h > 0
                else []
            )
            spots_out.append({
                "id": sp.get("id") or f"S{idx:03d}",
                "points": pts,
                "points_norm": pts_norm,
            })

        out_doc = {
            "lot_name": lot_name,
            "reference_image": f"停車場/{ref_img}" if ref_img and not ref_img.startswith("停車場/") else ref_img,
            "image_width": w,
            "image_height": h,
            "spot_count": len(spots_out),
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "spots": spots_out,
        }

        ROI_DIR.mkdir(parents=True, exist_ok=True)
        tmp = roi_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(out_doc, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, roi_path)

        return self._send_json({
            "ok": True,
            "saved_path": str(roi_path),
            "spot_count": len(spots_out),
            "updated_at": out_doc["updated_at"],
        })


def main():
    parser = argparse.ArgumentParser(description="Parking ROI Annotation Tool")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()

    ROI_DIR.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((args.host, args.port), RoiHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"Parking ROI Annotation Tool running at {url}")
    print(f"Images dir: {IMG_BASE_DIR}")
    print(f"ROIs output: {ROI_DIR}")
    print("Press Ctrl+C to stop.")
    if not args.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
