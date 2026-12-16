#!/opt/homebrew/bin/python3
"""
Local Web-based YOLO Bounding-Box Review & Correction Tool (zero external dependencies).

Directly reads/writes YOLO .txt labels inside:
    /Users/moder/Documents/NCU/IOT/dataset/

Features:
- Filter by lot, lighting (day/night), split (train/val), unreviewed, or zero-box frames
- Optional faint ROI overlay from /Users/moder/Documents/NCU/IOT/rois/<lot>.json
- One-click "Batch delete static false positive across same lot" (by IoU >= 0.65)
- Auto-saves standard YOLO format (0 cx cy w h) + tracks review progress in manifest.json

Usage:
    /opt/homebrew/bin/python3 /Users/moder/Documents/NCU/IOT/label_tool/server.py [--port 8766] [--no-open]
"""

import argparse
import json
import mimetypes
import os
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

TOOL_DIR = Path(__file__).resolve().parent
BASE_DIR = TOOL_DIR.parent
DATASET_DIR = BASE_DIR / "dataset"
MANIFEST_PATH = DATASET_DIR / "manifest.json"
ROI_DIR = BASE_DIR / "rois"


def load_manifest() -> dict:
    if not MANIFEST_PATH.exists():
        return {"items": []}
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def save_manifest(data: dict) -> None:
    tmp = MANIFEST_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, MANIFEST_PATH)


def read_yolo_labels(lbl_path: Path) -> list[dict]:
    if not lbl_path.exists():
        return []
    boxes = []
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        cx, cy, bw, bh = [float(x) for x in parts[1:5]]
        boxes.append({"cls": cls_id, "cx": cx, "cy": cy, "w": bw, "h": bh})
    return boxes


def write_yolo_labels(lbl_path: Path, boxes: list[dict]) -> None:
    lbl_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for b in boxes:
        cx = max(0.0, min(1.0, float(b["cx"])))
        cy = max(0.0, min(1.0, float(b["cy"])))
        bw = max(0.002, min(1.0, float(b["w"])))
        bh = max(0.002, min(1.0, float(b["h"])))
        cls_id = int(b.get("cls", 0))
        lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    tmp = lbl_path.with_suffix(".txt.tmp")
    tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    os.replace(tmp, lbl_path)


def box_iou_norm(a: dict, b: dict) -> float:
    ax1, ay1 = a["cx"] - a["w"] * 0.5, a["cy"] - a["h"] * 0.5
    ax2, ay2 = a["cx"] + a["w"] * 0.5, a["cy"] + a["h"] * 0.5
    bx1, by1 = b["cx"] - b["w"] * 0.5, b["cy"] - b["h"] * 0.5
    bx2, by2 = b["cx"] + b["w"] * 0.5, b["cy"] + b["h"] * 0.5
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    ua = max(1e-9, (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter)
    return inter / ua


def safe_dataset_file(rel: str) -> Path | None:
    try:
        p = (DATASET_DIR / rel).resolve()
        if DATASET_DIR.resolve() in p.parents and p.is_file():
            return p
    except Exception:
        pass
    return None


class LabelHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send_json(self, obj, status=HTTPStatus.OK):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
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

        if path in ("/", "/index.html"):
            return self._send_file(TOOL_DIR / "index.html", "text/html; charset=utf-8")

        if path == "/api/manifest":
            m = load_manifest()
            # Refresh current box count per item
            items = m.get("items", [])
            for it in items:
                lp = DATASET_DIR / it["label_rel"]
                it["box_count"] = len(read_yolo_labels(lp))
            return self._send_json({"items": items, "dataset_dir": str(DATASET_DIR)})

        if path == "/api/image":
            rel = qs.get("rel", [""])[0]
            p = safe_dataset_file(rel)
            if not p:
                return self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
            return self._send_file(p, "image/jpeg")

        if path == "/api/labels":
            rel = qs.get("rel", [""])[0]
            p = (DATASET_DIR / rel).resolve()
            if DATASET_DIR.resolve() not in p.parents:
                return self._send_json({"error": "Invalid path"}, HTTPStatus.BAD_REQUEST)
            return self._send_json({"boxes": read_yolo_labels(p)})

        if path == "/api/roi":
            lot = Path(qs.get("lot", [""])[0]).name
            rp = ROI_DIR / f"{lot}.json"
            if not lot or not rp.exists():
                return self._send_json({"spots": []})
            return self._send_json(json.loads(rp.read_text(encoding="utf-8")))

        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception as e:
            return self._send_json({"error": f"Invalid JSON: {e}"}, HTTPStatus.BAD_REQUEST)

        if parsed.path == "/api/labels":
            item_id = payload.get("id", "")
            rel = payload.get("label_rel", "")
            boxes = payload.get("boxes", [])
            reviewed = bool(payload.get("reviewed", True))

            p = (DATASET_DIR / rel).resolve()
            if DATASET_DIR.resolve() not in p.parents:
                return self._send_json({"error": "Invalid path"}, HTTPStatus.BAD_REQUEST)

            write_yolo_labels(p, boxes)
            m = load_manifest()
            for it in m.get("items", []):
                if it.get("id") == item_id:
                    it["reviewed"] = reviewed
                    it["box_count"] = len(boxes)
                    break
            save_manifest(m)
            return self._send_json({"ok": True, "box_count": len(boxes)})

        if parsed.path == "/api/batch_delete":
            lot = payload.get("lot", "")
            target_box = payload.get("box")
            iou_thresh = float(payload.get("iou_thresh", 0.65))
            if not lot or not target_box:
                return self._send_json({"error": "Missing lot or box"}, HTTPStatus.BAD_REQUEST)

            m = load_manifest()
            removed_total = 0
            affected_files = 0
            for it in m.get("items", []):
                if it.get("lot") != lot:
                    continue
                lp = DATASET_DIR / it["label_rel"]
                boxes = read_yolo_labels(lp)
                kept = [b for b in boxes if box_iou_norm(b, target_box) < iou_thresh]
                diff = len(boxes) - len(kept)
                if diff > 0:
                    write_yolo_labels(lp, kept)
                    it["box_count"] = len(kept)
                    removed_total += diff
                    affected_files += 1
            save_manifest(m)
            return self._send_json({
                "ok": True,
                "removed_boxes": removed_total,
                "affected_files": affected_files,
            })

        self.send_error(HTTPStatus.NOT_FOUND)


def main():
    parser = argparse.ArgumentParser(description="Local YOLO Box Review Tool")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), LabelHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"YOLO Label Review Tool running at {url}")
    print(f"Dataset dir: {DATASET_DIR}")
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
