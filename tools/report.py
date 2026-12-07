"""Render polygons/quads/folds over every photo in tests/fixtures/rooms into report/index.html.

Visual sanity check for the analysis pipeline end to end (segmentation + geometry +
plane fitting + polygon/quad snapping + fold detection): for each fixture photo it
draws the fitted polygon outline, the quad (thin line), and folds (white), plus the
raw JSON (minus the label map) so numbers can be read alongside the picture.

Usage: MODEL_PATH=/path/to/model.onnx python tools/report.py [--dir tests/fixtures/rooms]

Requires the real segmentation + geometry models (does NOT run with
ALLOW_MISSING_MODEL=1 — there would be nothing to draw).
"""
import argparse
import base64
import io
import json
import os
import sys
import time

# Running as `python tools/report.py` puts tools/ (not the repo root) on sys.path,
# so `import main` would fail; add the repo root explicitly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image, ImageDraw

import main
from analysis import analyze

COLORS = ["#f43f5e", "#0ea5e9", "#22c55e", "#f59e0b", "#a855f7", "#14b8a6"]


def draw(img: Image.Image, result: dict) -> Image.Image:
    W, H = result["analysisSize"]["width"], result["analysisSize"]["height"]
    im = img.convert("RGB").resize((W, H))
    d = ImageDraw.Draw(im, "RGBA")
    for p in result["planes"]:
        c = COLORS[(p["id"] - 1) % len(COLORS)]
        poly = [(x * W, y * H) for x, y in p["polygon"]]
        d.polygon(poly, outline=c, width=3)
        quad = [(x * W, y * H) for x, y in p["quad"]]
        d.line(quad + quad[:1], fill=c + "80", width=1)
        size = p["sizeCm"]
        txt = f"#{p['id']} {p['kind']}" + (f" {size['width']}x{size['height']} cm ({p['confidence']:.2f})" if size else "")
        d.text(poly[0], txt, fill=c)
    for f in result["folds"]:
        (x0, y0), (x1, y1) = f["edge"]
        d.line([(x0 * W, y0 * H), (x1 * W, y1 * H)], fill="#ffffff", width=4)
    return im


def main_() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="tests/fixtures/rooms")
    args = ap.parse_args()
    if main.segmenter is None or not main.geometry.available:
        raise SystemExit(
            "report.py needs the real models loaded (segmenter=%r, geometry.available=%r); "
            "set MODEL_PATH/GEOMETRY_MODEL_PATH and do not set ALLOW_MISSING_MODEL=1"
            % (main.segmenter is not None, main.geometry.available)
        )
    os.makedirs("report", exist_ok=True)
    rows = []
    for name in sorted(os.listdir(args.dir)):
        if not name.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
            continue
        img = Image.open(os.path.join(args.dir, name))
        t0 = time.perf_counter()
        result, _ = analyze(img, main.segmenter, main.geometry, geometry_short_side=main.GEOMETRY_INPUT_SIZE)
        ms = (time.perf_counter() - t0) * 1000
        stats = result.pop("_stats", {})          # internal telemetry, not part of the JSON contract
        buf = io.BytesIO()
        draw(img, result).save(buf, format="JPEG", quality=85)
        b64 = base64.b64encode(buf.getvalue()).decode()
        rows.append(
            f"<figure><img src='data:image/jpeg;base64,{b64}'>"
            f"<figcaption>{name} &middot; {ms:.0f} ms &middot; fov {result['fovDeg']} &middot; room {result['roomHeightCm']} cm</figcaption>"
            f"<pre>{json.dumps({k: v for k, v in result.items() if k != 'planes'}, indent=1)}</pre></figure>"
        )
        big = max(result["planes"], key=lambda p: p["areaRatio"], default=None)
        size = big["sizeCm"] if big else None
        largest = f"{size['width']}x{size['height']} cm" if size else "null"
        print(f"{name}: {ms:.0f} ms, {len(result['planes'])} plane(s), {len(result['folds'])} fold(s), "
              f"largest sizeCm {largest}")
        print("  stats: " + json.dumps(stats, separators=(",", ":")))
    with open("report/index.html", "w") as f:
        f.write(
            "<style>body{font-family:sans-serif;background:#111;color:#eee}"
            "figure{display:inline-block;margin:8px;vertical-align:top}"
            "img{max-width:560px}pre{font-size:10px}</style>" + "".join(rows)
        )
    print(f"report/index.html: {len(rows)} photos")


if __name__ == "__main__":
    main_()
