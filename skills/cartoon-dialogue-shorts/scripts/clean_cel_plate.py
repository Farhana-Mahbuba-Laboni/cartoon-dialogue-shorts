#!/usr/bin/env python3
"""Flat-cel plate cleanup & anti-AI raster/vector scrub (zero drawing required).

Transforms raw AI webtoon plates into crisp, noise-free digital cel art while
preserving dark-brown ink outlines and solid dot eyes:
  - Vector mode (default when vtracer + resvg_py are installed):
      1% geometric re-grid crop -> 2x Lanczos supersample -> SVG color-cluster trace
      via vtracer -> clean flat-fill rasterization via resvg_py (destroys raw pixel grid,
      diffusion noise, and SynthID micro-textures while keeping lines smooth).
  - Raster fallback mode (--raster):
      1% re-grid crop + pyrMeanShiftFiltering + bilateralFilter + Sobel ink restoration.

Usage:
  python3 clean_cel_plate.py --input raw_plate.jpg --output clean_plate.png [--raster]
"""

import argparse
import os
import tempfile
import cv2
import numpy as np
from PIL import Image

try:
    import vtracer
    import resvg_py
    HAS_VECTOR_STACK = True
except ImportError:
    HAS_VECTOR_STACK = False


def clean_cel_raster(pil_img, crop_pct=0.01):
    """Edge-preserving raster flat-cel cleanup fallback with metadata stripped."""
    rgb = np.array(pil_img.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]

    if crop_pct > 0.0:
        mx = max(1, int(round(w * crop_pct)))
        my = max(1, int(round(h * crop_pct)))
        if w - 2 * mx >= 64 and h - 2 * my >= 64:
            bgr = cv2.resize(bgr[my:h - my, mx:w - mx], (w, h), interpolation=cv2.INTER_LANCZOS4)

    ms = cv2.pyrMeanShiftFiltering(bgr, sp=9, sr=16, maxLevel=2)
    flat = cv2.bilateralFilter(ms, d=5, sigmaColor=14, sigmaSpace=8)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    ink_mask = np.clip(np.maximum((grad - 18.0) / 32.0, (58.0 - gray) / 18.0), 0.0, 1.0)[..., None]

    merged = ink_mask * bgr.astype(np.float32) + (1.0 - ink_mask) * flat.astype(np.float32)
    merged[:, :, 0] = merged[:, :, 0] * 1.02
    merged[:, :, 2] = merged[:, :, 2] * 0.99

    out_bgr = np.clip(merged, 0, 255).astype(np.uint8)
    return Image.fromarray(cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB))


def clean_cel_vector(pil_img, crop_pct=0.01, svg_out=None):
    """Supersampled SVG vector trace + flat-fill rasterization to wipe pixel-level AI noise."""
    if not HAS_VECTOR_STACK:
        return clean_cel_raster(pil_img, crop_pct=crop_pct)

    im = pil_img.convert("RGB")
    w, h = im.size
    if crop_pct > 0.0:
        mx = max(1, int(round(w * crop_pct)))
        my = max(1, int(round(h * crop_pct)))
        if w - 2 * mx >= 64 and h - 2 * my >= 64:
            im = im.crop((mx, my, w - mx, h - my))

    up = im.resize((w * 2, h * 2), Image.Resampling.LANCZOS)
    cfg = vtracer.Config(
        clustering="color-cluster",
        hierarchical="stacked",
        mode="spline",
        filter_speckle=4,
        color_precision=7,
        layer_difference=12,
        corner_threshold=50,
        length_threshold=4.0,
        max_iterations=10,
        splice_threshold=45,
        path_precision=4,
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_up = os.path.join(tmp, "up.png")
        tmp_svg = svg_out or os.path.join(tmp, "traced.svg")
        up.save(tmp_up)
        vtracer.convert_file(tmp_up, tmp_svg, config=cfg)
        with open(tmp_svg, "r", encoding="utf-8") as f:
            svg_str = f.read()
        png_bytes = resvg_py.svg_to_bytes(svg_string=svg_str, width=w, height=h)
        out_png = os.path.join(tmp, "out.png")
        with open(out_png, "wb") as f:
            f.write(png_bytes)
        return Image.open(out_png).convert("RGB")


def clean_cel_image(pil_img, crop_pct=0.01, mode="auto", svg_out=None):
    """Return a cleaned flat-cel RGB PIL.Image with metadata stripped."""
    use_vec = (mode == "vector") or (mode == "auto" and HAS_VECTOR_STACK)
    if use_vec:
        return clean_cel_vector(pil_img, crop_pct=crop_pct, svg_out=svg_out)
    return clean_cel_raster(pil_img, crop_pct=crop_pct)


def main():
    ap = argparse.ArgumentParser(description="Clean and vectorize 2D cel plates while preserving crisp ink and dot eyes.")
    ap.add_argument("--input", required=True, help="Raw input PNG/JPG plate")
    ap.add_argument("--output", required=True, help="Cleaned output PNG/JPG path")
    ap.add_argument("--svg-out", help="Optional path to also save the traced SVG file")
    ap.add_argument("--raster", action="store_true", help="Use fast OpenCV raster smoothing instead of SVG vector trace")
    ap.add_argument("--crop-pct", type=float, default=0.01, help="Subtle re-grid edge crop fraction (default: 0.01)")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    if args.svg_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.svg_out)), exist_ok=True)

    mode = "raster" if args.raster else "auto"
    cleaned = clean_cel_image(Image.open(args.input), crop_pct=args.crop_pct, mode=mode, svg_out=args.svg_out)
    if args.output.lower().endswith((".jpg", ".jpeg")):
        cleaned.save(args.output, quality=96, subsampling=0)
    else:
        cleaned.save(args.output, compress_level=3)
    print(f"Cleaned flat-cel plate ({'vector' if (not args.raster and HAS_VECTOR_STACK) else 'raster'}) -> {args.output} ({cleaned.size[0]}x{cleaned.size[1]})")


if __name__ == "__main__":
    main()
