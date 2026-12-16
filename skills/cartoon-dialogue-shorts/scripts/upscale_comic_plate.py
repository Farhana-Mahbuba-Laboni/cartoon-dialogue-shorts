#!/usr/bin/env python3
"""2x ink-edge sharpened PNG upscaler for low-resolution webtoon/cel plates."""

import argparse
import os
import cv2
import numpy as np


def comic_upscale(img_bgr, scale=2.0, shock_iters=2, shock_dt=0.18):
    """Upscale a flat-cel comic plate cleanly while tightening ink without eroding faint lines."""
    h, w = img_bgr.shape[:2]
    target_wh = (int(round(w * scale)), int(round(h * scale)))
    up = cv2.resize(img_bgr, target_wh, interpolation=cv2.INTER_LANCZOS4).astype(np.float32)

    ycc = cv2.cvtColor(np.clip(up, 0, 255).astype(np.uint8), cv2.COLOR_BGR2YCrCb).astype(np.float32)
    lum = ycc[:, :, 0]
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    for _ in range(shock_iters):
        sm = cv2.GaussianBlur(lum, (0, 0), 1.0)
        gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3) * 0.25
        gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3) * 0.25
        grad_mag = np.sqrt(gx * gx + gy * gy)
        lap = cv2.Laplacian(sm, cv2.CV_32F, ksize=3)
        ero = cv2.erode(lum, k3)
        edge_gate = np.clip(grad_mag / 10.0, 0.0, 1.0)
        # Never brighten/erode faint tapered jawlines or neck transitions (only deepen dark ink cores)
        dark_core_gate = np.clip((130.0 - lum) / 45.0, 0.0, 1.0)
        step = np.where(lap >= 0.0, np.minimum(0.0, ero - lum), 0.0)
        lum = lum + shock_dt * edge_gate * dark_core_gate * step

    ycc[:, :, 0] = np.clip(lum, 0, 255)
    res = cv2.cvtColor(ycc.astype(np.uint8), cv2.COLOR_YCrCb2BGR)
    bil = cv2.bilateralFilter(res, 5, 18, 2.0).astype(np.float32)
    blur = cv2.GaussianBlur(bil, (0, 0), 0.9)
    return np.clip(bil + 0.35 * (bil - blur), 0, 255).astype(np.uint8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--scale", type=float, default=2.0)
    p.add_argument("--iters", type=int, default=2)
    args = p.parse_args()

    img = cv2.imread(args.inp)
    if img is None:
        raise SystemExit(f"Failed to read image: {args.inp}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out = comic_upscale(img, scale=args.scale, shock_iters=args.iters)
    cv2.imwrite(args.out, out)
    print(f"Saved {out.shape[1]}x{out.shape[0]} -> {args.out}")


if __name__ == "__main__":
    main()
