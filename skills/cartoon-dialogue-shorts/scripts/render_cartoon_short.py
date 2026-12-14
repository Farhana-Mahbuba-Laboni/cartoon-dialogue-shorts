#!/usr/bin/env python3
"""Declarative 2D cartoon dialogue Short renderer (1080x1920, 30 fps).

Enforces locked body/torso/hair/couch (0 px drift), acoustic silence = closed mouth ('X'),
varied 6-shape webtoon visemes (O <= 5%), dynamic eyebrow acting, 4x closed-line blinks,
frame-accurate cuts, continuous 3.5% camera push-ins, diagonal split-screen climax,
and speaker color-coded CoreText karaoke subtitles.

Usage:
  python3 render_cartoon_short.py --config project.json --output out.mp4 [--previews ./previews]
"""

import argparse
import collections
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import wave
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from clean_cel_plate import clean_cel_image

W, H = 1080, 1920
FPS = 30
SUB_BIN = "/tmp/render_cartoon_subtitles"
SWIFT_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "render_cartoon_subtitles.swift")


def smoothstep(u):
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def load_wav_mono(path):
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        x = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    return sr, x


def ensure_subtitle_binary():
    if not os.path.exists(SUB_BIN) or os.path.getmtime(SWIFT_SRC) > os.path.getmtime(SUB_BIN):
        subprocess.run(["swiftc", "-O", SWIFT_SRC, "-o", SUB_BIN], check=True)


def _safe_skin_rgb(img, sp):
    rgb = img.getpixel(tuple(sp["skin_xy"]))
    lum0 = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    # Collect bright skin pixels on the 2px perimeter ring of sp["box"] for seamless tint matching
    bx0, by0, bx1, by1 = [int(round(v)) for v in sp["box"]]
    ring = []
    for px in range(max(1, bx0 - 2), min(img.width - 1, bx1 + 3), 2):
        for py in (max(1, by0 - 2), min(img.height - 1, by1 + 2)):
            c = img.getpixel((px, py))
            l = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
            if l >= 160.0 and c[0] > 180 and (c[0] - c[2]) > 18:
                ring.append(c)
    for py in range(max(1, by0 - 2), min(img.height - 1, by1 + 3), 2):
        for px in (max(1, bx0 - 2), min(img.width - 1, bx1 + 2)):
            c = img.getpixel((px, py))
            l = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
            if l >= 160.0 and c[0] > 180 and (c[0] - c[2]) > 18:
                ring.append(c)
    if lum0 >= 155.0:
        if len(ring) >= 8:
            med = tuple(int(round(np.median([p[ch] for p in ring]))) for ch in range(3))
            mlum = 0.299 * med[0] + 0.587 * med[1] + 0.114 * med[2]
            if abs(lum0 - mlum) > 12.0:
                return med
        return rgb
    if ring:
        return tuple(int(round(np.median([p[ch] for p in ring]))) for ch in range(3))
    best, best_l = rgb, -1.0
    for py in range(max(2, by0 - 4), min(img.height - 2, by1 + 6), 2):
        for px in (max(2, bx0 - 4), min(img.width - 2, bx1 + 4), (bx0 + bx1) // 2):
            cand = img.getpixel((px, py))
            l = 0.299 * cand[0] + 0.587 * cand[1] + 0.114 * cand[2]
            if cand[0] > 180 and (cand[0] - cand[2]) > 20 and l > best_l:
                best, best_l = cand, l
    return best


def apply_synthetic_blink(img, eye_specs, ink_rgb=(42, 28, 22)):
    """4x-supersampled curved closed blink lines covering full eye height down to bottom curve."""
    out = img.copy()
    for sp in eye_specs:
        mask = Image.new("L", img.size, 0)
        ImageDraw.Draw(mask).rounded_rectangle(tuple(sp["box"]), radius=4, fill=255)
        mask = mask.filter(ImageFilter.GaussianBlur(1.1))
        skin_layer = Image.new("RGB", img.size, _safe_skin_rgb(img, sp))
        out = Image.composite(skin_layer, out, mask)
    out = out.convert("RGBA")

    SS = 4
    ov = Image.new("RGBA", (img.width * SS, img.height * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    ink = (ink_rgb[0], ink_rgb[1], ink_rgb[2], 255)
    inter = abs(eye_specs[1]["curve"][0] - eye_specs[0]["curve"][0]) if len(eye_specs) >= 2 else 72.0
    lw_px = max(2.3, min(3.8, inter / 35.0))
    sw = int(round(lw_px * SS))
    for sp in eye_specs:
        cx, cy, half_w, drop = sp["curve"]
        pts = [
            ((cx + (-1.0 + 2.0 * i / 12.0) * half_w) * SS, (cy + drop * (1.0 - (-1.0 + 2.0 * i / 12.0) ** 2)) * SS)
            for i in range(13)
        ]
        d.line(pts, fill=ink, width=sw, joint="curve")
        for ep in (pts[0], pts[-1]):
            d.ellipse([ep[0] - sw * 0.45, ep[1] - sw * 0.45, ep[0] + sw * 0.45, ep[1] + sw * 0.45], fill=ink)
    sm = ov.resize(img.size, Image.Resampling.LANCZOS)
    return Image.alpha_composite(out, sm).convert("RGB")


def draw_webtoon_mouth_patch(kind, ink_rgb, scale_factor=1.0):
    """Natural 2D webtoon mouth shapes (M press, S soft teeth parting, H half-open cushion, E, A, O)."""
    SS = 4
    BW, BH = int(round(96 * SS)), int(round(64 * SS))
    c = Image.new("RGBA", (BW, BH), (0, 0, 0, 0))
    d = ImageDraw.Draw(c)
    cx, cy = BW // 2, BH // 2
    ink = (ink_rgb[0], ink_rgb[1], ink_rgb[2], 255)
    maroon = (86, 48, 46, 255)
    teeth = (228, 220, 210, 255)
    tongue = (194, 122, 110, 255)
    s = SS * scale_factor
    sw = max(2, int(round(1.95 * s)))

    if kind == "M":
        pts = [(cx - 10.5 * s, cy + 0.6 * s), (cx - 3.5 * s, cy - 0.3 * s), (cx + 3.5 * s, cy - 0.2 * s), (cx + 10.5 * s, cy + 0.7 * s)]
        d.line(pts, fill=ink, width=max(2, int(round(1.85 * s))), joint="curve")
    elif kind == "S":
        box = [cx - 9.8 * s, cy - 1.15 * s, cx + 9.8 * s, cy + 1.35 * s]
        m = Image.new("L", (BW, BH), 0)
        ImageDraw.Draw(m).rounded_rectangle(box, radius=max(2, int(round(1.2 * s))), fill=255)
        fl = Image.new("RGBA", (BW, BH), (224, 214, 204, 255))
        c = Image.alpha_composite(c, Image.composite(fl, Image.new("RGBA", (BW, BH), (0, 0, 0, 0)), m))
        d = ImageDraw.Draw(c)
        d.rounded_rectangle(box, radius=max(2, int(round(1.2 * s))), outline=ink, width=max(2, int(round(1.55 * s))))
    elif kind == "H":
        box = [cx - 9.6 * s, cy - 2.8 * s, cx + 9.6 * s, cy + 3.5 * s]
        m = Image.new("L", (BW, BH), 0)
        ImageDraw.Draw(m).ellipse(box, fill=255)
        fl = Image.new("RGBA", (BW, BH), maroon)
        ImageDraw.Draw(fl).ellipse([cx - 6.0 * s, cy + 0.6 * s, cx + 6.0 * s, cy + 4.4 * s], fill=tongue)
        c = Image.alpha_composite(c, Image.composite(fl, Image.new("RGBA", (BW, BH), (0, 0, 0, 0)), m))
        d = ImageDraw.Draw(c)
        d.ellipse(box, outline=ink, width=sw)
    elif kind == "E":
        box = [cx - 12.2 * s, cy - 3.8 * s, cx + 12.2 * s, cy + 4.8 * s]
        m = Image.new("L", (BW, BH), 0)
        ImageDraw.Draw(m).ellipse(box, fill=255)
        fl = Image.new("RGBA", (BW, BH), maroon)
        df = ImageDraw.Draw(fl)
        df.rectangle([cx - 12.0 * s, cy - 4.2 * s, cx + 12.0 * s, cy - 1.3 * s], fill=teeth)
        df.ellipse([cx - 7.8 * s, cy + 0.7 * s, cx + 7.8 * s, cy + 6.4 * s], fill=tongue)
        c = Image.alpha_composite(c, Image.composite(fl, Image.new("RGBA", (BW, BH), (0, 0, 0, 0)), m))
        d = ImageDraw.Draw(c)
        d.ellipse(box, outline=ink, width=sw)
    elif kind == "A":
        box = [cx - 13.0 * s, cy - 5.4 * s, cx + 13.0 * s, cy + 7.6 * s]
        m = Image.new("L", (BW, BH), 0)
        ImageDraw.Draw(m).ellipse(box, fill=255)
        fl = Image.new("RGBA", (BW, BH), maroon)
        df = ImageDraw.Draw(fl)
        df.ellipse([cx - 9.8 * s, cy - 6.2 * s, cx + 9.8 * s, cy - 1.8 * s], fill=teeth)
        df.ellipse([cx - 8.5 * s, cy + 1.3 * s, cx + 8.5 * s, cy + 8.8 * s], fill=tongue)
        c = Image.alpha_composite(c, Image.composite(fl, Image.new("RGBA", (BW, BH), (0, 0, 0, 0)), m))
        d = ImageDraw.Draw(c)
        d.ellipse(box, outline=ink, width=sw)
    elif kind == "O":
        box = [cx - 7.8 * s, cy - 4.5 * s, cx + 7.8 * s, cy + 4.8 * s]
        m = Image.new("L", (BW, BH), 0)
        ImageDraw.Draw(m).ellipse(box, fill=255)
        fl = Image.new("RGBA", (BW, BH), maroon)
        ImageDraw.Draw(fl).ellipse([cx - 5.0 * s, cy + 1.0 * s, cx + 5.0 * s, cy + 5.4 * s], fill=tongue)
        c = Image.alpha_composite(c, Image.composite(fl, Image.new("RGBA", (BW, BH), (0, 0, 0, 0)), m))
        d = ImageDraw.Draw(c)
        d.ellipse(box, outline=ink, width=sw)
    return c.resize((96, 64), Image.Resampling.LANCZOS)


def _gradient_erase_box(src, box):
    arr = np.array(src.convert("RGB"), dtype=np.float32)
    bx0, by0, bx1, by1 = [int(round(v)) for v in box]
    bx0, bx1 = max(2, bx0), min(arr.shape[1] - 3, bx1)
    by0, by1 = max(4, by0), min(arr.shape[0] - 5, by1)
    clean_arr = arr.copy()
    for xx in range(bx0 - 2, bx1 + 3):
        top_rgb = arr[by0 - 4:by0, xx].mean(axis=0)
        bot_rgb = arr[by1 + 1:by1 + 5, xx].mean(axis=0)
        h = max(1.0, float(by1 - by0 + 2))
        for yy in range(by0 - 1, by1 + 2):
            t = max(0.0, min(1.0, (yy - (by0 - 1)) / h))
            clean_arr[yy, xx] = (1.0 - t) * top_rgb + t * bot_rgb
    mask = Image.new("L", src.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((bx0, by0, bx1, by1), radius=6, fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(1.5))
    return Image.composite(Image.fromarray(np.clip(clean_arr, 0, 255).astype(np.uint8)), src.convert("RGB"), mask).convert("RGBA")


def build_mouth_variants(src, mouth_cfg, ink_rgb=(42, 28, 22)):
    variants = {"X": src}
    skin_rgb = src.getpixel(tuple(mouth_cfg["skin_xy"]))
    skin_lum = 0.299 * skin_rgb[0] + 0.587 * skin_rgb[1] + 0.114 * skin_rgb[2]
    if "erase_poly" in mouth_cfg:
        a = np.array(src.convert("RGB"))
        lum = 0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]
        pm = Image.new("L", src.size, 0)
        ImageDraw.Draw(pm).polygon([tuple(pt) for pt in mouth_cfg["erase_poly"]], fill=255)
        ink_m = ((np.array(pm) > 128) & (lum < 218)).astype(np.uint8) * 255
        ink_m = cv2.dilate(ink_m, np.ones((11, 11), np.uint8), iterations=1)
        blank = Image.fromarray(cv2.inpaint(a, ink_m, 7, cv2.INPAINT_TELEA)).convert("RGBA")
    elif mouth_cfg.get("gradient_erase", False):
        blank = _gradient_erase_box(src, mouth_cfg["box"])
    else:
        skin_layer = Image.new("RGB", src.size, skin_rgb)
        mask = Image.new("L", src.size, 0)
        ImageDraw.Draw(mask).rounded_rectangle(tuple(mouth_cfg["box"]), radius=6, fill=255)
        mask = mask.filter(ImageFilter.GaussianBlur(1.2))
        blank = Image.composite(skin_layer, src, mask).convert("RGBA")
    mx, my = mouth_cfg["center"]
    sc = float(mouth_cfg.get("scale", 0.85))
    aspect_x = float(mouth_cfg.get("aspect_x", 1.0))
    angle = float(mouth_cfg.get("angle", 0.0))
    ax, ay = mouth_cfg.get("anchor_frac", [0.5, 0.5])
    for k in ("M", "S", "H", "E", "A", "O"):
        patch = draw_webtoon_mouth_patch(k, ink_rgb=ink_rgb, scale_factor=sc)
        if abs(aspect_x - 1.0) > 0.01:
            patch = patch.resize((max(12, int(round(patch.width * aspect_x))), patch.height), Image.Resampling.LANCZOS)
        if abs(angle) > 0.1:
            patch = patch.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
        jaw_dy = 0 if sc < 0.70 else max(1, int(round(1.0 * sc))) if k == "A" else 0
        comp = blank.copy()
        comp.paste(patch, (int(round(mx - patch.width * ax)), int(round(my + jaw_dy - patch.height * ay))), patch)
        variants[k] = comp.convert("RGB")
    # Never flash an open-tooth or wide-open artwork mouth during silent "X" micro-pauses
    if not mouth_cfg.get("force_raw_x", False):
        bx0, by0, bx1, by1 = [int(round(v)) for v in mouth_cfg["box"]]
        roi = np.array(src.crop((bx0 + 3, by0 + 2, max(bx0 + 4, bx1 - 3), max(by0 + 3, by1 - 2))).convert("RGB"), dtype=float)
        rlum = 0.299 * roi[:, :, 0] + 0.587 * roi[:, :, 1] + 0.114 * roi[:, :, 2]
        sat = roi.max(axis=2) - roi.min(axis=2)
        teeth_px = int(np.sum((rlum > 224.0) & (rlum > skin_lum + 14.0) & (sat < 35.0)))
        dark_ys = np.where(np.any(rlum < skin_lum - 45.0, axis=1))[0]
        ink_h = int(dark_ys.max() - dark_ys.min() + 1) if len(dark_ys) else 0
        if teeth_px >= 12 or ink_h > max(12, int(round(11.0 * sc))):
            variants["X"] = variants["M"]
    return variants


def draw_tapered_stroke(draw, p0, p1, p2, w_mid=9, w_end=5, ink=(39, 27, 22)):
    steps = 24
    pts = []
    for i in range(steps + 1):
        u = i / float(steps)
        x = (1 - u) ** 2 * p0[0] + 2 * (1 - u) * u * p1[0] + u ** 2 * p2[0]
        y = (1 - u) ** 2 * p0[1] + 2 * (1 - u) * u * p1[1] + u ** 2 * p2[1]
        w = w_end + (w_mid - w_end) * math.sin(math.pi * u)
        pts.append((x, y, w))
    for i in range(len(pts) - 1):
        x0, y0, w0 = pts[i]
        x1, y1, w1 = pts[i + 1]
        draw.line([(x0, y0), (x1, y1)], fill=ink, width=max(1, int(round((w0 + w1) * 0.5))))
    for x, y, w in pts:
        r = w * 0.5
        draw.ellipse([x - r, y - r, x + r, y + r], fill=ink)


def clean_by_skin_dist(arr, box, skin, dist_thresh=45.0):
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(arr.shape[1], x1), min(arr.shape[0], y1)
    if x1 <= x0 or y1 <= y0:
        return
    patch = arr[y0:y1, x0:x1]
    sk_lum = float(np.mean(skin))
    p_lum = patch.mean(axis=2)
    # Target strictly dark ink & its immediate edge (< sk_lum - 48) so natural forehead shading is untouched
    dark_m = (p_lum < max(110.0, sk_lum - max(45.0, dist_thresh))).astype(np.uint8) * 255
    if dark_m.max() > 0:
        dark_m = cv2.dilate(dark_m, np.ones((3, 3), np.uint8), iterations=1)
        bgr = cv2.cvtColor(patch, cv2.COLOR_RGB2BGR)
        inpainted = cv2.inpaint(bgr, dark_m, 3, cv2.INPAINT_TELEA)
        arr[y0:y1, x0:x1] = cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB)


def apply_half_lid_expr(img, eye_specs, lid_frac=0.38, line_w=4, ink_rgb=(39, 27, 22)):
    arr = np.array(img.convert("RGB")).copy()
    for es in eye_specs:
        cx, cy, half_w, _ = es["curve"]
        x0, x1 = int(round(cx - half_w)), int(round(cx + half_w))
        y0, y1 = es["box"][1], es["box"][3]
        sx, sy = es["skin_xy"]
        skin = tuple(int(c) for c in arr[sy, sx])
        lid_y = int(round(y0 + (y1 - y0) * lid_frac))
        clean_by_skin_dist(arr, (x0 - 2, y0 - 2, x1 + 2, lid_y + 1), skin, dist_thresh=40.0)
    pil = Image.fromarray(arr)
    d = ImageDraw.Draw(pil)
    ink = tuple(ink_rgb)
    for es in eye_specs:
        cx, cy, half_w, _ = es["curve"]
        x0, x1 = cx - half_w, cx + half_w
        y0, y1 = es["box"][1], es["box"][3]
        lid_y = y0 + (y1 - y0) * lid_frac
        draw_tapered_stroke(d, (x0 - 1.5, lid_y + 0.5), (cx, lid_y - 1.0), (x1 + 1.5, lid_y + 0.5), w_mid=line_w, w_end=max(2, line_w - 1), ink=ink)
    return pil


def apply_cel_brow_pose(img, brow_cfg, pose="confused", ink_rgb=(39, 27, 22)):
    arr = np.array(img.convert("RGB")).copy()
    b0, b1 = brow_cfg["boxes"][0], brow_cfg["boxes"][1]
    skin0 = tuple(int(c) for c in arr[max(0, b0[1] - 4), min(arr.shape[1] - 1, (b0[0] + b0[2]) // 2)])
    skin1 = tuple(int(c) for c in arr[max(0, b1[1] - 4), min(arr.shape[1] - 1, (b1[0] + b1[2]) // 2)])
    clean_by_skin_dist(arr, (b0[0] - 4, b0[1] - 4, b0[2] + 4, b0[3] + 4), skin0, dist_thresh=45.0)
    clean_by_skin_dist(arr, (b1[0] - 4, b1[1] - 4, b1[2] + 4, b1[3] + 4), skin1, dist_thresh=45.0)
    pil = Image.fromarray(arr)
    d = ImageDraw.Draw(pil)
    ink = tuple(ink_rgb)
    w_mid = max(5, min(9, int(round((b0[3] - b0[1]) * 0.34))))
    w_end = max(3, int(round(w_mid * 0.65)))
    l_y = (b0[1] + b0[3]) * 0.5
    r_y = (b1[1] + b1[3]) * 0.5
    if pose == "shock":
        draw_tapered_stroke(d, (b0[0] + 6, l_y - 4), ((b0[0] + b0[2]) * 0.5, l_y - 13), (b0[2], l_y - 7), w_mid=w_mid, w_end=w_end, ink=ink)
        draw_tapered_stroke(d, (b1[0], r_y - 7), ((b1[0] + b1[2]) * 0.5, r_y - 13), (b1[2] - 4, r_y - 4), w_mid=w_mid, w_end=w_end, ink=ink)
    elif pose == "squint":
        draw_tapered_stroke(d, (b0[0] + 4, l_y + 4), ((b0[0] + b0[2]) * 0.5, l_y + 2), (b0[2], l_y + 6), w_mid=w_mid, w_end=w_end, ink=ink)
        draw_tapered_stroke(d, (b1[0], r_y + 6), ((b1[0] + b1[2]) * 0.5, r_y + 2), (b1[2] - 4, r_y + 4), w_mid=w_mid, w_end=w_end, ink=ink)
    else:  # confused / plead
        draw_tapered_stroke(d, (b0[0] + 4, l_y + 3), ((b0[0] + b0[2]) * 0.5, l_y - 3), (b0[2], l_y - 9), w_mid=w_mid, w_end=w_end, ink=ink)
        draw_tapered_stroke(d, (b1[0], r_y - 9), ((b1[0] + b1[2]) * 0.5, r_y - 3), (b1[2] - 4, r_y + 3), w_mid=w_mid, w_end=w_end, ink=ink)
        cx = (b0[2] + b1[0]) * 0.5
        cy = (l_y + r_y) * 0.5 - 6
        draw_tapered_stroke(d, (cx - 10, cy - 4), (cx - 8, cy), (cx - 9, cy + 4), w_mid=2, w_end=2, ink=ink)
        draw_tapered_stroke(d, (cx + 10, cy - 4), (cx + 8, cy), (cx + 9, cy + 4), w_mid=2, w_end=2, ink=ink)
    return pil


def apply_forehead_brow_shift(img, brow_cfg, dy_px):
    if abs(dy_px) < 0.4:
        return img
    dy = int(round(dy_px))
    skin_rgb = img.getpixel(tuple(brow_cfg["skin_xy"]))
    skin_layer = Image.new("RGB", img.size, skin_rgb)
    brows = [tuple(b) for b in brow_cfg["boxes"]]
    mask = Image.new("L", img.size, 0)
    md = ImageDraw.Draw(mask)
    for (x0, y0, x1, y1) in brows:
        md.rounded_rectangle((x0 - 4, y0 - 4, x1 + 4, y1 + 4), radius=3, fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(1.2))
    erased = Image.composite(skin_layer, img.copy(), mask)
    s_lum = 0.299 * skin_rgb[0] + 0.587 * skin_rgb[1] + 0.114 * skin_rgb[2]

    for (x0, y0, x1, y1) in brows:
        px0, py0, px1, py1 = max(0, x0 - 2), max(0, y0 - 2), min(img.width, x1 + 2), min(img.height, y1 + 2)
        p_arr = np.array(img.crop((px0, py0, px1, py1)).convert("RGBA"), dtype=np.int32)
        p_lum = 0.299 * p_arr[:, :, 0] + 0.587 * p_arr[:, :, 1] + 0.114 * p_arr[:, :, 2]
        p_arr[:, :, 3] = (np.clip((s_lum - p_lum - 18.0) / 30.0, 0.0, 1.0) * 255.0).astype(np.uint8)
        patch = Image.fromarray(p_arr.astype(np.uint8), mode="RGBA")
        ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ov.paste(patch, (px0, py0 + dy), patch)
        erased = Image.alpha_composite(erased.convert("RGBA"), ov).convert("RGB")
    return erased


def apply_cel_brow_swap(base_img, ref_img, box, blur=0.7):
    mask = Image.new("L", base_img.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle(tuple(box), radius=3, fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(blur))
    return Image.composite(ref_img, base_img, mask)


def _char_viseme(ch, nxt=""):
    if ch in ("m", "b", "p"):
        return "M"
    if ch in ("o", "u") or (ch == "w" and nxt in ("a", "o")):
        return "O"
    if ch in ("a", "i") and nxt not in ("i", "e"):
        return "A"
    if ch in ("e", "y"):
        return "E"
    return "S"


def word_viseme_hint(word):
    w = word.lower().strip(".,?!'\"—-")
    if not w:
        return ("E", "S")
    v0 = _char_viseme(w[0], w[1] if len(w) > 1 else "")
    if v0 == "S" and len(w) > 1:
        # Transition cleanly into vowel nucleus on consonant onsets (cr-i-me, fr-ie-nds, th-ir-ty)
        for idx, ch in enumerate(w[1:4], start=1):
            if ch in "aeiouy":
                v0 = _char_viseme(ch, w[idx + 1] if idx + 1 < len(w) else "")
                break
    v1 = _char_viseme(w[-1])
    if len(w) >= 2 and w[-1] in ("e", "s", "d") and w[-2] in "aeiou":
        v1 = _char_viseme(w[-2], w[-1])
    if v0 == v1 and w[-1] not in "aeiouy":
        v1 = "S" if v0 in ("A", "O") else "E"
    return (v0, v1)


RHUBARB_BIN = "/Applications/Tahoma2D.app/Contents/Resources/rhubarb/rhubarb"
RHUBARB_TO_VISEME = {
    "X": "X", "A": "M", "B": "S", "C": "E",
    "D": "A", "E": "E", "F": "O", "G": "S", "H": "E",
}


def run_rhubarb_cues(audio_wav, dialog_text=None):
    if not os.path.exists(RHUBARB_BIN):
        return None
    try:
        with tempfile.TemporaryDirectory() as tmp:
            out_json = os.path.join(tmp, "rhubarb.json")
            cmd = [RHUBARB_BIN, "-f", "json", "-q", "-o", out_json]
            if dialog_text:
                dlg = os.path.join(tmp, "dialog.txt")
                with open(dlg, "w", encoding="utf-8") as df:
                    df.write(dialog_text)
                cmd += ["-d", dlg]
            cmd.append(audio_wav)
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            with open(out_json) as f:
                data = json.load(f)
            return data.get("mouthCues", [])
    except Exception:
        return None


def build_viseme_schedule(audio_wav, words_json, speech_windows, hum_windows, total_frames, subtitles_json=None):
    sr, x = load_wav_mono(audio_wav)
    words = []
    if words_json and os.path.exists(words_json):
        with open(words_json) as f:
            words = json.load(f)

    card_spans = []
    dialog_parts = []
    sub_words = []
    if subtitles_json and os.path.exists(subtitles_json):
        with open(subtitles_json) as f:
            cards = json.load(f)
        for card in cards:
            tok_starts, tok_ends = [], []
            for line in card.get("lines", []):
                line_words = []
                for tok in line:
                    txt = tok.get("text", "")
                    line_words.append(txt)
                    if tok.get("start") is not None and tok.get("end") is not None:
                        s0, e0 = float(tok["start"]), float(tok["end"])
                        tok_starts.append(s0)
                        tok_ends.append(e0)
                        sub_words.append({"word": txt, "start": s0, "end": e0})
                if line_words:
                    dialog_parts.append(" ".join(line_words))
            if tok_starts and tok_ends:
                card_spans.append((float(card["start"]), float(card["end"]), min(tok_starts), max(tok_ends)))
    if sub_words:
        words = sub_words

    global_last_word_end = max([c[3] for c in card_spans] + [float(w["end"]) for w in words], default=None)
    rhubarb_cues = run_rhubarb_cues(audio_wav, " ".join(dialog_parts) if dialog_parts else None) if speech_windows else None

    visemes, silent_flags = [], []
    win_s = int(0.014 * sr)
    rc_idx = 0
    for f in range(total_frames):
        t = f / float(FPS)
        c = int(round(t * sr))
        seg = x[max(0, c - win_s): min(len(x), c + win_s)]
        db = 20.0 * math.log10(float(np.sqrt(np.mean(seg ** 2) + 1e-12)) + 1e-9)

        cur_w_win = any(float(w["start"]) - 0.015 <= t <= float(w["end"]) + 0.015 for w in words)
        in_card_win = any(cs - 0.015 <= t <= ce + 0.015 for cs, ce, _, _ in card_spans)
        in_sp = any(a <= t <= b for a, b in speech_windows) or (in_card_win and cur_w_win and db >= -31.5)
        in_word_window = True
        for cs, ce, w0, w1 in card_spans:
            if cs <= t <= ce and (t < w0 - 0.02 or t > w1 + 0.03):
                in_word_window = False
                break
        if global_last_word_end is not None and t > global_last_word_end + 0.03:
            in_word_window = False

        if not in_sp or not in_word_window or db < -34.0:
            visemes.append("X")
            silent_flags.append(True)
            continue

        silent_flags.append(False)
        if any(a <= t <= b for a, b in hum_windows):
            visemes.append("M")
            continue

        if rhubarb_cues:
            while rc_idx + 1 < len(rhubarb_cues) and float(rhubarb_cues[rc_idx]["end"]) <= t:
                rc_idx += 1
            cue = rhubarb_cues[rc_idx]
            if float(cue["start"]) <= t <= float(cue["end"]):
                mapped = RHUBARB_TO_VISEME.get(cue["value"], "E")
                if mapped == "O" and (float(cue["end"]) - float(cue["start"])) < 0.14:
                    mapped = "E"
                if mapped == "X":
                    mapped = "M" if db > -28.0 else "S"
                visemes.append(mapped)
                continue

        cur_w = next((w for w in words if w["start"] - 0.01 <= t <= w["end"]), None)
        if cur_w is not None:
            p = (t - cur_w["start"]) / max(0.06, cur_w["end"] - cur_w["start"])
            w_clean = re.sub(r"[^a-z]", "", cur_w["word"].lower())
            if len(w_clean) >= 5:
                vowels = [(idx, _char_viseme(ch, w_clean[idx + 1] if idx + 1 < len(w_clean) else "")) for idx, ch in enumerate(w_clean) if ch in "aeiouy"]
                if len(vowels) >= 2:
                    v0 = vowels[0][1]
                    v_mid = vowels[min(len(vowels) - 1, 1)][1]
                    v1 = vowels[-1][1] if w_clean[-1] in "aeiouyw" else ("M" if w_clean[-1] in "mbp" else "S")
                    if v_mid == v0 and v0 in ("A", "E", "O"):
                        v_mid = "H"
                    if any(ch_m in "mbp" for ch_m in w_clean[1:-1]) and 0.31 <= p <= 0.43:
                        hint = "M"
                    else:
                        hint = v0 if p < 0.34 else (v_mid if p < 0.78 else v1)
                else:
                    v0, v1 = word_viseme_hint(cur_w["word"])
                    hint = v0 if p < 0.65 else v1
            else:
                v0, v1 = word_viseme_hint(cur_w["word"])
                wdur = float(cur_w["end"]) - float(cur_w["start"])
                if wdur >= 0.42 and v0 == "O":
                    hint = "H" if p < 0.14 else ("E" if p < 0.30 else ("O" if p < 0.76 else "H"))
                elif wdur >= 0.35 and v0 in ("A", "E"):
                    hint = "H" if (p < 0.16 or p >= 0.78) else v0
                else:
                    hint = v0 if p < 0.65 else v1
        else:
            hint = "H" if db > -18.0 else "S"

        if db < -29.0:
            code = "S" if hint not in ("M", "O") else hint
        elif db > -9.5:
            code = "A" if hint not in ("O", "M") else hint
        elif db > -24.0 and hint == "S":
            code = "H"
        else:
            code = hint
        visemes.append(code)

    # Bridge brief <=4 frame (~133ms) mid-phrase consonant closures inside a subtitle word span
    i = 0
    while i < total_frames:
        if silent_flags[i]:
            j = i
            while j < total_frames and silent_flags[j]:
                j += 1
            if 0 < i and j < total_frames and (j - i) <= 4:
                t_mid = ((i + j) * 0.5) / float(FPS)
                in_card = any(w0 <= t_mid <= w1 for _, _, w0, w1 in card_spans)
                if in_card:
                    for k in range(i, j):
                        silent_flags[k] = False
                        visemes[k] = "S" if (j - i) >= 2 else "H"
            i = j
        else:
            i += 1

    sm = list(visemes)
    i = 0
    while i < total_frames:
        if silent_flags[i]:
            sm[i] = "X"
            i += 1
            continue
        j = i
        while j < total_frames and not silent_flags[j] and sm[j] == sm[i]:
            j += 1
        if (j - i) < 2 and i > 0 and not silent_flags[i - 1]:
            for k in range(i, j):
                sm[k] = sm[i - 1]
        i = j

    # Smooth jaw ease-in / ease-out via half-open "H" cushion (no harsh X->A or M->A pops)
    for f in range(1, total_frames - 1):
        if not silent_flags[f] and (silent_flags[f - 1] or sm[f - 1] == "M") and sm[f] in ("A", "E") and not silent_flags[f + 1] and sm[f + 1] in ("A", "E"):
            sm[f] = "H"
        elif not silent_flags[f] and (silent_flags[f + 1] or sm[f + 1] == "M") and sm[f] in ("A", "E") and not silent_flags[f - 1] and sm[f - 1] in ("A", "E"):
            sm[f] = "H"

    for f in range(total_frames):
        if silent_flags[f]:
            sm[f] = "X"
    return sm, silent_flags


def crop_lanczos(src, zoom, norm_cx=0.5, norm_cy=0.52):
    sw, sh = src.size
    aspect = W / float(H)
    ch = sh / zoom
    cw = min(float(sw), ch * aspect)
    ch = cw / aspect if cw == sw else ch
    x0 = max(0.0, min(sw - cw, norm_cx * sw - cw * 0.5))
    y0 = max(0.0, min(sh - ch, norm_cy * sh - ch * 0.5))
    crop = src.resize((W, H), Image.Resampling.LANCZOS, box=(x0, y0, x0 + cw, y0 + ch))
    return crop, (x0, y0, x0 + cw, y0 + ch)


def draw_rounded_arc(draw, cx, cy, rad, a_start, a_end, outer_w, inner_w, outer_col, inner_col, steps=12):
    pts = [(cx + rad * math.cos(math.radians(a_start + (a_end - a_start) * i / steps)),
            cy + rad * math.sin(math.radians(a_start + (a_end - a_start) * i / steps))) for i in range(steps + 1)]
    draw.line(pts, fill=outer_col, width=outer_w, joint="curve")
    for p in (pts[0], pts[-1]):
        draw.ellipse([p[0] - outer_w * 0.45, p[1] - outer_w * 0.45, p[0] + outer_w * 0.45, p[1] + outer_w * 0.45], fill=outer_col)
    draw.line(pts, fill=inner_col, width=inner_w, joint="curve")
    for p in (pts[0], pts[-1]):
        draw.ellipse([p[0] - inner_w * 0.45, p[1] - inner_w * 0.45, p[0] + inner_w * 0.45, p[1] + inner_w * 0.45], fill=inner_col)


def add_vein_pulse_fx(frame_rgb, box, t_sec, fx_cfg):
    t0, t1 = float(fx_cfg["start"]), float(fx_cfg["end"])
    if not (t0 <= t_sec <= t1):
        return frame_rgb
    x0, y0, x1, y1 = box
    vx, vy = fx_cfg["src_xy"]
    sx, sy = ((vx - x0) / (x1 - x0)) * W, ((vy - y0) / (y1 - y0)) * H
    dt = t_sec - t0
    pop = 1.16 - 0.16 * min(1.0, dt / 0.08)
    sc = float(fx_cfg.get("scale", 1.0))
    pulse = max(0.35, abs(math.sin(2.0 * math.pi * dt / 0.55)) ** 0.65)
    SS, pw, ph = 4, 220, 220
    patch = Image.new("RGBA", (pw * SS, ph * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(patch)
    rad = (26.0 + pulse * 13.0) * pop * sc * SS
    alpha = int(round(235.0 * min(1.0, pulse + 0.15)))
    for a0 in (16, 106, 196, 286):
        draw_rounded_arc(d, (pw * SS) * 0.5, (ph * SS) * 0.5, rad, a0, a0 + 54,
                         int(round(7.5 * sc * SS)), int(round(3.6 * sc * SS)), (155, 24, 24, alpha), (255, 212, 188, alpha))
    sm = patch.resize((pw, ph), Image.Resampling.LANCZOS)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ov.paste(sm, (int(round(sx - pw * 0.5)), int(round(sy - ph * 0.5))), sm)
    return Image.alpha_composite(frame_rgb.convert("RGBA"), ov).convert("RGB")


def add_comic_fx(frame_rgb, box, t_sec, fx_list, ink_rgb=(42, 28, 22)):
    out = frame_rgb.convert("RGBA")
    x0, y0, x1, y1 = box
    for fx in fx_list:
        t0, t1 = float(fx["start"]), float(fx["end"])
        if not (t0 <= t_sec <= t1):
            continue
        dt = t_sec - t0
        dur = max(0.08, t1 - t0)
        u = max(0.0, min(1.0, dt / dur))
        pop = 1.18 - 0.18 * min(1.0, dt / 0.08)
        sc = float(fx.get("scale", 1.0)) * pop
        vx, vy = fx["src_xy"]
        sx, sy = ((vx - x0) / (x1 - x0)) * W, ((vy - y0) / (y1 - y0)) * H
        kind = fx.get("type", "exclaim")
        ink = tuple(ink_rgb)

        if kind == "exclaim":
            SS, pw, ph = 4, 160, 180
            patch = Image.new("RGBA", (pw * SS, ph * SS), (0, 0, 0, 0))
            d = ImageDraw.Draw(patch)
            cx, cy = (pw * SS) * 0.5, (ph * SS) * 0.5
            s = SS * sc
            alpha = int(round(255.0 * min(1.0, (t1 - t_sec) / 0.08, 1.0)))
            fill_col = (244, 198, 78, alpha)
            ink_a = ink + (alpha,)
            # Bold comic exclamation bar + dot with thick ink outline & offset shadow
            bar = [(cx - 10 * s, cy - 42 * s), (cx + 12 * s, cy - 42 * s), (cx + 6 * s, cy + 8 * s), (cx - 6 * s, cy + 8 * s)]
            d.polygon([(px + 4 * s, py + 4 * s) for px, py in bar], fill=ink_a)
            d.polygon(bar, fill=fill_col, outline=ink_a, width=max(2, int(round(4.5 * s))))
            d.ellipse([cx - 8 * s + 4 * s, cy + 20 * s + 4 * s, cx + 8 * s + 4 * s, cy + 36 * s + 4 * s], fill=ink_a)
            d.ellipse([cx - 8 * s, cy + 20 * s, cx + 8 * s, cy + 36 * s], fill=fill_col, outline=ink_a, width=max(2, int(round(4.5 * s))))
            # Two crisp comic impact ticks beside the mark
            for deg in (-35, 10):
                ang = math.radians(deg)
                d.line([(cx + math.cos(ang) * 28 * s, cy + math.sin(ang) * 28 * s),
                        (cx + math.cos(ang) * 48 * s, cy + math.sin(ang) * 48 * s)], fill=ink_a, width=max(2, int(round(3.5 * s))))
            sm = patch.resize((pw, ph), Image.Resampling.LANCZOS)
            ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            ov.paste(sm, (int(round(sx - pw * 0.5)), int(round(sy - ph * 0.5))), sm)
            out = Image.alpha_composite(out, ov)

        elif kind == "sigh_puff":
            SS, pw, ph = 4, 220, 160
            patch = Image.new("RGBA", (pw * SS, ph * SS), (0, 0, 0, 0))
            d = ImageDraw.Draw(patch)
            cx = (pw * SS) * 0.62 - (36.0 * u * SS)
            cy = (ph * SS) * 0.60 - (18.0 * u * SS)
            s = SS * sc * (0.85 + 0.25 * math.sin(math.pi * u))
            alpha = int(round(230.0 * min(1.0, dt / 0.10, (t1 - t_sec) / 0.18)))
            if alpha > 5:
                fill_c = (242, 247, 252, alpha)
                ink_a = ink + (alpha,)
                # Comic cloud puff + swirl line
                blobs = [(-22, 4, 16), (-6, -8, 19), (14, -4, 17), (4, 8, 16)]
                for bx, by, br in blobs:
                    d.ellipse([cx + (bx - br) * s, cy + (by - br) * s, cx + (bx + br) * s, cy + (by + br) * s],
                              fill=ink_a)
                for bx, by, br in blobs:
                    ir = br - 3.5
                    d.ellipse([cx + (bx - ir) * s, cy + (by - ir) * s, cx + (bx + ir) * s, cy + (by + ir) * s],
                              fill=fill_c)
                sm = patch.resize((pw, ph), Image.Resampling.LANCZOS)
                ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                ov.paste(sm, (int(round(sx - pw * 0.5)), int(round(sy - ph * 0.5))), sm)
                out = Image.alpha_composite(out, ov)

        elif kind == "gloom_lines":
            SS, pw, ph = 4, 140, 170
            patch = Image.new("RGBA", (pw * SS, ph * SS), (0, 0, 0, 0))
            d = ImageDraw.Draw(patch)
            slide = 14.0 * u * SS
            alpha = int(round(195.0 * min(1.0, dt / 0.14)))
            line_c = (56, 68, 82, alpha)
            for lx, ly0, ly1 in [(36, 16, 118), (62, 6, 134), (88, 20, 112), (112, 10, 126)]:
                d.line([(lx * SS, ly0 * SS + slide), (lx * SS, ly1 * SS + slide)], fill=line_c, width=int(round(3.6 * SS)))
            sm = patch.resize((pw, ph), Image.Resampling.LANCZOS)
            ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            ov.paste(sm, (int(round(sx - pw * 0.5)), int(round(sy - ph * 0.5))), sm)
            out = Image.alpha_composite(out, ov)
    return out.convert("RGB")


def add_sweat_drop_fx(frame_rgb, box, t_sec, fx_cfg, ink_rgb=(42, 28, 22)):
    t0, t1 = float(fx_cfg["start"]), float(fx_cfg["end"])
    if not (t0 <= t_sec <= t1):
        return frame_rgb
    x0, y0, x1, y1 = box
    dt = t_sec - t0
    dur = max(0.2, t1 - t0)
    slide = float(fx_cfg.get("drop_px", 10.0)) * min(1.0, dt / dur)
    pop = 1.15 - 0.15 * min(1.0, dt / 0.07)
    sc = float(fx_cfg.get("scale", 1.0)) * pop
    vx, vy = float(fx_cfg["src_xy"][0]), float(fx_cfg["src_xy"][1]) + slide
    sx, sy = ((vx - x0) / (x1 - x0)) * W, ((vy - y0) / (y1 - y0)) * H
    SS, pw, ph = 4, 56, 72
    patch = Image.new("RGBA", (pw * SS, ph * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(patch)
    cx, cy = (pw * SS) * 0.5, (ph * SS) * 0.5
    s = SS * sc * 1.4
    pts = [(cx, cy - 13 * s), (cx + 8 * s, cy + 2 * s), (cx + 7 * s, cy + 9 * s), (cx, cy + 13 * s), (cx - 7 * s, cy + 9 * s), (cx - 8 * s, cy + 2 * s)]
    d.polygon(pts, fill=(195, 228, 242, 238), outline=tuple(ink_rgb) + (255,))
    d.line(pts + [pts[0]], fill=tuple(ink_rgb) + (255,), width=max(2, int(round(2.0 * SS))))
    d.ellipse([cx - 3.2 * s, cy + 1.0 * s, cx - 0.5 * s, cy + 5.8 * s], fill=(255, 255, 255, 235))
    sm = patch.resize((pw, ph), Image.Resampling.LANCZOS)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ov.paste(sm, (int(round(sx - pw * 0.5)), int(round(sy - ph * 0.5))), sm)
    return Image.alpha_composite(frame_rgb.convert("RGBA"), ov).convert("RGB")


def apply_collar_head_nod(img, t_sec, nods_cfg):
    for nd in nods_cfg:
        t0 = float(nd["start"])
        dur = max(0.08, float(nd.get("dur", 0.28)))
        if not (t0 <= t_sec <= t0 + dur):
            continue
        u = (t_sec - t0) / dur
        wave = math.sin(math.pi * (u ** 0.65)) - 0.14 * math.sin(2.0 * math.pi * u)
        deg = float(nd.get("deg", -1.4)) * wave
        if abs(deg) < 0.05:
            continue
        px, py = nd["pivot_xy"]
        cy = int(round(float(nd.get("collar_y", py))))
        bx0, by0, bx1, by1 = nd.get("head_box", [max(0, int(px - 170)), max(0, int(cy - 360)), min(img.width, int(px + 170)), cy])
        rot = img.rotate(deg, resample=Image.Resampling.BICUBIC, center=(px, py))
        mask = Image.new("L", img.size, 0)
        ImageDraw.Draw(mask).ellipse([bx0, by0, bx1, cy + 6], fill=255)
        # Hard-clip bottom cleanly right inside the collar shadow line (no horizontal bar!)
        ImageDraw.Draw(mask).rectangle([0, cy, img.width, img.height], fill=0)
        mask = mask.filter(ImageFilter.GaussianBlur(4.0))
        return Image.composite(rot, img, mask)
    return img


def apply_breath_or_tremor(img, t_sec, cut):
    if "tremor" in cut:
        tr = cut["tremor"]
        t0, t1 = float(tr["start"]), float(tr.get("end", cut["end"]))
        if t0 <= t_sec <= t1:
            amp = float(tr.get("amp_px", 1.2))
            dx = amp * math.sin(2.0 * math.pi * 11.5 * (t_sec - t0))
            dy = amp * 0.5 * math.cos(2.0 * math.pi * 17.0 * (t_sec - t0))
            if "box" in tr:
                bx0, by0, bx1, by1 = [int(round(v)) for v in tr["box"]]
                shifted = img.transform(img.size, Image.Transform.AFFINE, (1, 0, -dx, 0, 1, -dy), resample=Image.Resampling.BICUBIC)
                mask = Image.new("L", img.size, 0)
                ImageDraw.Draw(mask).rounded_rectangle([bx0, by0, bx1, by1], radius=16, fill=255)
                mask = mask.filter(ImageFilter.GaussianBlur(6.0))
                return Image.composite(shifted, img, mask)
            return img.transform(img.size, Image.Transform.AFFINE, (1, 0, -dx, 0, 1, -dy), resample=Image.Resampling.BICUBIC)
    if "breath" in cut:
        br = cut["breath"]
        amp = float(br.get("amp_px", 1.2))
        per = max(0.8, float(br.get("period", 2.6)))
        dy = amp * (0.5 - 0.5 * math.cos(2.0 * math.pi * (t_sec / per)))
        return img.transform(img.size, Image.Transform.AFFINE, (1, 0, 0, 0, 1, -dy), resample=Image.Resampling.BICUBIC)
    return img


def render_split_climax(top_img, bot_img, t_sec, split_cfg):
    t0 = float(split_cfg["start"])
    dur = float(split_cfg.get("total_dur", 2.35))
    glide = float(split_cfg.get("glide_dur", 0.14))
    s = smoothstep((t_sec - t0) / max(0.02, glide))
    p_clip = max(0.0, min(1.0, (t_sec - t0) / max(0.1, dur)))

    tw, th = top_img.size
    top_cfg = split_cfg["top"]
    sc_t = (W / float(tw)) * (float(top_cfg["start_zoom"]) * (1.0 - s) + (float(top_cfg["end_zoom"]) + float(top_cfg.get("push", 0.036)) * p_clip) * s)
    mw, mh = int(round(tw * sc_t)), int(round(th * sc_t))
    m_res = top_img.resize((mw, mh), Image.Resampling.LANCZOS)
    ax, ay = top_cfg["anchor_xy"]
    cx = float(top_cfg["start_screen_xy"][0]) * (1.0 - s) + float(top_cfg["end_screen_xy"][0]) * s
    cy = float(top_cfg["start_screen_xy"][1]) * (1.0 - s) + float(top_cfg["end_screen_xy"][1]) * s
    mx_p, my_p = int(round(cx - ax * (mw / float(tw)))), int(round(cy - ay * (mh / float(th))))

    top_canvas = Image.new("RGB", (W, H), top_img.getpixel((15, 15)))
    if mx_p > 0:
        top_canvas.paste(m_res.crop((0, 0, 8, mh)).resize((mx_p + 2, mh), Image.Resampling.BILINEAR), (0, my_p))
    if mx_p + mw < W:
        top_canvas.paste(m_res.crop((mw - 8, 0, mw, mh)).resize((W - (mx_p + mw) + 2, mh), Image.Resampling.BILINEAR), (mx_p + mw - 1, my_p))
    top_canvas.paste(m_res, (mx_p, my_p))
    if s <= 0.001:
        return top_canvas

    bw, bh = bot_img.size
    bot_cfg = split_cfg["bottom"]
    drop = (1.0 - s) * 1020.0
    y_left, y_right = int(round(990 + drop)), int(round(710 + drop))
    sc_b = (W / float(bw)) * (float(bot_cfg["zoom"]) + float(bot_cfg.get("push", 0.036)) * p_clip)
    dw, dh = int(round(bw * sc_b)), int(round(bh * sc_b))
    d_res = bot_img.resize((dw, dh), Image.Resampling.LANCZOS)
    bax, bay = bot_cfg["anchor_xy"]
    dx_p = int(round(float(bot_cfg["screen_xy"][0]) - bax * (dw / float(bw))))
    dy_p = int(round((float(bot_cfg["screen_xy"][1]) + drop * 0.48) - bay * (dh / float(bh))))

    bot_canvas = Image.new("RGB", (W, H), bot_img.getpixel((15, 15)))
    if dx_p > 0:
        bot_canvas.paste(d_res.crop((0, 0, 8, dh)).resize((dx_p + 2, dh), Image.Resampling.BILINEAR), (0, dy_p))
    if dx_p + dw < W:
        bot_canvas.paste(d_res.crop((dw - 8, 0, dw, dh)).resize((W - (dx_p + dw) + 2, dh), Image.Resampling.BILINEAR), (dx_p + dw - 1, dy_p))
    bot_canvas.paste(d_res, (dx_p, dy_p))

    if "sparks" in bot_cfg:
        st0, st1 = float(bot_cfg["sparks"]["start"]), float(bot_cfg["sparks"]["end"])
        if st0 <= t_sec <= st1:
            sp = math.sin(math.pi * max(0.0, min(1.0, (t_sec - st0) / max(0.05, st1 - st0))))
            if sp > 0.05:
                hx, hy = dx_p + bax * (dw / float(bw)), dy_p + (bay - 20.0) * (dh / float(bh))
                SS, pw, ph = 4, 640, 360
                patch = Image.new("RGBA", (pw * SS, ph * SS), (0, 0, 0, 0))
                pd = ImageDraw.Draw(patch)
                sa = int(round(240.0 * sp))
                for deg in (-162, -142, -38, -18):
                    rad = math.radians(deg)
                    r1, r2 = (196.0 + 14.0 * sp) * SS, (256.0 + 26.0 * sp) * SS
                    p1 = ((pw * SS) * 0.5 + math.cos(rad) * r1, (ph * SS) * 0.56 + math.sin(rad) * r1)
                    p2 = ((pw * SS) * 0.5 + math.cos(rad) * r2, (ph * SS) * 0.56 + math.sin(rad) * r2)
                    pd.line([p1, p2], fill=(42, 28, 22, sa), width=int(round(9.0 * SS)), joint="curve")
                    pd.line([p1, p2], fill=(255, 224, 128, sa), width=int(round(4.5 * SS)), joint="curve")
                ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                ov.paste(patch.resize((pw, ph), Image.Resampling.LANCZOS), (int(round(hx - pw * 0.5)), int(round(hy - ph * 0.5))), patch.resize((pw, ph), Image.Resampling.LANCZOS))
                bot_canvas = Image.alpha_composite(bot_canvas.convert("RGBA"), ov).convert("RGB")

    mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask).polygon([(0, y_left), (W, y_right), (W, H + 400), (0, H + 400)], fill=255)
    comp = Image.composite(bot_canvas, top_canvas, mask)
    ImageDraw.Draw(comp).line([(-10, y_left + 4), (W + 10, y_right - 4)], fill=(255, 255, 255), width=14)
    return comp


def main():
    ap = argparse.ArgumentParser(description="Render 1080x1920 2D cartoon Short from declarative project.json.")
    ap.add_argument("--config", required=True, help="Path to project.json")
    ap.add_argument("--output", required=True, help="Output .mp4 path (or .jpg/.png when --isolate-plate is set)")
    ap.add_argument("--previews", help="Optional folder for extracted preview JPEGs")
    ap.add_argument("--isolate-plate", help="Fast isolated preview of a single plate state (saves side-by-side hold + hairline crop image)")
    ap.add_argument("--dy", type=float, default=0.0, help="Optional brow dy shift (px) for --isolate-plate preview")
    ap.add_argument("--range", nargs=2, type=float, metavar=("START", "END"), help="Render only [START, END] seconds for rapid iteration")
    ap.add_argument("--clean-cel", action="store_true", help="Apply flat-cel anti-AI raster cleanup to all plates at load time")
    args = ap.parse_args()

    cfg_dir = os.path.dirname(os.path.abspath(args.config))
    with open(args.config) as f:
        cfg = json.load(f)

    def resolve(p):
        return p if os.path.isabs(p) else os.path.join(cfg_dir, p)

    if args.isolate_plate:
        if args.isolate_plate not in cfg.get("plates", {}):
            raise RuntimeError(f"Plate '{args.isolate_plate}' not found in {args.config}")
        pcfg = cfg["plates"][args.isolate_plate]
        base_img = Image.open(resolve(pcfg["image"])).convert("RGB")
        shifted_img = base_img
        if pcfg.get("forehead_brow") and abs(args.dy) >= 0.4:
            shifted_img = apply_forehead_brow_shift(base_img, pcfg["forehead_brow"], args.dy)
        # Build side-by-side: [Full 1080x1920 Scale | Hairline-to-Eyes Zoomed Hold | Shifted Transition Crop]
        anchor = pcfg["eye_specs"][0]["curve"][:2] if pcfg.get("eye_specs") else [base_img.width * 0.5, base_img.height * 0.4]
        cx = (pcfg["eye_specs"][0]["curve"][0] + pcfg["eye_specs"][1]["curve"][0]) * 0.5 if len(pcfg.get("eye_specs", [])) >= 2 else anchor[0]
        cy = anchor[1]
        cbox = (max(0, int(cx - 170)), max(0, int(cy - 180)), min(base_img.width, int(cx + 170)), min(base_img.height, int(cy + 120)))
        c_hold = base_img.crop(cbox).resize((540, 480), Image.Resampling.LANCZOS)
        c_shift = shifted_img.crop(cbox).resize((540, 480), Image.Resampling.LANCZOS)
        sheet = Image.new("RGB", (1080, 480))
        sheet.paste(c_hold, (0, 0))
        sheet.paste(c_shift, (540, 0))
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        sheet.save(args.output, quality=95)
        print(f"Isolated plate preview ('{args.isolate_plate}', dy={args.dy}) -> {args.output}")
        return

    audio_wav = resolve(cfg["audio"])
    words_json = resolve(cfg["words"]) if cfg.get("words") else None
    subtitles_json = resolve(cfg["subtitles"])
    ink = tuple(cfg.get("ink_rgb", [42, 28, 22]))
    mode = str(cfg.get("mode", "lip_sync")).lower()
    is_animatic = (mode == "animatic")
    sub_style = str(cfg.get("subtitle_style", "plan3")).lower()
    default_sub_y = 1480.0 if sub_style == "plan3" else 430.0
    sub_bottom_y = float(cfg.get("subtitle_bottom_y", default_sub_y))
    global_clean_cel = bool(args.clean_cel or cfg.get("clean_cel", False))

    with wave.open(audio_wav, "rb") as wf:
        dur = wf.getnframes() / float(wf.getframerate())
    total_frames = int(round(dur * FPS))

    speech_windows = cfg["speech_windows"]
    if isinstance(speech_windows, str):
        with open(resolve(speech_windows)) as f:
            speech_windows = json.load(f)
    hum_windows = cfg.get("hum_windows", [])

    for cut in cfg["timeline"]:
        z0 = float(cut.get("zoom_start", 1.0))
        default_z1 = z0 if (is_animatic or "video" in cut) else z0 * 1.035
        z1 = float(cut.get("zoom_end", default_z1))
        if z1 < z0 - 1e-6 and not cut.get("allow_zoom_out", False):
            raise RuntimeError(f"Zoom-out forbidden on beat '{cut.get('plate') or cut.get('video')}': zoom_start={z0} > zoom_end={z1}")
        pname = cut.get("plate")
        if pname and not is_animatic and not cut.get("force_closed", False) and not cut.get("allow_wide_speech", False):
            pcfg_chk = cfg.get("plates", {}).get(pname, {})
            if "mouth" in pcfg_chk and z0 < 1.35:
                img_path = resolve(pcfg_chk["image"])
                with Image.open(img_path) as im_chk:
                    is_wide_plate = (im_chk.width / float(max(1, im_chk.height))) > 0.65
                if is_wide_plate:
                    print(f"[QA WARNING] Speaking beat '{pname}' ({cut['start']}..{cut['end']}s) has wide zoom_start={z0} < 1.35 on multi/3:4 plate — prefer zoomed close-up (>=1.45x) when lips move or set force_closed=true!")

    visemes, silent_flags = build_viseme_schedule(
        audio_wav, words_json, speech_windows, hum_windows, total_frames, subtitles_json=subtitles_json
    )
    print("Viseme distribution:", dict(collections.Counter(visemes)))
    leaks = sum(1 for f, is_sil in enumerate(silent_flags) if is_sil and visemes[f] != "X")
    if leaks > 0:
        raise RuntimeError(f"Silence mouth leak assertion failed: {leaks} non-'X' silent frames")

    # Preload plates, synthetic blinks, mouth variants & cel brow swap caches
    raw_plates = {}
    plate_variants = {}
    for pname, pcfg in cfg.get("plates", {}).items():
        base_img = Image.open(resolve(pcfg["image"])).convert("RGB")
        if global_clean_cel or pcfg.get("clean_cel", False):
            base_img = clean_cel_image(base_img)
        raw_plates[pname] = base_img
        if "blink_image" in pcfg:
            blink_img = Image.open(resolve(pcfg["blink_image"])).convert("RGB")
        elif "eye_specs" in pcfg:
            blink_img = apply_synthetic_blink(base_img, pcfg["eye_specs"], ink_rgb=ink)
        else:
            blink_img = base_img

        if "mouth" in pcfg:
            v_open = build_mouth_variants(base_img, pcfg["mouth"], ink_rgb=ink)
            v_blink = build_mouth_variants(blink_img, pcfg["mouth"], ink_rgb=ink)
        else:
            v_open = {"X": base_img}
            v_blink = {"X": blink_img}

        if "secondary_eye_specs" in pcfg:
            sec_blink_img = apply_synthetic_blink(base_img, pcfg["secondary_eye_specs"], ink_rgb=ink)
            v_blink_sec = build_mouth_variants(sec_blink_img, pcfg["mouth"], ink_rgb=ink) if "mouth" in pcfg else {"X": sec_blink_img}
        else:
            v_blink_sec = None

        brow_swaps = {}
        for sname, scfg in pcfg.get("cel_brow_swaps", {}).items():
            ref_o = raw_plates.get(scfg["ref_plate"]) or Image.open(resolve(cfg["plates"][scfg["ref_plate"]]["image"])).convert("RGB")
            ref_b_path = cfg["plates"][scfg["ref_plate"]].get("blink_image")
            ref_b = Image.open(resolve(ref_b_path)).convert("RGB") if ref_b_path else ref_o
            brow_swaps[sname] = (
                {k: apply_cel_brow_swap(im, ref_o, scfg["box"], float(scfg.get("blur", 0.7))) for k, im in v_open.items()},
                {k: apply_cel_brow_swap(im, ref_b, scfg["box"], float(scfg.get("blur", 0.7))) for k, im in v_blink.items()},
            )

        # Safe procedural expressions (sampling blink STRICTLY from untouched base_img so lowered lids never corrupt skin_xy)
        expr_variants = {}
        for ename, ecfg in pcfg.get("expr_variants", {}).items():
            e_open_base = base_img
            e_blink_base = blink_img
            if "brow_pose" in ecfg and pcfg.get("forehead_brow"):
                e_open_base = apply_cel_brow_pose(e_open_base, pcfg["forehead_brow"], pose=ecfg["brow_pose"], ink_rgb=ink)
                e_blink_base = apply_cel_brow_pose(e_blink_base, pcfg["forehead_brow"], pose=ecfg["brow_pose"], ink_rgb=ink)
            if "lid_frac" in ecfg and pcfg.get("eye_specs"):
                e_open_base = apply_half_lid_expr(e_open_base, pcfg["eye_specs"], lid_frac=float(ecfg["lid_frac"]),
                                                  line_w=int(ecfg.get("line_w", 4)), ink_rgb=ink)
            if "mouth" in pcfg:
                ev_open = build_mouth_variants(e_open_base, pcfg["mouth"], ink_rgb=ink)
                ev_blink = build_mouth_variants(e_blink_base, pcfg["mouth"], ink_rgb=ink)
            else:
                ev_open = {"X": e_open_base}
                ev_blink = {"X": e_blink_base}
            expr_variants[ename] = (ev_open, ev_blink)

        plate_variants[pname] = {
            "open": v_open, "blink": v_blink,
            "blink_sec": v_blink_sec,
            "brow_cfg": pcfg.get("forehead_brow"),
            "brow_swaps": brow_swaps,
            "expr_variants": expr_variants,
        }

    def parse_blink_frames(times_list):
        frames = set()
        for bt in times_list:
            if isinstance(bt, list):
                f0, count = int(round(bt[0] * FPS)), int(bt[1])
            else:
                f0, count = int(round(float(bt) * FPS)), 2
            for k in range(count):
                frames.add(f0 + k)
        return frames

    blink_frames = parse_blink_frames(cfg.get("blink_times", []))
    sec_blink_frames = parse_blink_frames(cfg.get("secondary_blink_times", []))

    with tempfile.TemporaryDirectory() as tmp:
        raw_dir = os.path.join(tmp, "raw_frames")
        sub_dir = os.path.join(tmp, "sub_frames")
        os.makedirs(raw_dir, exist_ok=True)
        os.makedirs(sub_dir, exist_ok=True)

        ensure_subtitle_binary()
        subprocess.run([SUB_BIN, subtitles_json, sub_dir, str(total_frames), str(FPS), str(sub_bottom_y), sub_style], check=True)

        cuts = cfg["timeline"]
        split_cfg = cfg.get("split_climax")

        # Extract frames for any animated video clip beats (e.g., Cartoon Animator 5 / puppet MP4s)
        video_beat_frames = {}
        for c_idx, cut in enumerate(cuts):
            if "video" in cut:
                vpath = resolve(cut["video"])
                vstart = float(cut.get("video_start", 0.0))
                vdur = max(0.05, float(cut["end"]) - float(cut["start"]))
                vdir = os.path.join(tmp, f"vbeat_{c_idx}")
                os.makedirs(vdir, exist_ok=True)
                cmd = ["ffmpeg", "-y", "-ss", str(vstart), "-i", vpath]
                if not cut.get("loop", False):
                    cmd += ["-t", str(vdur + 0.1)]
                cmd += ["-vf", f"fps={FPS}", os.path.join(vdir, "vf_%05d.png"), "-loglevel", "error"]
                subprocess.run(cmd, check=True)
                files = sorted(f for f in os.listdir(vdir) if f.endswith(".png"))
                if not files:
                    raise RuntimeError(f"No frames extracted from video clip: {vpath}")
                video_beat_frames[c_idx] = [os.path.join(vdir, fn) for fn in files]

        if args.range:
            r_start = max(0.0, float(args.range[0]))
            r_end = min(dur, float(args.range[1]))
            f_start = max(0, int(round(r_start * FPS)))
            f_end = min(total_frames, int(round(r_end * FPS)))
        else:
            r_start, r_end = 0.0, dur
            f_start, f_end = 0, total_frames

        def render_cut_frame(c_idx, t_eval, v_eval, bl_eval, sec_bl_eval=False):
            c = cuts[c_idx]
            if c_idx in video_beat_frames:
                vlist = video_beat_frames[c_idx]
                local_f = max(0, int(round((t_eval - float(c["start"])) * FPS)))
                vfile = vlist[local_f % len(vlist)] if c.get("loop", False) else vlist[min(local_f, len(vlist) - 1)]
                c_img = Image.open(vfile).convert("RGB")
            else:
                pvars = plate_variants[c["plate"]]
                use_v = "X" if c.get("force_closed", is_animatic and not c.get("lip_sync", False)) else v_eval

                expr_name = None
                for ew in c.get("expr_events", []):
                    if float(ew["start"]) <= t_eval < float(ew.get("end", c["end"])):
                        expr_name = ew["expr"]

                swap_name = None
                for sw in c.get("cel_brow_events", []):
                    if float(sw["start"]) <= t_eval < float(sw.get("end", c["end"])):
                        swap_name = sw["swap"]
                if expr_name and expr_name in pvars["expr_variants"]:
                    e_open, e_blink = pvars["expr_variants"][expr_name]
                    c_img = (e_blink if bl_eval else e_open).get(use_v, e_open["X"])
                elif swap_name and swap_name in pvars["brow_swaps"]:
                    s_open, s_blink = pvars["brow_swaps"][swap_name]
                    c_img = (s_blink if bl_eval else s_open).get(use_v, s_open["X"])
                else:
                    if sec_bl_eval and not bl_eval and pvars.get("blink_sec") is not None:
                        c_img = pvars["blink_sec"].get(use_v, pvars["blink_sec"]["X"])
                    else:
                        c_img = (pvars["blink"] if bl_eval else pvars["open"]).get(use_v, pvars["open"]["X"])

                if pvars["brow_cfg"] and "brow_lift" in c:
                    bl_cfg = c["brow_lift"]
                    bt0 = float(bl_cfg.get("start", c["start"]))
                    bdur = float(bl_cfg.get("dur", float(c["end"]) - bt0))
                    if bt0 <= t_eval <= bt0 + bdur:
                        dy = float(bl_cfg["dy"]) * math.sin(math.pi * max(0.0, min(1.0, (t_eval - bt0) / max(0.05, bdur))))
                        c_img = apply_forehead_brow_shift(c_img, pvars["brow_cfg"], dy)

            u = max(0.0, min(1.0, (t_eval - float(c["start"])) / max(0.05, float(c["end"]) - float(c["start"]))))
            ease_mode = str(c.get("ease", cfg.get("ease", "linear"))).lower()
            if ease_mode == "snap_hold":
                snap_dur = float(c.get("snap_dur", 0.14))
                su = max(0.0, min(1.0, (t_eval - float(c["start"])) / max(0.04, snap_dur)))
                u_zoom = 0.85 * (1.0 - (1.0 - su) ** 2.6) + 0.15 * u
            elif ease_mode == "ease_out_hold":
                snap_dur = float(c.get("snap_dur", 0.60))
                su = max(0.0, min(1.0, (t_eval - float(c["start"])) / max(0.04, snap_dur)))
                u_zoom = smoothstep(su)
            else:
                u_zoom = u
            z0 = float(c.get("zoom_start", 1.0))
            default_z1 = z0 if (is_animatic or c_idx in video_beat_frames) else z0 * 1.035
            z1 = float(c.get("zoom_end", default_z1))
            cx0 = float(c.get("norm_cx_start", c.get("norm_cx", 0.5)))
            cx1 = float(c.get("norm_cx_end", c.get("norm_cx", 0.5)))
            cy0 = float(c.get("norm_cy_start", c.get("norm_cy", 0.52)))
            cy1 = float(c.get("norm_cy_end", c.get("norm_cy", 0.52)))
            cx_cur = cx0 + (cx1 - cx0) * u_zoom
            cy_cur = cy0 + (cy1 - cy0) * u_zoom
            sh_amp = float(c.get("shake", 0.0))
            if sh_amp > 0.0:
                cx_cur += (sh_amp / float(c_img.width)) * math.sin(t_eval * 88.0) * math.cos(t_eval * 37.0)
                cy_cur += (sh_amp / float(c_img.height)) * math.cos(t_eval * 94.0)
            out_fr, box = crop_lanczos(c_img, z0 + (z1 - z0) * u_zoom, cx_cur, cy_cur)
            if "vein_fx" in c:
                out_fr = add_vein_pulse_fx(out_fr, box, t_eval, c["vein_fx"])
            if "sweat_fx" in c:
                out_fr = add_sweat_drop_fx(out_fr, box, t_eval, c["sweat_fx"], ink_rgb=ink)
            if "comic_fx" in c:
                out_fr = add_comic_fx(out_fr, box, t_eval, c["comic_fx"], ink_rgb=ink)
            return out_fr

        print(f"Rendering frames {f_start}..{f_end} ({r_start:.2f}s..{r_end:.2f}s @ {FPS}fps)...")
        for idx, f in enumerate(range(f_start, f_end)):
            t = f / float(FPS)
            is_bl = f in blink_frames
            is_sec_bl = f in sec_blink_frames
            v = visemes[f]

            if split_cfg and t >= float(split_cfg["start"]):
                top_p = split_cfg["top"]["plate"]
                bot_p = split_cfg["bottom"]["plate"]
                t_vars = plate_variants[top_p]
                b_vars = plate_variants[bot_p]
                t_img = (t_vars["blink"] if is_bl else t_vars["open"]).get(v, t_vars["open"]["X"])
                b_img = (b_vars["blink"] if is_bl else b_vars["open"])["X"]
                frame = render_split_climax(t_img, b_img, t, split_cfg)
            else:
                cut_idx = next((i for i, c in enumerate(cuts) if float(c["start"]) <= t < float(c["end"])), len(cuts) - 1)
                cut = cuts[cut_idx]
                frame = render_cut_frame(cut_idx, t, v, is_bl, is_sec_bl)
                cf_dur = float(cut.get("crossfade_dur", 0.0))
                if cf_dur > 0.0 and cut_idx > 0:
                    dt_in = t - float(cut["start"])
                    if 0.0 <= dt_in < cf_dur:
                        prev_frame = render_cut_frame(cut_idx - 1, t, v, is_bl, is_sec_bl)
                        alpha = smoothstep(dt_in / cf_dur)
                        frame = Image.blend(prev_frame, frame, alpha)
                fade_rgb = tuple(cut.get("fade_rgb", [36, 44, 52]))
                fi_dur = float(cut.get("fade_in", 0.0))
                if fi_dur > 0.0 and (t - float(cut["start"])) < fi_dur:
                    a_in = smoothstep((t - float(cut["start"])) / fi_dur)
                    frame = Image.blend(Image.new("RGB", (W, H), fade_rgb), frame, a_in)
                fo_dur = float(cut.get("fade_out", 0.0))
                if fo_dur > 0.0 and (float(cut["end"]) - t) < fo_dur:
                    a_out = smoothstep((float(cut["end"]) - t) / fo_dur)
                    frame = Image.blend(Image.new("RGB", (W, H), fade_rgb), frame, a_out)

            frame.save(os.path.join(raw_dir, f"frame_{idx:05d}.png"), compress_level=1)
            if args.range:
                sub_src = os.path.join(sub_dir, f"frame_{f:04d}.png")
                sub_dst = os.path.join(sub_dir, f"range_{idx:04d}.png")
                shutil.copy2(sub_src, sub_dst)

        sub_pattern = "range_%04d.png" if args.range else "frame_%04d.png"
        audio_clip = audio_wav
        if args.range:
            audio_clip = os.path.join(tmp, "audio_slice.wav")
            subprocess.run([
                "ffmpeg", "-y", "-ss", str(r_start), "-to", str(r_end), "-i", audio_wav,
                "-ar", "48000", "-ac", "1", audio_clip, "-loglevel", "error",
            ], check=True)

        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        subprocess.run([
            "ffmpeg", "-y",
            "-framerate", str(FPS), "-i", os.path.join(raw_dir, "frame_%05d.png"),
            "-framerate", str(FPS), "-i", os.path.join(sub_dir, sub_pattern),
            "-i", audio_clip,
            "-filter_complex", "[0:v][1:v]overlay=0:0:shortest=1[vout]",
            "-map", "[vout]", "-map", "2:a",
            "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", "-r", str(FPS),
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest", args.output,
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        if args.previews:
            os.makedirs(args.previews, exist_ok=True)
            pts = cfg.get("preview_times", [0.85, 6.65, 12.80, 15.50, 18.12])
            if args.range:
                pts = [round(r_start + 0.15, 2), round((r_start + r_end) * 0.5, 2), round(max(r_start, r_end - 0.15), 2)]
            for pt in pts:
                seek_t = pt - r_start if args.range else pt
                if 0.0 <= seek_t <= (r_end - r_start):
                    subprocess.run(
                        ["ffmpeg", "-y", "-ss", str(seek_t), "-i", args.output, "-frames:v", "1", "-q:v", "2",
                         os.path.join(args.previews, f"preview_{pt:.2f}.jpg"), "-loglevel", "error"],
                        check=True,
                    )
            # Export a single QA contact sheet showing [Base | Blink | Open Mouth "A"] for all active calibrated plates
            qa_rows = []
            for pname, pcfg in cfg.get("plates", {}).items():
                if pname not in plate_variants:
                    continue
                if not any(k in pcfg for k in ("eye_specs", "mouth", "secondary_eye_specs")):
                    continue
                pv = plate_variants[pname]
                ref_x = pv["open"]["X"]
                ref_b = pv["blink"]["X"]
                ref_a = pv["open"].get("A", ref_x)
                pts_xy = []
                for es in pcfg.get("eye_specs", []):
                    pts_xy.append(es["curve"][:2])
                if "mouth" in pcfg:
                    pts_xy.append(pcfg["mouth"]["center"])
                if not pts_xy:
                    continue
                xs, ys = [q[0] for q in pts_xy], [q[1] for q in pts_xy]
                cx, cy = (min(xs) + max(xs)) * 0.5, (min(ys) + max(ys)) * 0.5
                half = max(110, int(round(max(max(xs) - min(xs), max(ys) - min(ys)) * 1.15)))
                cb = (max(0, int(cx - half)), max(0, int(cy - half)), min(ref_x.width, int(cx + half)), min(ref_x.height, int(cy + half)))
                row = Image.new("RGB", (180 * 3, 200), (242, 242, 242))
                rd = ImageDraw.Draw(row)
                for idx_c, (lbl_c, src_im) in enumerate([("X", ref_x), ("BLINK", ref_b), ("A", ref_a)]):
                    row.paste(src_im.crop(cb).resize((180, 180), Image.Resampling.LANCZOS), (idx_c * 180, 20))
                    rd.text((idx_c * 180 + 5, 3), f"{pname[:14]}:{lbl_c}", fill=(20, 20, 20))
                qa_rows.append(row)
            if qa_rows:
                qa_sheet = Image.new("RGB", (540, 200 * len(qa_rows)))
                for r_i, r_im in enumerate(qa_rows):
                    qa_sheet.paste(r_im, (0, r_i * 200))
                qa_sheet.save(os.path.join(args.previews, "qa_blink_mouth_sheet.jpg"), quality=92)
            # Export all 7 viseme mouth variants [X, M, S, H, E, A, O] per speaking mouth plate for instant alignment/scar check
            mouth_rows = []
            vis_order = ["X", "M", "S", "H", "E", "A", "O"]
            for pname, pcfg in cfg.get("plates", {}).items():
                if pname not in plate_variants or "mouth" not in pcfg:
                    continue
                pv = plate_variants[pname]
                mx, my = pcfg["mouth"]["center"]
                mhalf = max(75, int(round(48 * max(1.0, float(pcfg["mouth"].get("scale", 1.0))))))
                mcb = (max(0, int(mx - mhalf)), max(0, int(my - mhalf)),
                       min(pv["open"]["X"].width, int(mx + mhalf)), min(pv["open"]["X"].height, int(my + mhalf)))
                mrow = Image.new("RGB", (140 * len(vis_order), 160), (242, 242, 242))
                md = ImageDraw.Draw(mrow)
                for v_i, vc in enumerate(vis_order):
                    vim = pv["open"].get(vc, pv["open"]["X"])
                    mrow.paste(vim.crop(mcb).resize((140, 140), Image.Resampling.LANCZOS), (v_i * 140, 20))
                    md.text((v_i * 140 + 4, 3), f"{pname[:10]}:{vc}", fill=(20, 20, 20))
                mouth_rows.append(mrow)
            if mouth_rows:
                msheet = Image.new("RGB", (140 * len(vis_order), 160 * len(mouth_rows)))
                for r_i, r_im in enumerate(mouth_rows):
                    msheet.paste(r_im, (0, r_i * 160))
                msheet.save(os.path.join(args.previews, "qa_lip_sync_strip.jpg"), quality=92)

    probe = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name,width,height,r_frame_rate,sample_rate",
        "-of", "default=noprint_wrappers=1", args.output,
    ], text=True)
    print(f"Done -> {args.output}\n{probe.strip()}")


if __name__ == "__main__":
    main()
