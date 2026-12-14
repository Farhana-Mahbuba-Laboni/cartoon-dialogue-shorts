#!/usr/bin/env python3
"""Render an animated 1080x1920 30fps cool-slate halftone comic title card."""

import argparse
import math
import os
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1080, 1920, 30
INK = (42, 28, 22, 255)
INK_RGB = (42, 28, 22)
BG_A = np.array([154, 172, 184], dtype=np.float32)
BG_B = np.array([138, 156, 169], dtype=np.float32)


def find_font(size):
    for path in (
        "/System/Library/Fonts/Supplemental/ChalkboardSE.ttc",
        "/System/Library/Fonts/Supplemental/Chalkboard.ttc",
        "/System/Library/Fonts/Supplemental/Comic Sans MS Bold.ttf",
        "/System/Library/Fonts/HelveticaNeue.ttc",
    ):
        if os.path.exists(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def build_bg_plate():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ang = np.arctan2(yy - H * 0.46, xx - W * 0.50)
    rays = 0.5 + 0.5 * np.sign(np.sin(ang * 10.0))
    arr = (1.0 - rays[:, :, None]) * BG_A + rays[:, :, None] * BG_B
    bg = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    d = ImageDraw.Draw(bg)
    # Subtle halftone dot grid top/bottom fade
    for gy in range(28, H, 54):
        dist = abs(gy - H * 0.46) / (H * 0.50)
        if dist < 0.28:
            continue
        r = max(2.0, min(6.5, dist * 7.2))
        a = int(round(min(95, dist * 105)))
        for gx in range(28, W, 54):
            d.ellipse([gx - r, gy - r, gx + r, gy + r], fill=(95, 112, 126, a))
    # Full-bleed edge-to-edge background (no outer screen border that triggers FB border penalty)
    return bg


def draw_star(draw, cx, cy, r_out, r_in, rot_deg, fill=(247, 201, 74, 255)):
    pts = []
    for i in range(8):
        a = math.radians(rot_deg + i * 45.0)
        r = r_out if i % 2 == 0 else r_in
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    draw.polygon(pts, fill=fill, outline=INK)


def render_title_card(line1, line2, tag, dur_sec, out_mp4):
    n_frames = max(6, int(round(dur_sec * FPS)))
    bg = build_bg_plate()
    f_big = find_font(92)
    f_tag = find_font(34)

    os.makedirs(os.path.dirname(os.path.abspath(out_mp4)), exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p", out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    for fi in range(n_frames):
        t = fi / float(FPS)
        u = min(1.0, t / 0.16)
        pop = 0.88 + 0.14 * math.sin(u * math.pi * 0.5) + 0.02 * (1.0 - u)
        if u >= 1.0:
            pop = 1.0 + 0.008 * math.sin((t - 0.16) * 3.0)

        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        bw, bh = 880, 420
        bx0, by0 = (W - bw) // 2, int(H * 0.48 - bh // 2)
        card = Image.new("RGBA", (bw + 80, bh + 120), (0, 0, 0, 0))
        dc = ImageDraw.Draw(card)
        ox, oy = 40, 70
        # Drop shadow + white card
        dc.rounded_rectangle([ox + 14, oy + 14, ox + bw + 14, oy + bh + 14], radius=24, fill=INK)
        dc.rounded_rectangle([ox, oy, ox + bw, oy + bh], radius=24, fill=(249, 251, 252, 255), outline=INK, width=9)

        # Top yellow pill tag
        if tag:
            tw = dc.textlength(tag, font=f_tag) + 46
            dc.rounded_rectangle([ox + 44, oy - 24, ox + 44 + tw, oy + 32], radius=16, fill=(247, 201, 74, 255), outline=INK, width=6)
            dc.text((ox + 67, oy - 16), tag, font=f_tag, fill=INK)

        # Center text lines
        cx_c = ox + bw * 0.5
        dc.text((cx_c, oy + 145), line1, font=f_big, fill=INK, anchor="mm")
        if line2:
            dc.text((cx_c, oy + 275), line2, font=f_big, fill=(224, 108, 72, 255), stroke_width=4, stroke_fill=INK, anchor="mm")

        # Corner star sparkles
        rot = t * 40.0
        draw_star(dc, ox + bw - 6, oy + 4, 28, 9, rot)
        draw_star(dc, ox + 12, oy + bh - 8, 20, 7, -rot)

        rot_card = card.rotate(2.2, resample=Image.Resampling.BICUBIC, expand=True)
        sw = max(1, int(round(rot_card.width * pop)))
        sh = max(1, int(round(rot_card.height * pop)))
        scaled = rot_card.resize((sw, sh), Image.Resampling.LANCZOS)
        ov.paste(scaled, (bx0 + bw // 2 - sw // 2, by0 + bh // 2 - sh // 2), scaled)

        frame = Image.alpha_composite(bg, ov).convert("RGB")
        proc.stdin.write(frame.tobytes())

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed ({rc})")
    print(f"Rendered {n_frames} frames -> {out_mp4}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--line1", required=True)
    p.add_argument("--line2", default="")
    p.add_argument("--tag", default="TIME SKIP")
    p.add_argument("--dur", type=float, default=1.15)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    render_title_card(args.line1, args.line2, args.tag, args.dur, args.out)


if __name__ == "__main__":
    main()
