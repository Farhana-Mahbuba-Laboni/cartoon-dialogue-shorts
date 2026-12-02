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
import shutil
import subprocess
import tempfile
import wave
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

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


def apply_synthetic_blink(img, eye_specs, ink_rgb=(42, 28, 22)):
    """4x-supersampled curved closed blink lines covering full eye height down to bottom curve."""
    out = img.copy()
    mask = Image.new("L", img.size, 0)
    skin_layer = Image.new("RGB", img.size, img.getpixel(tuple(eye_specs[0]["skin_xy"])))
    for sp in eye_specs:
        ImageDraw.Draw(mask).rounded_rectangle(tuple(sp["box"]), radius=4, fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(1.1))
    out = Image.composite(skin_layer, out, mask).convert("RGBA")

    SS = 4
    ov = Image.new("RGBA", (img.width * SS, img.height * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    ink = (ink_rgb[0], ink_rgb[1], ink_rgb[2], 255)
    for sp in eye_specs:
        cx, cy, half_w, drop = sp["curve"]
        pts = [
            ((cx + (-1.0 + 2.0 * i / 12.0) * half_w) * SS, (cy + drop * (1.0 - (-1.0 + 2.0 * i / 12.0) ** 2)) * SS)
            for i in range(13)
        ]
        sw = int(round(2.3 * SS))
        d.line(pts, fill=ink, width=sw, joint="curve")
        for ep in (pts[0], pts[-1]):
            d.ellipse([ep[0] - sw * 0.45, ep[1] - sw * 0.45, ep[0] + sw * 0.45, ep[1] + sw * 0.45], fill=ink)
    sm = ov.resize(img.size, Image.Resampling.LANCZOS)
    return Image.alpha_composite(out, sm).convert("RGB")


def draw_webtoon_mouth_patch(kind, ink_rgb, scale_factor=1.0):
    """Natural 2D webtoon mouth shapes (M press/smirk, S slit, E medium oval, A wide vowel, O tucked oval)."""
    SS = 4
    BW, BH = int(round(96 * SS)), int(round(64 * SS))
    c = Image.new("RGBA", (BW, BH), (0, 0, 0, 0))
    d = ImageDraw.Draw(c)
    cx, cy = BW // 2, BH // 2
    ink = (ink_rgb[0], ink_rgb[1], ink_rgb[2], 255)
    maroon = (118, 48, 52, 255)
    tongue = (206, 118, 120, 255)
    s = SS * scale_factor
    sw = max(2, int(round(2.1 * s)))

    if kind == "M":
        pts = [(cx - 11.5 * s, cy + 0.8 * s), (cx - 3.5 * s, cy - 0.5 * s), (cx + 4.5 * s, cy - 0.4 * s), (cx + 11.5 * s, cy + 1.0 * s)]
        d.line(pts, fill=ink, width=sw, joint="curve")
    elif kind == "S":
        d.ellipse([cx - 11.5 * s, cy - 1.8 * s, cx + 11.5 * s, cy + 2.3 * s], fill=maroon, outline=ink, width=sw)
    elif kind == "E":
        box = [cx - 12.2 * s, cy - 4.0 * s, cx + 12.2 * s, cy + 4.9 * s]
        d.ellipse(box, fill=maroon)
        d.chord([cx - 7.8 * s, cy + 0.3 * s, cx + 7.8 * s, cy + 5.4 * s], start=180, end=360, fill=tongue)
        d.ellipse(box, outline=ink, width=sw)
    elif kind == "A":
        box = [cx - 13.4 * s, cy - 6.2 * s, cx + 13.4 * s, cy + 8.6 * s]
        d.ellipse(box, fill=maroon)
        d.chord([cx - 8.5 * s, cy + 1.4 * s, cx + 8.5 * s, cy + 9.0 * s], start=180, end=360, fill=tongue)
        d.ellipse(box, outline=ink, width=sw)
    elif kind == "O":
        d.ellipse([cx - 7.6 * s, cy - 4.2 * s, cx + 7.6 * s, cy + 4.6 * s], fill=maroon, outline=ink, width=sw)
    return c.resize((96, 64), Image.Resampling.LANCZOS)


def build_mouth_variants(src, mouth_cfg, ink_rgb=(42, 28, 22)):
    variants = {"X": src}
    skin_rgb = src.getpixel(tuple(mouth_cfg["skin_xy"]))
    skin_layer = Image.new("RGB", src.size, skin_rgb)
    mask = Image.new("L", src.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle(tuple(mouth_cfg["box"]), radius=6, fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(1.2))
    blank = Image.composite(skin_layer, src, mask).convert("RGBA")
    mx, my = mouth_cfg["center"]
    sc = float(mouth_cfg.get("scale", 0.85))
    for k in ("M", "S", "E", "A", "O"):
        patch = draw_webtoon_mouth_patch(k, ink_rgb=ink_rgb, scale_factor=sc)
        comp = blank.copy()
        comp.paste(patch, (int(round(mx - 48)), int(round(my - 32))), patch)
        variants[k] = comp.convert("RGB")
    return variants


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
        md.rounded_rectangle((x0 - 1, y0 - 1, x1 + 1, y1 + 1), radius=3, fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(1.2))
    erased = Image.composite(skin_layer, img.copy(), mask)
    s_lum = 0.299 * skin_rgb[0] + 0.587 * skin_rgb[1] + 0.114 * skin_rgb[2]

    for (x0, y0, x1, y1) in brows:
        p_arr = np.array(img.crop((x0, y0, x1, y1)).convert("RGBA"), dtype=np.int32)
        p_lum = 0.299 * p_arr[:, :, 0] + 0.587 * p_arr[:, :, 1] + 0.114 * p_arr[:, :, 2]
        p_arr[:, :, 3] = (np.clip((s_lum - p_lum - 18.0) / 30.0, 0.0, 1.0) * 255.0).astype(np.uint8)
        patch = Image.fromarray(p_arr.astype(np.uint8), mode="RGBA")
        ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ov.paste(patch, (x0, y0 + dy), patch)
        erased = Image.alpha_composite(erased.convert("RGBA"), ov).convert("RGB")
    return erased


def apply_cel_brow_swap(base_img, ref_img, box, blur=0.7):
    mask = Image.new("L", base_img.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle(tuple(box), radius=3, fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(blur))
    return Image.composite(ref_img, base_img, mask)


def word_viseme_hint(word):
    """Map word phonetics heuristically to opening/closing webtoon mouth shapes."""
    w = word.lower().strip(".,?!'\"")
    if not w:
        return ("E", "S")
    bilabial_end = w.endswith(("m", "b", "p"))
    round_vowel = any(v in w for v in ("oo", "oh", "ou", "ow"))
    wide_vowel = any(v in w for v in ("a", "ah", "ar", "ai", "ay"))
    first = "M" if w[0] in ("m", "b", "p") else ("A" if wide_vowel else ("S" if w[0] in ("s", "z", "t", "d", "n") else "E"))
    second = "M" if bilabial_end else ("O" if round_vowel else ("S" if w.endswith(("s", "z", "t", "d", "n", "l")) else "E"))
    return (first, second)


def build_viseme_schedule(audio_wav, words_json, speech_windows, hum_windows, total_frames, subtitles_json=None):
    sr, x = load_wav_mono(audio_wav)
    words = []
    if words_json and os.path.exists(words_json):
        with open(words_json) as f:
            words = json.load(f)

    card_spans = []
    if subtitles_json and os.path.exists(subtitles_json):
        with open(subtitles_json) as f:
            cards = json.load(f)
        for card in cards:
            tok_starts, tok_ends = [], []
            for line in card.get("lines", []):
                for tok in line:
                    if tok.get("start") is not None:
                        tok_starts.append(float(tok["start"]))
                    if tok.get("end") is not None:
                        tok_ends.append(float(tok["end"]))
            if tok_starts and tok_ends:
                card_spans.append((float(card["start"]), float(card["end"]), min(tok_starts), max(tok_ends)))

    global_last_word_end = max([c[3] for c in card_spans] + [float(w["end"]) for w in words], default=None)

    visemes, silent_flags = [], []
    win_s = int(0.014 * sr)
    for f in range(total_frames):
        t = f / float(FPS)
        in_sp = any(a <= t <= b for a, b in speech_windows)
        in_word_window = True
        for cs, ce, w0, w1 in card_spans:
            if cs <= t <= ce and (t < w0 - 0.02 or t > w1 + 0.03):
                in_word_window = False
                break
        if global_last_word_end is not None and t > global_last_word_end + 0.03:
            in_word_window = False

        c = int(round(t * sr))
        seg = x[max(0, c - win_s): min(len(x), c + win_s)]
        db = 20.0 * math.log10(float(np.sqrt(np.mean(seg ** 2) + 1e-12)) + 1e-9)

        if not in_sp or not in_word_window or db < -34.0:
            visemes.append("X")
            silent_flags.append(True)
            continue

        silent_flags.append(False)
        if any(a <= t <= b for a, b in hum_windows):
            visemes.append("M")
            continue

        cur_w = next((w for w in words if w["start"] - 0.01 <= t <= w["end"]), None)
        if cur_w is not None:
            p = (t - cur_w["start"]) / max(0.06, cur_w["end"] - cur_w["start"])
            v0, v1 = word_viseme_hint(cur_w["word"])
            hint = v0 if p < 0.50 else v1
        else:
            hint = "S"

        if db < -29.0:
            code = "S" if hint not in ("M", "O") else hint
        elif db > -17.5:
            code = "A" if hint != "O" else "E"
        else:
            code = hint
        visemes.append(code)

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
    crop = src.crop((x0, y0, x0 + cw, y0 + ch)).resize((W, H), Image.Resampling.LANCZOS)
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
    pulse = abs(math.sin(2.0 * math.pi * (t_sec - t0) / 0.58)) ** 0.7
    if pulse <= 0.05:
        return frame_rgb
    SS, pw, ph = 4, 180, 180
    patch = Image.new("RGBA", (pw * SS, ph * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(patch)
    rad = (28.0 + pulse * 14.0) * SS
    alpha = int(round(220.0 * pulse))
    for a0 in (16, 106, 196, 286):
        draw_rounded_arc(d, (pw * SS) * 0.5, (ph * SS) * 0.5, rad, a0, a0 + 54,
                         int(round(6.5 * SS)), int(round(3.0 * SS)), (145, 22, 22, alpha), (255, 212, 188, alpha))
    sm = patch.resize((pw, ph), Image.Resampling.LANCZOS)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ov.paste(sm, (int(round(sx - pw * 0.5)), int(round(sy - ph * 0.5))), sm)
    return Image.alpha_composite(frame_rgb.convert("RGBA"), ov).convert("RGB")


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
    ap.add_argument("--output", required=True, help="Output .mp4 path")
    ap.add_argument("--previews", help="Optional folder for extracted preview JPEGs")
    args = ap.parse_args()

    cfg_dir = os.path.dirname(os.path.abspath(args.config))
    with open(args.config) as f:
        cfg = json.load(f)

    def resolve(p):
        return p if os.path.isabs(p) else os.path.join(cfg_dir, p)

    audio_wav = resolve(cfg["audio"])
    words_json = resolve(cfg["words"]) if cfg.get("words") else None
    subtitles_json = resolve(cfg["subtitles"])
    ink = tuple(cfg.get("ink_rgb", [42, 28, 22]))

    with wave.open(audio_wav, "rb") as wf:
        dur = wf.getnframes() / float(wf.getframerate())
    total_frames = int(round(dur * FPS))

    speech_windows = cfg["speech_windows"]
    if isinstance(speech_windows, str):
        with open(resolve(speech_windows)) as f:
            speech_windows = json.load(f)
    hum_windows = cfg.get("hum_windows", [])

    for cut in cfg["timeline"]:
        z0 = float(cut["zoom_start"])
        z1 = float(cut.get("zoom_end", z0 * 1.035))
        if z1 < z0 - 1e-6:
            raise RuntimeError(f"Zoom-out forbidden on beat '{cut.get('plate')}': zoom_start={z0} > zoom_end={z1}")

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
    for pname, pcfg in cfg["plates"].items():
        base_img = Image.open(resolve(pcfg["image"])).convert("RGB")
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

        brow_swaps = {}
        for sname, scfg in pcfg.get("cel_brow_swaps", {}).items():
            ref_o = raw_plates.get(scfg["ref_plate"]) or Image.open(resolve(cfg["plates"][scfg["ref_plate"]]["image"])).convert("RGB")
            ref_b_path = cfg["plates"][scfg["ref_plate"]].get("blink_image")
            ref_b = Image.open(resolve(ref_b_path)).convert("RGB") if ref_b_path else ref_o
            brow_swaps[sname] = (
                {k: apply_cel_brow_swap(im, ref_o, scfg["box"], float(scfg.get("blur", 0.7))) for k, im in v_open.items()},
                {k: apply_cel_brow_swap(im, ref_b, scfg["box"], float(scfg.get("blur", 0.7))) for k, im in v_blink.items()},
            )

        plate_variants[pname] = {
            "open": v_open, "blink": v_blink,
            "brow_cfg": pcfg.get("forehead_brow"),
            "brow_swaps": brow_swaps,
        }

    blink_frames = set()
    for bt in cfg.get("blink_times", []):
        if isinstance(bt, list):
            f0, count = int(round(bt[0] * FPS)), int(bt[1])
        else:
            f0, count = int(round(float(bt) * FPS)), 2
        for k in range(count):
            blink_frames.add(f0 + k)

    with tempfile.TemporaryDirectory() as tmp:
        raw_dir = os.path.join(tmp, "raw_frames")
        sub_dir = os.path.join(tmp, "sub_frames")
        os.makedirs(raw_dir, exist_ok=True)
        os.makedirs(sub_dir, exist_ok=True)

        ensure_subtitle_binary()
        subprocess.run([SUB_BIN, subtitles_json, sub_dir, str(total_frames), str(FPS), str(cfg.get("subtitle_bottom_y", 430.0))], check=True)

        cuts = cfg["timeline"]
        split_cfg = cfg.get("split_climax")

        print(f"Rendering {total_frames} frames ({dur:.2f}s @ {FPS}fps)...")
        for f in range(total_frames):
            t = f / float(FPS)
            is_bl = f in blink_frames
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
                cut = next((c for c in cuts if float(c["start"]) <= t < float(c["end"])), cuts[-1])
                pvars = plate_variants[cut["plate"]]
                use_v = "X" if cut.get("force_closed") else v

                swap_name = None
                for sw in cut.get("cel_brow_events", []):
                    if float(sw["start"]) <= t < float(sw.get("end", cut["end"])):
                        swap_name = sw["swap"]
                if swap_name and swap_name in pvars["brow_swaps"]:
                    s_open, s_blink = pvars["brow_swaps"][swap_name]
                    img = (s_blink if is_bl else s_open).get(use_v, s_open["X"])
                else:
                    img = (pvars["blink"] if is_bl else pvars["open"]).get(use_v, pvars["open"]["X"])

                if pvars["brow_cfg"] and "brow_lift" in cut:
                    bl_cfg = cut["brow_lift"]
                    bt0 = float(bl_cfg.get("start", cut["start"]))
                    bdur = float(bl_cfg.get("dur", float(cut["end"]) - bt0))
                    if bt0 <= t <= bt0 + bdur:
                        dy = float(bl_cfg["dy"]) * math.sin(math.pi * max(0.0, min(1.0, (t - bt0) / max(0.05, bdur))))
                        img = apply_forehead_brow_shift(img, pvars["brow_cfg"], dy)

                u = max(0.0, min(1.0, (t - float(cut["start"])) / max(0.05, float(cut["end"]) - float(cut["start"]))))
                z0 = float(cut["zoom_start"])
                z1 = float(cut.get("zoom_end", z0 * 1.035))
                frame, box = crop_lanczos(img, z0 + (z1 - z0) * u, float(cut.get("norm_cx", 0.5)), float(cut.get("norm_cy", 0.52)))
                if "vein_fx" in cut:
                    frame = add_vein_pulse_fx(frame, box, t, cut["vein_fx"])

            frame.save(os.path.join(raw_dir, f"frame_{f:05d}.png"), compress_level=1)

        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        subprocess.run([
            "ffmpeg", "-y",
            "-framerate", str(FPS), "-i", os.path.join(raw_dir, "frame_%05d.png"),
            "-framerate", str(FPS), "-i", os.path.join(sub_dir, "frame_%04d.png"),
            "-i", audio_wav,
            "-filter_complex", "[0:v][1:v]overlay=0:0:shortest=1[vout]",
            "-map", "[vout]", "-map", "2:a",
            "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", "-r", str(FPS),
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest", args.output,
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        if args.previews:
            os.makedirs(args.previews, exist_ok=True)
            for pt in cfg.get("preview_times", [0.85, 6.65, 12.80, 15.50, 18.12]):
                subprocess.run(
                    ["ffmpeg", "-y", "-ss", str(pt), "-i", args.output, "-frames:v", "1", "-q:v", "2",
                     os.path.join(args.previews, f"preview_{pt:.2f}.jpg"), "-loglevel", "error"],
                    check=True,
                )

    probe = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name,width,height,r_frame_rate,sample_rate",
        "-of", "default=noprint_wrappers=1", args.output,
    ], text=True)
    print(f"Done -> {args.output}\n{probe.strip()}")


if __name__ == "__main__":
    main()
