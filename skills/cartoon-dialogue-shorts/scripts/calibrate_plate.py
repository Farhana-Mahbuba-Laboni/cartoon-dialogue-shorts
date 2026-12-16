#!/usr/bin/env python3
"""Automatically detect 2D webtoon facial landmarks (dot eyes, mouth, eyebrows, forehead skin)
on any new character PNG/JPG plate and emit exact `project.json` `plates` entries + a visual
verification preview with color-coded bounding boxes.

Usage:
  python3 calibrate_plate.py --image <plate.jpg> --name <plate_id> --preview /tmp/calib_preview.jpg
  python3 calibrate_plate.py --image <plate.jpg> --name <plate_id> --preview /tmp/calib.jpg --register project.json
"""

import argparse
import json
import math
import os
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


def find_solid_dot_eyes(arr, lum, roi="full"):
    h, w, _ = arr.shape
    y_min, y_max = int(0.18 * h), int(0.78 * h)
    if roi == "left":
        x_min, x_max = int(0.08 * w), int(0.52 * w)
    elif roi == "right":
        x_min, x_max = int(0.48 * w), int(0.92 * w)
    else:
        x_min, x_max = int(0.12 * w), int(0.88 * w)

    # Solid dark oval dot eyes are dark ink blobs with high solidity (excludes hollow glasses/hair lines)
    dark = np.zeros((h, w), dtype=bool)
    dark[y_min:y_max, x_min:x_max] = lum[y_min:y_max, x_min:x_max] < 98.0

    # Erode 1px lightly if glasses/brow touch eye top by 1px? Only keep raw connected components first;
    # if <2 candidates found, run 1-iter binary opening to detach thin 1-2px lashes/rims.
    def extract_candidates(mask_bin):
        lbl, n = ndimage.label(mask_bin)
        cands = []
        min_area = max(40, int(0.00007 * w * h))
        max_area = int(0.008 * w * h)
        for idx in range(1, n + 1):
            ys, xs = np.where(lbl == idx)
            area = len(xs)
            if not (min_area <= area <= max_area):
                continue
            x0, x1 = int(xs.min()), int(xs.max())
            y0, y1 = int(ys.min()), int(ys.max())
            bw, bh = x1 - x0 + 1, y1 - y0 + 1
            if bw < 6 or bh < 8:
                continue
            aspect = bh / float(bw)
            solidity = area / float(bw * bh)
            if not (1.05 <= aspect <= 2.65 and solidity >= 0.56):
                continue
            # Require bright skin neighbors nearby (scaled to image width) so dark buttons/hair blobs are ignored
            pad_sk = max(8, int(round(0.010 * w)))
            px0, px1 = max(0, x0 - pad_sk), min(w, x1 + pad_sk + 1)
            py0, py1 = max(0, y0 - pad_sk // 2), min(h, y1 + pad_sk + 1)
            patch = arr[py0:py1, px0:px1]
            skin_px = np.sum((patch[:, :, 0] > 185) & ((patch[:, :, 0] - patch[:, :, 2]) > 24))
            if skin_px < max(18, int(0.22 * bw * bh)):
                continue
            cands.append({
                "x0": x0, "y0": y0, "x1": x1, "y1": y1,
                "w": bw, "h": bh,
                "cx": (x0 + x1) * 0.5, "cy": (y0 + y1) * 0.5,
                "area": area, "solidity": solidity,
            })
        return cands

    cands = extract_candidates(dark)
    if len(cands) < 2:
        opened = ndimage.binary_opening(dark, structure=np.ones((3, 3), dtype=bool))
        cands = extract_candidates(opened)

    # Pair best two oval blobs at aligned horizontal level & plausible inter-eye spacing
    best_pair = None
    best_score = -1e9
    for i in range(len(cands)):
        for j in range(i + 1, len(cands)):
            a, b = cands[i], cands[j]
            if a["cx"] > b["cx"]:
                a, b = b, a
            dx = b["cx"] - a["cx"]
            dy = abs(b["cy"] - a["cy"])
            if not (0.032 * w <= dx <= 0.28 * w):
                continue
            if dy > 0.045 * h:
                continue
            size_ratio = min(a["area"], b["area"]) / float(max(a["area"], b["area"]))
            if size_ratio < 0.35:
                continue
            score = (a["solidity"] + b["solidity"]) * 100.0 + size_ratio * 50.0 - (dy / max(1.0, dx)) * 80.0
            if score > best_score:
                best_score = score
                best_pair = (a, b)

    if best_pair is None:
        raise RuntimeError("Could not automatically detect a pair of solid dark oval dot eyes.")
    return best_pair


def pick_clean_skin_xy(arr, lum, cx, cy, search_r=10, prefer_bright=True):
    h, w, _ = arr.shape
    x0, x1 = max(2, int(round(cx - search_r))), min(w - 2, int(round(cx + search_r + 1)))
    y0, y1 = max(2, int(round(cy - search_r))), min(h - 2, int(round(cy + search_r + 1)))
    best_xy = (int(round(cx)), int(round(cy)))
    best_score = -1e9
    for y in range(y0, y1):
        for x in range(x0, x1):
            r, g, b = int(arr[y, x, 0]), int(arr[y, x, 1]), int(arr[y, x, 2])
            l = lum[y, x]
            if r > 190 and (r - b) > 25 and l > 170:
                # Prefer clean skin at least 2px away from any dark ink pixel
                patch_min = float(lum[max(0, y - 2): min(h, y + 3), max(0, x - 2): min(w, x + 3)].min())
                if patch_min < 145:
                    continue
                sc = (l if prefer_bright else 0.0) - 0.6 * math.hypot(x - cx, y - cy)
                if sc > best_score:
                    best_score = sc
                    best_xy = (x, y)
    return list(best_xy)


def detect_mouth(arr, lum, eye_l, eye_r):
    h, w, _ = arr.shape
    d = eye_r["cx"] - eye_l["cx"]
    cx_mid = (eye_l["cx"] + eye_r["cx"]) * 0.5
    eye_y = (eye_l["cy"] + eye_r["cy"]) * 0.5

    # Capture high & low mouths safely below nose (~0.68*d) and above chin outline (~1.30*d)
    rx0 = max(0, int(round(cx_mid - 0.50 * d)))
    rx1 = min(w, int(round(cx_mid + 0.50 * d)))
    ry0 = max(0, int(round(eye_y + 0.68 * d)))
    ry1 = min(h, int(round(eye_y + 1.30 * d)))

    roi_rgb = arr[ry0:ry1, rx0:rx1]
    roi_lum = lum[ry0:ry1, rx0:rx1]
    skin_xy = pick_clean_skin_xy(arr, lum, cx_mid, eye_y + 0.62 * d, search_r=10)
    skin_lum = lum[skin_xy[1], skin_xy[0]]

    # Include both dark ink / open interior AND white teeth so open-grin corners never clip
    sat = roi_rgb.max(axis=2) - roi_rgb.min(axis=2)
    teeth_mask = (roi_lum - skin_lum > 18.0) & (roi_lum > 220.0) & (sat < 38.0)
    dark_mask = (skin_lum - roi_lum) > 35.0
    mouth_mask = ndimage.binary_closing(dark_mask | teeth_mask, structure=np.ones((3, 5)))
    lbl, n = ndimage.label(mouth_mask)
    best_comp = None
    best_score = -1e9
    for idx in range(1, n + 1):
        ys, xs = np.where(lbl == idx)
        if len(xs) < 6:
            continue
        mx0, mx1 = int(xs.min()) + rx0, int(xs.max()) + rx0
        my0, my1 = int(ys.min()) + ry0, int(ys.max()) + ry0
        mcx, mcy = (mx0 + mx1) * 0.5, (my0 + my1) * 0.5
        mw, mh = mx1 - mx0 + 1, my1 - my0 + 1
        # Reject chin/hand lines touching bottom of ROI or overly wide curves
        if my1 >= ry1 - 1 and my0 > eye_y + 1.18 * d:
            continue
        if mw > 0.92 * d:
            continue
        # Ink lip lines have strong dark contrast (>65 lum drop) vs faint chin shadows (~35-48 drop)
        comp_lums = roi_lum[ys, xs]
        contrast = max(0.0, float(skin_lum - np.percentile(comp_lums, 10)))
        dist_x = abs(mcx - cx_mid) / max(1.0, d)
        dist_y = abs(mcy - (eye_y + 0.96 * d)) / max(1.0, d)
        # Penalize tiny low-contrast blobs sitting low (typical chin-shadow dimple)
        shadow_pen = 120.0 if (contrast < 55.0 and mcy > eye_y + 1.08 * d) else 0.0
        sc = (
            min(mw, 0.75 * d) * 1.4
            + min(contrast, 105.0) * 1.5
            - dist_x * 65.0
            - dist_y * 95.0
            - shadow_pen
            - max(0, mh - 0.38 * d) * 3.0
        )
        if sc > best_score:
            best_score = sc
            best_comp = (mx0, my0, mx1, my1, mcx, mcy)

    if best_comp is None:
        mx, my = int(round(cx_mid)), int(round(eye_y + 1.00 * d))
        pad_x, pad_y = max(18, int(round(0.32 * d))), max(9, int(round(0.15 * d)))
        box = [mx - pad_x, my - pad_y, mx + pad_x, my + pad_y]
        center = [mx, my]
        mw_det = pad_x * 2
    else:
        mx0, my0, mx1, my1, mcx, mcy = best_comp
        mw_det = mx1 - mx0 + 1
        pad_x = max(14, int(round(0.24 * d)))
        pad_y = max(9, int(round(0.15 * d)))
        box = [mx0 - pad_x, my0 - pad_y, mx1 + pad_x, my1 + pad_y]
        # Never extend horizontal mouth-eraser box across dark cheek/jaw/chin outlines on 3/4 turned faces
        y_chk0 = max(0, my0 - 2)
        y_chk1 = min(lum.shape[0], box[3] + 2)
        for lx in range(mx0 - 3, max(-1, box[0] - 1), -1):
            if float(lum[y_chk0:y_chk1, lx].min()) < 115.0:
                box[0] = max(box[0], lx + 5)
                break
        for rx in range(mx1 + 3, min(lum.shape[1], box[2] + 1)):
            if float(lum[y_chk0:y_chk1, rx].min()) < 115.0:
                box[2] = min(box[2], rx - 5)
                break
        for by in range(my1 + 3, min(lum.shape[0], box[3] + 1)):
            if float(lum[by, max(0, box[0]):min(lum.shape[1], box[2])].min()) < 115.0:
                box[3] = min(box[3], by - 4)
                break
        center_x = mcx
        # Anchor wide asymmetrical smirks/grins toward nose midline instead of pulled corner tail
        if mw_det > 0.72 * d:
            center_x = 0.55 * mcx + 0.45 * cx_mid
        center = [int(round(center_x)), int(round(mcy))]

    skin_xy = pick_clean_skin_xy(arr, lum, center[0], box[1] - 5, search_r=7)
    eye_h = max(eye_l["h"], eye_r["h"])
    scale_ref = max(d, eye_h * 1.45)
    scale = round(max(0.75, min(2.95, scale_ref / 72.0)), 2)
    out = {"box": box, "skin_xy": skin_xy, "center": center, "scale": scale}

    # 3/4 side-turn foreshortening detection: narrow far eye means head turned toward that side
    ew_max = max(1.0, float(max(eye_l["w"], eye_r["w"])))
    ew_diff = (eye_l["w"] - eye_r["w"]) / ew_max
    if abs(ew_diff) >= 0.15:
        out["aspect_x"] = 0.88
        out["gradient_erase"] = True
        shift_dir = 1.0 if ew_diff > 0 else -1.0
        out["center"][0] = int(round(out["center"][0] + shift_dir * 0.14 * mw_det))
    elif mw_det > 0.72 * d:
        out["gradient_erase"] = True
    return out


def detect_brows(arr, lum, eye_l, eye_r):
    h, w, _ = arr.shape
    d = eye_r["cx"] - eye_l["cx"]
    eye_y = (eye_l["cy"] + eye_r["cy"]) * 0.5

    fx0 = max(0, int(round(eye_l["cx"] - 0.15 * d)))
    fx1 = min(w, int(round(eye_r["cx"] + 0.15 * d)))
    fy0 = max(0, int(round(eye_y - 1.12 * d)))
    fy1 = max(fy0 + 2, int(round(eye_y - 0.72 * d)))
    fpatch = arr[fy0:fy1, fx0:fx1]
    flum = lum[fy0:fy1, fx0:fx1]
    skin_frac = float(np.mean((fpatch[:, :, 0] > 185) & ((fpatch[:, :, 0] - fpatch[:, :, 2]) > 24) & (flum > 160)))
    has_bangs = skin_frac < 0.72

    brow_boxes = []
    for eye, side in ((eye_l, "left"), (eye_r, "right")):
        if side == "left":
            bx0 = max(0, int(round(eye["cx"] - 0.30 * d)))
            bx1 = min(w, int(round(eye["cx"] + 0.25 * d)))
        else:
            bx0 = max(0, int(round(eye["cx"] - 0.34 * d)))
            bx1 = min(w, int(round(eye["cx"] + 0.48 * d)))
        # Search high enough to capture raised/shocked brows cleanly on open foreheads
        by0 = max(0, int(round(eye["y0"] - (0.48 if has_bangs else 0.66) * d)))
        by1 = max(by0 + 4, int(round(eye["y0"] - 0.12 * d)))

        sub_lum = lum[by0:by1, bx0:bx1]
        dark = sub_lum < 150.0
        lbl, n = ndimage.label(dark)
        chosen = None
        best_sc = -1e9
        for idx in range(1, n + 1):
            ys, xs = np.where(lbl == idx)
            if len(xs) < 12:
                continue
            x0, x1 = int(xs.min()) + bx0, int(xs.max()) + bx0
            y0, y1 = int(ys.min()) + by0, int(ys.max()) + by0
            bw, bh = x1 - x0 + 1, y1 - y0 + 1
            if bw < 0.20 * d or bh > 0.36 * d:
                continue
            sc = bw * 2.0 - bh * 1.5
            if sc > best_sc:
                best_sc = sc
                chosen = [max(0, x0 - 1), max(0, y0 - 2), min(w, x1 + 2), min(h, y1 + 3)]
        if chosen is None:
            chosen = [bx0, int(round(eye["y0"] - 0.36 * d)), bx1, int(round(eye["y0"] - 0.16 * d))]
        brow_boxes.append(chosen)

    if not has_bangs:
        forehead_xy = pick_clean_skin_xy(arr, lum, (eye_l["cx"] + eye_r["cx"]) * 0.5, eye_y - 0.88 * d, search_r=10)
        return {
            "has_bangs": False,
            "forehead_brow": {"skin_xy": forehead_xy, "boxes": brow_boxes},
        }
    else:
        combined = [
            min(brow_boxes[0][0], brow_boxes[1][0]) - 2,
            min(brow_boxes[0][1], brow_boxes[1][1]) - 2,
            max(brow_boxes[0][2], brow_boxes[1][2]) + 2,
            max(brow_boxes[0][3], brow_boxes[1][3]) + 2,
        ]
        return {
            "has_bangs": True,
            "suggested_cel_brow_box": combined,
        }


def calibrate_image(image_path, roi="full"):
    img = Image.open(image_path).convert("RGB")
    arr = np.array(img, dtype=np.int32)
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    eye_l, eye_r = find_solid_dot_eyes(arr, lum, roi=roi)
    d = eye_r["cx"] - eye_l["cx"]
    pad_x = max(2, int(round(0.05 * d)))
    pad_y_top = max(2, int(round(0.04 * d)))
    pad_y_bot = max(4, int(round(0.08 * d)))

    eye_specs = []
    for eye, side in ((eye_l, "left"), (eye_r, "right")):
        skin_probe_x = eye["x0"] - 4 if side == "left" else eye["x1"] + 4
        skin_xy = pick_clean_skin_xy(arr, lum, skin_probe_x, eye["cy"], search_r=6)
        eye_specs.append({
            "box": [eye["x0"] - pad_x, eye["y0"] - pad_y_top, eye["x1"] + pad_x, eye["y1"] + pad_y_bot],
            "skin_xy": skin_xy,
            "curve": [round(eye["cx"], 1), round(eye["cy"] + 0.04 * eye["h"], 1),
                      round(max(8.0, 0.55 * eye["w"]), 1), round(max(2.5, 0.11 * eye["h"]), 1)],
        })

    mouth = detect_mouth(arr, lum, eye_l, eye_r)
    brow_info = detect_brows(arr, lum, eye_l, eye_r)

    plate_entry = {
        "image": image_path,
        "eye_specs": eye_specs,
        "mouth": mouth,
    }
    if not brow_info["has_bangs"]:
        plate_entry["forehead_brow"] = brow_info["forehead_brow"]
    else:
        plate_entry["_suggested_cel_brow_box"] = brow_info["suggested_cel_brow_box"]

    return img, plate_entry, (eye_l, eye_r), brow_info


def draw_preview(img, plate_entry, eyes, brow_info, out_path):
    vis = img.copy()
    d = ImageDraw.Draw(vis)
    eye_l, eye_r = eyes

    # Eyes = cyan boxes + skin dots; Mouth = bright green box + red center dot; Brows = orange/magenta boxes
    for sp in plate_entry["eye_specs"]:
        d.rectangle(sp["box"], outline=(0, 210, 255), width=2)
        sx, sy = sp["skin_xy"]
        d.ellipse([sx - 3, sy - 3, sx + 3, sy + 3], fill=(0, 210, 255))

    m = plate_entry["mouth"]
    d.rectangle(m["box"], outline=(0, 230, 90), width=2)
    mx, my = m["center"]
    d.ellipse([mx - 3, my - 3, mx + 3, my + 3], fill=(255, 60, 60))
    msx, msy = m["skin_xy"]
    d.ellipse([msx - 3, msy - 3, msx + 3, msy + 3], fill=(0, 230, 90))

    if "forehead_brow" in plate_entry:
        for b in plate_entry["forehead_brow"]["boxes"]:
            d.rectangle(b, outline=(255, 165, 0), width=2)
        fx, fy = plate_entry["forehead_brow"]["skin_xy"]
        d.ellipse([fx - 3, fy - 3, fx + 3, fy + 3], fill=(255, 165, 0))
    else:
        d.rectangle(brow_info["suggested_cel_brow_box"], outline=(220, 60, 255), width=2)

    # Crop tightly around face (with generous margin) & show [Annotated Boxes | Simulated Blink] side-by-side
    inter = eye_r["cx"] - eye_l["cx"]
    cx = (eye_l["cx"] + eye_r["cx"]) * 0.5
    cy = (eye_l["cy"] + eye_r["cy"]) * 0.5
    cw0 = max(0, int(round(cx - 2.2 * inter)))
    cw1 = min(img.width, int(round(cx + 2.2 * inter)))
    ch0 = max(0, int(round(cy - 1.8 * inter)))
    ch1 = min(img.height, int(round(cy + 2.4 * inter)))
    zw, zh = (cw1 - cw0) * 2, (ch1 - ch0) * 2
    face_zoom = vis.crop((cw0, ch0, cw1, ch1)).resize((zw, zh), Image.Resampling.NEAREST)

    # Render simulated Blink + Open Mouth 'A' + Rounded Mouth 'O' beside calibration boxes
    from render_cartoon_short import apply_synthetic_blink, build_mouth_variants
    sim_blink = apply_synthetic_blink(img, plate_entry["eye_specs"])
    m_vars = build_mouth_variants(img, plate_entry["mouth"])
    blink_zoom = sim_blink.crop((cw0, ch0, cw1, ch1)).resize((zw, zh), Image.Resampling.NEAREST)
    mouth_a_zoom = m_vars.get("A", img).crop((cw0, ch0, cw1, ch1)).resize((zw, zh), Image.Resampling.NEAREST)
    mouth_o_zoom = m_vars.get("O", img).crop((cw0, ch0, cw1, ch1)).resize((zw, zh), Image.Resampling.NEAREST)
    combined = Image.new("RGB", (zw * 4, zh))
    combined.paste(face_zoom, (0, 0))
    combined.paste(blink_zoom, (zw, 0))
    combined.paste(mouth_a_zoom, (zw * 2, 0))
    combined.paste(mouth_o_zoom, (zw * 3, 0))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    combined.save(out_path, quality=95)


def main():
    ap = argparse.ArgumentParser(description="Auto-detect 2D webtoon facial landmarks & output project.json plate spec.")
    ap.add_argument("--image", required=True, help="Path to new character PNG/JPG plate")
    ap.add_argument("--name", default="new_plate", help="Plate ID key for project.json")
    ap.add_argument("--preview", required=True, help="Output JPEG verification preview path")
    ap.add_argument("--out-json", help="Optional path to save plate JSON entry")
    ap.add_argument("--register", help="Optional project.json to update with this calibrated plate")
    ap.add_argument("--roi", choices=["full", "left", "right"], default="full", help="Horizontal search region for multi-character scenes")
    args = ap.parse_args()

    img, entry, eyes, brow_info = calibrate_image(args.image, roi=args.roi)
    draw_preview(img, entry, eyes, brow_info, args.preview)

    if args.register:
        proj_dir = os.path.dirname(os.path.abspath(args.register))
        if os.path.exists(args.register):
            with open(args.register) as f:
                proj = json.load(f)
        else:
            proj = {"plates": {}}
        rel_img = os.path.relpath(os.path.abspath(args.image), proj_dir)
        reg_entry = {k: v for k, v in entry.items() if not k.startswith("_")}
        reg_entry["image"] = rel_img if not rel_img.startswith("..") else os.path.abspath(args.image)
        proj.setdefault("plates", {})[args.name] = reg_entry
        with open(args.register, "w") as f:
            json.dump(proj, f, indent=2)
        print(f"Registered plate '{args.name}' in {args.register}")

    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump({args.name: entry}, f, indent=2)

    print(json.dumps({args.name: entry}, indent=2))
    print(f"Saved preview -> {args.preview}")


if __name__ == "__main__":
    main()
