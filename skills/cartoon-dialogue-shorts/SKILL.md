---
name: cartoon-dialogue-shorts
description: >-
  Fast declarative pipeline for 2D webtoon dialogue Shorts/Reels (1080x1920,
  30 fps) preserving tapered-ink matte digital cel art, Tahoma2D Rhubarb
  phonetic lip-sync, clean shifting expressions, off-beat primary & partner
  blinks, snap-hold push-ins, 48 kHz foley audio, and CoreText captions.
  Separate from hand-drawn watercolor explainer workflows.
---

# 2D Cartoon Dialogue Shorts (Fast Workflow)

> **Isolation & Clean Workspace:** Keep separate from hand-drawn ink/watercolor explainer pipelines. Save generated `.mp4`/`.wav`/previews in an artifact directory or `/tmp`. Reuse `references/prompt_template.md`, `templates/project_template.json`, and `templates/audio_mix_template.json`.

## Fast 4-Step Execution

### Step 0 — Script & Mode Setup
Pick either workflow:
- **Regular Skit Mode:** Dialogue short ending cleanly on the final comedy or reaction beat.
- **End-Card / Explainer Mode (optional):** Same dialogue scene, followed by an illustrated `9:16` summary/lesson end-card (`force_closed: true`, `~4.0–4.2s` with slow `"ease": "linear"` `1.00x → 1.06x` push-in so multi-diagram cards stay readable and never feel frozen) paired with an outro SFX or song clip (`extra_foley` `type: "file"` in `audio_mix.json`).

Deliver voice scripts **together in dialogue order as ONE combined block** using speaker labels + inline `[tone, delivery]` bracket tags on consecutive lines with **no blank line gaps**:
```text
Character A: [puzzled, conversational] Wait, seriously?
Character B: [deadpan, flat, quiet] Completely serious.
```

### Step 1 — Prep Art, Sequential Poses & Auto-Calibrate Plates (Mandatory)
- Attach your character reference sheets (`<character_a_sheet.png>`, `<character_b_sheet.png>`) and follow the matte tapered-ink + solid dot-eye prompt header in `references/prompt_template.md` (`clean_cel` stays **OFF** by default so ink taper stays natural).
- **Multi-Pose Sequential Movement (`Pose A -> Pose B -> Pose C`):** Never slice/rotate cutout limbs or alpha-crossfade moving hands/props (`crossfade_dur` disabled). Generate sequential Pose-to-Pose plates sharing the locked camera & background so characters move naturally with `0 px` ghosting.
- **Conversational Head Turns & Shared-Seat Framing:** Prompt **3/4 head turns toward the partner** via head/chin rotation (`"turns head 3/4 toward Character B on the right"`), never eye-direction words (`"looking left/right"`, `"side-eye"`, `"rolling eyes"`) that cause white sclera. On shared seats/tables, include **BOTH characters together in the `3:4` plate** so tight focus crops (`~1.42x–1.60x`) show the speaker with their partner beside them and allow independent partner blinking (`secondary_eye_specs` + `secondary_blink_times`).
- Run `upscale_comic_plate.py` on heavily zoomed low-res plates (`< 750px` wide — `3x` for tight `3:4` crops, `2x` for `9:16` cards/gags) and use `make_title_card.py` for halftone time-skip cards (`"TWO WEEKS LATER..."`).
- **Mandatory Calibration & Mouth-Sanity Gate:** Run `calibrate_plate.py` (`--roi left` / `--roi right` on shared 2-character plates so both speaker and listener get calibrated!) on every new plate, then inspect **all 4 preview panels (`[Boxes | Blink | Open 'A' | Rounded 'O']`)** (`read_file`):
  - Keep smooth cel curves only (never pointy polygons).
  - On `3/4` heads, shift `mouth["center"][0]` toward the nose midline with `aspect_x` (`~0.85–0.90`) + slight `angle`, and use `"gradient_erase": true` only when cheek shading requires it (disable if `mouth["box"]` touches nostrils or hairlines).
  - Never animate lips on wide shots (`zoom < 1.35`); mark wide/establishing/reaction beats `"force_closed": true` and punch in (`zoom >= 1.45x`) whenever lips move. Skip `blink_times` on deeply furrowed angry-brow plates so blinks never clip low brows.
```bash
python3 <skill_dir>/scripts/calibrate_plate.py \
  --image <plate.jpg> --name <plate_id> \
  --preview /tmp/<plate_id>_calib.jpg --register project.json
```

### Step 2 — Mix `48 kHz` Audio & Extract Speech Windows
Create `audio_mix.json` (`sources`, `clips`, `duration_sec`, `"scene"`: `"living_room"` | `"office"` | `"cafe"` | `"outdoor"`, optional `"foley": "auto"` / `"extra_foley"`) and run with `--project project.json`:
```bash
python3 <skill_dir>/scripts/mix_cartoon_audio.py \
  --config audio_mix.json \
  --project project.json \
  --out /tmp/dialogue_48k.wav \
  --speech-out /tmp/speech_windows.json
```

### Step 3 — Render `1080×1920` Video (`render_cartoon_short.py`)
Configure `project.json` with:
- `"subtitle_style": "plan3"` (bold white `#FCFCFC` with crisp black outline) or `"karaoke"` (speaker-coded `char_a` / `char_b` / `char_c` word highlights), with `"subtitle_bottom_y": 1480.0`
- `"ease": "snap_hold"` (`0.14s` forward ease-out settle + hold for quick dialogue cuts, `zoom_end >= zoom_start` for punch-ins, or `"ease_out_hold"` for wide reveal beats), **plus explicit `"ease": "linear"` on long `force_closed: true` static holds** (wide reveals, `~3–4s` scream gags `1.02x → 1.12x`, and `~4.0–4.2s` end-cards `1.00x → 1.06x`) so motion stays continuous instead of freezing after `0.14s`. Never alpha-crossfade (`crossfade_dur`) across mismatched zoom levels/crops (causes double-exposure ghosting — insert a clean hard-cut `~0.55s` wide reveal beat instead).
- Locked body (`0 px` cutout drift), `expr_variants` / `cel_brow_swaps`, `comic_fx` (`sigh_puff`, `exclaim`, `gloom_lines`), `"sweat_fx"` / `"vein_fx"`, and off-beat `blink_times` + `secondary_blink_times`
- Phonetic `rhubarb` lip-sync (`X, M, S, E, A` with `1`-frame `"M"` anticipation + `1 px` jaw drop on `"A"` when `sc >= 0.70`, `O <= 5%`, clamped `t <= last_word_end + 0.03s`)

Run:
```bash
python3 <skill_dir>/scripts/render_cartoon_short.py \
  --config project.json \
  --output /tmp/short_final.mp4 \
  --previews /tmp/previews
```
Verify `0` silent mouth leaks, inspect `ffprobe` (`1080×1920`, `30 fps`, `48 kHz` AAC), inspect **both `/tmp/previews/qa_blink_mouth_sheet.jpg` AND `/tmp/previews/qa_lip_sync_strip.jpg`** (`X, M, S, H, E, A, O` across every speaking plate — verifying natural 3/4 placement, zero cheek scars, smooth curves, zero clipped eyebrows, and intact resting smiles), and inspect keyframe preview JPEGs + rendered `.mp4` (`read_file`) before finalizing.
