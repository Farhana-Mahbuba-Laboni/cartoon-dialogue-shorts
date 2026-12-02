---
name: cartoon-dialogue-shorts
description: >-
  Fast declarative pipeline for 2D flat-shaded webtoon dialogue Shorts/Reels
  (1080x1920, 30 fps) with locked-torso facial animation, silence-gated 6-shape
  lip-sync, dynamic brows, escalating 3.5% push-ins, split-screen climaxes,
  48 kHz foley audio, and speaker color-coded karaoke captions.
---

# 2D Cartoon Dialogue Shorts (Fast Workflow)

> **Workspace Hygiene:** Save rendered `.mp4`/`.wav` media and preview frames outside your source directory (e.g., `/tmp` or an `output/` directory ignored by `.gitignore`).

## Fast 4-Step Execution

### Step 0 — Voice Script Formatting (TTS-Ready)
Deliver separate per-character lines (`Character A`, `Character B`, etc.) using inline `[tone, delivery]` bracket tags on consecutive lines with **no blank line gaps**, e.g.:
`[puzzled, conversational] Line one here.`
`[ice cold, flat, quiet] Punchline here.`

### Step 1 — Prep Character Plates & Auto-Calibrate (Mandatory)
- Preserve each character's **exact signature outfit** across shots (unless explicitly changed) and instruct attaching the user's **master dot-eye character reference sheet** when prompting image generation.
- Prompt **above-waist (`waist-up`/`chest-up`)**, front or gentle `3/4` angle, neutral closed-line mouth, static clean background, zero 3D shading. Every prompt **MUST** explicitly include:
  `"Minimalist 2D webtoon style with flat shading and clean dark-brown ink outlines. Eyes are simple, solid dark-brown vertical oval dots ONLY—strictly no white sclera, no eyeballs, no pupils, no highlights, no bottom eyelid lines, and no eyelashes."`
- **Ban Eye-Direction Phrases:** NEVER use `"glaring sideways"`, `"looking left"`, `"looking right"`, `"side-eye"`, or `"rolling eyes"` (they trigger white sclera). Express attitude via **eyebrows, head angle, and mouth** (e.g., `"facing forward, furrowed angled eyebrows, deadpan flat closed-line mouth, subtle annoyed head tilt"`).
- **Mandatory Calibration Gate:** Whenever any new character image is provided that is not yet in `timeline.json`, run `calibrate_plate.py` BEFORE rendering, visually inspect the preview image via `read_file` to verify colored bounding boxes (`cyan` eyes, `green` mouth, `orange/magenta` brows) align cleanly, and register the plate:
```bash
python3 <skill_dir>/scripts/calibrate_plate.py \
  --image <plate.jpg> --name <plate_id> \
  --preview /tmp/<plate_id>_calib.jpg --register timeline.json
```

### Step 2 — Mix `48 kHz` Audio & Extract Speech Windows
Create a minimal `audio_mix.json` (`sources`, `clips`, `duration_sec`, optional `"scene"`: `"living_room"` [default] | `"office"` | `"cafe"` | `"outdoor"` at `-43.5 dBFS`, optional `"foley": "auto"` or manual list override / `"extra_foley"`) and run with `--project timeline.json`:
```bash
python3 <skill_dir>/scripts/mix_cartoon_audio.py \
  --config audio_mix.json \
  --project timeline.json \
  --out /tmp/dialogue_48k.wav \
  --speech-out /tmp/speech_windows.json
```
*Produces broadcast `-16 LUFS` `48 kHz` mono WAV + continuous procedural scene ambience (`-38 dBFS`) + auto-timed foley (`whoosh` before `zoom>=1.14`, `mug_clink` on `"mug"` plates or `"foley_cue": "mug_clink"`, `tension_pad` across escalation up to pause, `vein_pop_drop` at `vein_fx.start`, `sub_thump` at `split_climax.start`) + acoustic `speech_windows.json` measured on dry speech BEFORE foley.*

### Step 3 — Render `1080×1920` Video from Declarative `timeline.json`
Write `subtitles.json` (`speaker`: `"char_a"` | `"char_b"` | `"char_c"`) and `timeline.json` (see `examples/timeline.json`), then run:
```bash
python3 <skill_dir>/scripts/render_cartoon_short.py \
  --config timeline.json \
  --output /tmp/short_final.mp4 \
  --previews /tmp/previews
```
`render_cartoon_short.py` automatically handles:
- `0 px` locked body/torso/hair/background (zero tilting/warping)
- Acoustic + word-clamped silence-gated 6-viseme lip-sync (`X, M, S, E, A, O` with `O <= 5%`, `t <= last_word_end + 0.03s`, `0` silent/tail leaks)
- Dynamic brow acting (open-forehead shift or lower-bangs cel furrow swap) + `2–3` frame `4x` closed-line blinks
- Frame-accurate cuts, `12–15%` punch-in escalation per repeat cut, continuous `3.5%` push-in (`zoom_end >= zoom_start` strictly — **never zoom out** on any beat or wide reveal; use static `1.00x` or `1.00x -> 1.035x`), diagonal split-screen climax + `4x` anger vein / shock sparks
- Swift CoreText karaoke subtitle compilation & compositing (`render_cartoon_subtitles.swift`, `bottom_y = 430.0`, no capsule)
- Built-in `ffprobe` + preview JPEG extraction at speech peaks, silent gaps, blinks, brows, and climax for visual inspection.
