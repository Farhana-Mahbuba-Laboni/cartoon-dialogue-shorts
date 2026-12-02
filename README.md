# cartoon-dialogue-shorts

A deterministic 2D animation engine and reusable AI coding agent skill (`SKILL.md` + `AGENTS.md`) for turning static 2D flat-shaded character plates and TTS dialogue tracks into frame-accurate `1080×1920` vertical comedy Shorts & Reels.

Built to run **standalone via CLI** or natively inside **Antigravity / coding-agent workspaces** with strict facial lock rules, zero silent mouth leaks, procedural foley, and CoreText karaoke subtitles.

---

## Demo

https://github.com/user-attachments/assets/f29a7dcf-2854-4f02-b001-f017e9074da2

---

## Architecture

```text
  Character Plates (.jpg/.png)         TTS Voice Tracks (.mp3/.wav)
               │                                    │
               ▼                                    ▼
      calibrate_plate.py                   mix_cartoon_audio.py
  ┌─────────────────────────┐          ┌──────────────────────────────┐
  │ Auto-detect solid dot   │          │ 48 kHz mono normalize (-16   │
  │ eyes, mouth, brows &    │          │ LUFS) + procedural scene     │
  │ register timeline.json  │          │ ambience + auto-foley cues   │
  └────────────┬────────────┘          └──────────────┬───────────────┘
               │                                      │
               ▼                                      ▼
   timeline.json + subtitles.json      /tmp/dialogue_48k.wav + speech_windows.json
               │                                      │
               └──────────────────┬───────────────────┘
                                  ▼
                       render_cartoon_short.py
       ┌──────────────────────────────────────────────────────┐
       │ • Locked body / hair / background (0 px drift)       │
       │ • -34 dB RMS + word-end clamped 6-viseme lip-sync    │
       │ • Procedural 4x closed-line blinks + brow acting     │
       │ • Forward-only push-ins (zoom_end >= zoom_start)     │
       │ • Swift CoreText karaoke overlay (AvenirNext-Heavy)  │
       └──────────────────────────┬───────────────────────────┘
                                  │  FFmpeg H.264 + AAC 48 kHz
                                  ▼
                    Final Short (1080×1920 @ 30 fps)
```

---

## Key Technical Features

- **Zero-Drift Facial Animation Engine (`render_cartoon_short.py`):** Locks head silhouettes, torsos, outfits, and backgrounds cleanly (`0 px` motion artifacts) while animating only `4x`-supersampled webtoon mouth patches (`X, M, S, E, A, O`), curved blink lines, and forehead/cel brow expressions.
- **Zero-Hang Lip-Sync Gating:** Combines dry-speech `[SPEECH]` interval detection (computed *before* foley mixing so bass thumps and whooshes never flap mouths) with a `-34 dB` RMS gate **and** strict word-window clamping (`t <= last_word_end + 0.03s`) so trailing breath noise after a line snaps cleanly to `"X"`.
- **Automatic Plate Calibration (`calibrate_plate.py`):** Detects solid dark oval dot eyes, closed-line mouths, skin sample coordinates, and eyebrows on any new character plate, outputs a cropped visual verification preview with colored bounding boxes, and registers the entry directly into `timeline.json`.
- **Procedural Audio & Auto-Foley (`mix_cartoon_audio.py`):** Generates continuous `48 kHz` room ambience presets (`living_room`, `office`, `cafe`, `outdoor` at `-43.5 dBFS` pre-`loudnorm`) and derives timed foley (`whoosh`, `mug_clink`, `tension_pad` ending at pre-punchline pauses, `vein_pop_drop`, `sub_thump`) automatically from `timeline.json` (with explicit `"foley"` / `"extra_foley"` overrides).
- **Forward-Only Camera Guardrails:** Enforces cut alignment on exact speech frames, escalating punch-ins (`1.00x → 1.14x → 1.30x → 1.48x`), continuous `3.5%` push-ins, and raises a hard error if any beat attempts a zoom-out (`zoom_end < zoom_start`).
- **Native CoreText Karaoke Captions (`render_cartoon_subtitles.swift`):** Renders crisp `AvenirNext-Heavy` captions with dark strokes and per-speaker highlight palettes (`char_a`, `char_b`, `char_c`).
- **Reusable Agent Guardrails (`SKILL.md` + `rules/AGENTS.md`):** Ships ready-to-load instructions for AI agents covering TTS delivery-tag script formatting, dot-eye prompt locking (banning eye-direction phrases that trigger white sclera), mandatory calibration inspection, and preview verification before delivery.

---

## Quickstart & Customization Guide

### 1. Use as an AI Agent Skill (or Run Standalone)
Drop the repo folder into your agent plugins/skills directory (preserving `plugin.json`, `rules/AGENTS.md`, and `skills/cartoon-dialogue-shorts/`), or run the scripts directly from any working directory:

```bash
export SKILL_DIR="./skills/cartoon-dialogue-shorts/scripts"
```

### 2. Prepare & Calibrate Your Own Character Plates
Create static, above-waist (`chest-up`/`waist-up`), flat-shaded 2D plates with **neutral closed-line mouths** and **solid dark-brown vertical oval dot eyes** (attach your character turnaround sheet and include the eye-lock clause from `SKILL.md`, avoiding eye-direction phrases like `"looking left"` or `"side-eye"`).

Start from `examples/timeline.json` and auto-calibrate each plate:

```bash
python3 "$SKILL_DIR/calibrate_plate.py" \
  --image ./assets/char_a_calm.jpg \
  --name char_a_calm \
  --preview /tmp/char_a_calm_calib.jpg \
  --register ./timeline.json
```

Inspect `/tmp/char_a_calm_calib.jpg` to confirm cyan eye boxes, green mouth bounds, and orange/magenta brow boxes align cleanly before rendering.

### 3. Configure `audio_mix.json`, `timeline.json`, and `subtitles.json`
Copy the starter templates from `examples/` into your project folder:
- Set `"sources"` and `"clips"` in `audio_mix.json`, choose `"scene"` (`"living_room"`, `"office"`, `"cafe"`, `"outdoor"`), and keep `"foley": "auto"`.
- Map beats, `zoom_start` / `zoom_end`, optional `"force_closed": true` silent beats, `"brow_lift"`, and `"split_climax"` in `timeline.json`.
- Set speaker palettes (`"char_a"`, `"char_b"`, `"char_c"`) and word start/end timestamps in `subtitles.json`.

### 4. Mix Audio & Render the Short

```bash
# Step A: Mix 48 kHz dialogue + scene ambience + auto-foley, and export dry speech intervals
python3 "$SKILL_DIR/mix_cartoon_audio.py" \
  --config ./audio_mix.json \
  --project ./timeline.json \
  --out /tmp/dialogue_48k.wav \
  --speech-out /tmp/speech_windows.json

# Step B: Render 1080x1920 H.264 video + extract verification preview JPEGs
python3 "$SKILL_DIR/render_cartoon_short.py" \
  --config ./timeline.json \
  --output /tmp/short_final.mp4 \
  --previews /tmp/previews
```

---

## Requirements

- **OS:** macOS (uses Apple `swiftc` + `Cocoa` / `CoreText` in `render_cartoon_subtitles.swift` with `AvenirNext-Heavy` system font)
- **CLI Tools:** `ffmpeg`, `ffprobe`, `swiftc`
- **Python 3.10+:** `numpy`, `pillow`, `scipy`

```bash
pip install numpy pillow scipy
```

---

## Repository Structure

```text
cartoon-dialogue-shorts-repo/
├── .gitignore
├── LICENSE
├── README.md
├── plugin.json
├── rules/
│   └── AGENTS.md
├── skills/
│   └── cartoon-dialogue-shorts/
│       ├── SKILL.md
│       └── scripts/
│           ├── calibrate_plate.py
│           ├── mix_cartoon_audio.py
│           ├── render_cartoon_short.py
│           └── render_cartoon_subtitles.swift
└── examples/
    ├── audio_mix.json
    ├── timeline.json
    └── subtitles.json
```

---

## License

MIT — see [LICENSE](LICENSE).
