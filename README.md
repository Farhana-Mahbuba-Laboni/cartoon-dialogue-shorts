

# cartoon-dialogue-shorts

A deterministic 2D animation engine and reusable AI coding agent skill (`SKILL.md` + `AGENTS.md`) for turning static 2D matte flat-shaded character plates and TTS dialogue tracks into frame-accurate `1080×1920` vertical comedy & explainer Shorts/Reels.

Built to run **standalone via CLI** or natively inside **Antigravity / coding-agent workspaces** with strict facial lock rules, Tahoma2D Rhubarb phonetic lip-sync, independent partner blinks, 48 kHz foley mixing, CoreText captions, and optional post-scene lesson/summary end-cards.

---

## Demo


https://github.com/user-attachments/assets/03205ae8-5740-4032-ae23-e3a5fb3fabb7


---

## Architecture

```text
  Character Plates (.jpg/.png)         TTS Voice Tracks (.mp3/.wav)
               │                                    │
               ▼                                    ▼
      calibrate_plate.py                   mix_cartoon_audio.py
  ┌─────────────────────────┐          ┌──────────────────────────────┐
  │ Auto-detect solid dot   │          │ 48 kHz mono normalize (-16   │
  │ eyes, mouth, brows &    │          │ LUFS) + scene ambience +     │
  │ secondary partner eyes  │          │ auto-foley + file SFX cues   │
  └────────────┬────────────┘          └──────────────┬───────────────┘
               │                                      │
               ▼                                      ▼
   project.json + subtitles.json      /tmp/dialogue_48k.wav + speech_windows.json
               │                                      │
               └──────────────────┬───────────────────┘
                                  ▼
                       render_cartoon_short.py
       ┌──────────────────────────────────────────────────────┐
       │ • Locked body / hair / background (0 px drift)       │
       │ • Rhubarb phonetic visemes + -34 dB RMS silence lock │
       │ • Primary & secondary_eye_specs off-beat blinks      │
       │ • snap_hold / ease_out_hold framing + comic FX       │
       │ • Swift CoreText captions (plan3 & karaoke modes)    │
       └──────────────────────────┬───────────────────────────┘
                                  │  FFmpeg H.264 + AAC 48 kHz
                                  ▼
                    Final Short (1080×1920 @ 30 fps)
```

---

## Key Technical Features

- **Zero-Drift Facial Animation Engine (`render_cartoon_short.py`):** Locks head silhouettes, torsos, outfits, and backgrounds (`0 px` cutout drift) while animating `4x`-supersampled webtoon mouth patches (`X, M, S, E, A, O`), curved blink lines, `expr_variants` / `cel_brow_swaps`, and `comic_fx` / `vein_fx` / `sweat_fx`.
- **Tahoma2D Rhubarb Lip-Sync + Zero-Hang Gate:** Combines Rhubarb phonetic cues (with automatic word-hint fallback), `1`-frame `"M"` anticipation before `"A"` bursts, `1 px` jaw drop on `"A"` vowels, dry `[SPEECH]` interval gating, `-34 dB` RMS checks, and strict word-end clamping (`t <= last_word_end + 0.03s`).
- **Dual-Character Calibration (`calibrate_plate.py`):** Detects solid dark oval dot eyes, mouths (auto-protecting `"X"` against open teeth), skin sample coordinates, and eyebrows — including `--roi left` / `--roi right` support so both speaker (`eye_specs`) and listener (`secondary_eye_specs`) blink independently on 2-shots.
- **Audio Mixer + Real SFX Files (`mix_cartoon_audio.py`):** Generates continuous `48 kHz` room ambience (`living_room`, `office`, `cafe`, `outdoor`), derives timed foley (`whoosh`, `mug_clink`, `coffee_sip`, `remote_click`, `tension_pad`, `vein_pop_drop`, `sub_thump`), and mixes external `.wav`/`.mp3` SFX or outro music via `"type": "file"`.
- **Helper Utilities:**
  - `upscale_comic_plate.py` — 2x ink-sharpened PNG upscaler for tightly cropped/zoomed plates (`< 750px`).
  - `make_title_card.py` — generates animated comic halftone time-skip cards (e.g., `"TWO WEEKS LATER..."`).
  - `clean_cel_plate.py` — optional vector/cel plate smoothing helper (`"clean_cel": false` by default to keep natural ink taper).
- **Native CoreText Captions (`render_cartoon_subtitles.swift`):** Renders `AvenirNext-Heavy` captions in either `"plan3"` (clean bold white `#FCFCFC` with crisp black stroke) or `"karaoke"` (speaker-coded `char_a`, `char_b`, `char_c` word highlights).
- **Automated QA Contact Sheet:** Outputs `<previews>/qa_blink_mouth_sheet.jpg` (`X`, `BLINK`, and `A` crops across every active plate) alongside timestamped preview JPEGs so mouth boxes and blink skin patches can be inspected before shipping.

---

## Quickstart & Customization Guide

### 1. Use as an AI Agent Skill (or Run Standalone)
Drop the repo folder into your agent plugins/skills directory (preserving `plugin.json`, `rules/AGENTS.md`, `templates/`, `references/prompt_template.md`, and `skills/cartoon-dialogue-shorts/`), or run the scripts directly:

```bash
export SKILL_DIR="./skills/cartoon-dialogue-shorts/scripts"
```

### 2. Prepare & Calibrate Your Own Character Plates
Create flat-shaded 2D plates with **neutral closed-line mouths** and **solid dark-brown vertical oval dot eyes** (attach your own character reference sheets and follow `references/prompt_template.md`).

Start from `templates/project_template.json` (or `examples/timeline.json`) and calibrate each plate:

```bash
python3 "$SKILL_DIR/calibrate_plate.py" \
  --image ./assets/char_a_calm.jpg \
  --name char_a_calm \
  --preview /tmp/char_a_calm_calib.jpg \
  --register ./project.json
```

Inspect `/tmp/char_a_calm_calib.jpg` to confirm cyan eye boxes, green mouth bounds/center, and brow boxes align cleanly before rendering.

### 3. Configure `audio_mix.json`, `project.json`, and `subtitles.json`
Copy the starter configs from `templates/` or `examples/` into your episode folder:
- Set `"sources"`, `"clips"`, `"scene"`, and optional `"extra_foley"` (`type: "file"`) in `audio_mix.json`.
- Map shots, `zoom_start` / `zoom_end`, `"ease"` (`"snap_hold"` / `"ease_out_hold"`), `blink_times`, `secondary_blink_times`, and optional `"force_closed": true` end-card beats in `project.json`.
- Choose `"subtitle_style": "plan3"` or `"karaoke"` and set word timestamps in `subtitles.json`.

### 4. Mix Audio & Render the Short

```bash
# Step A: Mix 48 kHz dialogue + scene ambience + foley, and export dry speech intervals
python3 "$SKILL_DIR/mix_cartoon_audio.py" \
  --config ./audio_mix.json \
  --project ./project.json \
  --out /tmp/dialogue_48k.wav \
  --speech-out /tmp/speech_windows.json

# Step B: Render 1080x1920 H.264 video + QA contact sheet & preview JPEGs
python3 "$SKILL_DIR/render_cartoon_short.py" \
  --config ./project.json \
  --output /tmp/short_final.mp4 \
  --previews /tmp/previews
```

---

## Requirements

- **OS:** macOS (uses Apple `swiftc` + `Cocoa` / `CoreText` in `render_cartoon_subtitles.swift` with `AvenirNext-Heavy` system font)
- **CLI Tools:** `ffmpeg`, `ffprobe`, `swiftc`, optional Tahoma2D `rhubarb` (`/Applications/Tahoma2D.app/Contents/Resources/rhubarb/rhubarb` — falls back cleanly if absent)
- **Python 3.10+:** `numpy`, `pillow`, `scipy`, `opencv-python`

```bash
pip install numpy pillow scipy opencv-python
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
├── references/
│   └── prompt_template.md
├── templates/
│   ├── audio_mix_template.json
│   └── project_template.json
├── skills/
│   └── cartoon-dialogue-shorts/
│       ├── SKILL.md
│       └── scripts/
│           ├── calibrate_plate.py
│           ├── clean_cel_plate.py
│           ├── make_title_card.py
│           ├── mix_cartoon_audio.py
│           ├── render_cartoon_short.py
│           ├── render_cartoon_subtitles.swift
│           └── upscale_comic_plate.py
└── examples/
    ├── audio_mix.json
    ├── timeline.json
    └── subtitles.json
```

---

## License

MIT — see [LICENSE](LICENSE).
