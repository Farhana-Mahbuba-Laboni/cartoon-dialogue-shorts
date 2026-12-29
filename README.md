# cartoon-dialogue-shorts

A Python + Swift 2D dialogue animation pipeline (plus reusable agent skill files) that turns static flat-shaded 2D character plates and voice tracks into `1080×1920` vertical Shorts/Reels.

> **Note:** This was my v1 2D pipeline for *UX Made Easy*. For the newer headless 3D Blender EEVEE version, see [3d-ux-studio](https://github.com/Farhana-Mahbuba-Laboni/3d-ux-studio).

Runs standalone from the CLI or as a plugin skill inside coding-agent workspaces, handling plate calibration, Tahoma2D Rhubarb lip-sync, independent speaker/listener blinks, 48 kHz audio + foley mixing, and macOS CoreText captions.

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

## How the Scripts Work

### Calibration & locked facial animation (`calibrate_plate.py`, `render_cartoon_short.py`)
`calibrate_plate.py` locates solid dot eyes, closed-line mouth boxes, skin sample patches, and brows on each static character plate. Passing `--roi left` or `--roi right` calibrates both characters on 2-shots so the silent listening partner (`secondary_eye_specs`) blinks on their own timing.

During rendering, head silhouettes, outfits, and backgrounds stay locked while the engine draws 4x-supersampled mouth shapes (`X, M, S, E, A, O`), curved blink lines, expression swaps (`expr_variants` / `cel_brow_swaps`), and simple comic FX (`comic_fx`, `vein_fx`, `sweat_fx`). Each render also writes `<previews>/qa_blink_mouth_sheet.jpg` so you can check `X`, `BLINK`, and `A` crops across every plate before exporting.

### Lip-sync & silence gating
Lip-sync reads Tahoma2D Rhubarb phonetic cues (with a word-hint fallback if Rhubarb isn't installed), inserts 1-frame `M` anticipation before open `A` shapes, adds a 1 px jaw drop on `A` vowels, and gates speech against dry speech intervals, `-34 dB` RMS silence thresholds, and `last_word_end + 0.03s` so mouths close cleanly between lines.

### Audio mixing & captions (`mix_cartoon_audio.py`, `render_cartoon_subtitles.swift`)
`mix_cartoon_audio.py` normalizes voice tracks to 48 kHz (`-16 LUFS`), layers room tone (`living_room`, `office`, `cafe`, `outdoor`), generates basic foley cues (`whoosh`, `mug_clink`, `coffee_sip`, `remote_click`, `tension_pad`, `vein_pop_drop`, `sub_thump`), and mixes external `.wav`/`.mp3` SFX or music via `"type": "file"`.

Captions are rendered natively via Apple CoreText (`render_cartoon_subtitles.swift`, `AvenirNext-Heavy`) in either `"plan3"` (bold white `#FCFCFC` with black outline) or `"karaoke"` (speaker-coded word highlights).

### Helper scripts
- `upscale_comic_plate.py`: 2x ink-sharpened PNG upscaler for tight crops under 750 px wide.
- `make_title_card.py`: generates animated halftone time-skip cards (for example, `"TWO WEEKS LATER..."`).
- `clean_cel_plate.py`: optional cel smoothing helper (disabled by default via `"clean_cel": false` to preserve ink taper).

---

## Quickstart

### 1. Run standalone or as a plugin skill
Keep the repo layout (`plugin.json`, `rules/AGENTS.md`, `templates/`, `references/prompt_template.md`, `skills/cartoon-dialogue-shorts/`) if installing as a coding-agent skill, or point directly to the scripts:

```bash
export SKILL_DIR="./skills/cartoon-dialogue-shorts/scripts"
```

### 2. Calibrate your character plates
Use flat-shaded 2D plates with neutral closed-line mouths and solid dark oval dot eyes (see `references/prompt_template.md`). Starting from `templates/project_template.json` or `examples/timeline.json`, calibrate each plate:

```bash
python3 "$SKILL_DIR/calibrate_plate.py" \
  --image ./assets/char_a_calm.jpg \
  --name char_a_calm \
  --preview /tmp/char_a_calm_calib.jpg \
  --register ./project.json
```

Open `/tmp/char_a_calm_calib.jpg` to verify the eye boxes, mouth bounds, and brow regions before rendering.

### 3. Configure `audio_mix.json`, `project.json`, and `subtitles.json`
Copy the starter configs from `templates/` or `examples/`:
- Set `"sources"`, `"clips"`, `"scene"`, and optional `"extra_foley"` in `audio_mix.json`.
- Map shots, zoom ranges (`zoom_start` / `zoom_end`), easing (`"snap_hold"` / `"ease_out_hold"`), `blink_times`, `secondary_blink_times`, and optional `"force_closed": true` beats in `project.json`.
- Pick `"subtitle_style": "plan3"` or `"karaoke"` and set word timestamps in `subtitles.json`.

### 4. Mix audio and render

```bash
# Mix 48 kHz dialogue + scene ambience + foley, and export dry speech windows
python3 "$SKILL_DIR/mix_cartoon_audio.py" \
  --config ./audio_mix.json \
  --project ./project.json \
  --out /tmp/dialogue_48k.wav \
  --speech-out /tmp/speech_windows.json

# Render 1080x1920 H.264 video + QA contact sheet & preview JPEGs
python3 "$SKILL_DIR/render_cartoon_short.py" \
  --config ./project.json \
  --output /tmp/short_final.mp4 \
  --previews /tmp/previews
```

---

## Requirements

- **OS:** macOS (`render_cartoon_subtitles.swift` compiles with `swiftc` against `Cocoa` / `CoreText` and uses the `AvenirNext-Heavy` system font)
- **CLI tools:** `ffmpeg`, `ffprobe`, `swiftc`, optional Tahoma2D `rhubarb` (`/Applications/Tahoma2D.app/Contents/Resources/rhubarb/rhubarb`, falls back cleanly if absent)
- **Python 3.10+:** `numpy`, `pillow`, `scipy`, `opencv-python`

```bash
pip install numpy pillow scipy opencv-python
```

---

## Limitations

- **macOS-only captions:** `render_cartoon_subtitles.swift` relies on Apple CoreText and macOS system fonts, so Linux/Windows runs require swapping the subtitle step.
- **Plate constraints:** Calibration expects flat-shaded 2D art with solid dark dot eyes and neutral closed mouths. Realistic portraits, open-tooth resting plates, or heavy lighting gradients will not calibrate cleanly.
- **Bring your own assets:** Character art, voice tracks, and third-party SFX files are not bundled in this repository.

---

## Repository Structure

```text
cartoon-dialogue-shorts/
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

- **Source code & templates:** [MIT License](./LICENSE).
- **Demo characters & video:** All Rights Reserved (&copy; 2026 Farhana Mahbuba Laboni). Characters and artwork shown in the embedded demo video are excluded from the MIT license.
