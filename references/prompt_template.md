# Prompt Templates (`cartoon-dialogue-shorts`)

> Attach your own character turnaround / expression reference sheets (`<character_a_sheet.png>`, `<character_b_sheet.png>`). Never hardcode external character designs into shared templates.

## Recommended Style & Continuity Header
```text
Minimalist 2D webtoon digital illustration with natural tapered dark-brown ink outlines, strictly matte flat digital cel colors (ZERO glossy highlights, ZERO specular shine on hair, skin, clothes, or props, ZERO 3D rendering, ZERO soft airbrush gradients), and crisp flat cel shadow ONLY under the chin and hair. Eyes are simple, solid dark-brown vertical oval dots ONLY — strictly no white sclera, no eyeballs, no pupils, no highlights, no bottom eyelid lines, and no eyelashes. Clean flat interior background with crisp matte trim and zero paper-grain void. Never include subtitles or speech bubbles inside generated images.
```

## Multi-Pose Talking Sequence Formula (Zero Frozen Stills)
For talking/reaction beats, generate 2–4 sequential plates sharing the exact locked camera & background so characters visibly move while talking with zero cutout drift:

- **Opening 2-Shot (`1a` -> `1b`):** Seated medium-wide two-shot, both neutral first (`1a`), then active speaker **turns head 3/4 toward partner** (`1b`, e.g., left-seated Character A turns their head 3/4 toward Character B on the right).
- **Speaker Pose Sequence (`2a` -> `2b` -> `2c`):** Same locked camera/background — `2a` neutral / holding prop -> `2b` starting hand lift / leaning in -> `2c` mid-gesture or open shrug. Maintain **conversational 180-degree eyelines**: left-seated character turns head 3/4 toward viewer's right; right-seated character turns head 3/4 toward viewer's left (unless intentionally distracted looking ahead).
- **Both Characters on Shared Seats (`3:4`):** Whenever two characters share a couch, bench, or table, **include BOTH characters together in the `3:4` plate** rather than isolating one character on an empty seat. Use `render_cartoon_short.py`'s `zoom` (`~1.42x–1.60x`) and `norm_cx` to focus tightly on the speaker while keeping the listener visibly beside them at the frame edge and enabling independent partner blinking (`secondary_eye_specs`).
- **Anti-Sclera Head-Turn Phrasing:** Prompt **head/chin rotation** (`"head turned 3/4 toward Character B on the right, solid dark-brown oval dot eyes centered naturally in the turned face"`), and **never** use eye-direction words like `"glaring sideways"`, `"eyes looking left/right"`, `"side-eye"`, or `"rolling eyes"` (they trigger unwanted white sclera).
- **Prefer Closed Mouths in Base Plates:** Request `"relaxed closed mouth"` where natural — if a plate renders with open teeth, calibrate `mouth["box"]` tightly around all teeth/smile corners so silent `"X"` frames cleanly swap to closed `"M"`.

## Optional Post-Scene End-Card Pattern (Explainer / Lesson Mode)
For shorts that append an illustrated summary or takeaway card after the dialogue scene:
- **Aspect Ratio `9:16`:** Match the same 2D webtoon ink linework and strictly matte flat cel colors, with a **full-bleed edge-to-edge background** (no outer border around screen edges), centered comic card, bold title, 1-sentence plain-English takeaway (8–12 words), and a clean before/after or visual diagram.
