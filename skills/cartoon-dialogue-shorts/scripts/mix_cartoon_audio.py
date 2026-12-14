#!/usr/bin/env python3
"""Modular 48 kHz cartoon dialogue + room tone + foley mixer and dry-speech window detector.

Usage:
  python3 mix_cartoon_audio.py --config audio_mix.json --out dialogue_48k.wav [--speech-out speech_windows.json]
"""

import argparse
import json
import os
import subprocess
import tempfile
import wave
import numpy as np
from scipy.signal import butter, sosfiltfilt

SR = 48000


def ensure_wav_48k(path, tmp_dir):
    if path.lower().endswith(".wav"):
        with wave.open(path, "rb") as wf:
            if wf.getframerate() == SR and wf.getnchannels() == 1:
                return path
    out_wav = os.path.join(tmp_dir, os.path.basename(path) + ".48k.wav")
    subprocess.run(
        ["ffmpeg", "-y", "-i", path, "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le", out_wav],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return out_wav


def load_wav_mono(path):
    with wave.open(path, "rb") as wf:
        return np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


def save_wav_mono(path, arr):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    pcm = (np.clip(arr, -0.98, 0.98) * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


def extract_slice(src, t0, t1, fade_sec=0.018):
    i0 = max(0, int(round(t0 * SR)))
    i1 = min(len(src), int(round(t1 * SR)))
    seg = src[i0:i1].copy()
    fn = min(len(seg) // 3, int(round(fade_sec * SR)))
    if fn > 0:
        seg[:fn] *= 0.5 * (1.0 - np.cos(np.pi * np.arange(fn) / fn))
        seg[-fn:] *= 0.5 * (1.0 + np.cos(np.pi * np.arange(fn) / fn))
    return seg


def add_at(mix, seg, t_start, gain=1.0):
    i0 = int(round(t_start * SR))
    if i0 >= len(mix):
        return
    i1 = min(len(mix), i0 + len(seg))
    mix[i0:i1] += seg[: i1 - i0] * gain


SCENE_AMBIENCE = {
    "living_room": {"band": [80, 950], "hum_hz": None, "hum_ratio": 0.0, "air_ratio": 0.0, "chatter_ratio": 0.0},
    "office": {"band": [95, 1450], "hum_hz": 60.0, "hum_ratio": 0.14, "air_ratio": 0.18, "chatter_ratio": 0.0},
    "cafe": {"band": [110, 1850], "hum_hz": None, "hum_ratio": 0.0, "air_ratio": 0.25, "chatter_ratio": 0.35},
    "outdoor": {"band": [120, 2600], "hum_hz": None, "hum_ratio": 0.0, "air_ratio": 0.45, "chatter_ratio": 0.0},
}


def synth_room_tone_db(rng, n_samples, scene="living_room", target_dbfs=-43.5):
    preset = SCENE_AMBIENCE.get(scene, SCENE_AMBIENCE["living_room"])
    noise = rng.normal(0.0, 1.0, n_samples).astype(np.float32)
    sos = butter(2, preset["band"], btype="bandpass", fs=SR, output="sos")
    amb = sosfiltfilt(sos, noise).astype(np.float32)
    rms_base = float(np.sqrt(np.mean(amb ** 2)) + 1e-9)
    amb /= rms_base

    t = np.arange(n_samples, dtype=np.float32) / SR
    if preset["hum_ratio"] > 0.0 and preset["hum_hz"]:
        # Subtle HVAC / fluorescent room hum (60 Hz + soft 120 Hz harmonic)
        hum = np.sin(2.0 * np.pi * preset["hum_hz"] * t) + 0.35 * np.sin(2.0 * np.pi * preset["hum_hz"] * 2.0 * t)
        hum = hum / (np.sqrt(np.mean(hum ** 2)) + 1e-9)
        amb = amb + np.float32(preset["hum_ratio"]) * hum.astype(np.float32)

    if preset["air_ratio"] > 0.0:
        # Gentle slow wind / HVAC air swell modulation
        swell = 0.65 + 0.35 * np.sin(2.0 * np.pi * 0.17 * t + 0.8) * np.sin(2.0 * np.pi * 0.07 * t)
        hi_noise = sosfiltfilt(butter(2, [500, preset["band"][1]], btype="bandpass", fs=SR, output="sos"), noise)
        hi_noise = hi_noise / (np.sqrt(np.mean(hi_noise ** 2)) + 1e-9)
        amb = amb + np.float32(preset["air_ratio"]) * (hi_noise * swell).astype(np.float32)

    if preset["chatter_ratio"] > 0.0:
        # Soft diffuse cafe murmur texture (band-limited syllable-rate envelope)
        mod_noise = sosfiltfilt(butter(2, [280, 1300], btype="bandpass", fs=SR, output="sos"),
                                rng.normal(0.0, 1.0, n_samples).astype(np.float32))
        env = 0.55 + 0.45 * np.sin(2.0 * np.pi * 2.3 * t) * np.cos(2.0 * np.pi * 0.9 * t + 0.4)
        murmur = mod_noise * env
        murmur = murmur / (np.sqrt(np.mean(murmur ** 2)) + 1e-9)
        amb = amb + np.float32(preset["chatter_ratio"]) * murmur.astype(np.float32)

    rms_target = 10.0 ** (target_dbfs / 20.0)
    return (amb / (np.sqrt(np.mean(amb ** 2)) + 1e-9) * rms_target).astype(np.float32)


def synth_whoosh(rng, dur=0.16, f_hi=1250, amp=0.09):
    n = int(round(dur * SR))
    t = np.linspace(0.0, 1.0, n, endpoint=False)
    noise = rng.normal(0.0, 1.0, n).astype(np.float32)
    sos = butter(2, [220, f_hi], btype="bandpass", fs=SR, output="sos")
    band = sosfiltfilt(sos, noise)
    env = np.sin(np.pi * t) ** 1.6
    return band / (np.max(np.abs(band)) + 1e-6) * env * amp


def synth_mug_clink(dur=0.16, amp=0.10):
    n = int(round(dur * SR))
    t = np.arange(n) / float(SR)
    sig = (
        0.55 * np.sin(2 * np.pi * 2420 * t) * np.exp(-36 * t)
        + 0.35 * np.sin(2 * np.pi * 3880 * t) * np.exp(-46 * t)
        + 0.20 * np.sin(2 * np.pi * 1240 * t) * np.exp(-28 * t)
    )
    sig[: min(40, n)] *= np.linspace(0, 1, min(40, n))
    return sig / (np.max(np.abs(sig)) + 1e-6) * amp


def synth_coffee_sip(rng, dur=0.56, amp=0.16):
    """Organic coffee/tea sip: soft turbulent slurp intake + gentle mouth swallow."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / float(SR)
    sip_end = int(round(min(dur * 0.72, 0.40) * SR))
    sig = np.zeros(n, dtype=np.float32)
    if sip_end > 64:
        noise = rng.normal(0.0, 1.0, sip_end).astype(np.float32)
        lo = sosfiltfilt(butter(2, [450, 1450], btype="bandpass", fs=SR, output="sos"), noise)
        hi = sosfiltfilt(butter(2, [1500, 3600], btype="bandpass", fs=SR, output="sos"), noise)
        u = np.linspace(0.0, 1.0, sip_end, dtype=np.float32)
        # Rising pitch-sweep texture during intake + micro liquid flutter
        flutter = 0.62 + 0.38 * np.sin(2.0 * np.pi * 36.0 * t[:sip_end]) * np.cos(2.0 * np.pi * 19.0 * t[:sip_end])
        env_in = (np.maximum(0.0, np.sin(np.pi * u)) ** 0.75) * flutter
        slurp = ((1.0 - 0.65 * u) * lo + (0.35 + 0.65 * u) * hi) * env_in
        sig[:sip_end] += slurp / (np.max(np.abs(slurp)) + 1e-6) * 0.85
    # Gentle lip-part / muted gulp tail
    gulp_t0 = int(round(min(dur * 0.68, 0.38) * SR))
    if gulp_t0 < n - 32:
        tg = np.arange(n - gulp_t0, dtype=np.float32) / float(SR)
        gulp = np.sin(2.0 * np.pi * (230.0 * np.exp(-24.0 * tg) + 95.0) * tg) * np.exp(-18.0 * tg)
        gulp[: min(40, len(gulp))] *= np.linspace(0.0, 1.0, min(40, len(gulp)), dtype=np.float32)
        sig[gulp_t0:] += gulp * 0.28
    return sig / (np.max(np.abs(sig)) + 1e-6) * amp


def synth_remote_click(rng, dur=0.035, amp=0.18):
    """Fallback dry non-tonal mechanical switch click (prefer real recorded file clips when available)."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / float(SR)
    noise = rng.normal(0.0, 1.0, n).astype(np.float32)
    snap = sosfiltfilt(butter(2, [1400, 5600], btype="bandpass", fs=SR, output="sos"), noise) * np.exp(-260.0 * t)
    sig = snap / (np.max(np.abs(snap)) + 1e-6)
    sig[: min(12, n)] *= np.linspace(0.0, 1.0, min(12, n), dtype=np.float32)
    return sig * amp


def synth_pop_sting(f0=520, f1=960, dur=0.08, amp=0.12):
    n = int(round(dur * SR))
    t = np.linspace(0.0, dur, n, endpoint=False)
    phase = 2 * np.pi * (f0 * t + 0.5 * (f1 - f0) / dur * t * t)
    env = np.exp(-34 * t) * np.sin(np.pi * np.minimum(1.0, t / 0.014))
    return np.sin(phase) * env * amp


def synth_vein_pop_drop(dur=0.34, amp=1.0):
    n = int(round(dur * SR))
    t = np.arange(n) / float(SR)
    pop = np.sin(2 * np.pi * (920 * np.exp(-42 * t) + 210) * t) * np.exp(-45 * t) * 0.22
    drop_f = 42.0 + 78.0 * np.exp(-18 * t)
    drop = np.sin(2 * np.pi * np.cumsum(drop_f) / SR) * np.exp(-9.5 * t) * 0.26
    drop[: min(80, n)] *= np.linspace(0.0, 1.0, min(80, n))
    return (pop + drop) * amp


def synth_sub_thump(dur=0.55, f0=114.0, f1=42.0, amp=0.42):
    n = int(round(dur * SR))
    t = np.arange(n) / float(SR)
    freq = f1 + (f0 - f1) * np.exp(-16 * t)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    env = np.exp(-5.6 * t)
    env[: min(160, n)] *= np.linspace(0.0, 1.0, min(160, n))
    return np.sin(phase) * env * amp


def synth_tension_pad(start_t, end_t, amp=0.026):
    n = int(round((end_t - start_t) * SR))
    t = np.arange(n) / float(SR)
    sig = 0.65 * np.sin(2 * np.pi * 110.0 * t) + 0.35 * np.sin(2 * np.pi * 155.56 * t)
    env = np.clip((t / max(0.01, end_t - start_t)) * 1.15, 0.0, 1.0)
    cut_n = int(0.012 * SR)
    if n > cut_n:
        env[-cut_n:] *= np.linspace(1.0, 0.0, cut_n)
    return sig * env * amp


def detect_speech_windows(dry_mix, db_thresh=-34.0, merge_gap=0.09, min_len=0.06):
    """Detect exact dry speech windows BEFORE foley so whooshes/thumps never cause mouth flaps."""
    step = int(0.010 * SR)
    win = int(0.014 * SR)
    active = []
    for c in range(0, len(dry_mix), step):
        seg = dry_mix[max(0, c - win): min(len(dry_mix), c + win)]
        db = 20.0 * np.log10(np.sqrt(np.mean(seg ** 2) + 1e-12) + 1e-9)
        t = c / float(SR)
        if db >= db_thresh:
            if not active or (t - active[-1][1]) > merge_gap:
                active.append([round(t, 3), round(t + 0.01, 3)])
            else:
                active[-1][1] = round(t + 0.01, 3)
    return [[a, b] for a, b in active if (b - a) >= min_len]


def auto_generate_foley(proj, speech_windows):
    """Derive timed foley events automatically from declarative project.json timeline."""
    events = []
    timeline = proj.get("timeline", [])
    split_climax = proj.get("split_climax") or {}
    climax_start = float(split_climax["start"]) if isinstance(split_climax, dict) and "start" in split_climax else None

    high_zoom_starts = []
    pause_start = climax_start

    for beat in timeline:
        b_start = float(beat["start"])
        zoom_start = float(beat.get("zoom_start", 1.0))

        # 1. Whoosh 0.08s before hard punch-in cuts (skip t=0 opening frame and same-shot pose continuations)
        if zoom_start >= 1.14 and b_start > 0.1 and float(beat.get("crossfade_dur", 0.0)) == 0.0 and not beat.get("same_shot", False):
            events.append({"type": "whoosh", "at": round(max(0.0, b_start - 0.08), 3)})

        # 2. Mug clink at the start of any prop mug beat
        if beat.get("foley_cue") == "mug_clink" or "mug" in str(beat.get("plate", "")).lower():
            events.append({"type": "mug_clink", "at": round(b_start, 3)})

        # Track high-zoom escalation beats before climax
        if zoom_start >= 1.25 and (climax_start is None or b_start < climax_start):
            high_zoom_starts.append(b_start)

        # First force_closed beat after escalation marks the pre-punchline pause
        if beat.get("force_closed") and high_zoom_starts and (pause_start is None or b_start <= pause_start):
            pause_start = b_start

        # 4a. Vein pop drop at vein_fx.start
        vein_fx = beat.get("vein_fx")
        if isinstance(vein_fx, dict) and "start" in vein_fx:
            events.append({"type": "vein_pop_drop", "at": round(float(vein_fx["start"]), 3)})

    # 3. Tension pad across high-zoom escalation beats up to pre-punchline silent pause
    if high_zoom_starts:
        pad_start = min(high_zoom_starts)
        cutoff = pause_start if pause_start is not None else float(timeline[-1]["end"])
        prior_speech = [w[1] for w in speech_windows if w[0] < cutoff and w[1] <= cutoff + 0.15]
        pad_end = max(prior_speech) if prior_speech else cutoff
        if pad_end > pad_start + 0.25:
            events.append({"type": "tension_pad", "at": round(pad_start, 3), "end": round(pad_end, 3)})

    # 4b. Sub thump at split_climax.start
    if climax_start is not None:
        events.append({"type": "sub_thump", "at": round(climax_start, 3)})

    events.sort(key=lambda e: float(e["at"]))
    return events


def main():
    ap = argparse.ArgumentParser(description="Mix 48kHz cartoon dialogue + room tone + foley.")
    ap.add_argument("--config", required=True, help="Path to audio_mix.json")
    ap.add_argument("--project", help="Optional project.json for automatic foley placement")
    ap.add_argument("--out", required=True, help="Output mastered 48kHz WAV")
    ap.add_argument("--speech-out", help="Optional output JSON for exact dry speech windows")
    args = ap.parse_args()

    cfg_dir = os.path.dirname(os.path.abspath(args.config))
    with open(args.config) as f:
        cfg = json.load(f)

    dur = float(cfg["duration_sec"])
    n_samples = int(round(dur * SR))
    rng = np.random.default_rng(int(cfg.get("seed", 101)))

    with tempfile.TemporaryDirectory() as tmp:
        sources = {}
        for name, p in cfg["sources"].items():
            full_p = p if os.path.isabs(p) else os.path.join(cfg_dir, p)
            wav_p = ensure_wav_48k(full_p, tmp)
            arr = load_wav_mono(wav_p)
            active = arr[np.abs(arr) > 0.02]
            if len(active) > 0:
                arr = arr / (np.sqrt(np.mean(active ** 2)) + 1e-6) * 0.12
            sources[name] = arr

        dry_mix = np.zeros(n_samples, dtype=np.float32)
        for clip in cfg["clips"]:
            src = sources[clip["speaker"]]
            seg = extract_slice(src, float(clip["src_start"]), float(clip["src_end"]), fade_sec=float(clip.get("fade", 0.018)))
            add_at(dry_mix, seg, float(clip["at"]), gain=float(clip.get("gain", 1.0)))

        # Compute exact dry speech intervals before adding room tone or SFX!
        norm_dry = dry_mix / (np.max(np.abs(dry_mix)) + 1e-6) * 0.65
        speech_windows = detect_speech_windows(norm_dry)

        scene = str(cfg.get("scene", "living_room"))
        mix = dry_mix + synth_room_tone_db(
            rng, n_samples, scene=scene, target_dbfs=float(cfg.get("room_tone_dbfs", -43.5))
        )

        foley_spec = cfg.get("foley", "auto")
        if isinstance(foley_spec, list):
            foley_events = list(foley_spec)
            foley_mode = "manual"
        elif foley_spec in (None, "auto"):
            proj_path = args.project or cfg.get("project")
            if proj_path:
                full_proj = proj_path if os.path.isabs(proj_path) else os.path.join(cfg_dir, proj_path)
                with open(full_proj) as pf:
                    proj = json.load(pf)
                foley_events = auto_generate_foley(proj, speech_windows)
                foley_mode = "auto"
            else:
                foley_events = []
                foley_mode = "none"
        else:
            raise ValueError(f"Unsupported 'foley' value: {foley_spec!r} (expected list or 'auto')")

        if isinstance(cfg.get("extra_foley"), list):
            foley_events.extend(cfg["extra_foley"])

        for fx in foley_events:
            kind = fx["type"]
            t0 = float(fx["at"])
            if kind == "whoosh":
                add_at(mix, synth_whoosh(rng, fx.get("dur", 0.16), fx.get("f_hi", 1250), fx.get("amp", 0.09)), t0)
            elif kind == "mug_clink":
                add_at(mix, synth_mug_clink(fx.get("dur", 0.16), fx.get("amp", 0.10)), t0)
            elif kind == "coffee_sip":
                add_at(mix, synth_coffee_sip(rng, fx.get("dur", 0.56), fx.get("amp", 0.16)), t0)
            elif kind == "remote_click":
                add_at(mix, synth_remote_click(rng, fx.get("dur", 0.075), fx.get("amp", 0.22)), t0)
            elif kind == "pop_sting":
                add_at(mix, synth_pop_sting(fx.get("f0", 520), fx.get("f1", 960), fx.get("dur", 0.08), fx.get("amp", 0.12)), t0)
            elif kind == "vein_pop_drop":
                add_at(mix, synth_vein_pop_drop(fx.get("dur", 0.34), fx.get("amp", 1.0)), t0)
            elif kind == "sub_thump":
                add_at(mix, synth_sub_thump(fx.get("dur", 0.55), fx.get("f0", 114.0), fx.get("f1", 42.0), fx.get("amp", 0.42)), t0)
            elif kind == "tension_pad":
                add_at(mix, synth_tension_pad(t0, float(fx["end"]), fx.get("amp", 0.026)), t0)
            elif kind == "file":
                fpath = fx["path"] if os.path.isabs(fx["path"]) else os.path.join(cfg_dir, fx["path"])
                fwav = ensure_wav_48k(fpath, tmp)
                farr = load_wav_mono(fwav)
                fseg = extract_slice(farr, float(fx.get("src_start", 0.0)), float(fx.get("src_end", len(farr) / float(SR))), fade_sec=float(fx.get("fade", 0.03)))
                pk = float(np.max(np.abs(fseg))) + 1e-9
                add_at(mix, fseg / pk * float(fx.get("amp", 0.22)), t0)

        raw_wav = os.path.join(tmp, "raw_mix.wav")
        save_wav_mono(raw_wav, mix)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        subprocess.run(
            ["ffmpeg", "-y", "-i", raw_wav, "-af", "loudnorm=I=-16:TP=-1.5:LRA=9", "-ar", str(SR), "-ac", "1", args.out],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    if args.speech_out:
        with open(args.speech_out, "w") as f:
            json.dump(speech_windows, f, indent=2)
    print(
        f"Mixed 48kHz audio -> {args.out} ({dur:.2f}s, scene={scene}, "
        f"foley={foley_mode}:{len(foley_events)}, {len(speech_windows)} dry speech windows)"
    )


if __name__ == "__main__":
    main()
