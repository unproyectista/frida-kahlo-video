#!/usr/bin/env python3
"""
Frida Kahlo: Vida y Obra — Vertical 9:16 Video Generator
========================================================
Generates a 1080x1920 @ 30fps documentary Reel / Short featuring:
- Mexican Spanish neural voiceover (edge-tts) with word-level timing
- Synthesized warm nylon-string classical guitar & ambient score with voice ducking
- Smooth subpixel Ken Burns motion, crossfades, chapter badges, and highlighted subtitles
- Export to H.264 MP4, SRT subtitles, and cover thumbnail
"""

import asyncio
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import edge_tts
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.io import wavfile
from scipy.signal import butter, filtfilt

ROOT = Path(__file__).resolve().parent
BUILD_DIR = ROOT / ".build"
OUTPUT_DIR = ROOT / "output"

FONT_SERIF_BOLD = "/usr/share/fonts/truetype/noto/NotoSerif-Bold.ttf"
FONT_SERIF_ITALIC = "/usr/share/fonts/truetype/noto/NotoSerif-Italic.ttf"
FONT_SERIF_REG = "/usr/share/fonts/truetype/noto/NotoSerif-Regular.ttf"
FONT_SANS_BOLD = "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"
FONT_SANS_REG = "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"


# ---------------------------------------------------------------------------
# 1. TTS Generation + Word-level Timestamps
# ---------------------------------------------------------------------------

async def synthesize_scene_tts(text: str, voice: str, rate: str, mp3_path: Path):
    """Synthesize speech with edge-tts and collect exact WordBoundary timings."""
    communicate = edge_tts.Communicate(text, voice=voice, rate=rate, boundary="WordBoundary")
    words = []
    with open(mp3_path, "wb") as f:
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                f.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                start_s = chunk["offset"] / 10_000_000.0
                dur_s = chunk["duration"] / 10_000_000.0
                words.append({
                    "text": chunk["text"],
                    "start": start_s,
                    "end": start_s + dur_s,
                })
    return words


def convert_mp3_to_wav(mp3_path: Path, wav_path: Path, sr: int = 44100):
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp3_path),
         "-ar", str(sr), "-ac", "1", "-c:a", "pcm_s16le", str(wav_path)],
        check=True,
    )
    sample_rate, data = wavfile.read(wav_path)
    audio = data.astype(np.float32) / 32768.0
    return sample_rate, audio


async def generate_all_narration(cfg: dict, sr: int = 44100):
    """Generate all scene narrations and compute master timeline."""
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    voice = cfg["voice"]
    rate = cfg.get("voice_rate", "-4%")
    crossfade = cfg.get("crossfade_sec", 0.65)

    timeline = []
    cursor = 0.0
    for idx, scene in enumerate(cfg["scenes"]):
        mp3_path = BUILD_DIR / f"scene_{scene['id']}.mp3"
        wav_path = BUILD_DIR / f"scene_{scene['id']}.wav"
        words = await synthesize_scene_tts(scene["narration"], voice, rate, mp3_path)
        _, audio = convert_mp3_to_wav(mp3_path, wav_path, sr=sr)

        # Trim trailing silence gently so pacing stays tight
        non_silent = np.where(np.abs(audio) > 0.008)[0]
        if len(non_silent) > 0:
            end_idx = min(len(audio), int(non_silent[-1] + 0.18 * sr))
            audio = audio[:end_idx]

        speech_dur = len(audio) / sr
        lead_in = float(scene.get("lead_in", 0.55))
        lead_out = float(scene.get("lead_out", 0.65))
        scene_dur = lead_in + speech_dur + lead_out

        # Visual scene starts overlapped by crossfade with previous scene
        visual_start = cursor if idx == 0 else cursor - crossfade
        visual_end = visual_start + scene_dur
        speech_start = visual_start + lead_in

        abs_words = [
            {
                "text": w["text"],
                "start": speech_start + w["start"],
                "end": speech_start + w["end"],
            }
            for w in words
        ]

        timeline.append({
            "scene": scene,
            "visual_start": visual_start,
            "visual_end": visual_end,
            "duration": scene_dur,
            "speech_start": speech_start,
            "speech_end": speech_start + speech_dur,
            "audio": audio,
            "words": abs_words,
        })
        cursor = visual_end

    total_duration = timeline[-1]["visual_end"]
    return timeline, total_duration


# ---------------------------------------------------------------------------
# 2. Warm Mexican Acoustic Guitar + Ambient Score Synthesis
# ---------------------------------------------------------------------------

def karplus_strong_nylon(freq: float, dur: float, sr: int = 44100, amp: float = 0.22):
    """Synthesize a warm plucked nylon-string classical guitar note."""
    n_samples = int(dur * sr)
    period = max(2, int(round(sr / freq)))
    # Warm excitation: filtered noise + soft sine transient for nylon body
    rng = np.random.default_rng(int(freq * 100) % 100000)
    exc = rng.uniform(-1.0, 1.0, period).astype(np.float64)
    # Smooth excitation to remove harsh metallic click
    b_exc, a_exc = butter(2, min(0.45, (freq * 3.2) / (sr / 2)), btype="low")
    if period > 12:
        exc = filtfilt(b_exc, a_exc, exc)
    exc = exc - np.mean(exc)
    peak = np.max(np.abs(exc)) + 1e-8
    exc = (exc / peak) * amp

    out = np.zeros(n_samples, dtype=np.float64)
    buf = exc.copy()
    decay = 0.9962 if freq < 260 else 0.9945
    idx = 0
    for i in range(n_samples):
        val = buf[idx]
        out[i] = val
        nxt = (idx + 1) % period
        buf[idx] = decay * 0.5 * (val + buf[nxt])
        idx = nxt

    # Gentle attack & release envelope
    att = min(int(0.006 * sr), n_samples)
    out[:att] *= np.linspace(0.0, 1.0, att)
    rel = min(int(0.15 * sr), n_samples)
    out[-rel:] *= np.linspace(1.0, 0.0, rel)
    return out.astype(np.float32)


def midi_to_hz(midi: int) -> float:
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def synthesize_music(total_duration: float, sr: int = 44100) -> np.ndarray:
    """Create a poignant Mexican bolero/valseado classical guitar + warm pad score."""
    n_total = int(math.ceil((total_duration + 0.5) * sr))
    left = np.zeros(n_total, dtype=np.float32)
    right = np.zeros(n_total, dtype=np.float32)

    # 3/4 Mexican valseado feel at ~108 BPM (beat = 0.555s, bar = 1.667s)
    beat = 0.555
    bar = beat * 3.0

    # Minor poetic progression for first ~65% (pain, resilience, passion),
    # then warm luminous major resolution for final ~35% (icon, Viva la Vida!)
    minor_prog = [
        # (bass, [chord_arpeggio_midi], melody_top)
        (45, [52, 57, 60, 64, 60], 69),  # Am
        (41, [48, 53, 57, 60, 57], 65),  # F
        (48, [52, 55, 60, 64, 60], 67),  # C
        (40, [47, 52, 56, 59, 56], 64),  # E7
        (45, [52, 57, 60, 64, 60], 72),  # Am
        (50, [53, 57, 62, 65, 62], 69),  # Dm
        (40, [47, 52, 56, 62, 56], 68),  # E7
        (45, [52, 57, 60, 64, 60], 69),  # Am
    ]
    major_prog = [
        (45, [52, 57, 61, 64, 61], 73),  # A
        (42, [49, 54, 57, 61, 57], 69),  # F#m
        (50, [54, 57, 62, 66, 62], 74),  # D
        (40, [47, 52, 56, 62, 56], 71),  # E7
        (45, [52, 57, 61, 64, 61], 76),  # A
        (50, [54, 57, 62, 66, 62], 73),  # D
        (40, [47, 52, 56, 59, 56], 71),  # E
        (45, [52, 57, 61, 64, 69], 73),  # A (resolved)
    ]

    t = 0.0
    bar_idx = 0
    while t < total_duration - 1.2:
        progress = t / total_duration
        if progress < 0.66:
            bass, arp, mel = minor_prog[bar_idx % len(minor_prog)]
        else:
            bass, arp, mel = major_prog[bar_idx % len(major_prog)]

        # 6 eighth-note guitar arpeggio pattern per 3/4 bar
        eighth = beat / 2.0
        notes = [
            (0.0, bass, 2.2, 0.28, -0.15),
            (eighth * 1, arp[0], 1.5, 0.16, 0.18),
            (eighth * 2, arp[1], 1.4, 0.15, -0.10),
            (eighth * 3, arp[2], 1.4, 0.17, 0.14),
            (eighth * 4, arp[3], 1.3, 0.15, -0.12),
            (eighth * 5, arp[4], 1.2, 0.13, 0.10),
        ]
        # Expressive delicate high melody note on every second bar
        if bar_idx % 2 == 0 or progress >= 0.66:
            notes.append((beat * 1.0, mel, 1.9, 0.14, 0.22))

        for offset, midi_n, dur, amp, pan in notes:
            start_i = int((t + offset) * sr)
            if start_i >= n_total:
                continue
            tone = karplus_strong_nylon(midi_to_hz(midi_n), dur, sr=sr, amp=amp)
            end_i = min(n_total, start_i + len(tone))
            seg = tone[: end_i - start_i]
            l_gain = math.sqrt(0.5 * (1.0 - pan))
            r_gain = math.sqrt(0.5 * (1.0 + pan))
            left[start_i:end_i] += seg * l_gain
            right[start_i:end_i] += seg * r_gain

        # Warm soft cello/string pad underneath each bar
        pad_start = int(t * sr)
        pad_len = min(n_total - pad_start, int((bar + 0.4) * sr))
        if pad_len > 100:
            pt = np.arange(pad_len, dtype=np.float32) / sr
            f_bass = midi_to_hz(bass)
            f_fifth = midi_to_hz(bass + 7)
            pad = (
                0.045 * np.sin(2 * np.pi * f_bass * pt)
                + 0.022 * np.sin(2 * np.pi * f_bass * 2.0 * pt)
                + 0.024 * np.sin(2 * np.pi * f_fifth * pt)
            )
            env = np.maximum(0.0, np.sin(np.pi * np.linspace(0, 1, pad_len, dtype=np.float32))) ** 0.7
            pad *= env
            left[pad_start: pad_start + pad_len] += pad * 0.92
            right[pad_start: pad_start + pad_len] += pad * 1.05

        t += bar
        bar_idx += 1

    # Final warm resonant A-major arpeggio chord flourish near the end
    final_t = max(0.0, total_duration - 3.0)
    for k, midi_n in enumerate([45, 52, 57, 61, 64, 69]):
        s_i = int((final_t + k * 0.085) * sr)
        if s_i < n_total:
            tone = karplus_strong_nylon(midi_to_hz(midi_n), 3.1, sr=sr, amp=0.19)
            e_i = min(n_total, s_i + len(tone))
            seg = tone[: e_i - s_i]
            pan = -0.25 + 0.1 * k
            left[s_i:e_i] += seg * math.sqrt(0.5 * (1.0 - pan))
            right[s_i:e_i] += seg * math.sqrt(0.5 * (1.0 + pan))

    # Gentle stereo room reverb (multi-tap diffused echoes)
    taps = [(0.031, 0.22), (0.053, 0.17), (0.089, 0.13), (0.141, 0.09)]
    wet_l = left.copy()
    wet_r = right.copy()
    for delay_s, gain in taps:
        d = int(delay_s * sr)
        if d < n_total:
            wet_l[d:] += right[:-d] * gain
            wet_r[d:] += left[:-d] * gain

    # Warm low-pass sheen
    b, a = butter(2, 4800.0 / (sr / 2), btype="low")
    wet_l = filtfilt(b, a, wet_l).astype(np.float32)
    wet_r = filtfilt(b, a, wet_r).astype(np.float32)

    # Global fade-in (1.2s) and fade-out (2.2s)
    fi = int(1.2 * sr)
    fo = int(2.2 * sr)
    wet_l[:fi] *= np.linspace(0, 1, fi, dtype=np.float32)
    wet_r[:fi] *= np.linspace(0, 1, fi, dtype=np.float32)
    end_s = int(total_duration * sr)
    if end_s < n_total:
        wet_l[end_s:] = 0.0
        wet_r[end_s:] = 0.0
    fo_start = max(0, end_s - fo)
    ramp = np.linspace(1, 0, end_s - fo_start, dtype=np.float32)
    wet_l[fo_start:end_s] *= ramp
    wet_r[fo_start:end_s] *= ramp

    stereo = np.stack([wet_l, wet_r], axis=1)
    peak = np.max(np.abs(stereo)) + 1e-8
    stereo = stereo / peak * 0.75
    return stereo[: int(math.ceil(total_duration * sr))]


def mix_master_audio(timeline: list, total_duration: float, out_wav: Path, sr: int = 44100):
    """Mix Spanish narration with ducked warm guitar score into master stereo WAV."""
    n_samples = int(math.ceil(total_duration * sr))
    voice_track = np.zeros(n_samples, dtype=np.float32)

    for item in timeline:
        s_i = int(round(item["speech_start"] * sr))
        a = item["audio"]
        e_i = min(n_samples, s_i + len(a))
        voice_track[s_i:e_i] += a[: e_i - s_i]

    # Normalize voice cleanly to -2 dB peak
    v_peak = np.max(np.abs(voice_track)) + 1e-8
    voice_track = voice_track / v_peak * 0.82

    # Compute smooth voice activity envelope for automatic music ducking
    env_abs = np.abs(voice_track)
    win = int(0.35 * sr)
    kernel = np.ones(win, dtype=np.float32) / win
    smooth_env = np.convolve(env_abs, kernel, mode="same")
    # Duck music from 0.30 (open) down to 0.13 (during speech)
    speaking_ratio = np.clip(smooth_env / 0.035, 0.0, 1.0)
    duck_gain = 0.30 - 0.17 * speaking_ratio

    music = synthesize_music(total_duration, sr=sr)
    if len(music) < n_samples:
        pad = np.zeros((n_samples - len(music), 2), dtype=np.float32)
        music = np.vstack([music, pad])
    else:
        music = music[:n_samples]

    mixed = np.zeros((n_samples, 2), dtype=np.float32)
    mixed[:, 0] = voice_track + music[:, 0] * duck_gain
    mixed[:, 1] = voice_track + music[:, 1] * duck_gain

    # Soft limiter to prevent any digital clipping
    if not np.isfinite(mixed).all():
        raise ValueError("Non-finite values detected in mixed audio track")
    mixed = np.tanh(mixed * 0.96) * 0.95
    pcm = (mixed * 32767.0).astype(np.int16)
    wavfile.write(out_wav, sr, pcm)


# ---------------------------------------------------------------------------
# 3. Subtitle Chunking + SRT Export
# ---------------------------------------------------------------------------

def build_subtitle_cues(timeline: list, max_chars: int = 34):
    """Group word timestamps into natural, rhythmic 1-2 line vertical subtitle cards."""
    cues = []
    for item in timeline:
        words = item["words"]
        if not words:
            continue
        buf = []
        buf_len = 0
        for w in words:
            txt = w["text"].strip()
            if not txt:
                continue
            add_len = len(txt) + (1 if buf else 0)
            # Break cue on punctuation or max length
            if buf and (buf_len + add_len > max_chars or len(buf) >= 5):
                cues.append({
                    "start": buf[0]["start"],
                    "end": buf[-1]["end"] + 0.08,
                    "words": buf,
                })
                buf = []
                buf_len = 0
            buf.append(w)
            buf_len += len(txt) + (1 if len(buf) > 1 else 0)
            if txt.endswith((".", ":", "!", "?", ";")) and len(buf) >= 2:
                cues.append({
                    "start": buf[0]["start"],
                    "end": buf[-1]["end"] + 0.14,
                    "words": buf,
                })
                buf = []
                buf_len = 0
        if buf:
            cues.append({
                "start": buf[0]["start"],
                "end": buf[-1]["end"] + 0.16,
                "words": buf,
            })

    # Ensure cues never overlap each other
    for i in range(len(cues) - 1):
        if cues[i]["end"] > cues[i + 1]["start"] - 0.02:
            cues[i]["end"] = cues[i + 1]["start"] - 0.02
    return cues


def format_srt_time(seconds: float) -> str:
    ms = int(round(max(0.0, seconds) * 1000))
    h, rem = divmod(ms, 3600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def export_srt(cues: list, srt_path: Path):
    lines = []
    for idx, cue in enumerate(cues, 1):
        text = " ".join(w["text"] for w in cue["words"])
        lines.append(f"{idx}\n{format_srt_time(cue['start'])} --> {format_srt_time(cue['end'])}\n{text}\n")
    srt_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# 4. Cinematic Vertical Frame Renderer
# ---------------------------------------------------------------------------

def ease_in_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))


def prepare_scene_image(path: Path, target_w: int, target_h: int) -> Image.Image:
    """Load and resize scene image to crisp working canvas (1.25x target for smooth zoom)."""
    img = Image.open(path).convert("RGB")
    work_w = int(target_w * 1.25)
    work_h = int(target_h * 1.25)
    src_ratio = img.width / img.height
    dst_ratio = work_w / work_h
    if src_ratio > dst_ratio:
        new_h = work_h
        new_w = int(round(work_h * src_ratio))
    else:
        new_w = work_w
        new_h = int(round(work_w / src_ratio))
    img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    left = (new_w - work_w) // 2
    top = (new_h - work_h) // 2
    return img.crop((left, top, left + work_w, top + work_h))


def render_ken_burns_frame(src: Image.Image, progress: float, motion: dict, w: int, h: int) -> Image.Image:
    """Render smooth subpixel Ken Burns transform with Pillow AFFINE BICUBIC."""
    p = ease_in_out(progress)
    zoom = motion["zoom_start"] + (motion["zoom_end"] - motion["zoom_start"]) * p
    pan_x = motion["pan_x_start"] + (motion["pan_x_end"] - motion["pan_x_start"]) * p
    pan_y = motion["pan_y_start"] + (motion["pan_y_end"] - motion["pan_y_start"]) * p

    sw, sh = src.size
    # Base scale maps output (w,h) into source (sw,sh) at zoom=1.0
    scale = (sw / w) / zoom
    cx = sw * (0.5 + pan_x)
    cy = sh * (0.5 + pan_y)
    # Clamp center so crop stays safely inside source boundaries
    half_w = 0.5 * w * scale
    half_h = 0.5 * h * scale
    cx = max(half_w, min(sw - half_w, cx))
    cy = max(half_h, min(sh - half_h, cy))

    x0 = cx - half_w
    y0 = cy - half_h
    coeffs = (scale, 0.0, x0, 0.0, scale, y0)
    return src.transform((w, h), Image.Transform.AFFINE, coeffs, resample=Image.Resampling.BILINEAR)


def build_scrim_overlay(w: int, h: int) -> Image.Image:
    """Precompute cinematic top/bottom dark vignette gradient scrim as RGBA."""
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    # Top scrim for chapter badge + bottom scrim for subtitles
    top_alpha = np.clip((0.24 - y) / 0.24, 0.0, 1.0) ** 1.6 * 150.0
    bot_alpha = np.clip((y - 0.62) / 0.38, 0.0, 1.0) ** 1.5 * 195.0
    alpha = np.clip(top_alpha + bot_alpha, 0, 210).astype(np.uint8)
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, 0] = 10
    rgba[:, :, 1] = 8
    rgba[:, :, 2] = 14
    rgba[:, :, 3] = alpha
    return Image.fromarray(rgba, mode="RGBA")


def draw_centered_text(draw: ImageDraw.ImageDraw, x_center: float, y: float, text: str,
                       font: ImageFont.FreeTypeFont, fill: tuple, shadow: tuple = None):
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    x = x_center - tw / 2.0
    if shadow:
        draw.text((x + 2, y + 3), text, font=font, fill=shadow)
    draw.text((x, y), text, font=font, fill=fill)


def draw_chapter_badge(overlay: Image.Image, tag: str, heading: str, alpha_f: float,
                       font_tag, font_head, w: int):
    if alpha_f <= 0.01:
        return
    draw = ImageDraw.Draw(overlay)
    a = int(255 * alpha_f)
    gold = (245, 192, 72, a)
    cream = (255, 250, 240, a)
    bg = (14, 11, 18, int(168 * alpha_f))
    border = (245, 192, 72, int(145 * alpha_f))

    tag_bb = draw.textbbox((0, 0), tag, font=font_tag)
    head_bb = draw.textbbox((0, 0), heading, font=font_head)
    tw = max(tag_bb[2] - tag_bb[0], head_bb[2] - head_bb[0])
    pad_x = 42
    box_w = max(360, tw + pad_x * 2)
    box_h = 114
    x0 = (w - box_w) // 2
    y0 = 118
    draw.rounded_rectangle([x0, y0, x0 + box_w, y0 + box_h], radius=24, fill=bg, outline=border, width=2)
    draw_centered_text(draw, w / 2, y0 + 18, tag, font_tag, gold)
    draw_centered_text(draw, w / 2, y0 + 54, heading, font_head, cream)


def draw_opening_title(overlay: Image.Image, alpha_f: float, fonts: dict, w: int, h: int, y_ratio: float = 0.44):
    if alpha_f <= 0.01:
        return
    draw = ImageDraw.Draw(overlay)
    # Soft backdrop veil so the title pops cinematically
    veil = (10, 8, 16, int((90 if y_ratio > 0.55 else 135) * alpha_f))
    draw.rectangle([0, 0, w, h], fill=veil)

    a = int(255 * alpha_f)
    gold = (247, 196, 78, a)
    cream = (255, 252, 245, a)
    shadow = (0, 0, 0, int(190 * alpha_f))

    cy = h * y_ratio
    yr_text = "1907 — 1954"
    draw_centered_text(draw, w / 2, cy - 115, yr_text, fonts["title_year"], gold, shadow)
    draw_centered_text(draw, w / 2, cy - 40, "FRIDA KAHLO", fonts["title_main"], cream, shadow)
    line_w = int(240 * alpha_f)
    draw.line([(w / 2 - line_w, cy + 88), (w / 2 + line_w, cy + 88)], fill=gold, width=3)
    draw_centered_text(draw, w / 2, cy + 114, "VIDA Y OBRA", fonts["title_sub"], gold, shadow)


def draw_closing_quote(overlay: Image.Image, quote: str, author: str, alpha_f: float,
                       fonts: dict, w: int, h: int):
    if alpha_f <= 0.01:
        return
    draw = ImageDraw.Draw(overlay)
    veil = (10, 8, 16, int(165 * alpha_f))
    draw.rectangle([0, 0, w, h], fill=veil)

    a = int(255 * alpha_f)
    gold = (247, 196, 78, a)
    cream = (255, 252, 245, a)
    shadow = (0, 0, 0, int(185 * alpha_f))

    lines = quote.split("\n")
    cy = h * 0.45
    line_w = int(160 * alpha_f)
    draw.line([(w / 2 - line_w, cy - 82), (w / 2 + line_w, cy - 82)], fill=gold, width=3)

    for idx, line in enumerate(lines):
        draw_centered_text(draw, w / 2, cy - 42 + idx * 66, line, fonts["quote"], cream, shadow)

    draw_centered_text(draw, w / 2, cy + len(lines) * 66 + 8, author, fonts["quote_author"], gold, shadow)


def draw_subtitle_card(overlay: Image.Image, cue: dict, t: float, font, w: int):
    """Draw active TikTok/Reel-style rounded pill subtitle with active word highlight."""
    words = cue["words"]
    if not words:
        return
    draw = ImageDraw.Draw(overlay)
    max_line_w = w - 160  # generous side margins for vertical safe area

    # Wrap words into 1 or 2 balanced lines
    lines = []
    current = []
    for wd in words:
        candidate = " ".join([x["text"] for x in current] + [wd["text"]])
        bb = draw.textbbox((0, 0), candidate, font=font)
        if current and (bb[2] - bb[0]) > max_line_w:
            lines.append(current)
            current = [wd]
        else:
            current.append(wd)
    if current:
        lines.append(current)

    # Fade in/out slightly per cue
    fade_in = clamp01((t - cue["start"]) / 0.10)
    fade_out = clamp01((cue["end"] - t) / 0.10)
    alpha_f = min(fade_in, fade_out)
    if alpha_f <= 0.02:
        return

    line_h = 62
    pad_x = 34
    pad_y = 22
    line_widths = []
    for ln in lines:
        full_txt = " ".join(x["text"] for x in ln)
        bb = draw.textbbox((0, 0), full_txt, font=font)
        line_widths.append(bb[2] - bb[0])

    box_w = max(line_widths) + pad_x * 2
    box_h = len(lines) * line_h + pad_y * 2 - 8
    x0 = (w - box_w) // 2
    # Center vertically around y = 1525 (safe above TikTok/Reels bottom UI)
    y0 = int(1525 - box_h / 2)

    bg = (12, 10, 18, int(192 * alpha_f))
    border = (245, 192, 72, int(115 * alpha_f))
    draw.rounded_rectangle([x0, y0, x0 + box_w, y0 + box_h], radius=24, fill=bg, outline=border, width=2)

    space_w = draw.textbbox((0, 0), " ", font=font)[2]
    a = int(255 * alpha_f)
    col_active = (248, 200, 76, a)
    col_normal = (255, 252, 245, a)
    col_shadow = (0, 0, 0, int(165 * alpha_f))

    for li, ln in enumerate(lines):
        lw = line_widths[li]
        cur_x = (w - lw) / 2.0
        cur_y = y0 + pad_y + li * line_h
        for wi, wd in enumerate(ln):
            txt = wd["text"]
            is_active = (wd["start"] - 0.04) <= t <= (wd["end"] + 0.10)
            color = col_active if is_active else col_normal
            draw.text((cur_x + 2, cur_y + 2), txt, font=font, fill=col_shadow)
            draw.text((cur_x, cur_y), txt, font=font, fill=color)
            tw = draw.textbbox((0, 0), txt, font=font)[2]
            cur_x += tw + space_w


def draw_progress_bar(overlay: Image.Image, progress: float, w: int, h: int):
    draw = ImageDraw.Draw(overlay)
    bar_h = 6
    y0 = h - 34
    margin = 56
    full_w = w - margin * 2
    draw.rounded_rectangle([margin, y0, margin + full_w, y0 + bar_h], radius=3, fill=(255, 255, 255, 55))
    fill_w = max(6, int(full_w * clamp01(progress)))
    draw.rounded_rectangle([margin, y0, margin + fill_w, y0 + bar_h], radius=3, fill=(247, 196, 78, 225))


def _render_chunk_worker(args):
    """Render a contiguous slice of frames [start_f, end_f) to an intermediate MP4 segment."""
    chunk_idx, start_f, end_f, total_frames, total_duration, cfg, light_timeline, cues, chunk_path = args
    w = cfg["width"]
    h = cfg["height"]
    fps = cfg["fps"]
    crossfade = cfg["crossfade_sec"]

    scene_imgs = [prepare_scene_image(ROOT / item["scene"]["image"], w, h) for item in light_timeline]
    scrim = build_scrim_overlay(w, h)
    black_frame = Image.new("RGB", (w, h), (8, 6, 12))
    fonts = {
        "tag": ImageFont.truetype(FONT_SANS_BOLD, 26),
        "head": ImageFont.truetype(FONT_SERIF_BOLD, 36),
        "sub": ImageFont.truetype(FONT_SANS_BOLD, 44),
        "title_year": ImageFont.truetype(FONT_SANS_BOLD, 34),
        "title_main": ImageFont.truetype(FONT_SERIF_BOLD, 102),
        "title_sub": ImageFont.truetype(FONT_SANS_BOLD, 40),
        "quote": ImageFont.truetype(FONT_SERIF_ITALIC, 48),
        "quote_author": ImageFont.truetype(FONT_SANS_BOLD, 30),
    }

    cmd = [
        "ffmpeg", "-y", "-loglevel", "warning",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-profile:v", "high", "-level", "4.1",
        "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "fast",
        "-threads", "2",
        str(chunk_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    cue_idx = 0
    count = end_f - start_f
    for local_i, f_idx in enumerate(range(start_f, end_f)):
        t = f_idx / fps

        active = []
        for idx, item in enumerate(light_timeline):
            if item["visual_start"] <= t <= item["visual_end"]:
                active.append(idx)
        if not active:
            active = [len(light_timeline) - 1]

        if len(active) == 1:
            idx = active[0]
            item = light_timeline[idx]
            prog = (t - item["visual_start"]) / max(0.01, item["duration"])
            base = render_ken_burns_frame(scene_imgs[idx], prog, item["scene"]["motion"], w, h)
            cur_scene_idx = idx
        else:
            prev_i, next_i = active[0], active[1]
            p_item, n_item = light_timeline[prev_i], light_timeline[next_i]
            p_prog = (t - p_item["visual_start"]) / max(0.01, p_item["duration"])
            n_prog = (t - n_item["visual_start"]) / max(0.01, n_item["duration"])
            img_prev = render_ken_burns_frame(scene_imgs[prev_i], p_prog, p_item["scene"]["motion"], w, h)
            img_next = render_ken_burns_frame(scene_imgs[next_i], n_prog, n_item["scene"]["motion"], w, h)
            blend = ease_in_out((t - n_item["visual_start"]) / max(0.01, crossfade))
            base = Image.blend(img_prev, img_next, blend)
            cur_scene_idx = next_i if blend >= 0.45 else prev_i

        base.paste(scrim, (0, 0), scrim)
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))

        title_alpha = 0.0
        if t < 2.65:
            fi = clamp01((t - 0.10) / 0.40)
            fo = clamp01((2.65 - t) / 0.50)
            title_alpha = min(fi, fo)
            draw_opening_title(overlay, title_alpha, fonts, w, h)

        quote_start = total_duration - 2.90
        quote_alpha = 0.0
        if t >= quote_start:
            fi = clamp01((t - quote_start) / 0.55)
            fo = clamp01((total_duration - t) / 0.50)
            quote_alpha = min(fi, fo)
            draw_closing_quote(overlay, cfg["closing_quote"], cfg["closing_author"],
                               quote_alpha, fonts, w, h)

        if title_alpha < 0.5 and quote_alpha < 0.4:
            item = light_timeline[cur_scene_idx]
            s_in = clamp01((t - item["visual_start"] - 0.22) / 0.40)
            if cur_scene_idx == 0:
                s_in = clamp01((t - 2.45) / 0.40)
            s_out = clamp01((item["visual_end"] - t - 0.15) / 0.35)
            badge_alpha = min(s_in, s_out) * (1.0 - max(title_alpha, quote_alpha))
            draw_chapter_badge(
                overlay, item["scene"]["tag"], item["scene"]["heading"],
                badge_alpha, fonts["tag"], fonts["head"], w,
            )

        while cue_idx < len(cues) and cues[cue_idx]["end"] < t:
            cue_idx += 1
        if cue_idx < len(cues):
            cue = cues[cue_idx]
            if cue["start"] <= t <= cue["end"] and quote_alpha < 0.35:
                draw_subtitle_card(overlay, cue, t, fonts["sub"], w)

        draw_progress_bar(overlay, t / total_duration, w, h)

        base.paste(overlay, (0, 0), overlay)
        composed = base
        if t < 0.35:
            composed = Image.blend(black_frame, composed, ease_in_out(t / 0.35))
        elif t > total_duration - 0.50:
            composed = Image.blend(black_frame, composed, ease_in_out((total_duration - t) / 0.50))

        proc.stdin.write(composed.tobytes())
        if (local_i + 1) % 150 == 0 or local_i + 1 == count:
            print(f"  [worker {chunk_idx + 1}] {local_i + 1}/{count} frames", flush=True)

    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"FFmpeg worker {chunk_idx} exited with status {ret}")
    return str(chunk_path)


def render_video(cfg: dict, timeline: list, cues: list, total_duration: float,
                 audio_wav: Path, out_mp4: Path, cover_jpg: Path):
    w = cfg["width"]
    h = cfg["height"]
    fps = cfg["fps"]
    total_frames = int(math.ceil(total_duration * fps))

    # Generate high-res cover image from Scene 5 (iconic Frida portrait)
    scrim = build_scrim_overlay(w, h)
    fonts = {
        "title_year": ImageFont.truetype(FONT_SANS_BOLD, 34),
        "title_main": ImageFont.truetype(FONT_SERIF_BOLD, 102),
        "title_sub": ImageFont.truetype(FONT_SANS_BOLD, 40),
    }
    cover_src = prepare_scene_image(ROOT / timeline[4]["scene"]["image"], w, h)
    cover_frame = render_ken_burns_frame(cover_src, 0.35, timeline[4]["scene"]["motion"], w, h)
    cover_frame.paste(scrim, (0, 0), scrim)
    cover_ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw_opening_title(cover_ov, 0.96, fonts, w, h, y_ratio=0.73)
    cover_frame.paste(cover_ov, (0, 0), cover_ov)
    cover_frame.save(cover_jpg, quality=92)

    # Strip audio arrays before passing timeline to worker processes
    light_timeline = [
        {k: v for k, v in item.items() if k != "audio"}
        for item in timeline
    ]

    workers = min(os.cpu_count() or 4, 4)
    chunk_size = math.ceil(total_frames / workers)
    jobs = []
    for wi in range(workers):
        sf = wi * chunk_size
        ef = min(total_frames, sf + chunk_size)
        if sf >= ef:
            continue
        chunk_path = BUILD_DIR / f"chunk_{wi:02d}.mp4"
        jobs.append((wi, sf, ef, total_frames, total_duration, cfg, light_timeline, cues, chunk_path))

    print(f"Rendering {total_frames} frames ({total_duration:.2f}s @ {fps}fps) across {len(jobs)} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
        chunk_paths = list(pool.map(_render_chunk_worker, jobs))

    concat_list = BUILD_DIR / "chunks.txt"
    concat_list.write_text("\n".join(f"file '{p}'" for p in chunk_paths) + "\n", encoding="utf-8")

    print("Muxing video segments with master audio track...", flush=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "warning",
            "-f", "concat", "-safe", "0", "-i", str(concat_list),
            "-i", str(audio_wav),
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest", "-movflags", "+faststart",
            str(out_mp4),
        ],
        check=True,
    )


async def main():
    cfg = json.loads((ROOT / "script.json").read_text(encoding="utf-8"))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    BUILD_DIR.mkdir(parents=True, exist_ok=True)

    print("1/4 Generating Mexican Spanish neural narration (es-MX-DaliaNeural)...")
    timeline, total_duration = await generate_all_narration(cfg)
    print(f"    Total timeline duration: {total_duration:.2f}s across {len(timeline)} scenes")
    for item in timeline:
        sc = item["scene"]
        print(f"    - Scene {sc['id']} ({sc['heading']}): {item['visual_start']:.2f}s -> {item['visual_end']:.2f}s "
              f"({len(item['words'])} words)")

    print("2/4 Synthesizing warm acoustic guitar score & mixing master audio...")
    master_wav = BUILD_DIR / "master_audio.wav"
    mix_master_audio(timeline, total_duration, master_wav)

    print("3/4 Building synced Spanish subtitles (.srt)...")
    cues = build_subtitle_cues(timeline)
    srt_path = OUTPUT_DIR / "frida_kahlo_vida_y_obra.srt"
    export_srt(cues, srt_path)
    print(f"    Exported {len(cues)} subtitle cues to {srt_path.name}")

    print("4/4 Rendering 1080x1920 vertical video...")
    out_mp4 = OUTPUT_DIR / "frida_kahlo_vida_y_obra.mp4"
    cover_jpg = OUTPUT_DIR / "cover.jpg"
    render_video(cfg, timeline, cues, total_duration, master_wav, out_mp4, cover_jpg)

    size_mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"\nDone! Video saved to {out_mp4} ({size_mb:.2f} MB, {total_duration:.2f}s)")


if __name__ == "__main__":
    asyncio.run(main())
