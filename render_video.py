#!/usr/bin/env python3
"""
Studio-Grade Documentary Video Engine
-------------------------------------
- Expressive human voiceover via Google Gemini TTS (`google-genai` SDK,
  `gemini-3.8-flash-tts` with fallback to `gemini-3.8-flash-lite-tts`),
  supporting scene-level `voice_direction` and inline emotional tags
  (`[sigh]`, `[gasp]`, `[chuckle]`, `[short pause]`).
- Dynamic Visual Theme Engine (`primary_bg`, `accent_color`, `secondary_color`,
  `bg_pattern`, `transition_style`) so every documentary feels unique.
- Fast-paced micro-cuts (2.5–4.0s per visual beat) alternating between
  `full_image_zoom`, `split_screen`, `stat_counter`, and `evidence_card`
  (plus animated `chart_line` / `chart_bar` support).
- Procedural royalty-free SFX & dark ambient drone bed synthesized with
  NumPy + SciPy and mixed under the narration.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps

# MoviePy v1 / v2 compatibility
try:
    from moviepy import AudioFileClip, VideoClip

    MOVIEPY_V2 = True
except ImportError:  # pragma: no cover
    from moviepy.editor import AudioFileClip, VideoClip  # type: ignore

    MOVIEPY_V2 = False


def set_clip_audio(clip: Any, audio: Any) -> Any:
    return clip.with_audio(audio) if MOVIEPY_V2 else clip.set_audio(audio)


USER_AGENT = (
    "AICinematicVideosBot/2.0 "
    "(https://github.com/freeuse102/AI-Cinematic-Videos; documentary renderer)"
)
AUDIO_SR = 44100


# ---------------------------------------------------------------------------
# Presets & Dynamic Theme Engine
# ---------------------------------------------------------------------------
THEME_PRESETS: Dict[str, Dict[str, Any]] = {
    "slate": {
        "primary_bg": "#0C1119",
        "secondary_bg": "#182230",
        "panel_color": "#0E1520",
        "accent_color": "#E2B45A",
        "secondary_color": "#57A7A9",
        "danger_color": "#E0524B",
        "ink_color": "#F2EDE4",
        "muted_color": "#9BA5B4",
        "bg_pattern": "film_grain",
        "transition_style": "zoom_punch",
    },
    "night": {
        "primary_bg": "#070B14",
        "secondary_bg": "#121C2E",
        "panel_color": "#0A1120",
        "accent_color": "#00D4FF",
        "secondary_color": "#FF5E3A",
        "danger_color": "#FF453A",
        "ink_color": "#EEF4FA",
        "muted_color": "#8FA3BD",
        "bg_pattern": "radar_grid",
        "transition_style": "whip_pan",
    },
    "blueprint": {
        "primary_bg": "#07162B",
        "secondary_bg": "#102849",
        "panel_color": "#081C35",
        "accent_color": "#5BD2FF",
        "secondary_color": "#F6C768",
        "danger_color": "#F0645C",
        "ink_color": "#ECF4FC",
        "muted_color": "#8FB2D4",
        "bg_pattern": "blueprint_lines",
        "transition_style": "slide_cut",
    },
    "charcoal": {
        "primary_bg": "#101012",
        "secondary_bg": "#212024",
        "panel_color": "#141417",
        "accent_color": "#E2B86B",
        "secondary_color": "#7AB0C4",
        "danger_color": "#DC5A52",
        "ink_color": "#F4F1EC",
        "muted_color": "#9D9A94",
        "bg_pattern": "floating_particles",
        "transition_style": "flash",
    },
}


def hex_to_rgb(value: Any, fallback: Tuple[int, int, int]) -> Tuple[int, int, int]:
    if isinstance(value, (list, tuple)) and len(value) == 3:
        return (int(value[0]), int(value[1]), int(value[2]))
    if isinstance(value, str):
        s = value.strip().lstrip("#")
        if len(s) == 6:
            try:
                return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
            except ValueError:
                pass
    return fallback


def mix_rgb(a: Tuple[int, int, int], b: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    t = clamp(t)
    return (
        int(round(a[0] * (1.0 - t) + b[0] * t)),
        int(round(a[1] * (1.0 - t) + b[1] * t)),
        int(round(a[2] * (1.0 - t) + b[2] * t)),
    )


@dataclass
class Theme:
    primary_bg: Tuple[int, int, int]
    secondary_bg: Tuple[int, int, int]
    panel: Tuple[int, int, int]
    panel_border: Tuple[int, int, int]
    accent: Tuple[int, int, int]
    secondary: Tuple[int, int, int]
    danger: Tuple[int, int, int]
    ink: Tuple[int, int, int]
    muted: Tuple[int, int, int]
    bg_pattern: str
    transition_style: str

    def color(self, key: Optional[str]) -> Tuple[int, int, int]:
        k = (key or "accent").lower()
        if k in ("secondary", "coral", "orange", "teal"):
            return self.secondary
        if k in ("danger", "crimson", "red", "alert"):
            return self.danger
        if k in ("muted", "slate", "gray"):
            return self.muted
        if k in ("ink", "white"):
            return self.ink
        return self.accent


def resolve_theme(raw_theme: Any) -> Theme:
    base = dict(THEME_PRESETS["night"])
    if isinstance(raw_theme, str):
        base.update(THEME_PRESETS.get(raw_theme.lower(), THEME_PRESETS["night"]))
    elif isinstance(raw_theme, dict):
        preset_name = str(raw_theme.get("preset", raw_theme.get("name", ""))).lower()
        if preset_name in THEME_PRESETS:
            base.update(THEME_PRESETS[preset_name])
        base.update({k: v for k, v in raw_theme.items() if v is not None})

    primary = hex_to_rgb(base.get("primary_bg"), (7, 11, 20))
    secondary_bg = hex_to_rgb(base.get("secondary_bg"), mix_rgb(primary, (28, 52, 76), 0.55))
    panel = hex_to_rgb(base.get("panel_color"), mix_rgb(primary, (255, 255, 255), 0.04))
    accent = hex_to_rgb(base.get("accent_color"), (0, 212, 255))
    secondary = hex_to_rgb(base.get("secondary_color"), (255, 94, 58))
    danger = hex_to_rgb(base.get("danger_color"), (255, 72, 66))
    ink = hex_to_rgb(base.get("ink_color"), (240, 246, 252))
    muted = hex_to_rgb(base.get("muted_color"), (142, 166, 188))
    border = mix_rgb(panel, accent, 0.28)
    pattern = str(base.get("bg_pattern", "radar_grid")).lower()
    if pattern not in ("radar_grid", "film_grain", "floating_particles", "blueprint_lines"):
        pattern = "radar_grid"
    transition = str(base.get("transition_style", "whip_pan")).lower()
    if transition not in ("whip_pan", "zoom_punch", "slide_cut", "flash"):
        transition = "whip_pan"
    return Theme(
        primary_bg=primary,
        secondary_bg=secondary_bg,
        panel=panel,
        panel_border=border,
        accent=accent,
        secondary=secondary,
        danger=danger,
        ink=ink,
        muted=muted,
        bg_pattern=pattern,
        transition_style=transition,
    )


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass
class CaptionChunk:
    text: str
    words: List[Tuple[str, float, float]]  # (word, start, end) relative to scene audio
    start: float
    end: float


@dataclass
class PreparedBeat:
    index: int
    data: Dict[str, Any]
    layout: str
    start_time: float      # global timeline start
    duration: float
    local_in_scene: float  # offset within parent scene
    base_image: Optional[Image.Image]
    image_failed: bool
    transition_in: str
    is_scene_start: bool


@dataclass
class PreparedScene:
    index: int
    data: Dict[str, Any]
    audio_path: Path
    audio_duration: float
    lead_in: float
    lead_out: float
    start_time: float
    duration: float
    captions: List[CaptionChunk]
    beats: List[PreparedBeat] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Easing & math helpers
# ---------------------------------------------------------------------------
def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else (hi if x > hi else x)


def ease_out_cubic(t: float) -> float:
    t = clamp(t)
    return 1.0 - (1.0 - t) ** 3


def ease_in_out_cubic(t: float) -> float:
    t = clamp(t)
    return 4.0 * t * t * t if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


def ease_out_back(t: float) -> float:
    t = clamp(t)
    c1 = 1.70158
    c3 = c1 + 1.0
    return 1.0 + c3 * (t - 1.0) ** 3 + c1 * (t - 1.0) ** 2


def rgba(rgb: Tuple[int, int, int], alpha: float) -> Tuple[int, int, int, int]:
    return (rgb[0], rgb[1], rgb[2], int(round(clamp(alpha) * 255)))


def format_number_like(template: str, frac: float) -> str:
    m = re.match(r"^(\s*[^\d\-−]*)([−\-]?\d[\d,]*(?:\.\d+)?)(.*)$", template)
    if not m:
        return template
    prefix, num_str, suffix = m.groups()
    negative = num_str.startswith(("−", "-"))
    clean = num_str.lstrip("−-").replace(",", "")
    try:
        target = float(clean)
    except ValueError:
        return template
    current = target * clamp(frac)
    if "." in clean:
        decimals = len(clean.split(".")[1])
        formatted = f"{current:,.{decimals}f}"
    else:
        formatted = f"{int(round(current)):,}"
    if negative and current > 0:
        formatted = f"-{formatted}"
    return f"{prefix}{formatted}{suffix}"


# ---------------------------------------------------------------------------
# Text & Emotional Cue Helpers (Gemini 3.8 TTS uses <tag> inline)
# ---------------------------------------------------------------------------
CUE_PATTERN = re.compile(r"\[([A-Za-z][A-Za-z\s\-]{1,24})\]|<([A-Za-z][A-Za-z\s\-]{1,24})>")


def normalize_for_gemini_tts(text: str) -> str:
    """Convert [sigh] / [gasp] / [short pause] cues to Gemini 3.8 angle-bracket tags."""
    def _repl(m: re.Match[str]) -> str:
        tag = (m.group(1) or m.group(2)).strip().lower()
        return f"<{tag}>"
    return re.sub(r"\s+", " ", CUE_PATTERN.sub(_repl, text)).strip()


def strip_emotional_cues(text: str) -> str:
    """Remove [sigh] / <short pause> cues so burned-in captions stay clean."""
    cleaned = CUE_PATTERN.sub(" ", text)
    cleaned = re.sub(r"\s+([,.!?;:])", r"\1", cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


# ---------------------------------------------------------------------------
# Fonts
# ---------------------------------------------------------------------------
_FONT_CACHE: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}

FONT_CANDIDATES = {
    "serif_bold": [
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSerifBold.ttf",
        "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
        "C:/Windows/Fonts/georgiab.ttf",
    ],
    "sans_bold": [
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ],
    "sans": [
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ],
    "mono_bold": [
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeMonoBold.ttf",
        "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
        "C:/Windows/Fonts/courbd.ttf",
    ],
}


def get_font(style: str, size: int) -> ImageFont.FreeTypeFont:
    size = max(10, int(round(size)))
    key = (style, size)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    for path in FONT_CANDIDATES.get(style, FONT_CANDIDATES["sans"]):
        if os.path.exists(path):
            font = ImageFont.truetype(path, size=size)
            _FONT_CACHE[key] = font
            return font
    try:
        font = ImageFont.load_default(size=size)
    except TypeError:
        font = ImageFont.load_default()
    _FONT_CACHE[key] = font
    return font


def text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont) -> Tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    max_width: int,
) -> List[str]:
    words = text.split()
    if not words:
        return []
    lines: List[str] = []
    current = words[0]
    for word in words[1:]:
        trial = f"{current} {word}"
        if text_size(draw, trial, font)[0] <= max_width:
            current = trial
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


# ---------------------------------------------------------------------------
# Expressive Voiceover via Google Gemini TTS (`google-genai` SDK)
# ---------------------------------------------------------------------------
GEMINI_TTS_MODELS = [
    "gemini-3.8-flash-tts",
    "gemini-3.8-flash-lite-tts",
]

DEFAULT_NARRATOR_VOICE = "Charon"
LOCKED_PERSONA_PROMPT = (
    "Same consistent deep, resonant male Indian documentary narrator speaking "
    "natural Hinglish with subtle emotional inflection—never change speaker "
    "identity, age, accent, or core vocal timbre"
)


def _save_gemini_audio_bytes(raw_bytes: bytes, mime_type: str, out_wav: Path) -> None:
    """Save Gemini output audio (RIFF WAV or raw PCM L16) as a valid WAV file."""
    if raw_bytes[:4] == b"RIFF":
        out_wav.write_bytes(raw_bytes)
        return
    # Handle raw PCM (e.g., audio/l16;rate=24000)
    rate_match = re.search(r"rate=(\d+)", mime_type or "")
    sr = int(rate_match.group(1)) if rate_match else 24000
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(raw_bytes)


def _extract_retry_seconds(err_text: str, attempt: int) -> float:
    m = re.search(r"retry\s*(?:in|after|delay)?\s*[:=]?\s*(\d+(?:\.\d+)?)\s*s", err_text, re.I)
    if m:
        return clamp(float(m.group(1)) + 1.5, 4.0, 65.0)
    return min(45.0, 5.0 * (2 ** (attempt - 1)))


def build_locked_style_prompt(
    voice: str,
    default_voice: str,
    voice_direction: str,
    persona_prompt: str,
) -> str:
    """Keep narrator timbre locked across scenes while permitting gentle tone/pacing shifts."""
    tone = voice_direction.strip()
    if voice == default_voice:
        if tone:
            return f"{persona_prompt}. Gentle pacing and tone for this segment: {tone}."
        return f"{persona_prompt}."
    # Explicit alternate character voice (e.g., Kore / Puck quote)
    return tone or "natural, expressive dramatic quote"


def synthesize_gemini_tts(
    spoken_text: str,
    voice: str,
    style_prompt: str,
    primary_model: str,
    out_wav: Path,
    api_key: str,
    api_sleep_s: float = 2.8,
) -> None:
    from google import genai

    client = genai.Client(
        api_key=api_key,
        http_options={"api_version": "v1beta", "timeout": 120_000},
    )

    tts_text = normalize_for_gemini_tts(spoken_text)
    content_item: Dict[str, Any] = {"type": "text", "text": tts_text}
    if style_prompt.strip():
        content_item["annotations"] = [
            {
                "type": "speech_metadata",
                "style": style_prompt.strip(),
            }
        ]

    models_to_try = [primary_model] + [m for m in GEMINI_TTS_MODELS if m != primary_model]
    last_err: Optional[Exception] = None

    for model_name in models_to_try:
        for attempt in range(1, 5):
            try:
                interaction = client.interactions.create(
                    model=model_name,
                    input=[{"type": "user_input", "content": [content_item]}],
                    response_format={"type": "audio"},
                    generation_config={"speech_config": [{"voice": voice}]},
                )
                audio_obj = getattr(interaction, "output_audio", None)
                if audio_obj is None or not getattr(audio_obj, "data", None):
                    raise RuntimeError(f"Model {model_name} returned no audio payload")
                raw_data = audio_obj.data
                raw_bytes = raw_data if isinstance(raw_data, (bytes, bytearray)) else base64.b64decode(raw_data)
                mime_type = str(getattr(audio_obj, "mime_type", "audio/wav") or "audio/wav")
                _save_gemini_audio_bytes(bytes(raw_bytes), mime_type, out_wav)
                if model_name != primary_model:
                    print(f"  [TTS] Fallback model succeeded: {model_name}")
                # Respect free-tier rate limits with gentle inter-scene spacing
                if api_sleep_s > 0:
                    time.sleep(api_sleep_s)
                return
            except Exception as exc:
                last_err = exc
                err_str = str(exc)
                # Don't retry 404/invalid model names repeatedly — jump to fallback model
                if "not found" in err_str.lower() or "404" in err_str:
                    print(f"  [TTS] Model {model_name} unavailable ({err_str[:120]}); trying next model...")
                    break
                wait_s = _extract_retry_seconds(err_str, attempt)
                print(
                    f"  [TTS] {model_name} attempt {attempt}/4 failed "
                    f"({type(exc).__name__}: {err_str[:140]}); waiting {wait_s:.1f}s..."
                )
                time.sleep(wait_s)

    raise RuntimeError(f"Gemini TTS failed across all models {models_to_try}: {last_err}")


def probe_audio_duration(audio_path: Path) -> float:
    try:
        res = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(audio_path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        return max(0.3, float(res.stdout.strip()))
    except Exception:
        with wave.open(str(audio_path), "rb") as wf:
            return max(0.3, wf.getnframes() / float(wf.getframerate()))


def generate_mock_wav(spoken_text: str, out_wav: Path) -> float:
    """Offline test helper when GEMINI_API_KEY is absent locally."""
    words = max(4, len(strip_emotional_cues(spoken_text).split()))
    dur = max(5.5, words / 2.6)
    n = int(dur * 24000)
    t = np.linspace(0, dur, n, endpoint=False, dtype=np.float32)
    # Very quiet gentle tone so audio pipeline is verified end-to-end
    sig = 0.015 * np.sin(2.0 * np.pi * 220.0 * t) * np.clip(np.sin(2.0 * np.pi * 0.5 * t) + 0.5, 0.0, 1.0)
    pcm = np.clip(sig * 32767.0, -32767, 32767).astype(np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(pcm.tobytes())
    return dur


def generate_scene_audio(
    spoken_text: str,
    voice: str,
    style_prompt: str,
    model_name: str,
    cache_dir: Path,
    no_cache: bool,
    mock_audio: bool,
) -> Tuple[Path, float]:
    key_src = f"{model_name}|{voice}|{style_prompt}|{spoken_text}|mock={mock_audio}".encode("utf-8")
    digest = hashlib.sha256(key_src).hexdigest()[:16]
    wav_path = cache_dir / f"gemini_tts_{digest}.wav"

    if not no_cache and wav_path.exists() and wav_path.stat().st_size > 1000:
        return wav_path, probe_audio_duration(wav_path)

    if mock_audio:
        dur = generate_mock_wav(spoken_text, wav_path)
        return wav_path, dur

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY environment variable is required for Gemini TTS "
            "(pass --mock-audio only for local offline visual tests)."
        )

    synthesize_gemini_tts(
        spoken_text=spoken_text,
        voice=voice,
        style_prompt=style_prompt,
        primary_model=model_name,
        out_wav=wav_path,
        api_key=api_key,
    )
    return wav_path, probe_audio_duration(wav_path)


def build_caption_chunks(
    narration: str,
    duration: float,
    max_chars: int = 58,
    max_words: int = 10,
) -> List[CaptionChunk]:
    clean_text = strip_emotional_cues(narration)
    tokens = clean_text.split()
    if not tokens:
        return []

    weights = []
    for tok in tokens:
        w = max(2.0, float(len(re.sub(r"[^A-Za-z0-9]", "", tok))))
        if tok.endswith((".", "!", "?", "—")):
            w += 4.5
        elif tok.endswith((",", ";", ":")):
            w += 2.2
        weights.append(w)

    total_w = sum(weights)
    timed_words: List[Tuple[str, float, float]] = []
    t = 0.0
    for tok, w in zip(tokens, weights):
        seg = (w / total_w) * duration
        timed_words.append((tok, t, t + seg))
        t += seg

    chunks: List[CaptionChunk] = []
    buf: List[Tuple[str, float, float]] = []
    char_len = 0
    for item in timed_words:
        tok = item[0]
        projected = char_len + (1 if buf else 0) + len(tok)
        sent_end = bool(buf) and buf[-1][0].endswith((".", "!", "?"))
        if buf and (projected > max_chars or len(buf) >= max_words or sent_end):
            chunks.append(
                CaptionChunk(
                    text=" ".join(x[0] for x in buf),
                    words=buf,
                    start=buf[0][1],
                    end=buf[-1][2],
                )
            )
            buf = [item]
            char_len = len(tok)
        else:
            buf.append(item)
            char_len = projected
    if buf:
        chunks.append(
            CaptionChunk(
                text=" ".join(x[0] for x in buf),
                words=buf,
                start=buf[0][1],
                end=max(buf[-1][2], duration),
            )
        )
    for i in range(len(chunks) - 1):
        chunks[i].end = chunks[i + 1].start
    return chunks


# ---------------------------------------------------------------------------
# Procedural Royalty-Free SFX & Dark Cinematic Ambient Drone (NumPy + SciPy)
# ---------------------------------------------------------------------------
def load_audio_mono_44k(path: Path) -> np.ndarray:
    """Decode any WAV/MP3 cleanly to float32 mono array at 44.1 kHz via FFmpeg."""
    res = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-ac",
            "1",
            "-ar",
            str(AUDIO_SR),
            "-f",
            "f32le",
            "-",
        ],
        capture_output=True,
        check=True,
    )
    arr = np.frombuffer(res.stdout, dtype=np.float32)
    return arr.copy()


SFX_DIR = Path(__file__).resolve().parent / "assets" / "sfx"


def _load_sfx_asset(filename: str) -> np.ndarray:
    path = SFX_DIR / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Missing real cinematic SFX asset: {path}. "
            "Expected whoosh.wav, boom.wav, tick.wav, and ambient_bed.wav inside assets/sfx/."
        )
    return load_audio_mono_44k(path)


def _loop_with_crossfade(arr: np.ndarray, target_len: int, fade_s: float = 2.4) -> np.ndarray:
    """Seamlessly loop ambient background music using equal-power crossfades."""
    if len(arr) >= target_len:
        return arr[:target_len].copy()
    fade = min(int(fade_s * AUDIO_SR), max(1, len(arr) // 5))
    out = np.zeros(target_len + len(arr), dtype=np.float32)
    step = max(1, len(arr) - fade)
    t_fade = np.linspace(0.0, np.pi / 2.0, fade, dtype=np.float32)
    fin = np.sin(t_fade)
    fout = np.cos(t_fade)

    pos = 0
    first = True
    while pos < target_len:
        chunk = arr.copy()
        if not first:
            chunk[:fade] *= fin
            out[pos : pos + fade] *= fout
        out[pos : pos + len(chunk)] += chunk
        pos += step
        first = False
    return out[:target_len]


def _apply_fade(arr: np.ndarray, fade_in_s: float, fade_out_s: float) -> np.ndarray:
    out = arr.copy()
    n = len(out)
    fi = min(n // 2, int(fade_in_s * AUDIO_SR))
    fo = min(n // 2, int(fade_out_s * AUDIO_SR))
    if fi > 1:
        out[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    if fo > 1:
        out[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
    return out


def _normalize_rms(arr: np.ndarray, target_rms: float, max_peak: float = 0.88) -> np.ndarray:
    rms = float(np.sqrt(np.mean(arr ** 2)))
    if rms < 1e-5:
        return arr
    scaled = arr * (target_rms / rms)
    peak = float(np.max(np.abs(scaled)))
    if peak > max_peak:
        scaled *= max_peak / peak
    return scaled.astype(np.float32)


def build_mixed_master_audio(
    scenes: List[PreparedScene],
    total_duration: float,
    out_wav: Path,
    bed_volume: float = 0.11,
) -> Path:
    """Mix voiceover with real CC0 cinematic SFX & warm dark documentary music bed."""
    n_total = int(math.ceil(total_duration * AUDIO_SR)) + AUDIO_SR // 4
    exact_len = int(math.ceil(total_duration * AUDIO_SR))

    ambient_raw = _load_sfx_asset("ambient_bed.wav")
    sfx_whoosh = _normalize_rms(_load_sfx_asset("whoosh.wav"), target_rms=0.09, max_peak=0.38)
    sfx_boom = _normalize_rms(_load_sfx_asset("boom.wav"), target_rms=0.14, max_peak=0.52)
    sfx_tick = _normalize_rms(_load_sfx_asset("tick.wav"), target_rms=0.09, max_peak=0.30)

    # Loop ambient bed seamlessly at warm low level (10–12% under narration)
    ambient_bed = _loop_with_crossfade(ambient_raw, n_total, fade_s=2.4)
    ambient_bed = _normalize_rms(ambient_bed, target_rms=0.18, max_peak=0.75)
    ambient_bed = _apply_fade(ambient_bed, fade_in_s=1.4, fade_out_s=2.6)
    mix = ambient_bed * clamp(bed_volume, 0.04, 0.25)

    def _add(start_s: float, clip_arr: np.ndarray, gain: float = 1.0) -> None:
        i0 = max(0, int(start_s * AUDIO_SR))
        if i0 >= n_total:
            return
        i1 = min(n_total, i0 + len(clip_arr))
        mix[i0:i1] += clip_arr[: i1 - i0] * gain

    # Subtle cinematic opening sub-bass impact
    _add(0.05, sfx_boom, 0.72)

    for sc in scenes:
        vo = load_audio_mono_44k(sc.audio_path)
        vo = _normalize_rms(vo, target_rms=0.18, max_peak=0.88)
        vo = _apply_fade(vo, fade_in_s=0.025, fade_out_s=0.06)
        _add(sc.start_time + sc.lead_in, vo, 1.0)

        for b in sc.beats:
            if b.is_scene_start and sc.index > 0:
                _add(max(0.0, b.start_time - 0.16), sfx_whoosh, 0.70)
            elif not b.is_scene_start:
                # Subtle soft air sweep on rapid micro-cuts
                _add(max(0.0, b.start_time - 0.12), sfx_whoosh, 0.34)

            if b.layout == "stat_counter":
                _add(b.start_time + 0.08, sfx_tick, 0.65)
                if b.data.get("boom"):
                    _add(b.start_time, sfx_boom, 0.58)
            elif b.layout == "evidence_card":
                _add(b.start_time + 0.28, sfx_tick, 0.48)
            elif b.data.get("boom") and not (b.is_scene_start and sc.index == 0):
                _add(b.start_time, sfx_boom, 0.62)

    # Soft safety limiter before FFmpeg broadcast loudnorm mastering pass
    mix = np.tanh(mix * 1.02) * 0.94
    mix = mix[:exact_len]
    tmp_wav = out_wav.with_name(out_wav.stem + "_pre.wav")
    pcm = np.clip(mix * 32767.0, -32767, 32767).astype(np.int16)
    stereo = np.column_stack((pcm, pcm)).ravel()
    with wave.open(str(tmp_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(AUDIO_SR)
        wf.writeframes(stereo.tobytes())

    # Broadcast LUFS normalization (-16 LUFS, true peak -1.5 dBTP) for clean mobile/headphone playback
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(tmp_wav),
                "-af",
                "loudnorm=I=-16:TP=-1.5:LRA=11",
                "-ar",
                str(AUDIO_SR),
                "-ac",
                "2",
                "-sample_fmt",
                "s16",
                str(out_wav),
            ],
            check=True,
        )
        tmp_wav.unlink(missing_ok=True)
    except Exception:
        tmp_wav.replace(out_wav)
    return out_wav


# ---------------------------------------------------------------------------
# Image downloading, portrait dossier framing, and dynamic pattern backdrops
# ---------------------------------------------------------------------------
def download_image(url: str, cache_dir: Path, no_cache: bool = False) -> Optional[Image.Image]:
    if not url:
        return None
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
    if not no_cache:
        existing = list(cache_dir.glob(f"img_{digest}.*"))
        if existing and existing[0].stat().st_size > 1000:
            try:
                return ImageOps.exif_transpose(Image.open(existing[0])).convert("RGB")
            except Exception:
                pass
    last_err: Optional[Exception] = None
    for attempt in range(1, 3):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": USER_AGENT, "Accept": "image/*,*/*;q=0.8"},
            )
            with urllib.request.urlopen(req, timeout=25) as resp:
                raw = resp.read()
            if len(raw) < 500:
                raise ValueError(f"Tiny image payload ({len(raw)} bytes)")
            img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
            img.save(cache_dir / f"img_{digest}.jpg", format="JPEG", quality=92)
            return img
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            last_err = exc
            if attempt < 2:
                time.sleep(1.5)
    print(f"  [IMG] Fallback backdrop activated for {url}: {last_err}")
    return None


def grade_image_for_canvas(img: Image.Image, target_w: int, target_h: int, dim: bool = False) -> Image.Image:
    canvas_w = int(target_w * 1.32)
    canvas_h = int(target_h * 1.32)
    src_ar = img.width / max(1, img.height)

    if not dim and src_ar < 0.88:
        bg_scale = max(canvas_w / img.width, canvas_h / img.height)
        bg = img.resize((int(img.width * bg_scale) + 2, int(img.height * bg_scale) + 2), Image.Resampling.LANCZOS)
        left, top = (bg.width - canvas_w) // 2, (bg.height - canvas_h) // 2
        bg = bg.crop((left, top, left + canvas_w, top + canvas_h))
        bg = ImageEnhance.Brightness(ImageEnhance.Color(bg).enhance(0.28)).enhance(0.30)
        bg = bg.filter(ImageFilter.GaussianBlur(radius=max(12, target_w // 65)))

        fg_scale = min((canvas_w * 0.44) / img.width, (canvas_h * 0.80) / img.height)
        fg_w, fg_h = max(1, int(img.width * fg_scale)), max(1, int(img.height * fg_scale))
        fg = ImageEnhance.Contrast(ImageEnhance.Color(img.resize((fg_w, fg_h), Image.Resampling.LANCZOS)).enhance(0.68)).enhance(1.12)
        px = int(canvas_w * 0.50) - fg_w // 2
        py = int(canvas_h * 0.47) - fg_h // 2
        border = max(5, target_w // 200)
        dr = ImageDraw.Draw(bg, "RGBA")
        dr.rectangle([px - border + 8, py - border + 10, px + fg_w + border + 8, py + fg_h + border + 10], fill=(0, 0, 0, 150))
        dr.rectangle([px - border, py - border, px + fg_w + border, py + fg_h + border], fill=(228, 232, 236, 230))
        bg.paste(fg, (px, py))
        return bg

    scale = max(canvas_w / img.width, canvas_h / img.height)
    new_w = max(target_w, int(img.width * scale))
    new_h = max(target_h, int(img.height * scale))
    max_w = int(target_w * 1.65)
    if new_w > max_w and src_ar <= 2.4:
        r = max_w / new_w
        new_w, new_h = max(target_w, int(new_w * r)), max(target_h, int(new_h * r))

    graded = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    graded = ImageEnhance.Color(graded).enhance(0.72 if not dim else 0.25)
    graded = ImageEnhance.Contrast(graded).enhance(1.12)
    graded = ImageEnhance.Brightness(graded).enhance(0.86 if not dim else 0.28)
    if dim:
        graded = graded.filter(ImageFilter.GaussianBlur(radius=max(6, target_w // 170)))
    return graded


def make_theme_backdrop(width: int, height: int, theme: Theme) -> np.ndarray:
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    p0 = np.array(theme.primary_bg, dtype=np.float32)
    p1 = np.array(theme.secondary_bg, dtype=np.float32)
    acc = np.array(theme.accent, dtype=np.float32)
    sec = np.array(theme.secondary, dtype=np.float32)

    img = p0[None, None, :] * (1.0 - y[:, :, None]) + p1[None, None, :] * y[:, :, None]
    glow1 = np.exp(-(((x - 0.30) * 1.1) ** 2 + ((y - 0.35) * 1.3) ** 2) * 3.8)[:, :, None] * 0.13
    glow2 = np.exp(-(((x - 0.78) * 1.2) ** 2 + ((y - 0.72) * 1.3) ** 2) * 4.2)[:, :, None] * 0.08
    img = img + acc[None, None, :] * glow1 + sec[None, None, :] * glow2

    vdist = ((x - 0.5) * 1.4) ** 2 + ((y - 0.5) * 1.4) ** 2
    img = img * np.clip(1.0 - vdist * 0.45, 0.42, 1.0)[:, :, None]
    return np.clip(img, 0, 255).astype(np.uint8)


def make_vignette_mask(width: int, height: int) -> np.ndarray:
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    vdist = ((x - 0.5) * 1.38) ** 2 + ((y - 0.48) * 1.38) ** 2
    vig = np.clip(1.0 - vdist * 0.55, 0.32, 1.0)
    scrim_bot = np.clip((0.92 - y) / 0.28, 0.28, 1.0)
    scrim_top = np.clip((y + 0.06) / 0.18, 0.55, 1.0)
    return np.minimum(np.minimum(vig, scrim_bot), scrim_top)[:, :, None].astype(np.float32)


def draw_bg_pattern(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    global_t: float,
    theme: Theme,
    intensity: float = 1.0,
) -> None:
    s = w / 1280.0
    pat = theme.bg_pattern
    a = clamp(intensity)

    if pat == "radar_grid":
        cx, cy = int(w * 0.52), int(h * 0.48)
        for mult in (0.14, 0.26, 0.39, 0.53):
            r = int(w * mult)
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=rgba(theme.accent, 0.11 * a), width=1)
        draw.line([(0, cy), (w, cy)], fill=rgba(theme.accent, 0.08 * a), width=1)
        draw.line([(cx, 0), (cx, h)], fill=rgba(theme.accent, 0.08 * a), width=1)
        # Sweeping sonar line
        ang = (global_t * 0.85) % (2.0 * math.pi)
        rx = cx + int(math.cos(ang) * w * 0.6)
        ry = cy + int(math.sin(ang) * w * 0.6)
        draw.line([(cx, cy), (rx, ry)], fill=rgba(theme.accent, 0.24 * a), width=max(1, int(2 * s)))
        # Faint trail cone
        for k in range(1, 5):
            ka = ang - k * 0.06
            tx = cx + int(math.cos(ka) * w * 0.6)
            ty = cy + int(math.sin(ka) * w * 0.6)
            draw.line([(cx, cy), (tx, ty)], fill=rgba(theme.accent, (0.14 - k * 0.025) * a), width=max(1, int(2 * s)))

    elif pat == "blueprint_lines":
        step = max(36, int(56 * s))
        for gx in range(0, w, step):
            draw.line([(gx, 0), (gx, h)], fill=rgba(theme.accent, 0.09 * a), width=1)
        for gy in range(0, h, step):
            draw.line([(0, gy), (w, gy)], fill=rgba(theme.accent, 0.09 * a), width=1)
        # Subtle moving scan bar
        sy = int((global_t * 55) % (h + 120)) - 60
        draw.line([(0, sy), (w, sy)], fill=rgba(theme.accent, 0.18 * a), width=max(1, int(2 * s)))

    elif pat == "floating_particles":
        for i in range(28):
            px = int(((i * 97.3 + global_t * (12 + (i % 7) * 5)) % (w + 40)) - 20)
            py = int(((i * 61.7 - global_t * (10 + (i % 5) * 4)) % (h + 40)) - 20)
            pr = max(1, int((1.5 + (i % 4) * 0.9) * s))
            col = theme.accent if i % 3 != 0 else theme.secondary
            tw = 0.22 + 0.18 * math.sin(global_t * 2.1 + i)
            draw.ellipse([px - pr, py - pr, px + pr, py + pr], fill=rgba(col, tw * a))

    else:  # film_grain
        rng = np.random.default_rng(int(global_t * 12))
        for _ in range(42):
            gx = int(rng.integers(0, w))
            gy = int(rng.integers(0, h))
            gl = int(rng.integers(1, max(2, int(3 * s))))
            draw.rectangle([gx, gy, gx + gl, gy + gl], fill=rgba(theme.ink, 0.08 * a))


# ---------------------------------------------------------------------------
# Fast Ken Burns Camera Crop
# ---------------------------------------------------------------------------
def apply_camera_motion(
    img: Image.Image,
    out_w: int,
    out_h: int,
    progress: float,
    movement: str = "punch_in",
    start_zoom: float = 1.02,
    end_zoom: float = 1.18,
) -> Image.Image:
    p = ease_in_out_cubic(progress)
    mv = movement.lower()
    if mv in ("zoom_out", "punch_out") and start_zoom < end_zoom:
        start_zoom, end_zoom = end_zoom, start_zoom
    zoom = max(1.0, start_zoom + (end_zoom - start_zoom) * p)

    src_w, src_h = img.size
    target_ar = out_w / out_h
    if src_w / src_h >= target_ar:
        base_h, base_w = float(src_h), float(src_h) * target_ar
    else:
        base_w, base_h = float(src_w), float(src_w) / target_ar
    crop_w, crop_h = base_w / zoom, base_h / zoom
    max_dx, max_dy = max(0.0, src_w - crop_w), max(0.0, src_h - crop_h)

    cx, cy = 0.5, 0.48
    if mv == "pan_right":
        cx = 0.14 + 0.72 * p
    elif mv == "pan_left":
        cx = 0.86 - 0.72 * p
    elif mv == "pan_up":
        cy = 0.82 - 0.62 * p
    elif mv == "pan_down":
        cy = 0.18 + 0.62 * p
    elif mv == "drift_in":
        cx, cy = 0.36 + 0.28 * p, 0.40 + 0.16 * p

    x0, y0 = max_dx * clamp(cx), max_dy * clamp(cy)
    return img.resize((out_w, out_h), Image.Resampling.BILINEAR, box=(x0, y0, x0 + crop_w, y0 + crop_h))


# ---------------------------------------------------------------------------
# Beat Layout Renderers (4 Fast-Paced Alternating Layouts + Charts)
# ---------------------------------------------------------------------------
def draw_top_chrome(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    scene: PreparedScene,
    global_progress: float,
    theme: Theme,
) -> None:
    s = w / 1280.0
    pad_x = int(38 * s)
    top_y = int(24 * s)

    # Progress bar along top edge
    bar_h = max(4, int(5 * s))
    draw.rectangle([0, 0, w, bar_h], fill=rgba(theme.panel, 0.85))
    draw.rectangle([0, 0, int(w * clamp(global_progress)), bar_h], fill=rgba(theme.accent, 0.98))

    chapter = str(scene.data.get("chapter", "")).upper()
    if chapter:
        fc = get_font("mono_bold", int(15 * s))
        tw, th = text_size(draw, chapter, fc)
        dot_r = int(4 * s)
        pw = tw + int(42 * s)
        ph = th + int(16 * s)
        draw.rounded_rectangle(
            [pad_x, top_y, pad_x + pw, top_y + ph],
            radius=int(4 * s),
            fill=rgba(theme.panel, 0.88),
            outline=rgba(theme.accent, 0.68),
            width=max(1, int(1.5 * s)),
        )
        draw.ellipse(
            [pad_x + int(12 * s), top_y + ph // 2 - dot_r, pad_x + int(12 * s) + dot_r * 2, top_y + ph // 2 + dot_r],
            fill=rgba(theme.secondary, 1.0),
        )
        draw.text((pad_x + int(28 * s), top_y + int(7 * s)), chapter, font=fc, fill=rgba(theme.ink, 0.98))

    badge = str(scene.data.get("badge", "")).upper()
    if badge:
        fb = get_font("mono_bold", int(13 * s))
        bw, bh = text_size(draw, badge, fb)
        bx = w - pad_x - bw - int(22 * s)
        draw.rounded_rectangle(
            [bx, top_y + int(2 * s), w - pad_x, top_y + bh + int(16 * s)],
            radius=int(4 * s),
            fill=rgba(theme.panel, 0.90),
            outline=rgba(theme.panel_border, 0.82),
            width=1,
        )
        draw.text((bx + int(11 * s), top_y + int(8 * s)), badge, font=fb, fill=rgba(theme.accent, 0.96))


def draw_captions(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    scene: PreparedScene,
    audio_t: float,
    theme: Theme,
) -> None:
    if audio_t < -0.05 or audio_t > scene.audio_duration + 0.35:
        return
    active = None
    for ch in scene.captions:
        if ch.start - 0.05 <= audio_t <= ch.end + 0.12:
            active = ch
            break
    if not active:
        return

    s = w / 1280.0
    font = get_font("sans_bold", int(24 * s))
    lines = wrap_text(draw, active.text, font, int(w * 0.82))
    if not lines:
        return
    widths = [text_size(draw, ln, font)[0] for ln in lines]
    line_h = int(32 * s)
    box_pad_x, box_pad_y = int(24 * s), int(11 * s)
    total_h = len(lines) * line_h
    cx = w // 2
    by1 = h - int(36 * s)
    by0 = by1 - total_h - box_pad_y * 2
    bx0 = cx - max(widths) // 2 - box_pad_x
    bx1 = cx + max(widths) // 2 + box_pad_x

    draw.rounded_rectangle(
        [bx0, by0, bx1, by1],
        radius=int(8 * s),
        fill=rgba(theme.primary_bg, 0.84),
        outline=rgba(theme.accent, 0.30),
        width=1,
    )

    wi = 0
    space_w = text_size(draw, " ", font)[0]
    for li, ln in enumerate(lines):
        cur_x = cx - widths[li] // 2
        cur_y = by0 + box_pad_y + li * line_h
        for tok in ln.split():
            is_hi = False
            if wi < len(active.words):
                _, ws, we = active.words[wi]
                is_hi = ws - 0.04 <= audio_t <= we + 0.08
            col = theme.accent if is_hi else theme.ink
            draw.text((cur_x + 1, cur_y + 1), tok, font=font, fill=rgba((0, 0, 0), 0.78))
            draw.text((cur_x, cur_y), tok, font=font, fill=rgba(col, 1.0))
            cur_x += text_size(draw, tok, font)[0] + space_w
            wi += 1


def draw_beat_full_image_zoom(
    base_frame: Image.Image,
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    beat: PreparedBeat,
    bt: float,
    theme: Theme,
) -> None:
    s = w / 1280.0
    p = ease_out_cubic(bt / 0.38)
    accent = theme.color(beat.data.get("accent"))

    # Crisp tactical corner reticles
    m, bl = int(38 * s), int(22 * s)
    c = rgba(accent, 0.65 * p)
    for (x, y, sx, sy) in [
        (m, int(86 * s), 1, 1),
        (w - m, int(86 * s), -1, 1),
        (m, h - int(118 * s), 1, -1),
        (w - m, h - int(118 * s), -1, -1),
    ]:
        draw.line([(x, y), (x + sx * bl, y)], fill=c, width=max(2, int(2 * s)))
        draw.line([(x, y), (x, y + sy * bl)], fill=c, width=max(2, int(2 * s)))

    headline = str(beat.data.get("headline", "")).upper().strip()
    kicker = str(beat.data.get("kicker", "")).upper().strip()
    subtext = str(beat.data.get("subtext", "")).strip()
    if not headline and not kicker:
        return

    fh = get_font("serif_bold", int(64 * s if beat.data.get("hero") else 52 * s))
    fk = get_font("mono_bold", int(16 * s))
    fs = get_font("sans_bold", int(19 * s))
    lines = wrap_text(draw, headline, fh, int(w * 0.78)) if headline else []
    lh = int(72 * s if beat.data.get("hero") else 58 * s)
    head_h = len(lines) * lh
    head_w = max((text_size(draw, ln, fh)[0] for ln in lines), default=0)
    kw = text_size(draw, kicker, fk)[0] if kicker else 0
    sw = text_size(draw, subtext, fs)[0] if subtext else 0

    box_w = min(int(w * 0.88), max(head_w, kw, sw) + int(80 * s))
    cy = int(h * (0.45 if beat.data.get("hero") else 0.48)) + int((1.0 - p) * 24 * s)
    by0 = cy - head_h // 2 - int(48 * s)
    by1 = cy + head_h // 2 + int(56 * s if subtext else 28 * s)
    cx = w // 2
    draw.rounded_rectangle(
        [cx - box_w // 2, by0, cx + box_w // 2, by1],
        radius=int(8 * s),
        fill=rgba(theme.panel, 0.74 * p),
        outline=rgba(accent, 0.55 * p),
        width=max(1, int(1.5 * s)),
    )
    if kicker:
        draw.text((cx - kw // 2, by0 + int(16 * s)), kicker, font=fk, fill=rgba(accent, p))
    y0 = cy - head_h // 2 - int(4 * s)
    for ln in lines:
        lw = text_size(draw, ln, fh)[0]
        draw.text((cx - lw // 2 + 2, y0 + 2), ln, font=fh, fill=rgba((0, 0, 0), 0.78 * p))
        draw.text((cx - lw // 2, y0), ln, font=fh, fill=rgba(theme.ink, p))
        y0 += lh
    rule_w = int(min(240, box_w * 0.5) * s * ease_out_cubic((bt - 0.12) / 0.45))
    draw.rectangle([cx - rule_w // 2, y0 + int(4 * s), cx + rule_w // 2, y0 + int(8 * s)], fill=rgba(accent, 0.96 * p))
    if subtext:
        draw.text((cx - sw // 2, y0 + int(18 * s)), subtext, font=fs, fill=rgba(theme.muted, p))


def draw_beat_split_screen(
    base_rgb: Image.Image,
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    beat: PreparedBeat,
    bt: float,
    theme: Theme,
) -> Image.Image:
    s = w / 1280.0
    side = str(beat.data.get("side", "left")).lower()
    accent = theme.color(beat.data.get("accent"))
    split_x = int(w * 0.50)

    # Paste sharp animated image panel into one half
    prog = clamp(bt / max(0.05, beat.duration))
    panel_w = split_x
    panel_h = h
    if beat.base_image is not None:
        cropped = apply_camera_motion(
            beat.base_image,
            panel_w,
            panel_h,
            prog,
            movement=str(beat.data.get("camera_move", "zoom_in")),
            start_zoom=1.02,
            end_zoom=1.16,
        )
        # Paste behind overlay text via composite mask
        px0 = 0 if side == "left" else split_x
        base_rgb.paste(cropped, (px0, 0))

    # Darken the kinetic keyword half sharply
    tx0 = split_x if side == "left" else 0
    tx1 = w if side == "left" else split_x
    draw.rectangle([tx0, 0, tx1, h], fill=rgba(theme.primary_bg, 0.90))
    # Subtle accent divider line animating vertically
    div_p = ease_out_cubic(bt / 0.35)
    div_y1 = int(h * div_p)
    draw.rectangle([split_x - int(3 * s), 0, split_x + int(3 * s), div_y1], fill=rgba(accent, 0.95))

    pad_x = tx0 + int(52 * s)
    inner_w = (tx1 - tx0) - int(96 * s)
    kicker = str(beat.data.get("kicker", "")).upper()
    keywords: List[str] = beat.data.get("keywords") or []
    subtext = str(beat.data.get("subtext", ""))

    fk = get_font("mono_bold", int(16 * s))
    fw = get_font("serif_bold", int(46 * s))
    fs = get_font("sans", int(19 * s))

    cur_y = int(h * 0.24)
    if kicker:
        kp = ease_out_cubic(bt / 0.30)
        draw.text((pad_x, cur_y), kicker, font=fk, fill=rgba(accent, kp))
        cur_y += int(36 * s)

    for idx, kw_line in enumerate(keywords[:4]):
        lp = ease_out_cubic((bt - 0.10 - idx * 0.18) / 0.35)
        if lp > 0.01:
            dx = int((1.0 - lp) * (36 * s if side == "left" else -36 * s))
            col = accent if idx == 0 and len(keywords) > 1 else theme.ink
            for wln in wrap_text(draw, kw_line.upper(), fw, inner_w):
                draw.text((pad_x + dx, cur_y), wln, font=fw, fill=rgba(col, lp))
                cur_y += int(52 * s)
            cur_y += int(6 * s)

    if subtext:
        sp = ease_out_cubic((bt - 0.40) / 0.38)
        if sp > 0.01:
            draw.line([(pad_x, cur_y + int(4 * s)), (pad_x + int(90 * s), cur_y + int(4 * s))], fill=rgba(accent, 0.7 * sp), width=2)
            cur_y += int(18 * s)
            for ln in wrap_text(draw, subtext, fs, inner_w):
                draw.text((pad_x, cur_y), ln, font=fs, fill=rgba(theme.muted, sp))
                cur_y += int(26 * s)

    return base_rgb


def draw_beat_stat_counter(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    beat: PreparedBeat,
    bt: float,
    theme: Theme,
) -> None:
    s = w / 1280.0
    accent = theme.color(beat.data.get("accent"))
    p_in = ease_out_back(bt / 0.42)
    p_count = ease_out_cubic(bt / min(1.35, beat.duration * 0.55))
    cx, cy = w // 2, int(h * 0.46)

    # Expanding glowing accent pulse ring
    ring_phase = (bt * 1.1) % 1.0
    rr = int((110 + 170 * ring_phase) * s)
    draw.ellipse(
        [cx - rr, cy - rr, cx + rr, cy + rr],
        outline=rgba(accent, (1.0 - ring_phase) * 0.45),
        width=max(2, int(3 * s)),
    )
    rr2 = int(130 * s * clamp(p_in, 0.5, 1.12))
    draw.ellipse([cx - rr2, cy - rr2, cx + rr2, cy + rr2], outline=rgba(accent, 0.28), width=max(1, int(2 * s)))

    kicker = str(beat.data.get("kicker", "")).upper()
    stat_raw = str(beat.data.get("stat", "0"))
    stat_disp = format_number_like(stat_raw, p_count)
    label = str(beat.data.get("label", "")).upper()
    subtext = str(beat.data.get("subtext", ""))

    fk = get_font("mono_bold", int(18 * s))
    fstat = get_font("serif_bold", int(108 * s))
    fl = get_font("sans_bold", int(26 * s))
    fs = get_font("sans", int(19 * s))

    # Auto-shrink giant stat if string is long
    if text_size(draw, stat_disp, fstat)[0] > int(w * 0.84):
        fstat = get_font("serif_bold", int(80 * s))

    alpha = clamp(ease_out_cubic(bt / 0.28))
    if kicker:
        kw = text_size(draw, kicker, fk)[0]
        draw.text((cx - kw // 2, cy - int(112 * s)), kicker, font=fk, fill=rgba(accent, alpha))

    sw, sh = text_size(draw, stat_disp, fstat)
    draw.text((cx - sw // 2 + 3, cy - sh // 2 - int(14 * s) + 3), stat_disp, font=fstat, fill=rgba((0, 0, 0), 0.72 * alpha))
    draw.text((cx - sw // 2, cy - sh // 2 - int(14 * s)), stat_disp, font=fstat, fill=rgba(theme.ink, alpha))

    if label:
        lw = text_size(draw, label, fl)[0]
        draw.text((cx - lw // 2, cy + int(56 * s)), label, font=fl, fill=rgba(accent, alpha))
    if subtext:
        ub = text_size(draw, subtext, fs)[0]
        draw.text((cx - ub // 2, cy + int(94 * s)), subtext, font=fs, fill=rgba(theme.muted, alpha))


def draw_beat_evidence_card(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    beat: PreparedBeat,
    bt: float,
    theme: Theme,
) -> None:
    s = w / 1280.0
    accent = theme.color(beat.data.get("accent"))
    p_in = ease_out_cubic(bt / 0.40)
    hi_prog = ease_in_out_cubic((bt - 0.35) / max(0.7, beat.duration * 0.42))

    card_w = int(790 * s)
    title = str(beat.data.get("title", "")).upper()
    body = str(beat.data.get("body", ""))
    highlight = str(beat.data.get("highlight", "")).strip()

    ft = get_font("serif_bold", int(30 * s))
    fb = get_font("sans_bold", int(24 * s))
    inner_w = card_w - int(68 * s)
    body_lines = wrap_text(draw, body, fb, inner_w) if body else []
    body_h = len(body_lines) * int(36 * s)
    title_h = int(60 * s) if title else 0
    card_h = max(int(210 * s), int(46 * s + 26 * s + title_h + body_h + 36 * s))

    cx = w // 2
    cy = int(h * 0.46) + int((1.0 - p_in) * 34 * s)
    x0, y0 = cx - card_w // 2, cy - card_h // 2
    x1, y1 = cx + card_w // 2, cy + card_h // 2

    # Drop shadow + warm archival paper/dossier card
    draw.rounded_rectangle([x0 + 10, y0 + 12, x1 + 10, y1 + 12], radius=int(8 * s), fill=rgba((0, 0, 0), 0.55 * p_in))
    paper = (232, 227, 214)
    ink_dark = (22, 26, 32)
    draw.rounded_rectangle(
        [x0, y0, x1, y1],
        radius=int(8 * s),
        fill=rgba(paper, 0.96 * p_in),
        outline=rgba(accent, 0.9 * p_in),
        width=max(2, int(2.5 * s)),
    )
    # Header bar
    draw.rectangle([x0, y0, x1, y0 + int(46 * s)], fill=rgba(theme.panel, 0.96 * p_in))

    stamp = str(beat.data.get("stamp", "DECLASSIFIED")).upper()
    doc_ref = str(beat.data.get("doc_ref", "ARCHIVE RECORD")).upper()
    fs_top = get_font("mono_bold", int(14 * s))
    draw.text((x0 + int(22 * s), y0 + int(15 * s)), doc_ref, font=fs_top, fill=rgba(theme.muted, p_in))

    # Glowing classified stamp badge
    stw, sth = text_size(draw, stamp, fs_top)
    sbx0 = x1 - stw - int(40 * s)
    draw.rounded_rectangle(
        [sbx0, y0 + int(10 * s), x1 - int(18 * s), y0 + int(36 * s)],
        radius=int(3 * s),
        outline=rgba(theme.secondary, p_in),
        width=max(1, int(2 * s)),
    )
    draw.text((sbx0 + int(11 * s), y0 + int(15 * s)), stamp, font=fs_top, fill=rgba(theme.secondary, p_in))

    # Document title & body with animated marker highlight sweep (works across line wraps!)
    tx, ty = x0 + int(34 * s), y0 + int(68 * s)
    if title:
        draw.text((tx, ty), title, font=ft, fill=rgba(ink_dark, p_in))
        ty += int(46 * s)
        draw.line([(tx, ty - int(4 * s)), (x1 - int(34 * s), ty - int(4 * s))], fill=rgba((90, 96, 106), 0.45 * p_in), width=1)
        ty += int(14 * s)

    if body_lines:
        flat_words = [re.sub(r"[^a-z0-9]", "", tok.lower()) for ln in body_lines for tok in ln.split()]
        hi_tokens = [re.sub(r"[^a-z0-9]", "", tok.lower()) for tok in highlight.split() if tok.strip()]
        hi_indices = set()
        if hi_tokens:
            k_len = len(hi_tokens)
            for i in range(len(flat_words) - k_len + 1):
                if flat_words[i : i + k_len] == hi_tokens:
                    hi_indices.update(range(i, i + k_len))

        space_w = text_size(draw, " ", fb)[0]
        wi = 0
        for ln in body_lines[:5]:
            cur_x = tx
            tokens = ln.split()
            for tok in tokens:
                tw, th = text_size(draw, tok, fb)
                if wi in hi_indices and hi_prog > 0.01:
                    draw.rounded_rectangle(
                        [cur_x - int(3 * s), ty - int(2 * s), cur_x + (tw + int(6 * s)) * hi_prog, ty + th + int(5 * s)],
                        radius=int(3 * s),
                        fill=rgba(accent, 0.56 * p_in),
                    )
                draw.text((cur_x, ty), tok, font=fb, fill=rgba(ink_dark, p_in))
                cur_x += tw + space_w
                wi += 1
            ty += int(36 * s)


def draw_beat_credit(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    beat: PreparedBeat,
    theme: Theme,
) -> None:
    credit = str(beat.data.get("image_credit", ""))
    if not credit or beat.image_failed or beat.layout in ("stat_counter", "evidence_card"):
        return
    s = w / 1280.0
    fc = get_font("mono_bold", int(11 * s))
    cw, ch = text_size(draw, credit, fc)
    draw.text((w - int(22 * s) - cw, h - int(18 * s) - ch // 2), credit, font=fc, fill=rgba(theme.muted, 0.65))


# ---------------------------------------------------------------------------
# Cinematic Transitions (whip_pan, zoom_punch, slide_cut, flash)
# ---------------------------------------------------------------------------
def apply_transition(
    prev_frame: np.ndarray,
    curr_frame: np.ndarray,
    u: float,
    style: str,
    theme: Theme,
) -> np.ndarray:
    u = clamp(u)
    k = ease_in_out_cubic(u)
    h, w, _ = curr_frame.shape

    if style == "whip_pan":
        shift = int(round(w * k))
        out = np.empty_like(curr_frame)
        if shift == 0:
            return prev_frame
        if shift >= w:
            return curr_frame
        out[:, : w - shift] = prev_frame[:, shift:]
        out[:, w - shift :] = curr_frame[:, :shift]
        # Accent seam flash line
        seam = max(2, w // 220)
        x0 = max(0, w - shift - seam)
        x1 = min(w, w - shift + seam)
        acc = np.array(theme.accent, dtype=np.float32)
        out[:, x0:x1] = np.clip(out[:, x0:x1].astype(np.float32) * 0.4 + acc * 0.6, 0, 255).astype(np.uint8)
        return out

    if style == "slide_cut":
        split = int(round(w * k))
        out = prev_frame.copy()
        out[:, :split] = curr_frame[:, :split]
        seam = max(2, w // 260)
        acc = np.array(theme.accent, dtype=np.float32)
        out[:, max(0, split - seam) : min(w, split + seam)] = acc.astype(np.uint8)
        return out

    if style == "zoom_punch":
        # Punch zoom out of prev -> into curr with quick crossfade
        scale = 1.0 + 0.14 * (1.0 - k)
        cw, ch = max(1, int(w / scale)), max(1, int(h / scale))
        x0, y0 = (w - cw) // 2, (h - ch) // 2
        zoomed = np.asarray(
            Image.fromarray(curr_frame).resize((w, h), Image.Resampling.BILINEAR, box=(x0, y0, x0 + cw, y0 + ch)),
            dtype=np.float32,
        )
        blended = prev_frame.astype(np.float32) * (1.0 - k) + zoomed * k
        return np.clip(blended, 0, 255).astype(np.uint8)

    # flash
    flash_amt = math.sin(math.pi * u) ** 2.2 * 0.72
    base = prev_frame if u < 0.5 else curr_frame
    acc_tint = np.array(mix_rgb((255, 255, 255), theme.accent, 0.30), dtype=np.float32)
    out = base.astype(np.float32) * (1.0 - flash_amt) + acc_tint * flash_amt
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Render single beat frame
# ---------------------------------------------------------------------------
def render_beat_frame(
    scene: PreparedScene,
    beat: PreparedBeat,
    bt: float,
    global_t: float,
    total_duration: float,
    out_w: int,
    out_h: int,
    theme: Theme,
    base_backdrop: np.ndarray,
    vignette_mask: np.ndarray,
) -> np.ndarray:
    progress = clamp(bt / max(0.05, beat.duration))
    layout = beat.layout

    if layout == "full_image_zoom" and beat.base_image is not None:
        bg_pil = apply_camera_motion(
            beat.base_image,
            out_w,
            out_h,
            progress,
            movement=str(beat.data.get("camera_move", "punch_in")),
            start_zoom=float(beat.data.get("start_zoom", 1.02)),
            end_zoom=float(beat.data.get("end_zoom", 1.18)),
        )
        frame_rgb = Image.fromarray(np.clip(np.asarray(bg_pil, dtype=np.float32) * vignette_mask, 0, 255).astype(np.uint8))
    elif layout in ("stat_counter", "evidence_card") and beat.base_image is not None:
        bg_pil = apply_camera_motion(beat.base_image, out_w, out_h, progress, movement="zoom_in", start_zoom=1.0, end_zoom=1.08)
        frame_rgb = Image.fromarray(np.clip(np.asarray(bg_pil, dtype=np.float32) * 0.42, 0, 255).astype(np.uint8))
    else:
        frame_rgb = Image.fromarray(base_backdrop.copy(), mode="RGB")

    overlay = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")

    # Background dynamic pattern
    pat_strength = 0.45 if (layout == "full_image_zoom" and beat.base_image is not None) else 1.0
    draw_bg_pattern(draw, out_w, out_h, global_t, theme, intensity=pat_strength)

    if layout == "split_screen":
        frame_rgb = draw_beat_split_screen(frame_rgb, draw, out_w, out_h, beat, bt, theme)
    elif layout == "stat_counter":
        draw_beat_stat_counter(draw, out_w, out_h, beat, bt, theme)
    elif layout == "evidence_card":
        draw_beat_evidence_card(draw, out_w, out_h, beat, bt, theme)
    else:
        draw_beat_full_image_zoom(frame_rgb, draw, out_w, out_h, beat, bt, theme)

    draw_top_chrome(draw, out_w, out_h, scene, global_t / max(0.1, total_duration), theme)
    scene_local_t = beat.local_in_scene + bt
    draw_captions(draw, out_w, out_h, scene, scene_local_t - scene.lead_in, theme)
    draw_beat_credit(draw, out_w, out_h, beat, theme)

    return np.asarray(Image.alpha_composite(frame_rgb.convert("RGBA"), overlay).convert("RGB"), dtype=np.uint8)


# ---------------------------------------------------------------------------
# Auto-splitting fallback & timeline preparation
# ---------------------------------------------------------------------------
def build_default_beats_from_scene(sc: Dict[str, Any], scene_dur: float) -> List[Dict[str, Any]]:
    """Auto-split any scene without explicit beats into alternating 2.8–3.8s micro-cuts."""
    n = max(1, int(round(scene_dur / 3.3)))
    img = sc.get("image_url", "")
    cred = sc.get("image_credit", "")
    headline = str(sc.get("title", sc.get("chapter", "")))
    out: List[Dict[str, Any]] = []
    cycle = ["full_image_zoom", "split_screen", "full_image_zoom", "evidence_card"]
    for i in range(n):
        lay = cycle[i % len(cycle)]
        out.append(
            {
                "layout": lay,
                "image_url": img,
                "image_credit": cred,
                "camera_move": "pan_right" if i % 2 else "zoom_in",
                "kicker": sc.get("badge", ""),
                "headline": headline if i == 0 else "",
                "keywords": headline.split()[:3],
                "doc_ref": sc.get("chapter", ""),
                "body": strip_emotional_cues(str(sc.get("narration", "")))[:120],
            }
        )
    return out


def parse_resolution(spec: Any) -> Tuple[int, int]:
    if isinstance(spec, (list, tuple)) and len(spec) == 2:
        w, h = int(spec[0]), int(spec[1])
    elif isinstance(spec, str):
        s = spec.strip().lower()
        if s == "1080p":
            return 1920, 1080
        if s == "720p":
            return 1280, 720
        m = re.match(r"^(\d+)x(\d+)$", s)
        if not m:
            raise ValueError(f"Unrecognized resolution: {spec}")
        w, h = int(m.group(1)), int(m.group(2))
    else:
        return 1280, 720
    return w - (w % 2), h - (h % 2)


def prepare_timeline(
    script: Dict[str, Any],
    out_w: int,
    out_h: int,
    theme: Theme,
    cache_dir: Path,
    voice_override: Optional[str],
    model_override: Optional[str],
    no_cache: bool,
    mock_audio: bool,
) -> Tuple[List[PreparedScene], List[PreparedBeat], float]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    default_voice = voice_override or str(script.get("voice", DEFAULT_NARRATOR_VOICE)).strip() or DEFAULT_NARRATOR_VOICE
    persona_prompt = str(script.get("narrator_persona", LOCKED_PERSONA_PROMPT)).strip() or LOCKED_PERSONA_PROMPT
    tts_model = model_override or str(script.get("tts_model", "gemini-3.8-flash-tts"))
    default_lead_in = float(script.get("lead_in_seconds", 0.25))
    default_lead_out = float(script.get("lead_out_seconds", 0.35))
    max_beat_dur = float(script.get("max_beat_duration", 4.0))

    scenes_raw = script.get("scenes", [])
    if not scenes_raw:
        raise ValueError("script.json contains no scenes")

    # Image cache inside memory for graded images so repeated URLs across beats stay instant
    graded_cache: Dict[Tuple[str, bool], Optional[Image.Image]] = {}
    scenes: List[PreparedScene] = []
    all_beats: List[PreparedBeat] = []
    cursor = 0.0

    alt_moves = ("punch_in", "pan_right", "pan_left", "zoom_out", "pan_up")

    for idx, sc in enumerate(scenes_raw):
        sid = sc.get("id", f"scene_{idx + 1:02d}")
        narration = str(sc.get("narration", "")).strip()
        if not narration:
            raise ValueError(f"Scene '{sid}' missing narration")
        spoken = str(sc.get("spoken", "")).strip() or narration
        # Per-scene optional "speaker" override (e.g., "Kore" or "Puck" for a quote); otherwise always default narrator ("Charon")
        scene_voice = voice_override or str(sc.get("speaker", default_voice)).strip() or default_voice
        voice_dir = str(sc.get("voice_direction", script.get("default_voice_direction", "measured, authoritative tone"))).strip()
        style_prompt = build_locked_style_prompt(scene_voice, default_voice, voice_dir, persona_prompt)

        print(f"[{idx + 1}/{len(scenes_raw)}] {sid} | speaker={scene_voice} | dir='{voice_dir[:44]}'")
        wav_path, audio_dur = generate_scene_audio(
            spoken_text=spoken,
            voice=scene_voice,
            style_prompt=style_prompt,
            model_name=tts_model,
            cache_dir=cache_dir,
            no_cache=no_cache,
            mock_audio=mock_audio,
        )
        print(f"  [TTS] {audio_dur:.2f}s -> {wav_path.name}")

        lead_in = float(sc.get("lead_in_seconds", default_lead_in))
        lead_out = float(sc.get("lead_out_seconds", default_lead_out))
        scene_dur = lead_in + audio_dur + lead_out
        captions = build_caption_chunks(narration, audio_dur)

        ps = PreparedScene(
            index=idx,
            data=sc,
            audio_path=wav_path,
            audio_duration=audio_dur,
            lead_in=lead_in,
            lead_out=lead_out,
            start_time=cursor,
            duration=scene_dur,
            captions=captions,
        )

        raw_beats = sc.get("beats") or build_default_beats_from_scene(sc, scene_dur)
        weights = [max(0.4, float(b.get("weight", 1.0))) for b in raw_beats]
        w_sum = sum(weights)

        # Expand any beat > max_beat_dur (4.0s) into crisp alternating sub-cuts so nothing sits static
        expanded_beats: List[Tuple[Dict[str, Any], float]] = []
        for bdata, bw in zip(raw_beats, weights):
            bdur = (bw / w_sum) * scene_dur
            if bdur > max_beat_dur:
                parts = int(math.ceil(bdur / max_beat_dur))
                sub_dur = bdur / parts
                for pi in range(parts):
                    sub = dict(bdata)
                    if pi > 0:
                        # Alternate camera direction & flip split side so the cut feels fresh
                        base_lay = str(bdata.get("layout", "full_image_zoom")).lower()
                        if base_lay == "split_screen":
                            sub["side"] = "left" if str(bdata.get("side", "left")).lower() == "right" else "right"
                            sub["camera_move"] = alt_moves[(pi + 1) % len(alt_moves)]
                        elif base_lay == "full_image_zoom":
                            sub["camera_move"] = alt_moves[(pi + idx) % len(alt_moves)]
                            sub["start_zoom"] = 1.06
                            sub["end_zoom"] = 1.22
                        else:
                            # On long stat/evidence beats, cut out to a dynamic zoom on the image then return
                            if pi % 2 == 1 and bdata.get("image_url"):
                                sub["layout"] = "full_image_zoom"
                                sub["camera_move"] = alt_moves[(pi + 2) % len(alt_moves)]
                                sub["headline"] = ""
                                sub["kicker"] = bdata.get("kicker", "")
                                sub["boom"] = False
                    expanded_beats.append((sub, sub_dur))
            else:
                expanded_beats.append((bdata, bdur))

        local_off = 0.0
        for bi, (bdata, bdur) in enumerate(expanded_beats):
            layout = str(bdata.get("layout", "full_image_zoom")).lower()
            img_url = str(bdata.get("image_url", sc.get("image_url", ""))).strip()
            is_dim = layout in ("stat_counter", "evidence_card")
            ckey = (img_url, is_dim)
            if img_url and ckey not in graded_cache:
                raw_img = download_image(img_url, cache_dir, no_cache=no_cache)
                graded_cache[ckey] = grade_image_for_canvas(raw_img, out_w, out_h, dim=is_dim) if raw_img else None
            gimg = graded_cache.get(ckey) if img_url else None

            pb = PreparedBeat(
                index=len(all_beats),
                data=bdata,
                layout=layout,
                start_time=cursor + local_off,
                duration=bdur,
                local_in_scene=local_off,
                base_image=gimg,
                image_failed=(gimg is None),
                transition_in=str(bdata.get("transition", theme.transition_style)).lower(),
                is_scene_start=(bi == 0),
            )
            ps.beats.append(pb)
            all_beats.append(pb)
            local_off += bdur

        max_seen = max(b.duration for b in ps.beats)
        print(f"  [BEATS] {len(ps.beats)} micro-cuts (avg {scene_dur / len(ps.beats):.2f}s, max {max_seen:.2f}s)")
        scenes.append(ps)
        cursor += scene_dur

    return scenes, all_beats, cursor


# ---------------------------------------------------------------------------
# Main Render Pipeline
# ---------------------------------------------------------------------------
def render_documentary(
    script_path: Path,
    output_path: Path,
    work_dir: Path,
    resolution_override: Optional[str] = None,
    fps_override: Optional[int] = None,
    voice_override: Optional[str] = None,
    model_override: Optional[str] = None,
    no_cache: bool = False,
    mock_audio: bool = False,
    preview_dir: Optional[Path] = None,
) -> None:
    script = json.loads(script_path.read_text(encoding="utf-8"))
    title = script.get("title", "Documentary")
    theme = resolve_theme(script.get("theme", "night"))
    out_w, out_h = parse_resolution(resolution_override or script.get("resolution", [1280, 720]))
    fps = int(fps_override or script.get("fps", 24))
    bed_vol = float(script.get("ambient_bed_volume", script.get("ambient_drone_volume", 0.11)))

    print(
        f"=== Rendering '{title}' | {out_w}x{out_h} @ {fps}fps | "
        f"pattern={theme.bg_pattern} | transition={theme.transition_style} ==="
    )
    scenes, all_beats, total_duration = prepare_timeline(
        script=script,
        out_w=out_w,
        out_h=out_h,
        theme=theme,
        cache_dir=work_dir,
        voice_override=voice_override,
        model_override=model_override,
        no_cache=no_cache,
        mock_audio=mock_audio,
    )
    print(f"Total runtime: {total_duration:.2f}s ({total_duration / 60:.2f} min) | {len(scenes)} scenes | {len(all_beats)} micro-cuts")

    print("Mixing narration with real CC0 SFX & dark ambient bed (assets/sfx/, -16 LUFS)...")
    mixed_wav = work_dir / "mixed_master_audio.wav"
    build_mixed_master_audio(scenes, total_duration, mixed_wav, bed_volume=bed_vol)

    base_backdrop = make_theme_backdrop(out_w, out_h, theme)
    vignette_mask = make_vignette_mask(out_w, out_h)

    # Map beat index -> parent scene
    beat_scene: Dict[int, PreparedScene] = {b.index: sc for sc in scenes for b in sc.beats}

    def make_frame(t: float) -> np.ndarray:
        t = clamp(t, 0.0, total_duration - 1e-4)
        bi = len(all_beats) - 1
        for i, b in enumerate(all_beats):
            if t < b.start_time + b.duration:
                bi = i
                break
        beat = all_beats[bi]
        sc = beat_scene[beat.index]
        bt = t - beat.start_time
        frame = render_beat_frame(sc, beat, bt, t, total_duration, out_w, out_h, theme, base_backdrop, vignette_mask)

        trans_dur = min(0.32 if not beat.is_scene_start else 0.40, beat.duration * 0.25)
        if bi == 0 and bt < 0.45:
            k = ease_out_cubic(bt / 0.45)
            frame = np.clip(frame.astype(np.float32) * k, 0, 255).astype(np.uint8)
        elif bi == len(all_beats) - 1 and (beat.duration - bt) < 0.65:
            k = ease_out_cubic((beat.duration - bt) / 0.65)
            frame = np.clip(frame.astype(np.float32) * k, 0, 255).astype(np.uint8)
        elif bi > 0 and bt < trans_dur:
            prev_b = all_beats[bi - 1]
            prev_sc = beat_scene[prev_b.index]
            prev_f = render_beat_frame(
                prev_sc, prev_b, prev_b.duration, t, total_duration, out_w, out_h, theme, base_backdrop, vignette_mask
            )
            frame = apply_transition(prev_f, frame, bt / trans_dur, beat.transition_in, theme)
        return frame

    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        # Save one frame per unique layout + sample beats
        saved = 0
        for b in all_beats:
            if saved < 8 or b.is_scene_start:
                sample_t = b.start_time + b.duration * 0.58
                Image.fromarray(make_frame(sample_t)).save(preview_dir / f"{b.index + 1:02d}_{b.layout}.png")
                saved += 1
        print(f"Saved {saved} preview keyframes to {preview_dir}")

    audio_clip = None
    video_clip = None
    final_clip = None
    try:
        audio_clip = AudioFileClip(str(mixed_wav))
        video_clip = VideoClip(make_frame, duration=total_duration)
        final_clip = set_clip_audio(video_clip, audio_clip)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        final_clip.write_videofile(
            str(output_path),
            fps=fps,
            codec="libx264",
            audio_codec="aac",
            audio_bitrate="160k",
            preset="faster",
            ffmpeg_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "22"],
            logger="bar",
        )
    finally:
        for obj in (final_clip, video_clip, audio_clip):
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"=== Done! Rendered {output_path} ({size_mb:.2f} MB, {total_duration:.1f}s) ===")


def main() -> int:
    parser = argparse.ArgumentParser(description="Expressive Gemini TTS documentary renderer.")
    parser.add_argument("--script", type=Path, default=Path("script.json"))
    parser.add_argument("--output", type=Path, default=Path("output.mp4"))
    parser.add_argument("--work-dir", type=Path, default=Path(".render_cache"))
    parser.add_argument("--resolution", type=str, default=None)
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument("--voice", type=str, default=None)
    parser.add_argument("--tts-model", type=str, default=None)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--mock-audio", action="store_true")
    parser.add_argument("--preview-frames", type=Path, default=None)
    args = parser.parse_args()

    render_documentary(
        script_path=args.script,
        output_path=args.output,
        work_dir=args.work_dir,
        resolution_override=args.resolution,
        fps_override=args.fps,
        voice_override=args.voice,
        model_override=args.tts_model,
        no_cache=args.no_cache,
        mock_audio=args.mock_audio,
        preview_dir=args.preview_frames,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
