#!/usr/bin/env python3
"""
Zero-API Programmatic Documentary Video Engine
Inspired by Moh4696/cinematic-skill.

Reads a local `script.json` (no LLM API keys required), synthesizes realistic
narration with `edge-tts`, downloads public-domain archival imagery with a
cinematic dark-gradient + animated typography fallback, and renders smooth
Ken Burns camera moves, animated charts, kinetic callouts, synced captions,
and transitions to `output.mp4` using Pillow, NumPy, MoviePy, and FFmpeg.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps

# ---------------------------------------------------------------------------
# MoviePy v1 / v2 compatibility layer
# ---------------------------------------------------------------------------
try:
    from moviepy import AudioFileClip, CompositeAudioClip, VideoClip

    MOVIEPY_V2 = True
except ImportError:  # pragma: no cover - fallback for MoviePy 1.x
    from moviepy.editor import AudioFileClip, CompositeAudioClip, VideoClip  # type: ignore

    MOVIEPY_V2 = False


def set_clip_start(clip: Any, start: float) -> Any:
    return clip.with_start(start) if MOVIEPY_V2 else clip.set_start(start)


def set_clip_audio(clip: Any, audio: Any) -> Any:
    return clip.with_audio(audio) if MOVIEPY_V2 else clip.set_audio(audio)


# ---------------------------------------------------------------------------
# Themes (inspired by Moh4696/cinematic-skill looks)
# ---------------------------------------------------------------------------
THEMES: Dict[str, Dict[str, Tuple[int, int, int]]] = {
    "slate": {
        "bg_top": (12, 17, 25),
        "bg_bottom": (24, 34, 48),
        "panel": (13, 19, 28),
        "panel_border": (78, 96, 120),
        "accent": (226, 180, 90),     # archival warm amber
        "secondary": (87, 167, 169),  # muted Atlantic teal
        "danger": (209, 82, 75),      # signal crimson
        "muted": (140, 154, 173),
        "ink": (242, 237, 228),       # warm ivory text
        "subtle_grid": (38, 51, 70),
    },
    "night": {
        "bg_top": (7, 11, 20),
        "bg_bottom": (18, 28, 46),
        "panel": (9, 15, 28),
        "panel_border": (60, 88, 128),
        "accent": (91, 192, 235),
        "secondary": (140, 214, 163),
        "danger": (235, 94, 85),
        "muted": (135, 152, 178),
        "ink": (238, 244, 250),
        "subtle_grid": (26, 42, 68),
    },
    "charcoal": {
        "bg_top": (16, 16, 18),
        "bg_bottom": (34, 33, 36),
        "panel": (18, 18, 21),
        "panel_border": (84, 82, 88),
        "accent": (217, 178, 111),
        "secondary": (130, 170, 190),
        "danger": (205, 86, 78),
        "muted": (150, 148, 144),
        "ink": (244, 241, 236),
        "subtle_grid": (46, 45, 50),
    },
    "blueprint": {
        "bg_top": (9, 25, 47),
        "bg_bottom": (17, 41, 74),
        "panel": (8, 22, 42),
        "panel_border": (76, 134, 196),
        "accent": (100, 210, 255),
        "secondary": (246, 199, 104),
        "danger": (232, 93, 93),
        "muted": (136, 170, 206),
        "ink": (236, 244, 252),
        "subtle_grid": (27, 57, 96),
    },
}

CHART_COLOR_KEYS = {
    "amber": "accent",
    "gold": "accent",
    "teal": "secondary",
    "cyan": "secondary",
    "crimson": "danger",
    "red": "danger",
    "slate": "muted",
    "muted": "muted",
}

USER_AGENT = (
    "AICinematicVideosBot/1.0 "
    "(https://github.com/freeuse102/AI-Cinematic-Videos; documentary renderer)"
)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass
class WordTiming:
    text: str
    start: float  # seconds relative to audio start
    end: float


@dataclass
class CaptionChunk:
    text: str
    words: List[WordTiming]
    start: float
    end: float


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
    base_image: Optional[Image.Image]
    image_failed: bool
    captions: List[CaptionChunk]
    fallback_bg: np.ndarray
    transition_in: str
    transition_duration: float
    extra: Dict[str, Any] = field(default_factory=dict)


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
    """Animate leading integer/decimal inside a stat string (e.g. '22.5 KTS' or '4 / 16')."""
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
# Font discovery (works across Ubuntu, Debian, macOS, and Windows)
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
    "serif": [
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
        "/System/Library/Fonts/Supplemental/Georgia.ttf",
        "C:/Windows/Fonts/georgia.ttf",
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
        font = ImageFont.load_default(size=size)  # Pillow >= 10.1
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
        w, _ = text_size(draw, trial, font)
        if w <= max_width:
            current = trial
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


# ---------------------------------------------------------------------------
# TTS generation with word-level boundary extraction (100% free via edge-tts)
# ---------------------------------------------------------------------------
async def _synthesize_edge_tts_async(
    text: str,
    voice: str,
    rate: str,
    pitch: str,
    out_mp3: Path,
) -> List[WordTiming]:
    import edge_tts

    # Request WordBoundary events explicitly when supported by edge-tts >= 7.x
    try:
        communicate = edge_tts.Communicate(
            text=text, voice=voice, rate=rate, pitch=pitch, boundary="WordBoundary"
        )
    except TypeError:
        communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)

    word_timings: List[WordTiming] = []
    audio_bytes = bytearray()

    async for chunk in communicate.stream():
        ctype = chunk.get("type")
        if ctype == "audio":
            audio_bytes.extend(chunk["data"])
        elif ctype == "WordBoundary":
            # edge-tts reports offset/duration in 100-nanosecond ticks
            offset_s = float(chunk.get("offset", 0)) / 10_000_000.0
            dur_s = float(chunk.get("duration", 0)) / 10_000_000.0
            word_text = str(chunk.get("text", "")).strip()
            if word_text:
                word_timings.append(
                    WordTiming(text=word_text, start=offset_s, end=offset_s + max(dur_s, 0.05))
                )

    if not audio_bytes:
        raise RuntimeError("edge-tts returned empty audio stream")
    out_mp3.write_bytes(bytes(audio_bytes))
    return word_timings


def probe_audio_duration(audio_path: Path) -> float:
    """Read accurate audio duration via ffprobe, falling back to MoviePy."""
    try:
        result = subprocess.run(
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
        return max(0.2, float(result.stdout.strip()))
    except Exception:
        clip = AudioFileClip(str(audio_path))
        try:
            return max(0.2, float(clip.duration))
        finally:
            clip.close()


def generate_mock_audio(text: str, out_mp3: Path) -> float:
    """Generate silent MP3 audio sized to natural narration pace (offline test flag)."""
    words = max(1, len(text.split()))
    duration = max(3.5, words / 2.65)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=24000:cl=mono",
            "-t",
            f"{duration:.3f}",
            "-q:a",
            "9",
            "-acodec",
            "libmp3lame",
            str(out_mp3),
        ],
        check=True,
        capture_output=True,
    )
    return probe_audio_duration(out_mp3)


FALLBACK_VOICES = [
    "en-US-ChristopherNeural",
    "en-US-GuyNeural",
    "en-GB-RyanNeural",
    "en-US-AriaNeural",
]

FALLBACK_VOICES_IN = [
    "hi-IN-MadhurNeural",
    "en-IN-PrabhatNeural",
    "hi-IN-SwaraNeural",
    "en-IN-NeerjaNeural",
]


def generate_tts(
    text: str,
    voice: str,
    rate: str,
    pitch: str,
    cache_dir: Path,
    no_cache: bool = False,
    mock_audio: bool = False,
) -> Tuple[Path, float, List[WordTiming]]:
    key_src = f"{voice}|{rate}|{pitch}|{text}|mock={mock_audio}".encode("utf-8")
    digest = hashlib.sha256(key_src).hexdigest()[:16]
    mp3_path = cache_dir / f"tts_{digest}.mp3"
    meta_path = cache_dir / f"tts_{digest}.json"

    if not no_cache and mp3_path.exists() and mp3_path.stat().st_size > 200 and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        words = [WordTiming(**w) for w in meta.get("words", [])]
        dur = probe_audio_duration(mp3_path)
        return mp3_path, dur, words

    if mock_audio:
        dur = generate_mock_audio(text, mp3_path)
        words = estimate_word_timings(text, dur)
        meta_path.write_text(
            json.dumps({"duration": dur, "words": [w.__dict__ for w in words]}),
            encoding="utf-8",
        )
        return mp3_path, dur, words

    # Pick locale-matched fallback voices so Indian/Hinglish videos stay consistent
    fb_pool = FALLBACK_VOICES_IN if voice.startswith(("hi-", "en-IN")) else FALLBACK_VOICES

    # Try requested voice first, then reliable fallback voices if edge-tts drops (e.g. code 1006)
    candidates: List[Tuple[str, str, str]] = [
        (voice, rate, pitch),
        (voice, "+0%", "+0Hz"),
        (voice, rate, pitch),
    ]
    for fb in fb_pool:
        if fb != voice:
            candidates.append((fb, "+0%", "+0Hz"))

    last_err: Optional[Exception] = None
    for idx, (cand_voice, cand_rate, cand_pitch) in enumerate(candidates, start=1):
        try:
            words = asyncio.run(
                _synthesize_edge_tts_async(text, cand_voice, cand_rate, cand_pitch, mp3_path)
            )
            dur = probe_audio_duration(mp3_path)
            if not words:
                words = estimate_word_timings(text, dur)
            if cand_voice != voice:
                print(f"  [TTS] Fallback voice succeeded: {cand_voice}")
            meta_path.write_text(
                json.dumps({"duration": dur, "words": [w.__dict__ for w in words], "voice": cand_voice}),
                encoding="utf-8",
            )
            time.sleep(0.5)  # gentle pacing to avoid WebSocket throttling
            return mp3_path, dur, words
        except Exception as exc:
            last_err = exc
            wait_s = min(6.0, 1.5 * idx)
            print(f"  [TTS] Attempt {idx}/{len(candidates)} ({cand_voice}) failed ({exc}); retrying in {wait_s:.1f}s...")
            time.sleep(wait_s)

    raise RuntimeError(f"Failed to synthesize TTS across all voices: {last_err}")


def estimate_word_timings(text: str, duration: float) -> List[WordTiming]:
    """Proportional character-weight word timing fallback when TTS omits boundaries."""
    tokens = text.split()
    if not tokens:
        return []
    weights = []
    for tok in tokens:
        w = max(2.0, float(len(re.sub(r"[^A-Za-z0-9]", "", tok))))
        if tok.endswith((".", "!", "?", "—")):
            w += 4.0
        elif tok.endswith((",", ";", ":")):
            w += 2.0
        weights.append(w)
    total = sum(weights)
    t = 0.0
    timings: List[WordTiming] = []
    for tok, w in zip(tokens, weights):
        seg = (w / total) * duration
        timings.append(WordTiming(text=tok, start=t, end=t + seg))
        t += seg
    return timings


def align_display_words(narration: str, raw_timings: List[WordTiming], duration: float) -> List[WordTiming]:
    """Map narration display words (with punctuation preserved) to timing list."""
    display_tokens = narration.split()
    if not display_tokens:
        return []
    if len(raw_timings) == len(display_tokens):
        return [
            WordTiming(text=d, start=w.start, end=w.end)
            for d, w in zip(display_tokens, raw_timings)
        ]
    # If boundary token count differs (e.g. hyphenated words or numbers), distribute proportionally
    if raw_timings:
        start_0 = raw_timings[0].start
        end_n = max(raw_timings[-1].end, duration * 0.95)
        span = max(0.3, end_n - start_0)
        est = estimate_word_timings(narration, span)
        return [WordTiming(text=w.text, start=w.start + start_0, end=w.end + start_0) for w in est]
    return estimate_word_timings(narration, duration)


def build_caption_chunks(
    narration: str,
    raw_timings: List[WordTiming],
    duration: float,
    max_chars: int = 68,
    max_words: int = 12,
) -> List[CaptionChunk]:
    words = align_display_words(narration, raw_timings, duration)
    if not words:
        return []

    chunks: List[CaptionChunk] = []
    buf: List[WordTiming] = []
    char_len = 0

    for w in words:
        projected = char_len + (1 if buf else 0) + len(w.text)
        sentence_break = bool(buf) and buf[-1].text.endswith((".", "!", "?"))
        if buf and (projected > max_chars or len(buf) >= max_words or sentence_break):
            chunks.append(
                CaptionChunk(
                    text=" ".join(x.text for x in buf),
                    words=buf,
                    start=buf[0].start,
                    end=buf[-1].end,
                )
            )
            buf = [w]
            char_len = len(w.text)
        else:
            buf.append(w)
            char_len = projected

    if buf:
        chunks.append(
            CaptionChunk(
                text=" ".join(x.text for x in buf),
                words=buf,
                start=buf[0].start,
                end=max(buf[-1].end, duration),
            )
        )

    # Extend each chunk's end slightly up to the next chunk's start so captions don't flicker
    for i in range(len(chunks) - 1):
        if chunks[i + 1].start - chunks[i].end < 0.45:
            chunks[i].end = chunks[i + 1].start
    return chunks


# ---------------------------------------------------------------------------
# Image downloading, grading, and procedural dark-gradient fallback
# ---------------------------------------------------------------------------
def download_image(url: str, cache_dir: Path, no_cache: bool = False) -> Optional[Image.Image]:
    if not url:
        return None
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
    # Check existing cache file with any extension
    if not no_cache:
        existing = list(cache_dir.glob(f"img_{digest}.*"))
        if existing and existing[0].stat().st_size > 1000:
            try:
                img = Image.open(existing[0])
                img = ImageOps.exif_transpose(img).convert("RGB")
                return img
            except Exception:
                pass

    last_err: Optional[Exception] = None
    for attempt in range(1, 3):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": USER_AGENT,
                    "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
                },
            )
            with urllib.request.urlopen(req, timeout=25) as resp:
                raw = resp.read()
            if len(raw) < 500:
                raise ValueError(f"Downloaded payload too small ({len(raw)} bytes)")
            img = Image.open(io.BytesIO(raw))
            img = ImageOps.exif_transpose(img).convert("RGB")
            ext = ".jpg"
            out_path = cache_dir / f"img_{digest}{ext}"
            img.save(out_path, format="JPEG", quality=92)
            return img
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            last_err = exc
            if attempt < 2:
                time.sleep(1.5)
    print(f"  [IMG] Fallback activated (failed to download {url}): {last_err}")
    return None


def grade_archival_image(img: Image.Image, target_w: int, target_h: int, is_chart_bg: bool) -> Image.Image:
    """Resize/crop to cover an oversized canvas for jitter-free Ken Burns, with documentary grade.

    For tall portrait photos (e.g. historical person portraits), composites the sharp framed
    portrait on the right side over a blurred dark archival backdrop so faces aren't cropped.
    """
    canvas_w = int(target_w * 1.32)
    canvas_h = int(target_h * 1.32)
    src_ar = img.width / max(1, img.height)

    if not is_chart_bg and src_ar < 0.92:
        # Blurred atmospheric backdrop filling 16:9 canvas
        bg_scale = max(canvas_w / img.width, canvas_h / img.height)
        bg = img.resize((int(img.width * bg_scale) + 2, int(img.height * bg_scale) + 2), Image.Resampling.LANCZOS)
        left = (bg.width - canvas_w) // 2
        top = (bg.height - canvas_h) // 2
        bg = bg.crop((left, top, left + canvas_w, top + canvas_h))
        bg = ImageEnhance.Color(bg).enhance(0.28)
        bg = ImageEnhance.Brightness(bg).enhance(0.32)
        bg = bg.filter(ImageFilter.GaussianBlur(radius=max(14, target_w // 65)))

        # Crisp framed portrait positioned in the right half (clear of left kinetic card)
        fg_max_h = int(canvas_h * 0.80)
        fg_max_w = int(canvas_w * 0.42)
        fg_scale = min(fg_max_w / img.width, fg_max_h / img.height)
        fg_w = max(1, int(img.width * fg_scale))
        fg_h = max(1, int(img.height * fg_scale))
        fg = img.resize((fg_w, fg_h), Image.Resampling.LANCZOS)
        fg = ImageEnhance.Color(fg).enhance(0.55)
        fg = ImageEnhance.Contrast(fg).enhance(1.10)
        fg = ImageEnhance.Brightness(fg).enhance(0.92)

        # Subtle matte border & drop shadow (evidence-board dossier print)
        border = max(6, target_w // 180)
        px = int(canvas_w * 0.67) - fg_w // 2
        py = int(canvas_h * 0.46) - fg_h // 2
        draw_bg = ImageDraw.Draw(bg, "RGBA")
        draw_bg.rectangle(
            [px - border + 10, py - border + 12, px + fg_w + border + 10, py + fg_h + border + 12],
            fill=(0, 0, 0, 145),
        )
        draw_bg.rectangle(
            [px - border, py - border, px + fg_w + border, py + fg_h + border],
            fill=(228, 222, 210, 235),
        )
        bg.paste(fg, (px, py))
        return bg

    # Oversize by 1.32x to allow generous pan/zoom headroom without upscaling artifacts
    scale_cover = max(canvas_w / img.width, canvas_h / img.height)
    # Cap extreme archival scans so memory stays lean
    max_w = int(target_w * 1.65)
    new_w = max(int(img.width * scale_cover), target_w)
    new_h = max(int(img.height * scale_cover), target_h)
    if new_w > max_w and src_ar <= 2.4:
        ratio = max_w / new_w
        new_w = max(target_w, int(new_w * ratio))
        new_h = max(target_h, int(new_h * ratio))

    graded = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    # Subtle documentary color grade: slightly muted saturation, gentle contrast boost
    graded = ImageEnhance.Color(graded).enhance(0.55 if not is_chart_bg else 0.30)
    graded = ImageEnhance.Contrast(graded).enhance(1.08)
    graded = ImageEnhance.Brightness(graded).enhance(0.84 if not is_chart_bg else 0.34)
    if is_chart_bg:
        graded = graded.filter(ImageFilter.GaussianBlur(radius=max(3, target_w // 260)))
    return graded


def make_gradient_backdrop(width: int, height: int, theme: Dict[str, Tuple[int, int, int]]) -> np.ndarray:
    """Build a crisp dark vertical + radial atmospheric gradient with subtle editorial grid."""
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]

    top = np.array(theme["bg_top"], dtype=np.float32)
    bot = np.array(theme["bg_bottom"], dtype=np.float32)
    accent = np.array(theme["accent"], dtype=np.float32)

    img = top[None, None, :] * (1.0 - y[:, :, None]) + bot[None, None, :] * y[:, :, None]

    # Soft off-center radial glow
    dist2 = ((x - 0.50) * 1.1) ** 2 + ((y - 0.42) * 1.35) ** 2
    glow = np.exp(-dist2 * 3.8)[:, :, None] * 0.14
    img = img + accent[None, None, :] * glow

    # Subtle corner vignette
    vdist = ((x - 0.5) * 1.4) ** 2 + ((y - 0.5) * 1.4) ** 2
    vig = np.clip(1.0 - vdist * 0.42, 0.45, 1.0)[:, :, None]
    img = img * vig

    # Fine editorial grid lines (inspired by cinematic-skill slate/blueprint boards)
    grid_color = np.array(theme["subtle_grid"], dtype=np.float32)
    step = max(48, width // 22)
    img[::step, :, :] = img[::step, :, :] * 0.72 + grid_color * 0.28
    img[:, ::step, :] = img[:, ::step, :] * 0.72 + grid_color * 0.28

    return np.clip(img, 0, 255).astype(np.uint8)


def make_vignette_mask(width: int, height: int) -> np.ndarray:
    """Precomputed multiplicative vignette + bottom caption scrim for fast per-frame blend."""
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    vdist = ((x - 0.5) * 1.35) ** 2 + ((y - 0.48) * 1.35) ** 2
    vig = np.clip(1.0 - vdist * 0.52, 0.36, 1.0)
    # Darken bottom 26% for crisp subtitle legibility
    scrim_bot = np.clip((0.92 - y) / 0.28, 0.30, 1.0)
    # Subtle darken top 14% for chapter eyebrow bar
    scrim_top = np.clip((y + 0.08) / 0.20, 0.55, 1.0)
    combined = np.minimum(vig, scrim_bot)
    combined = np.minimum(combined, scrim_top)
    return combined[:, :, None].astype(np.float32)


# ---------------------------------------------------------------------------
# Camera motion (smooth Ken Burns crop)
# ---------------------------------------------------------------------------
def apply_ken_burns(
    img: Image.Image,
    out_w: int,
    out_h: int,
    progress: float,
    camera: Dict[str, Any],
) -> Image.Image:
    movement = str(camera.get("movement", "zoom_in")).lower()
    start_z = float(camera.get("start_zoom", 1.02))
    end_z = float(camera.get("end_zoom", 1.15))
    p = ease_in_out_cubic(progress)

    if movement == "zoom_out" and start_z < end_z:
        start_z, end_z = end_z, start_z
    zoom = start_z + (end_z - start_z) * p
    zoom = max(1.0, zoom)

    src_w, src_h = img.size
    target_ar = out_w / out_h
    src_ar = src_w / src_h

    if src_ar >= target_ar:
        base_h = float(src_h)
        base_w = base_h * target_ar
    else:
        base_w = float(src_w)
        base_h = base_w / target_ar

    crop_w = base_w / zoom
    crop_h = base_h / zoom

    max_dx = max(0.0, src_w - crop_w)
    max_dy = max(0.0, src_h - crop_h)

    # Default center
    cx = 0.5
    cy = 0.5
    if movement == "pan_right":
        cx = 0.15 + 0.70 * p
        cy = 0.48
    elif movement == "pan_left":
        cx = 0.85 - 0.70 * p
        cy = 0.48
    elif movement == "pan_up":
        cx = 0.50
        cy = 0.80 - 0.60 * p
    elif movement == "pan_down":
        cx = 0.50
        cy = 0.20 + 0.60 * p
    elif movement == "drift_in":
        cx = 0.38 + 0.24 * p
        cy = 0.44 + 0.12 * p
    else:  # zoom_in / zoom_out subtle center drift
        cx = 0.50 + 0.04 * (p - 0.5)
        cy = 0.46

    x0 = max_dx * clamp(cx)
    y0 = max_dy * clamp(cy)

    return img.resize(
        (out_w, out_h),
        resample=Image.Resampling.BILINEAR,
        box=(x0, y0, x0 + crop_w, y0 + crop_h),
    )


# ---------------------------------------------------------------------------
# Overlay renderers (Pillow RGBA layer composited smoothly onto RGB frame)
# ---------------------------------------------------------------------------
def draw_top_chrome(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    scene: PreparedScene,
    local_t: float,
    global_progress: float,
    theme: Dict[str, Tuple[int, int, int]],
) -> None:
    s = w / 1280.0
    pad_x = int(42 * s)
    top_y = int(28 * s)

    # Global film progress hairline at very top
    bar_h = max(3, int(4 * s))
    draw.rectangle([0, 0, w, bar_h], fill=rgba(theme["subtle_grid"], 0.65))
    draw.rectangle([0, 0, int(w * clamp(global_progress)), bar_h], fill=rgba(theme["accent"], 0.95))

    alpha = ease_out_cubic(local_t / 0.45)

    chapter = str(scene.data.get("chapter", "")).upper()
    if chapter:
        font_ch = get_font("mono_bold", int(16 * s))
        tw, th = text_size(draw, chapter, font_ch)
        pill_pad_x = int(14 * s)
        pill_pad_y = int(8 * s)
        draw.rounded_rectangle(
            [pad_x, top_y, pad_x + tw + pill_pad_x * 2 + int(12 * s), top_y + th + pill_pad_y * 2],
            radius=int(4 * s),
            fill=rgba(theme["panel"], 0.78 * alpha),
            outline=rgba(theme["accent"], 0.55 * alpha),
            width=max(1, int(1.5 * s)),
        )
        # Small amber marker dot
        dot_r = int(4 * s)
        dot_cx = pad_x + pill_pad_x + dot_r
        dot_cy = top_y + pill_pad_y + th // 2
        draw.ellipse(
            [dot_cx - dot_r, dot_cy - dot_r, dot_cx + dot_r, dot_cy + dot_r],
            fill=rgba(theme["accent"], alpha),
        )
        draw.text(
            (dot_cx + dot_r + int(8 * s), top_y + pill_pad_y - int(1 * s)),
            chapter,
            font=font_ch,
            fill=rgba(theme["ink"], alpha),
        )

    badge = str(scene.data.get("badge", "")).upper()
    if badge:
        font_b = get_font("mono_bold", int(14 * s))
        bw, bh = text_size(draw, badge, font_b)
        bx = w - pad_x - bw - int(22 * s)
        draw.rounded_rectangle(
            [bx, top_y + int(2 * s), w - pad_x, top_y + bh + int(16 * s)],
            radius=int(4 * s),
            fill=rgba(theme["panel"], 0.88 * alpha),
            outline=rgba(theme["panel_border"], 0.72 * alpha),
            width=1,
        )
        draw.text(
            (bx + int(11 * s), top_y + int(8 * s)),
            badge,
            font=font_b,
            fill=rgba(theme["ink"], 0.88 * alpha),
        )


def draw_hero_title(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    kt: Dict[str, Any],
    local_t: float,
    theme: Dict[str, Tuple[int, int, int]],
) -> None:
    s = w / 1280.0
    p = ease_out_cubic((local_t - 0.15) / 0.85)
    if p <= 0.01:
        return
    offset_y = int((1.0 - p) * 28 * s)

    kicker = str(kt.get("kicker", "")).upper()
    headline = str(kt.get("headline", "")).upper()
    subtext = str(kt.get("subtext", ""))

    center_x = w // 2
    cy = int(h * 0.43) + offset_y

    fk = get_font("mono_bold", int(19 * s))
    fh = get_font("serif_bold", int(68 * s))
    fs = get_font("mono_bold", int(17 * s))

    lines = wrap_text(draw, headline, fh, int(w * 0.80)) if headline else []
    line_h = int(76 * s)
    head_h = len(lines) * line_h
    head_w = max((text_size(draw, ln, fh)[0] for ln in lines), default=0)
    sub_w = text_size(draw, subtext, fs)[0] if subtext else 0
    k_w = text_size(draw, kicker, fk)[0] if kicker else 0

    # Frosted dark cinema scrim behind hero title so text pops over bright archival skies
    box_w = min(int(w * 0.90), max(head_w, sub_w, k_w) + int(88 * s))
    box_y0 = cy - head_h // 2 - int(58 * s)
    box_y1 = cy + head_h // 2 + int(68 * s)
    draw.rounded_rectangle(
        [center_x - box_w // 2, box_y0, center_x + box_w // 2, box_y1],
        radius=int(10 * s),
        fill=rgba(theme["panel"], 0.70 * p),
        outline=rgba(theme["panel_border"], 0.38 * p),
        width=1,
    )

    if kicker:
        draw.text((center_x - k_w // 2, box_y0 + int(22 * s)), kicker, font=fk, fill=rgba(theme["accent"], p))

    if lines:
        y0 = cy - head_h // 2 - int(4 * s)
        for line in lines:
            lw, _ = text_size(draw, line, fh)
            draw.text((center_x - lw // 2 + 2, y0 + 3), line, font=fh, fill=rgba((0, 0, 0), 0.75 * p))
            draw.text((center_x - lw // 2, y0), line, font=fh, fill=rgba(theme["ink"], p))
            y0 += line_h
        rule_w = int(260 * s * ease_out_cubic((local_t - 0.35) / 0.75))
        draw.rectangle(
            [center_x - rule_w // 2, y0 + int(8 * s), center_x + rule_w // 2, y0 + int(12 * s)],
            fill=rgba(theme["accent"], 0.96 * p),
        )
        sub_y = y0 + int(24 * s)
    else:
        sub_y = cy

    if subtext:
        p_sub = ease_out_cubic((local_t - 0.55) / 0.75)
        draw.text((center_x - sub_w // 2, sub_y), subtext, font=fs, fill=rgba(theme["ink"], 0.88 * p_sub))


def draw_kinetic_card(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    kt: Dict[str, Any],
    local_t: float,
    scene_dur: float,
    theme: Dict[str, Tuple[int, int, int]],
) -> None:
    s = w / 1280.0
    appear_t = 0.45
    fade_in = ease_out_cubic((local_t - appear_t) / 0.55)
    fade_out = 1.0 - ease_in_out_cubic((local_t - (scene_dur - 0.75)) / 0.55)
    alpha = clamp(fade_in * fade_out)
    if alpha <= 0.01:
        return

    style = str(kt.get("style", "fade_up"))
    dx, dy = 0, 0
    if style == "slide_left":
        dx = int((1.0 - ease_out_cubic((local_t - appear_t) / 0.6)) * -44 * s)
    elif style == "fade_up":
        dy = int((1.0 - ease_out_cubic((local_t - appear_t) / 0.6)) * 28 * s)

    kicker = str(kt.get("kicker", "")).upper()
    stat = str(kt.get("stat", ""))
    stat_label = str(kt.get("stat_label", "")).upper()
    headline = str(kt.get("headline", "")).upper()
    subtext = str(kt.get("subtext", ""))

    # Animate numeric count-up inside stat string
    count_p = ease_out_cubic((local_t - appear_t) / 1.1)
    stat_display = format_number_like(stat, count_p) if stat else ""

    fk = get_font("mono_bold", int(15 * s))
    fstat = get_font("serif_bold", int(64 * s))
    fhead = get_font("serif_bold", int(46 * s))
    flabel = get_font("sans_bold", int(19 * s))
    fsub = get_font("sans", int(17 * s))

    card_w = int(430 * s)
    card_x = int(44 * s) + dx
    inner_w = card_w - int(52 * s)

    # Pre-measure card height dynamically
    total_h = int(34 * s)
    if kicker:
        total_h += int(26 * s)
    if stat_display:
        total_h += int(72 * s)
    elif headline:
        h_lines = wrap_text(draw, headline, fhead, inner_w)
        total_h += len(h_lines) * int(52 * s) + int(6 * s)
    if stat_label:
        total_h += int(28 * s)
    if subtext:
        s_lines = wrap_text(draw, subtext, fsub, inner_w)
        total_h += len(s_lines) * int(23 * s) + int(10 * s)
    total_h += int(18 * s)

    card_y = int(h * 0.56) - total_h + dy
    if card_y < int(96 * s):
        card_y = int(96 * s) + dy

    # Optional accent override ("amber", "teal", "crimson", "slate")
    accent_key = CHART_COLOR_KEYS.get(str(kt.get("accent", "amber")).lower(), "accent")
    accent_col = theme[accent_key]
    draw.rounded_rectangle(
        [card_x, card_y, card_x + card_w, card_y + total_h],
        radius=int(6 * s),
        fill=rgba(theme["panel"], 0.84 * alpha),
        outline=rgba(theme["panel_border"], 0.65 * alpha),
        width=1,
    )
    # Left accent bar
    draw.rectangle(
        [card_x, card_y + int(10 * s), card_x + int(6 * s), card_y + total_h - int(10 * s)],
        fill=rgba(accent_col, 0.96 * alpha),
    )

    tx = card_x + int(28 * s)
    ty = card_y + int(22 * s)

    if kicker:
        draw.text((tx, ty), kicker, font=fk, fill=rgba(accent_col, alpha))
        ty += int(26 * s)

    if stat_display:
        draw.text((tx, ty - int(4 * s)), stat_display, font=fstat, fill=rgba(theme["ink"], alpha))
        ty += int(72 * s)
    elif headline:
        for line in wrap_text(draw, headline, fhead, inner_w):
            draw.text((tx, ty), line, font=fhead, fill=rgba(theme["ink"], alpha))
            ty += int(52 * s)
        ty += int(6 * s)

    if stat_label:
        draw.text((tx, ty), stat_label, font=flabel, fill=rgba(theme["ink"], 0.92 * alpha))
        ty += int(28 * s)

    if subtext:
        draw.line(
            [(tx, ty + int(2 * s)), (tx + int(110 * s), ty + int(2 * s))],
            fill=rgba(accent_col, 0.55 * alpha),
            width=max(1, int(2 * s)),
        )
        ty += int(12 * s)
        for line in wrap_text(draw, subtext, fsub, inner_w):
            draw.text((tx, ty), line, font=fsub, fill=rgba(theme["muted"], alpha))
            ty += int(23 * s)


def draw_line_chart(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    chart: Dict[str, Any],
    local_t: float,
    scene_dur: float,
    theme: Dict[str, Tuple[int, int, int]],
) -> None:
    s = w / 1280.0
    points = chart.get("points", [])
    if len(points) < 2:
        return

    alpha = clamp(ease_out_cubic(local_t / 0.55) * (1.0 - ease_in_out_cubic((local_t - (scene_dur - 0.6)) / 0.45)))
    if alpha <= 0.01:
        return

    panel_x0, panel_y0 = int(68 * s), int(96 * s)
    panel_x1, panel_y1 = w - int(68 * s), int(h - 148 * s)
    draw.rounded_rectangle(
        [panel_x0, panel_y0, panel_x1, panel_y1],
        radius=int(8 * s),
        fill=rgba(theme["panel"], 0.86 * alpha),
        outline=rgba(theme["panel_border"], 0.65 * alpha),
        width=max(1, int(1.5 * s)),
    )

    ftitle = get_font("serif_bold", int(30 * s))
    fsub = get_font("sans", int(16 * s))
    flabel = get_font("mono_bold", int(14 * s))
    fnote = get_font("sans_bold", int(13 * s))

    tx = panel_x0 + int(38 * s)
    ty = panel_y0 + int(24 * s)
    draw.text((tx, ty), str(chart.get("title", "")).upper(), font=ftitle, fill=rgba(theme["ink"], alpha))
    draw.text((tx, ty + int(38 * s)), str(chart.get("subtitle", "")), font=fsub, fill=rgba(theme["muted"], alpha))

    # Plot bounds
    px0 = panel_x0 + int(76 * s)
    px1 = panel_x1 - int(58 * s)
    py0 = panel_y0 + int(112 * s)
    py1 = panel_y1 - int(64 * s)
    pw = max(1, px1 - px0)
    ph = max(1, py1 - py0)

    vals = [float(p.get("value", 0)) for p in points]
    unit = str(chart.get("unit", ""))
    if chart.get("max_value") is not None:
        vmax = max(1.0, float(chart["max_value"]))
    elif unit == "%":
        vmax = max(100.0, max(vals))
    else:
        vmax = max(1.0, max(vals) * 1.15)
    line_col_key = CHART_COLOR_KEYS.get(str(chart.get("color", "amber")).lower(), "accent")
    line_col = theme[line_col_key]
    y_steps = chart.get("y_ticks") or [0, 25, 50, 75, 100]

    # Horizontal gridlines & Y ticks
    if chart.get("y_ticks"):
        for val_tick in y_steps:
            frac_y = clamp(float(val_tick) / vmax)
            gy = int(py1 - frac_y * ph)
            draw.line([(px0, gy), (px1, gy)], fill=rgba(theme["subtle_grid"], 0.85 * alpha), width=1)
            tick_str = f"{int(val_tick) if float(val_tick).is_integer() else val_tick}{unit}"
            tw, th = text_size(draw, tick_str, flabel)
            draw.text((px0 - tw - int(12 * s), gy - th // 2), tick_str, font=flabel, fill=rgba(theme["muted"], 0.85 * alpha))
    else:
        for pct in (0, 25, 50, 75, 100):
            gy = int(py1 - (pct / 100.0) * ph)
            draw.line([(px0, gy), (px1, gy)], fill=rgba(theme["subtle_grid"], 0.85 * alpha), width=1)
            tick_str = f"{int(round(vmax * pct / 100.0))}{unit}"
            tw, th = text_size(draw, tick_str, flabel)
            draw.text((px0 - tw - int(12 * s), gy - th // 2), tick_str, font=flabel, fill=rgba(theme["muted"], 0.85 * alpha))

    # Compute screen coordinates
    coords: List[Tuple[float, float]] = []
    for i, pt in enumerate(points):
        cx = px0 + (i / (len(points) - 1)) * pw
        cy = py1 - (clamp(float(pt.get("value", 0)) / vmax) * ph)
        coords.append((cx, cy))

    # Progress of line reveal over ~70% of narration window
    anim_end = max(2.2, scene_dur * 0.72)
    prog = ease_in_out_cubic((local_t - 0.5) / (anim_end - 0.5))
    exact_idx = prog * (len(coords) - 1)
    full_segs = int(math.floor(exact_idx))
    frac = exact_idx - full_segs

    visible_pts: List[Tuple[float, float]] = list(coords[: full_segs + 1])
    if full_segs < len(coords) - 1:
        x_a, y_a = coords[full_segs]
        x_b, y_b = coords[full_segs + 1]
        visible_pts.append((x_a + (x_b - x_a) * frac, y_a + (y_b - y_a) * frac))

    if len(visible_pts) >= 2:
        # Soft filled area under curve
        poly = [(visible_pts[0][0], py1)] + visible_pts + [(visible_pts[-1][0], py1)]
        draw.polygon(poly, fill=rgba(line_col, 0.16 * alpha))
        # Glow stroke + main stroke
        draw.line(visible_pts, fill=rgba(line_col, 0.35 * alpha), width=max(5, int(10 * s)), joint="curve")
        draw.line(visible_pts, fill=rgba(line_col, 0.98 * alpha), width=max(2, int(4 * s)), joint="curve")

    # Milestone nodes & X-axis labels
    for i, (pt, (cx, cy)) in enumerate(zip(points, coords)):
        lbl = str(pt.get("label", ""))
        lw, _ = text_size(draw, lbl, flabel)
        draw.text((cx - lw / 2, py1 + int(16 * s)), lbl, font=flabel, fill=rgba(theme["muted"], alpha))

        node_p = clamp((exact_idx - i + 0.15) / 0.25)
        if node_p > 0.01:
            r = int((5 + 2 * (1.0 - node_p)) * s)
            col = theme["danger"] if i == len(points) - 1 else line_col
            draw.ellipse([cx - r - 2, cy - r - 2, cx + r + 2, cy + r + 2], fill=rgba(theme["panel"], alpha))
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=rgba(col, node_p * alpha))
            note = str(pt.get("note", ""))
            if note:
                nw, nh = text_size(draw, note, fnote)
                ny = cy - nh - int(24 * s) if cy - nh - int(28 * s) > py0 else cy + int(16 * s)
                nx = clamp(cx - nw / 2, px0 + 4, px1 - nw - 4)
                draw.rounded_rectangle(
                    [nx - int(5 * s), ny - int(3 * s), nx + nw + int(5 * s), ny + nh + int(3 * s)],
                    radius=int(3 * s),
                    fill=rgba(theme["panel"], 0.85 * node_p * alpha),
                )
                draw.text((nx, ny), note, font=fnote, fill=rgba(theme["ink"], 0.95 * node_p * alpha))


def draw_bar_chart(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    chart: Dict[str, Any],
    local_t: float,
    scene_dur: float,
    theme: Dict[str, Tuple[int, int, int]],
) -> None:
    s = w / 1280.0
    bars = chart.get("bars", [])
    if not bars:
        return

    alpha = clamp(ease_out_cubic(local_t / 0.55) * (1.0 - ease_in_out_cubic((local_t - (scene_dur - 0.6)) / 0.45)))
    if alpha <= 0.01:
        return

    panel_x0, panel_y0 = int(68 * s), int(96 * s)
    panel_x1, panel_y1 = w - int(68 * s), int(h - 148 * s)
    draw.rounded_rectangle(
        [panel_x0, panel_y0, panel_x1, panel_y1],
        radius=int(8 * s),
        fill=rgba(theme["panel"], 0.87 * alpha),
        outline=rgba(theme["panel_border"], 0.65 * alpha),
        width=max(1, int(1.5 * s)),
    )

    ftitle = get_font("serif_bold", int(30 * s))
    fsub = get_font("sans", int(16 * s))
    flabel = get_font("sans_bold", int(19 * s))
    fval = get_font("serif_bold", int(28 * s))
    fnote = get_font("mono_bold", int(13 * s))

    tx = panel_x0 + int(38 * s)
    ty = panel_y0 + int(24 * s)
    draw.text((tx, ty), str(chart.get("title", "")).upper(), font=ftitle, fill=rgba(theme["ink"], alpha))
    draw.text((tx, ty + int(38 * s)), str(chart.get("subtitle", "")), font=fsub, fill=rgba(theme["muted"], alpha))

    max_val = float(chart.get("max_value") or max(float(b.get("value", 1)) for b in bars) * 1.1)
    area_top = panel_y0 + int(108 * s)
    area_bot = panel_y1 - int(32 * s)
    row_h = (area_bot - area_top) / len(bars)

    label_x = panel_x0 + int(38 * s)
    bar_x0 = panel_x0 + int(265 * s)
    bar_x1 = panel_x1 - int(175 * s)
    bar_max_w = max(10, bar_x1 - bar_x0)
    bar_h = min(int(42 * s), int(row_h * 0.56))

    for i, bar in enumerate(bars):
        cy = area_top + i * row_h + row_h / 2
        stagger_t = 0.45 + i * 0.55
        p = ease_out_cubic((local_t - stagger_t) / 1.15)
        val = float(bar.get("value", 0))
        color_key = CHART_COLOR_KEYS.get(str(bar.get("color", "amber")).lower(), "accent")
        bar_col = theme[color_key]

        # Label & note
        draw.text((label_x, cy - int(20 * s)), str(bar.get("label", "")), font=flabel, fill=rgba(theme["ink"], alpha))
        note = str(bar.get("note", ""))
        if note:
            draw.text((label_x, cy + int(5 * s)), note, font=fnote, fill=rgba(theme["muted"], 0.9 * alpha))

        # Track background
        by0 = int(cy - bar_h / 2)
        by1 = int(cy + bar_h / 2)
        draw.rounded_rectangle(
            [bar_x0, by0, bar_x1, by1],
            radius=int(4 * s),
            fill=rgba(theme["subtle_grid"], 0.55 * alpha),
        )
        # Animated fill bar
        cur_w = int(bar_max_w * clamp(val / max_val) * p)
        if cur_w > 4:
            draw.rounded_rectangle(
                [bar_x0, by0, bar_x0 + cur_w, by1],
                radius=int(4 * s),
                fill=rgba(bar_col, 0.94 * alpha),
            )

        # Animated count-up number
        val_str = f"{int(round(val * p)):,}"
        draw.text((bar_x1 + int(20 * s), cy - int(16 * s)), val_str, font=fval, fill=rgba(theme["ink"], alpha))


def draw_fallback_editorial(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    scene: PreparedScene,
    local_t: float,
    theme: Dict[str, Tuple[int, int, int]],
) -> None:
    """Clean animated typography + framing marks when an archival image fails to load."""
    s = w / 1280.0
    alpha = ease_out_cubic(local_t / 0.65)
    # Corner registration brackets (documentary evidence-board vibe)
    m = int(42 * s)
    bl = int(26 * s)
    c = rgba(theme["accent"], 0.45 * alpha)
    lw = max(2, int(2 * s))
    for (x, y, sx, sy) in [
        (m, m + int(46 * s), 1, 1),
        (w - m, m + int(46 * s), -1, 1),
        (m, h - int(120 * s), 1, -1),
        (w - m, h - int(120 * s), -1, -1),
    ]:
        draw.line([(x, y), (x + sx * bl, y)], fill=c, width=lw)
        draw.line([(x, y), (x, y + sy * bl)], fill=c, width=lw)

    # Subtle drifting diagonal light line
    sweep = ((local_t * 48) % (w + h)) - h * 0.5
    draw.line(
        [(sweep, 0), (sweep + h * 0.45, h)],
        fill=rgba(theme["accent"], 0.06),
        width=max(2, int(22 * s)),
    )


def draw_captions(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    scene: PreparedScene,
    audio_t: float,
    theme: Dict[str, Tuple[int, int, int]],
) -> None:
    if audio_t < -0.05 or audio_t > scene.audio_duration + 0.35:
        return
    active_chunk: Optional[CaptionChunk] = None
    for ch in scene.captions:
        if ch.start - 0.05 <= audio_t <= ch.end + 0.12:
            active_chunk = ch
            break
    if not active_chunk:
        return

    s = w / 1280.0
    font = get_font("sans_bold", int(24 * s))
    max_text_w = int(w * 0.80)
    lines = wrap_text(draw, active_chunk.text, font, max_text_w)
    if not lines:
        return

    line_h = int(32 * s)
    box_pad_x = int(24 * s)
    box_pad_y = int(12 * s)
    widths = [text_size(draw, ln, font)[0] for ln in lines]
    max_lw = max(widths)
    total_h = len(lines) * line_h

    cx = w // 2
    box_y1 = h - int(42 * s)
    box_y0 = box_y1 - total_h - box_pad_y * 2
    box_x0 = cx - max_lw // 2 - box_pad_x
    box_x1 = cx + max_lw // 2 + box_pad_x

    draw.rounded_rectangle(
        [box_x0, box_y0, box_x1, box_y1],
        radius=int(8 * s),
        fill=rgba((8, 12, 18), 0.78),
        outline=rgba(theme["panel_border"], 0.28),
        width=1,
    )

    # Highlight currently spoken word inside the caption chunk
    word_idx = 0
    for li, ln in enumerate(lines):
        tokens = ln.split()
        lw = widths[li]
        cur_x = cx - lw // 2
        cur_y = box_y0 + box_pad_y + li * line_h
        space_w = text_size(draw, " ", font)[0]
        for tok in tokens:
            is_active = False
            if word_idx < len(active_chunk.words):
                wt = active_chunk.words[word_idx]
                is_active = wt.start - 0.04 <= audio_t <= wt.end + 0.08
            color = theme["accent"] if is_active else theme["ink"]
            draw.text((cur_x + 1, cur_y + 1), tok, font=font, fill=rgba((0, 0, 0), 0.75))
            draw.text((cur_x, cur_y), tok, font=font, fill=rgba(color, 1.0))
            tw = text_size(draw, tok, font)[0]
            cur_x += tw + space_w
            word_idx += 1


def draw_credit(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    scene: PreparedScene,
    local_t: float,
    theme: Dict[str, Tuple[int, int, int]],
) -> None:
    credit = str(scene.data.get("image_credit", ""))
    if not credit or scene.image_failed:
        return
    s = w / 1280.0
    font = get_font("mono_bold", int(11 * s))
    cw, ch = text_size(draw, credit, font)
    alpha = 0.62 * ease_out_cubic(local_t / 0.8)
    draw.text((w - int(24 * s) - cw, h - int(22 * s) - ch // 2), credit, font=font, fill=rgba(theme["muted"], alpha))


# ---------------------------------------------------------------------------
# Single-scene frame rendering
# ---------------------------------------------------------------------------
def render_scene_frame(
    scene: PreparedScene,
    local_t: float,
    global_t: float,
    total_duration: float,
    out_w: int,
    out_h: int,
    theme: Dict[str, Tuple[int, int, int]],
    vignette_mask: np.ndarray,
) -> np.ndarray:
    progress = clamp(local_t / max(0.01, scene.duration))

    if scene.base_image is not None:
        cam = scene.data.get("camera", {})
        bg_pil = apply_ken_burns(scene.base_image, out_w, out_h, progress, cam)
        bg_arr = np.asarray(bg_pil, dtype=np.float32) * vignette_mask
        frame_rgb = np.clip(bg_arr, 0, 255).astype(np.uint8)
        frame = Image.fromarray(frame_rgb, mode="RGB").convert("RGBA")
    else:
        frame = Image.fromarray(scene.fallback_bg, mode="RGB").convert("RGBA")

    overlay = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")

    if scene.base_image is None:
        draw_fallback_editorial(draw, out_w, out_h, scene, local_t, theme)

    visual_type = str(scene.data.get("visual_type", "photo_ken_burns")).lower()
    if visual_type == "chart_line" and scene.data.get("chart"):
        draw_line_chart(draw, out_w, out_h, scene.data["chart"], local_t, scene.duration, theme)
    elif visual_type == "chart_bar" and scene.data.get("chart"):
        draw_bar_chart(draw, out_w, out_h, scene.data["chart"], local_t, scene.duration, theme)
    elif visual_type in ("photo_hero", "hero_title") and scene.data.get("kinetic_text"):
        draw_hero_title(draw, out_w, out_h, scene.data["kinetic_text"], local_t, theme)
    elif scene.data.get("kinetic_text"):
        draw_kinetic_card(draw, out_w, out_h, scene.data["kinetic_text"], local_t, scene.duration, theme)

    draw_top_chrome(draw, out_w, out_h, scene, local_t, global_t / max(0.1, total_duration), theme)
    draw_captions(draw, out_w, out_h, scene, local_t - scene.lead_in, theme)
    draw_credit(draw, out_w, out_h, scene, local_t, theme)

    composited = Image.alpha_composite(frame, overlay).convert("RGB")
    return np.asarray(composited, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Timeline preparation & assembly
# ---------------------------------------------------------------------------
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
            raise ValueError(f"Unrecognized resolution spec: {spec}")
        w, h = int(m.group(1)), int(m.group(2))
    else:
        return 1280, 720
    # libx264 yuv420p requires even dimensions
    return w - (w % 2), h - (h % 2)


def prepare_scenes(
    script: Dict[str, Any],
    out_w: int,
    out_h: int,
    theme: Dict[str, Tuple[int, int, int]],
    cache_dir: Path,
    voice_override: Optional[str],
    no_cache: bool,
    mock_audio: bool,
) -> Tuple[List[PreparedScene], float]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    voice = voice_override or str(script.get("voice", "en-US-ChristopherNeural"))
    voice_rate = str(script.get("voice_rate", "-2%"))
    voice_pitch = str(script.get("voice_pitch", "+0Hz"))
    default_lead_in = float(script.get("lead_in_seconds", 0.4))
    default_lead_out = float(script.get("lead_out_seconds", 0.6))
    default_trans_dur = float(script.get("transition_duration", 0.6))

    fallback_bg = make_gradient_backdrop(out_w, out_h, theme)
    scenes_raw = script.get("scenes", [])
    if not scenes_raw:
        raise ValueError("script.json contains no scenes")

    prepared: List[PreparedScene] = []
    cursor = 0.0

    for idx, sc in enumerate(scenes_raw):
        sid = sc.get("id", f"scene_{idx + 1:02d}")
        narration = str(sc.get("narration", "")).strip()
        if not narration:
            raise ValueError(f"Scene '{sid}' is missing narration text")
        spoken = str(sc.get("spoken", "")).strip() or narration

        print(f"[{idx + 1}/{len(scenes_raw)}] Preparing {sid}...")
        audio_path, audio_dur, word_timings = generate_tts(
            text=spoken,
            voice=voice,
            rate=voice_rate,
            pitch=voice_pitch,
            cache_dir=cache_dir,
            no_cache=no_cache,
            mock_audio=mock_audio,
        )
        print(f"  [TTS] {audio_dur:.2f}s ({len(word_timings)} timing markers)")

        lead_in = float(sc.get("lead_in_seconds", default_lead_in))
        lead_out = float(sc.get("lead_out_seconds", default_lead_out))
        scene_dur = lead_in + audio_dur + lead_out

        visual_type = str(sc.get("visual_type", "photo_ken_burns")).lower()
        is_chart_bg = visual_type in ("chart_line", "chart_bar")
        img_url = str(sc.get("image_url", "")).strip()
        raw_img = download_image(img_url, cache_dir, no_cache=no_cache) if img_url else None
        graded_img = grade_archival_image(raw_img, out_w, out_h, is_chart_bg) if raw_img else None
        if raw_img is not None:
            print(f"  [IMG] Loaded {raw_img.width}x{raw_img.height} -> graded {graded_img.width}x{graded_img.height}")

        captions = build_caption_chunks(narration, word_timings, audio_dur)
        trans_in = str(sc.get("transition", "crossfade")).lower()
        trans_dur = min(float(sc.get("transition_duration", default_trans_dur)), scene_dur * 0.35)

        prepared.append(
            PreparedScene(
                index=idx,
                data=sc,
                audio_path=audio_path,
                audio_duration=audio_dur,
                lead_in=lead_in,
                lead_out=lead_out,
                start_time=cursor,
                duration=scene_dur,
                base_image=graded_img,
                image_failed=(raw_img is None),
                captions=captions,
                fallback_bg=fallback_bg,
                transition_in=trans_in,
                transition_duration=trans_dur,
            )
        )
        cursor += scene_dur

    return prepared, cursor


def render_documentary(
    script_path: Path,
    output_path: Path,
    work_dir: Path,
    resolution_override: Optional[str] = None,
    fps_override: Optional[int] = None,
    voice_override: Optional[str] = None,
    no_cache: bool = False,
    mock_audio: bool = False,
    preview_dir: Optional[Path] = None,
) -> None:
    script = json.loads(script_path.read_text(encoding="utf-8"))
    title = script.get("title", "Documentary")
    theme_name = str(script.get("theme", "slate")).lower()
    theme = THEMES.get(theme_name, THEMES["slate"])
    out_w, out_h = parse_resolution(resolution_override or script.get("resolution", [1280, 720]))
    fps = int(fps_override or script.get("fps", 24))

    print(f"=== Rendering '{title}' | {out_w}x{out_h} @ {fps}fps | theme={theme_name} ===")
    scenes, total_duration = prepare_scenes(
        script=script,
        out_w=out_w,
        out_h=out_h,
        theme=theme,
        cache_dir=work_dir,
        voice_override=voice_override,
        no_cache=no_cache,
        mock_audio=mock_audio,
    )
    print(f"Total documentary duration: {total_duration:.2f}s across {len(scenes)} scenes")

    vignette_mask = make_vignette_mask(out_w, out_h)

    def make_frame(t: float) -> np.ndarray:
        t = clamp(t, 0.0, total_duration - 1e-4)
        # Find active scene
        idx = len(scenes) - 1
        for i, sc in enumerate(scenes):
            if t < sc.start_time + sc.duration:
                idx = i
                break
        sc = scenes[idx]
        local_t = t - sc.start_time
        frame = render_scene_frame(sc, local_t, t, total_duration, out_w, out_h, theme, vignette_mask)

        # Opening fade-in from black
        if idx == 0 and local_t < 0.7:
            k = ease_out_cubic(local_t / 0.7)
            frame = np.clip(frame.astype(np.float32) * k, 0, 255).astype(np.uint8)
        # Closing fade-out to black
        elif idx == len(scenes) - 1 and (sc.duration - local_t) < 0.9:
            k = ease_out_cubic((sc.duration - local_t) / 0.9)
            frame = np.clip(frame.astype(np.float32) * k, 0, 255).astype(np.uint8)
        # Inter-scene transitions
        elif idx > 0 and local_t < sc.transition_duration:
            td = max(0.05, sc.transition_duration)
            u = local_t / td
            if sc.transition_in == "dip_to_black":
                k = ease_out_cubic(u)
                frame = np.clip(frame.astype(np.float32) * k, 0, 255).astype(np.uint8)
            else:
                prev_sc = scenes[idx - 1]
                prev_frame = render_scene_frame(
                    prev_sc, prev_sc.duration, t, total_duration, out_w, out_h, theme, vignette_mask
                )
                k = ease_in_out_cubic(u)
                blended = prev_frame.astype(np.float32) * (1.0 - k) + frame.astype(np.float32) * k
                frame = np.clip(blended, 0, 255).astype(np.uint8)

        # Dip-to-black tail of previous scene
        if idx < len(scenes) - 1:
            next_sc = scenes[idx + 1]
            if next_sc.transition_in == "dip_to_black":
                rem = sc.duration - local_t
                td = max(0.05, next_sc.transition_duration)
                if rem < td:
                    k = ease_out_cubic(rem / td)
                    frame = np.clip(frame.astype(np.float32) * k, 0, 255).astype(np.uint8)

        return frame

    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        for sc in scenes:
            sample_t = sc.start_time + sc.duration * 0.58
            img = Image.fromarray(make_frame(sample_t))
            out_png = preview_dir / f"{sc.index + 1:02d}_{sc.data.get('id', 'scene')}.png"
            img.save(out_png)
        print(f"Saved {len(scenes)} preview keyframes to {preview_dir}")

    audio_clips: List[Any] = []
    video_clip = None
    final_clip = None
    try:
        for sc in scenes:
            ac = AudioFileClip(str(sc.audio_path))
            ac = set_clip_start(ac, sc.start_time + sc.lead_in)
            audio_clips.append(ac)
        composite_audio = CompositeAudioClip(audio_clips)

        video_clip = VideoClip(make_frame, duration=total_duration)
        final_clip = set_clip_audio(video_clip, composite_audio)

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
        if final_clip is not None and final_clip is not video_clip:
            try:
                final_clip.close()
            except Exception:
                pass
        if video_clip is not None:
            try:
                video_clip.close()
            except Exception:
                pass
        for ac in audio_clips:
            try:
                ac.close()
            except Exception:
                pass

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"=== Done! Rendered {output_path} ({size_mb:.2f} MB, {total_duration:.1f}s) ===")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Zero-API programmatic documentary video engine (edge-tts + Pillow + MoviePy/FFmpeg)."
    )
    parser.add_argument("--script", type=Path, default=Path("script.json"), help="Path to script.json")
    parser.add_argument("--output", type=Path, default=Path("output.mp4"), help="Output MP4 path")
    parser.add_argument("--work-dir", type=Path, default=Path(".render_cache"), help="Cache dir for audio/images")
    parser.add_argument("--resolution", type=str, default=None, help="Override resolution: 720p, 1080p, or WxH")
    parser.add_argument("--fps", type=int, default=None, help="Override frames per second")
    parser.add_argument("--voice", type=str, default=None, help="Override edge-tts voice name")
    parser.add_argument("--no-cache", action="store_true", help="Re-download images and re-synthesize audio")
    parser.add_argument("--mock-audio", action="store_true", help="Use silent placeholder audio (offline testing only)")
    parser.add_argument("--preview-frames", type=Path, default=None, help="Optional dir to save mid-scene PNG frames")
    args = parser.parse_args()

    render_documentary(
        script_path=args.script,
        output_path=args.output,
        work_dir=args.work_dir,
        resolution_override=args.resolution,
        fps_override=args.fps,
        voice_override=args.voice,
        no_cache=args.no_cache,
        mock_audio=args.mock_audio,
        preview_dir=args.preview_frames,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
