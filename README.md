# AI-Cinematic-Videos

Programmatic, fast-paced documentary video generator powered by **Google Gemini Expressive TTS** (`google-genai` SDK), **rapid micro-cut visual layouts**, a **dynamic theme engine**, and **real CC0 cinematic SFX & ambient music**.

## Pipeline

| File | Role |
| --- | --- |
| `script.json` | Documentary blueprint: `theme` block, locked default `voice` (`Charon`), `narrator_persona`, optional per-scene `speaker`, subtle `voice_direction`, `max_beat_duration` (`4.0s`), Hinglish narration, and rapid 2.5–4s `beats`. |
| `render_video.py` | Renders expressive narration with `gemini-3.8-flash-tts` (fallback `gemini-3.8-flash-lite-tts`), enforces consistent `Charon` narrator identity (switching only when a scene sets a different `speaker`), auto-splits any beat over `max_beat_duration`, mixes mastered CC0 WAV SFX from `assets/sfx/` with FFmpeg `-16 LUFS` loudnorm, and builds `output.mp4` via `Pillow`, `MoviePy`, and `FFmpeg`. |
| `assets/sfx/` | Mastered CC0 1.0 audio assets (`ambient_bed.wav`, `whoosh.wav`, `boom.wav`, `tick.wav`) — zero procedural static/noise. See `assets/sfx/LICENSES.md`. |
| `.github/workflows/auto_render.yml` | Auto-triggers on pushes to `main` updating `script.json`, `render_video.py`, or `requirements.txt`. Reads `GEMINI_API_KEY` from GitHub Secrets, renders `output.mp4`, and publishes a downloadable **GitHub Release**. |
| `requirements.txt` | `google-genai>=3.8.0`, `moviepy>=2.0.0`, `Pillow>=10.0.0`, `numpy>=1.24.0`. |

## Visual & Audio Features

- **Locked Narrator Identity + Multi-Character Support**: Defaults every scene to `Charon` with a shared `narrator_persona` lock prompt so vocal timbre never drifts mid-video. Add `"speaker": "Kore"` (or `"Puck"`, etc.) on a scene to voice a distinct character or quote.
- **Dynamic Theme Engine**: Configure `primary_bg`, `secondary_bg`, `accent_color`, `secondary_color`, `bg_pattern` (`radar_grid`, `film_grain`, `floating_particles`, `blueprint_lines`), and `transition_style` (`whip_pan`, `zoom_punch`, `slide_cut`, `flash`).
- **Fast-Paced Micro-Cut Layouts (≤ 4.0s per beat)**:
  - `full_image_zoom` — Punchy Ken Burns motion with tactical corner reticles & hero title scrims.
  - `split_screen` — Framed archival image on left/right with stacked animated keywords on the opposite half.
  - `stat_counter` — Giant glowing pulsing counter with animated numeric count-up.
  - `evidence_card` — Classified dossier card with animated multi-line marker highlight sweep.
- **Mastered CC0 Audio Engine**: Loads real recordings from `assets/sfx/`, loops `ambient_bed.wav` with equal-power crossfades (~11% volume), RMS-normalizes VO per scene, layers smooth `whoosh`, `boom`, and `tick` cues, and runs an FFmpeg `loudnorm` pass (`-16 LUFS`, `-1.5 dBTP`).

## Run Locally

```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your-key"
python render_video.py --script script.json --output output.mp4
```

For quick offline visual QA without spending API calls:

```bash
python render_video.py --script script.json --output preview.mp4 --mock-audio --preview-frames preview_frames/
```