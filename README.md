# AI-Cinematic-Videos

Programmatic, fast-paced documentary video generator powered by **Google Gemini Expressive TTS** (`google-genai` SDK), **rapid micro-cut visual layouts**, a **dynamic theme engine**, and **procedural royalty-free SFX & ambient soundscapes**.

## Pipeline

| File | Role |
| --- | --- |
| `script.json` | Documentary blueprint: `theme` block, `voice` (`Charon`/`Fenrir`), per-scene `voice_direction`, inline emotional cues (`[sigh]`, `[gasp]`, `[chuckle]`, `[short pause]`), Hinglish narration, and rapid 2.5–4s `beats`. |
| `render_video.py` | Renders expressive narration with `gemini-3.8-flash-tts` (fallback `gemini-3.8-flash-lite-tts`), synthesizes procedural SFX (`whoosh`, `tick`, `boom`) and dark ambient drone via `numpy`/`scipy`, and builds `output.mp4` via `Pillow`, `MoviePy`, and `FFmpeg`. |
| `.github/workflows/auto_render.yml` | Auto-triggers on pushes to `main` updating `script.json`, `render_video.py`, or `requirements.txt`. Reads `GEMINI_API_KEY` from GitHub Secrets, renders `output.mp4`, and publishes a downloadable **GitHub Release**. |
| `requirements.txt` | `google-genai>=3.8.0`, `moviepy>=2.0.0`, `Pillow>=10.0.0`, `numpy>=1.24.0`, `scipy>=1.11.0`. |

## Visual Features

- **Dynamic Theme Engine**: Configure `primary_bg`, `secondary_bg`, `accent_color`, `secondary_color`, `bg_pattern` (`radar_grid`, `film_grain`, `floating_particles`, `blueprint_lines`), and `transition_style` (`whip_pan`, `zoom_punch`, `slide_cut`, `flash`).
- **Fast-Paced Micro-Cut Layouts (2.5–4s per beat)**:
  - `full_image_zoom` — Punchy Ken Burns motion with tactical corner reticles & hero title scrims.
  - `split_screen` — Framed archival image on left/right with stacked animated keywords on the opposite half.
  - `stat_counter` — Giant glowing pulsing counter with animated numeric count-up.
  - `evidence_card` — Classified dossier card with animated multi-line marker highlight sweep.
- **Procedural Audio Engine**: 44.1 kHz stereo WAV synthesis mixing a low ambient suspense drone (~11% volume) + periodic sonar pings, transition whooshes, stat ticks, and cinematic sub-booms cleanly beneath the Gemini voiceover.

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