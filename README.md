# AI-Cinematic-Videos (Zero-API Documentary Generator)

A **Zero-API** programmatic documentary video engine inspired by [Moh4696/cinematic-skill](https://github.com/Moh4696/cinematic-skill).

**No external LLM API keys** (OpenAI, Gemini, Anthropic, etc.) are used inside the Python renderer. Antigravity (or you) writes `script.json` directly, pushes it to `main`, and GitHub Actions automatically renders a finished MP4 documentary and publishes it as a downloadable **GitHub Release** for your phone or desktop.

## Architecture

| File | Role |
| --- | --- |
| `script.json` | Documentary data: title, theme, voice, narration per scene, visual cues, animated chart data, camera moves, and Wikimedia Commons public-domain URLs. |
| `render_video.py` | Local Python engine using `edge-tts` (free voiceover + word timings), `Pillow`, `NumPy`, `MoviePy` (v1/v2 compatible), and `FFmpeg` to render `output.mp4`. |
| `.github/workflows/auto_render.yml` | Runs automatically whenever `script.json` is pushed to `main` (or manually via `workflow_dispatch`), renders `output.mp4`, and publishes a new GitHub Release via `softprops/action-gh-release@v2`. |
| `requirements.txt` | Python dependencies (`edge-tts`, `moviepy`, `Pillow`, `numpy`). |

## Sample Included

- **How the Titanic Sank** — 8-scene archival documentary featuring:
  - Public-domain Wikimedia Commons photographs & 1911 engineering side plan
  - Smooth Ken Burns pan/zoom camera movements
  - Hero title card & kinetic stat callout cards with animated count-up
  - Animated **160-Minute Sinking Curve** (`chart_line`)
  - Animated **Souls Aboard vs. Survival Reality** bar comparison (`chart_bar`)
  - Synced word-highlighted captions and `crossfade` / `dip_to_black` transitions
  - Procedural dark-gradient + animated typography fallback whenever an image fails to download

## Supported Options in `script.json`

- **Themes**: `slate` (default), `night`, `charcoal`, `blueprint`
- **Resolutions**: `[1280, 720]` (720p, default) or `[1920, 1080]` (1080p)
- **Visual types**: `photo_hero`, `photo_ken_burns`, `chart_line`, `chart_bar`
- **Camera movements**: `zoom_in`, `zoom_out`, `pan_left`, `pan_right`, `pan_up`, `pan_down`, `drift_in`
- **Transitions**: `crossfade`, `dip_to_black`
- **Kinetic card accents**: `amber`, `teal`, `crimson`, `slate`

## Run Locally

```bash
pip install -r requirements.txt
# Ensure ffmpeg is installed (e.g. sudo apt-get install -y ffmpeg)
python render_video.py --script script.json --output output.mp4
```

Optional flags:

```bash
python render_video.py --resolution 1080p --fps 30 --preview-frames preview_frames/
```