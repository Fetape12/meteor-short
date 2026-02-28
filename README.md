# meteor-short

A 12-second CGI short film of a meteor impacting Earth — rendered entirely in Python using ModernGL. No Unity, no Blender, no Unreal Engine.

## What it renders

- Earth with procedural continents, ocean, night city lights, cloud layer, and ocean specular
- Atmospheric scattering (Rayleigh-approximate) with visible terminator and sunset rim
- Procedural starfield
- Meteor with emissive heating, plasma trail, and billboard segments
- Impact: crater decal, flash, expanding shockwave ring, GPU-instanced debris and dust
- Post: ACES tonemapping, bloom, vignette, optional film grain

## Requirements

- Python 3.10+
- GPU with OpenGL 3.3 support (integrated GPU is fine)
- ffmpeg (for video assembly, external)

## Install

```bash
cd C:\Users\felip\Documents\meteor-short
python -m venv venv

# Windows (Git Bash)
source venv/Scripts/activate

# Windows (CMD / PowerShell)
# venv\Scripts\activate

pip install -r requirements.txt
```

## Textures

### Option A — Procedural (no downloads, recommended for first run)

```bash
python generate_textures.py
```

Generates 4 textures in `assets/textures/` using fractal noise (~15s at 4096x2048).

### Option B — NASA textures (best quality)

See `assets/README.md` for download links and placement instructions.

## Render

```bash
# Full 12-second film (288 frames @ 4K — takes several minutes)
python main.py

# MVP / quick test — first 3 seconds (72 frames)
python main.py --end-frame 71

# Impact sequence only
python main.py --start-frame 200 --end-frame 287

# Custom config
python main.py --config my_config.json
```

Output frames saved to `output/frames/frame_NNNNN.png`.

## Assemble video with ffmpeg

```bash
# H.264 MP4 (universal compatibility)
ffmpeg -r 24 -i output/frames/frame_%05d.png \
       -c:v libx264 -crf 18 -pix_fmt yuv420p \
       output/meteor_short.mp4

# ProRes (higher quality, for editing software)
ffmpeg -r 24 -i output/frames/frame_%05d.png \
       -c:v prores_ks -profile:v 3 \
       output/meteor_short.mov

# Preview at 1080p (faster encode)
ffmpeg -r 24 -i output/frames/frame_%05d.png \
       -vf "scale=1920:1080" \
       -c:v libx264 -crf 20 -pix_fmt yuv420p \
       output/preview_1080p.mp4

# From a specific frame range (e.g. frames 200-287)
ffmpeg -r 24 -start_number 200 \
       -i output/frames/frame_%05d.png \
       -frames:v 88 \
       -c:v libx264 -crf 18 -pix_fmt yuv420p \
       output/impact_sequence.mp4
```

## Configure

Edit `config.json` to customise:

| Key | Description | Default |
|-----|-------------|---------|
| `width` / `height` | Resolution | 3840 x 2160 |
| `fps` | Frames per second | 24 |
| `duration_seconds` | Total length | 12 |
| `camera.orbit_speed_deg_per_sec` | Earth orbit speed | 8.0 |
| `camera.start_distance` | Camera distance (start) | 3.5 |
| `camera.handheld_strength` | Subtle camera jitter | 0.0008 |
| `meteor.start_pos` | Meteor start position | [3.0, 2.0, 1.5] |
| `meteor.entry_frame` | Frame atmosphere entry begins | 60 |
| `meteor.impact_frame` | Frame of impact | 215 |
| `meteor.glow_max_intensity` | Peak emissive glow | 8.0 |
| `impact.lat_deg` / `lon_deg` | Impact location | 20 N, 45 E |
| `impact.debris_count` | Number of debris particles | 800 |
| `bloom.threshold` | Bloom trigger luminance | 1.2 |
| `bloom.strength` | Bloom intensity | 0.6 |
| `post.tonemap` | Tonemapping curve | `"aces"` |
| `post.vignette_strength` | Edge darkening | 0.4 |
| `post.grain_strength` | Film grain amount | 0.02 |

## Architecture

```
Render pipeline (per frame):

  Pass 1  Scene -> HDR float32 FBO (3840x2160)
          Stars (procedural, additive)
          Earth sphere (day/night/clouds/specular + crater decal)
          Atmosphere shell (Rayleigh-approximate, additive)
          Meteor mesh (emissive glow, ablation heating)
          Plasma trail (billboard segments, additive)
          Shockwave ring (expanding quad, additive)
          Particles (GPU-instanced debris + dust, additive)

  Pass 2  Bloom threshold -> half-res FBO (1920x1080)
          Extract bright pixels above luminance threshold

  Pass 3  Separable Gaussian blur (4 passes)
          Horizontal then vertical, repeated for radius

  Pass 4  Composite -> uint8 FBO
          scene + bloom, ACES tonemap, vignette, film grain, gamma
          Read pixels -> numpy -> Pillow -> PNG
```

## Project structure

```
meteor-short/
├── main.py                 # Render orchestrator
├── generate_textures.py    # Pre-generate procedural textures
├── config.json             # All parameters
├── requirements.txt
├── renderer/
│   ├── animation.py        # Keyframe interpolation
│   ├── camera.py           # Orbital camera with handheld jitter
│   ├── config_loader.py    # JSON config loader + validation
│   ├── context.py          # ModernGL standalone context
│   ├── fbo.py              # Framebuffer object helpers
│   ├── geometry.py         # Icosphere, quads, billboard generation
│   ├── particles.py        # CPU particle system (GPU instancing)
│   └── pipeline.py         # Multi-pass RenderPipeline
├── shaders/
│   ├── earth.vert/frag     # Day/night/clouds/specular/crater
│   ├── atmosphere.vert/frag
│   ├── meteor.vert/frag
│   ├── trail.vert/frag
│   ├── particles.vert/frag
│   ├── shockwave.vert/frag
│   ├── stars.vert/frag
│   ├── bloom_threshold.frag
│   ├── bloom_blur.frag
│   ├── post.frag           # ACES + vignette + grain
│   └── screen.vert         # Shared fullscreen quad vertex shader
├── assets/
│   ├── README.md
│   └── textures/           # Procedural or NASA textures
├── tests/
│   ├── test_animation.py
│   ├── test_config.py
│   ├── test_context.py
│   └── test_geometry.py
└── output/frames/          # Rendered PNG sequence
```

## Run tests

```bash
pytest tests/ -v
```

## Tips

- **Speed**: Start at `"subdivisions": 3` and `"width": 1920` for fast iteration, bump to 5 and 3840 for final render.
- **Textures**: Run `generate_textures.py` once; the renderer re-uses the saved JPEGs on subsequent runs.
- **Impact location**: Change `impact.lat_deg` and `impact.lon_deg` in `config.json` to move the impact site.
- **Dramatic**: Increase `meteor.glow_max_intensity` to 12+ for a brighter fireball.
