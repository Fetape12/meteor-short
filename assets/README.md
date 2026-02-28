# Assets — Earth Textures

Place texture files in `assets/textures/`.
The renderer auto-detects them by filename. Missing files fall back to procedural generation.

## Option A — Pre-generate procedural textures (no downloads)

```bash
python generate_textures.py
```

Generates all 4 textures using fractal noise (looks good, 100% code-based).

## Option B — Use real NASA textures (best quality)

| Filename | Description | Recommended source |
|----------|-------------|-------------------|
| `earth_day.jpg`      | Day-side albedo (land/ocean) | NASA Blue Marble |
| `earth_night.jpg`    | Night city lights (emissive) | NASA Black Marble |
| `earth_clouds.jpg`   | Cloud layer (grayscale)      | NASA cloud map |
| `earth_specular.jpg` | Ocean gloss/specular mask    | NASA water mask |

### Download links (free, public domain)

- **Blue Marble** (day): https://visibleearth.nasa.gov/collection/1484/blue-marble-next-generation
  → Download any month's `world.topo.bathy.*.jpg` at 8192×4096 or 4096×2048

- **Black Marble** (night lights): https://visibleearth.nasa.gov/view.php?id=79765
  → `BlackMarble_*.jpg`

- **Cloud map**: https://visibleearth.nasa.gov/view.php?id=57747
  → Grayscale cloud texture

- **Alternative (all-in-one)**: https://www.solarsystemscope.com/textures/
  → Free high-res Earth textures in one download

### After downloading

Rename files to match the expected names and place them in `assets/textures/`:

```
assets/
└── textures/
    ├── earth_day.jpg
    ├── earth_night.jpg
    ├── earth_clouds.jpg
    └── earth_specular.jpg
```

Any size works (the renderer resizes to 2048×1024 internally).
The `.gitignore` excludes these files from git.
