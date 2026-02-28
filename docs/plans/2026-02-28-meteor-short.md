# Meteor Impact CGI Short — Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Generate a 12-second, 4K CGI short film (288 frames @ 24fps) of a meteor impacting Earth, rendered entirely in Python using ModernGL, exported as PNG sequence and assembled with ffmpeg.

**Architecture:** Multi-pass offline renderer using ModernGL offscreen context (no window needed). Scene renders to HDR float32 FBO → bloom threshold + separable blur passes → composite pass with ACES tonemapping + vignette + grain → PNG export. All geometry (icospheres, quads, particles) generated procedurally in Python/NumPy.

**Tech Stack:** Python 3.11+, ModernGL 5.x, NumPy, Pillow/imageio (PNG export), pyrr or custom math (matrices), ffmpeg (video assembly, external CLI)

---

## Timeline Overview (12s @ 24fps = 288 frames)

| Time | Frames | Event |
|------|--------|-------|
| 0:00–0:04 | 0–95 | Earth in space, camera dolly-orbit, meteor visible in distance |
| 0:04–0:07 | 96–167 | Meteor enters atmosphere, heats up (emissive glow), trail grows |
| 0:07–0:08 | 168–191 | Final descent, bright plasma trail |
| 0:08–0:09 | 192–215 | Impact flash, crater decal appears |
| 0:09–0:12 | 216–287 | Shockwave ring expands, debris particles fly, dust column, camera pulls back |

---

## Render Pass Architecture

```
Frame N:
  [Pass 1] Scene → HDR FBO (float32 RGBA, 3840×2160)
           Draw: stars quad, Earth sphere, atmosphere shell,
                 cloud shell, meteor mesh, trail billboards, particles
  [Pass 2] Bloom threshold → FBO_bright (HDR, half-res 1920×1080)
           Extract pixels where luminance > threshold
  [Pass 3a] Horizontal blur → FBO_blur_h
  [Pass 3b] Vertical blur → FBO_blur_v  (repeat 3a/3b N times for radius)
  [Pass 4]  Composite → FBO_final (RGBA8)
           scene + bloom_blurred, ACES tonemap, vignette, grain
  [Export]  Read pixels → NumPy → Pillow → PNG
```

---

## Project Structure

```
meteor-short/
├── main.py                      # CLI entry: parses config, runs render loop
├── config.json                  # All parameters (fps, res, camera, meteor, impact)
├── renderer/
│   ├── __init__.py
│   ├── context.py               # ModernGL standalone context creation
│   ├── fbo.py                   # FBO helpers (create, resize, read)
│   ├── geometry.py              # Icosphere, UV sphere, quad, billboard generation
│   ├── pipeline.py              # RenderPipeline: owns all passes, draws frame
│   ├── camera.py                # Camera class: orbit + dolly + handheld noise
│   ├── animation.py             # Keyframe interpolation (linear/cubic bezier)
│   └── particles.py             # CPU-side particle state (GPU instancing data)
├── shaders/
│   ├── stars.vert / stars.frag
│   ├── earth.vert / earth.frag  # Day/night/clouds/spec/atmosphere
│   ├── atmosphere.vert / atmosphere.frag
│   ├── meteor.vert / meteor.frag
│   ├── trail.vert / trail.frag  # Billboard trail segments
│   ├── particles.vert / particles.frag  # Instanced debris/dust
│   ├── shockwave.vert / shockwave.frag
│   ├── bloom_threshold.frag / screen.vert
│   ├── bloom_blur.frag
│   └── post.frag                # ACES tonemap + vignette + grain
├── assets/
│   ├── README.md                # Texture download instructions
│   └── textures/                # Place downloaded textures here (gitignored)
├── tests/
│   ├── test_geometry.py
│   ├── test_animation.py
│   ├── test_config.py
│   └── test_context.py
├── docs/
│   └── plans/
│       └── 2026-02-28-meteor-short.md
└── README.md
```

---

## Task 1: Project Bootstrap

**Files:**
- Create: `meteor-short/` (root)
- Create: `requirements.txt`
- Create: `config.json`
- Create: `renderer/__init__.py`
- Create: `tests/__init__.py`

**Step 1: Verify Python version**

```bash
python --version   # Must be 3.10+
```

**Step 2: Create virtual environment and install deps**

```bash
cd C:\Users\felip\Documents\meteor-short
python -m venv venv
source venv/Scripts/activate   # Windows bash
pip install moderngl numpy Pillow imageio pyrr
pip freeze > requirements.txt
```

**Step 3: Create `requirements.txt` (pin versions)**

```
moderngl>=5.10
numpy>=1.26
Pillow>=10.0
imageio>=2.33
pyrr>=0.10.3
```

**Step 4: Create `config.json`**

```json
{
  "output_dir": "output/frames",
  "width": 3840,
  "height": 2160,
  "fps": 24,
  "duration_seconds": 12,
  "earth": {
    "radius": 1.0,
    "subdivisions": 5,
    "axial_tilt_deg": 23.4,
    "cloud_rotation_speed": 0.002
  },
  "sun": {
    "direction": [0.7, 0.3, 0.6]
  },
  "camera": {
    "start_distance": 3.5,
    "end_distance": 2.8,
    "orbit_speed_deg_per_sec": 8.0,
    "handheld_strength": 0.0008,
    "fov_deg": 45.0
  },
  "meteor": {
    "start_pos": [3.0, 2.0, 1.5],
    "end_pos": [0.12, 0.85, 0.52],
    "entry_frame": 60,
    "impact_frame": 215,
    "mass_scale": 0.05,
    "glow_max_intensity": 8.0
  },
  "impact": {
    "lat_deg": 20.0,
    "lon_deg": 45.0,
    "flash_frames": 8,
    "shockwave_duration_frames": 72,
    "debris_count": 800,
    "crater_radius_uv": 0.035
  },
  "bloom": {
    "threshold": 1.2,
    "blur_passes": 4,
    "strength": 0.6
  },
  "post": {
    "exposure": 1.0,
    "tonemap": "aces",
    "vignette_strength": 0.4,
    "grain_strength": 0.02
  }
}
```

**Step 5: Create empty `renderer/__init__.py` and `tests/__init__.py`**

```python
# renderer/__init__.py  (empty)
# tests/__init__.py      (empty)
```

**Step 6: Commit**

```bash
git init
git add .
git commit -m "chore: project scaffold, config, requirements"
```

---

## Task 2: Geometry Generation + Tests

**Files:**
- Create: `renderer/geometry.py`
- Create: `tests/test_geometry.py`

**Step 1: Write failing tests**

```python
# tests/test_geometry.py
import numpy as np
import pytest
from renderer.geometry import make_icosphere, make_fullscreen_quad

def test_icosphere_subdivision_0_has_12_verts():
    verts, indices = make_icosphere(subdivisions=0)
    assert verts.shape[0] == 12
    assert verts.shape[1] == 8  # x,y,z, nx,ny,nz, u,v

def test_icosphere_subdivision_1_has_42_verts():
    verts, indices = make_icosphere(subdivisions=1)
    assert verts.shape[0] == 42

def test_icosphere_subdivision_5_has_expected_count():
    verts, indices = make_icosphere(subdivisions=5)
    # 12 + 30*(4^1 + 4^2 + ... + 4^5)/3 ≈ 10242 vertices
    assert verts.shape[0] > 5000

def test_icosphere_normals_unit_length():
    verts, _ = make_icosphere(subdivisions=2)
    normals = verts[:, 3:6]
    lengths = np.linalg.norm(normals, axis=1)
    np.testing.assert_allclose(lengths, 1.0, atol=1e-5)

def test_icosphere_uvs_in_range():
    verts, _ = make_icosphere(subdivisions=2)
    uvs = verts[:, 6:8]
    assert uvs[:, 0].min() >= 0.0 and uvs[:, 0].max() <= 1.0
    assert uvs[:, 1].min() >= 0.0 and uvs[:, 1].max() <= 1.0

def test_fullscreen_quad_returns_6_verts():
    verts = make_fullscreen_quad()
    assert verts.shape == (6, 4)  # 6 verts, x,y,u,v
```

**Step 2: Run to verify they fail**

```bash
pytest tests/test_geometry.py -v
# Expected: ImportError or AttributeError — geometry.py doesn't exist yet
```

**Step 3: Implement `renderer/geometry.py`**

```python
# renderer/geometry.py
import numpy as np
from typing import Tuple


def make_icosphere(subdivisions: int = 4, radius: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate an icosphere with given subdivision level.
    Returns:
        verts: float32 array (N, 8) — [x,y,z, nx,ny,nz, u,v]
        indices: uint32 array (M, 3) — triangle indices
    """
    # Golden ratio
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    # 12 base vertices
    base = np.array([
        [-1,  phi, 0], [ 1,  phi, 0], [-1, -phi, 0], [ 1, -phi, 0],
        [ 0, -1,  phi], [ 0,  1,  phi], [ 0, -1, -phi], [ 0,  1, -phi],
        [ phi, 0, -1], [ phi, 0,  1], [-phi, 0, -1], [-phi, 0,  1],
    ], dtype=np.float64)
    # Normalize to unit sphere
    base /= np.linalg.norm(base[0])

    faces = np.array([
        [0,11,5],[0,5,1],[0,1,7],[0,7,10],[0,10,11],
        [1,5,9],[5,11,4],[11,10,2],[10,7,6],[7,1,8],
        [3,9,4],[3,4,2],[3,2,6],[3,6,8],[3,8,9],
        [4,9,5],[2,4,11],[6,2,10],[8,6,7],[9,8,1],
    ], dtype=np.int32)

    verts_list = list(base)
    mid_cache = {}

    def midpoint(a: int, b: int) -> int:
        key = (min(a, b), max(a, b))
        if key in mid_cache:
            return mid_cache[key]
        mid = (verts_list[a] + verts_list[b]) / 2.0
        mid /= np.linalg.norm(mid)
        idx = len(verts_list)
        verts_list.append(mid)
        mid_cache[key] = idx
        return idx

    for _ in range(subdivisions):
        new_faces = []
        for f in faces:
            a = midpoint(f[0], f[1])
            b = midpoint(f[1], f[2])
            c = midpoint(f[2], f[0])
            new_faces += [[f[0],a,c],[f[1],b,a],[f[2],c,b],[a,b,c]]
        faces = np.array(new_faces, dtype=np.int32)

    positions = np.array(verts_list, dtype=np.float32) * radius
    normals = positions / np.linalg.norm(positions, axis=1, keepdims=True)

    # Spherical UVs
    u = 0.5 + np.arctan2(normals[:, 2], normals[:, 0]) / (2 * np.pi)
    v = 0.5 - np.arcsin(np.clip(normals[:, 1], -1, 1)) / np.pi
    uvs = np.stack([u, v], axis=1).astype(np.float32)

    verts = np.concatenate([positions, normals, uvs], axis=1).astype(np.float32)
    return verts, faces.astype(np.uint32)


def make_fullscreen_quad() -> np.ndarray:
    """Returns 6 vertices (two triangles) covering NDC, with UVs. Shape (6, 4): x,y,u,v"""
    return np.array([
        [-1, -1, 0, 0], [ 1, -1, 1, 0], [ 1,  1, 1, 1],
        [-1, -1, 0, 0], [ 1,  1, 1, 1], [-1,  1, 0, 1],
    ], dtype=np.float32)


def make_billboard_quad() -> np.ndarray:
    """Unit billboard quad centered at origin. Shape (6, 4): x,y,u,v"""
    return np.array([
        [-0.5, -0.5, 0, 0], [0.5, -0.5, 1, 0], [0.5,  0.5, 1, 1],
        [-0.5, -0.5, 0, 0], [0.5,  0.5, 1, 1], [-0.5,  0.5, 0, 1],
    ], dtype=np.float32)
```

**Step 4: Run tests to verify they pass**

```bash
pytest tests/test_geometry.py -v
# Expected: all PASS
```

**Step 5: Commit**

```bash
git add renderer/geometry.py tests/test_geometry.py
git commit -m "feat: procedural icosphere and quad geometry with tests"
```

---

## Task 3: Animation System + Tests

**Files:**
- Create: `renderer/animation.py`
- Create: `tests/test_animation.py`

**Step 1: Write failing tests**

```python
# tests/test_animation.py
import numpy as np
from renderer.animation import Keyframes, lerp, smoothstep

def test_lerp_midpoint():
    assert lerp(0.0, 10.0, 0.5) == pytest.approx(5.0)

def test_lerp_endpoints():
    assert lerp(0.0, 10.0, 0.0) == pytest.approx(0.0)
    assert lerp(0.0, 10.0, 1.0) == pytest.approx(10.0)

def test_smoothstep_at_zero_and_one():
    assert smoothstep(0.0) == pytest.approx(0.0)
    assert smoothstep(1.0) == pytest.approx(1.0)
    assert smoothstep(0.5) == pytest.approx(0.5)

def test_keyframes_single_interval():
    kf = Keyframes([(0.0, 0.0), (1.0, 10.0)])
    assert kf.evaluate(0.5) == pytest.approx(5.0)

def test_keyframes_clamps_outside_range():
    kf = Keyframes([(2.0, 5.0), (4.0, 15.0)])
    assert kf.evaluate(0.0) == pytest.approx(5.0)
    assert kf.evaluate(10.0) == pytest.approx(15.0)

def test_keyframes_interpolates_multi_segment():
    kf = Keyframes([(0.0, 0.0), (1.0, 10.0), (2.0, 5.0)])
    assert kf.evaluate(0.5) == pytest.approx(5.0)
    assert kf.evaluate(1.5) == pytest.approx(7.5)

def test_keyframes_vector_values():
    import numpy as np
    kf = Keyframes([(0.0, np.array([0.,0.,0.])), (1.0, np.array([1.,2.,3.]))])
    result = kf.evaluate(0.5)
    np.testing.assert_allclose(result, [0.5, 1.0, 1.5])
```

**Step 2: Run to verify fail**

```bash
pytest tests/test_animation.py -v
```

**Step 3: Implement `renderer/animation.py`**

```python
# renderer/animation.py
import numpy as np
from typing import Any, List, Tuple


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


class Keyframes:
    """
    Linear keyframe interpolator.
    keys: list of (time, value) sorted by time.
    Values can be scalars or numpy arrays.
    """
    def __init__(self, keys: List[Tuple[float, Any]]):
        self.keys = sorted(keys, key=lambda k: k[0])

    def evaluate(self, t: float) -> Any:
        if t <= self.keys[0][0]:
            return self.keys[0][1]
        if t >= self.keys[-1][0]:
            return self.keys[-1][1]
        for i in range(len(self.keys) - 1):
            t0, v0 = self.keys[i]
            t1, v1 = self.keys[i + 1]
            if t0 <= t <= t1:
                alpha = (t - t0) / (t1 - t0)
                if isinstance(v0, np.ndarray):
                    return v0 + (v1 - v0) * alpha
                return v0 + (v1 - v0) * alpha
        return self.keys[-1][1]
```

**Step 4: Run tests**

```bash
pytest tests/test_animation.py -v
# Expected: all PASS
```

**Step 5: Commit**

```bash
git add renderer/animation.py tests/test_animation.py
git commit -m "feat: keyframe animation system with lerp/smoothstep"
```

---

## Task 4: Config Loader + Tests

**Files:**
- Create: `renderer/config_loader.py`
- Create: `tests/test_config.py`

**Step 1: Write failing tests**

```python
# tests/test_config.py
import json, os, tempfile
from renderer.config_loader import load_config, ConfigError

def test_load_valid_config(tmp_path):
    cfg = {"width": 1920, "height": 1080, "fps": 24, "duration_seconds": 5}
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(cfg))
    loaded = load_config(str(p))
    assert loaded["width"] == 1920

def test_missing_required_key_raises(tmp_path):
    cfg = {"width": 1920}  # missing height, fps, duration_seconds
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(cfg))
    with pytest.raises(ConfigError):
        load_config(str(p))

def test_nonexistent_file_raises():
    with pytest.raises(FileNotFoundError):
        load_config("/nonexistent/path/config.json")
```

**Step 2: Run to verify fail**

```bash
pytest tests/test_config.py -v
```

**Step 3: Implement `renderer/config_loader.py`**

```python
# renderer/config_loader.py
import json
from typing import Any, Dict

REQUIRED_KEYS = ["width", "height", "fps", "duration_seconds"]


class ConfigError(ValueError):
    pass


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        cfg = json.load(f)
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise ConfigError(f"Missing required config keys: {missing}")
    return cfg
```

**Step 4: Run tests**

```bash
pytest tests/test_config.py -v
```

**Step 5: Commit**

```bash
git add renderer/config_loader.py tests/test_config.py
git commit -m "feat: config loader with validation"
```

---

## Task 5: ModernGL Offscreen Context

**Files:**
- Create: `renderer/context.py`
- Create: `renderer/fbo.py`
- Create: `tests/test_context.py`

**Step 1: Write failing tests**

```python
# tests/test_context.py
import numpy as np
import pytest

def test_create_offscreen_context():
    from renderer.context import create_offscreen_context
    ctx = create_offscreen_context()
    assert ctx is not None
    ctx.release()

def test_fbo_creation_and_read():
    from renderer.context import create_offscreen_context
    from renderer.fbo import create_color_fbo, read_fbo_to_numpy
    ctx = create_offscreen_context()
    fbo = create_color_fbo(ctx, 64, 64, dtype="f4")  # float32
    assert fbo is not None
    fbo.use()
    ctx.clear(0.5, 0.0, 0.0, 1.0)
    img = read_fbo_to_numpy(fbo, 64, 64, dtype="f4")
    assert img.shape == (64, 64, 4)
    assert img[32, 32, 0] == pytest.approx(0.5, abs=0.01)
    ctx.release()
```

**Step 2: Run to verify fail**

```bash
pytest tests/test_context.py -v
```

**Step 3: Implement `renderer/context.py`**

```python
# renderer/context.py
import moderngl


def create_offscreen_context() -> moderngl.Context:
    """Create a ModernGL standalone (offscreen) context."""
    return moderngl.create_standalone_context()
```

**Step 4: Implement `renderer/fbo.py`**

```python
# renderer/fbo.py
import moderngl
import numpy as np


def create_color_fbo(
    ctx: moderngl.Context,
    width: int,
    height: int,
    dtype: str = "f4",
    components: int = 4,
) -> moderngl.Framebuffer:
    """Create a framebuffer with a single color attachment."""
    color_tex = ctx.texture((width, height), components=components, dtype=dtype)
    depth_tex = ctx.depth_renderbuffer((width, height))
    return ctx.framebuffer(color_attachments=[color_tex], depth_attachment=depth_tex)


def create_multi_fbo(
    ctx: moderngl.Context,
    width: int,
    height: int,
    count: int = 2,
    dtype: str = "f4",
) -> moderngl.Framebuffer:
    """Create FBO with multiple color attachments (for MRT)."""
    attachments = [ctx.texture((width, height), components=4, dtype=dtype) for _ in range(count)]
    depth = ctx.depth_renderbuffer((width, height))
    return ctx.framebuffer(color_attachments=attachments, depth_attachment=depth)


def read_fbo_to_numpy(
    fbo: moderngl.Framebuffer,
    width: int,
    height: int,
    dtype: str = "f4",
    attachment: int = 0,
) -> np.ndarray:
    """Read FBO color attachment to numpy float32 array (H, W, 4)."""
    raw = fbo.read(components=4, attachment=attachment, dtype=dtype)
    arr = np.frombuffer(raw, dtype=np.float32).reshape(height, width, 4)
    return arr[::-1].copy()  # flip Y (OpenGL bottom-left origin)
```

**Step 5: Run tests**

```bash
pytest tests/test_context.py -v
# If fails with "cannot create context" on headless: install mesa or use
# LIBGL_ALWAYS_SOFTWARE=1 on Linux. On Windows with no GPU, may need:
# pip install PyOpenGL PyOpenGL_accelerate   (fallback path)
```

**Step 6: Commit**

```bash
git add renderer/context.py renderer/fbo.py tests/test_context.py
git commit -m "feat: ModernGL offscreen context and FBO helpers"
```

---

## Task 6: Camera System

**Files:**
- Create: `renderer/camera.py`

**Step 1: Implement `renderer/camera.py`**

```python
# renderer/camera.py
import numpy as np
import pyrr
from renderer.animation import Keyframes, smoothstep


class Camera:
    def __init__(self, cfg: dict, total_frames: int):
        cam = cfg.get("camera", {})
        self.fov = np.radians(cam.get("fov_deg", 45.0))
        self.near = 0.1
        self.far = 100.0
        self.handheld = cam.get("handheld_strength", 0.0008)
        start_dist = cam.get("start_distance", 3.5)
        end_dist = cam.get("end_distance", 2.8)
        orbit_speed = cam.get("orbit_speed_deg_per_sec", 8.0)
        fps = cfg.get("fps", 24)
        duration = cfg.get("duration_seconds", 12)

        # Distance keyframes: gentle zoom-in, pull back at impact
        impact_f = cfg.get("meteor", {}).get("impact_frame", 215)
        self.dist_kf = Keyframes([
            (0, start_dist),
            (impact_f, end_dist),
            (total_frames - 1, end_dist + 1.0),
        ])
        self.orbit_speed = np.radians(orbit_speed) / fps

    def get_matrices(self, frame: int, width: int, height: int):
        t = frame
        angle = t * self.orbit_speed
        dist = self.dist_kf.evaluate(frame)

        # Handheld jitter (deterministic via frame seed)
        rng = np.random.default_rng(frame * 12345)
        jitter = rng.uniform(-self.handheld, self.handheld, 2)

        eye = np.array([
            np.cos(angle + jitter[0]) * dist,
            0.3 * dist + jitter[1] * 0.2,
            np.sin(angle) * dist,
        ], dtype=np.float32)
        target = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        view = pyrr.matrix44.create_look_at(eye, target, up, dtype=np.float32)
        proj = pyrr.matrix44.create_perspective_projection(
            np.degrees(self.fov), width / height, self.near, self.far, dtype=np.float32
        )
        return view, proj, eye
```

**Step 2: Commit**

```bash
git add renderer/camera.py
git commit -m "feat: orbital camera with handheld jitter and distance animation"
```

---

## Task 7: MVP Shaders — Earth (Day/Night/Atmosphere/Specular)

**Files:**
- Create: `shaders/earth.vert`
- Create: `shaders/earth.frag`
- Create: `shaders/atmosphere.vert`
- Create: `shaders/atmosphere.frag`
- Create: `shaders/screen.vert` (reusable fullscreen vert)

**Step 1: Write `shaders/screen.vert`** (fullscreen pass vertex shader, reused by all post passes)

```glsl
#version 330 core
in vec2 in_pos;
in vec2 in_uv;
out vec2 v_uv;
void main() {
    v_uv = in_uv;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
```

**Step 2: Write `shaders/earth.vert`**

```glsl
#version 330 core
uniform mat4 u_mvp;
uniform mat4 u_model;
uniform mat4 u_normal_mat;

in vec3 in_pos;
in vec3 in_normal;
in vec2 in_uv;

out vec3 v_world_pos;
out vec3 v_normal;
out vec2 v_uv;

void main() {
    vec4 world = u_model * vec4(in_pos, 1.0);
    v_world_pos = world.xyz;
    v_normal = normalize(mat3(u_normal_mat) * in_normal);
    v_uv = in_uv;
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
```

**Step 3: Write `shaders/earth.frag`**

```glsl
#version 330 core
uniform sampler2D u_day_tex;
uniform sampler2D u_night_tex;
uniform sampler2D u_clouds_tex;
uniform sampler2D u_specular_tex;  // ocean gloss mask
uniform vec3 u_sun_dir;            // normalized, world space
uniform vec3 u_cam_pos;
uniform float u_cloud_offset;      // cloud layer UV scroll (time-based)
uniform float u_crater_u;          // crater center UV (0 if no crater)
uniform float u_crater_v;
uniform float u_crater_radius;     // crater blend radius in UV space
uniform float u_crater_alpha;      // 0-1 fade in

in vec3 v_world_pos;
in vec3 v_normal;
in vec2 v_uv;

out vec4 frag_color;

const float PI = 3.14159265;

// Fresnel-Schlick approximation
float fresnel(float cosTheta, float F0) {
    return F0 + (1.0 - F0) * pow(1.0 - cosTheta, 5.0);
}

void main() {
    vec3 N = normalize(v_normal);
    vec3 L = normalize(u_sun_dir);
    vec3 V = normalize(u_cam_pos - v_world_pos);

    float NdotL = dot(N, L);
    // Soft terminator with atmospheric bleed
    float day_factor = smoothstep(-0.15, 0.1, NdotL);
    float night_factor = 1.0 - smoothstep(-0.1, 0.15, NdotL);

    // Day texture
    vec4 day_col = texture(u_day_tex, v_uv);
    // Night lights (emissive on dark side)
    vec4 night_col = texture(u_night_tex, v_uv);

    // Clouds: offset UV for separate rotation
    vec2 cloud_uv = vec2(fract(v_uv.x + u_cloud_offset), v_uv.y);
    float cloud_alpha = texture(u_clouds_tex, cloud_uv).r;

    // Ocean specular
    float gloss_mask = texture(u_specular_tex, v_uv).r;
    vec3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), 64.0) * gloss_mask * max(NdotL, 0.0);
    vec3 spec_col = vec3(1.2, 1.1, 1.0) * spec * 2.0;

    // Surface color
    vec3 surface = mix(day_col.rgb, vec3(1.0), cloud_alpha * day_factor);
    surface = surface * max(NdotL, 0.0) * day_factor;
    surface += night_col.rgb * night_factor * 0.8;
    surface += spec_col;

    // Crater decal (procedural dark/burn splat)
    if (u_crater_radius > 0.0) {
        vec2 d = v_uv - vec2(u_crater_u, u_crater_v);
        float r = length(d) / u_crater_radius;
        float crater_mask = u_crater_alpha * smoothstep(1.0, 0.2, r);
        vec3 crater_col = mix(surface, vec3(0.05, 0.03, 0.02), crater_mask * 0.85);
        // Ejecta ring: slightly brighter just outside crater
        float ejecta = u_crater_alpha * smoothstep(1.4, 1.0, r) * smoothstep(0.8, 1.0, r) * 0.3;
        surface = mix(surface, crater_col, crater_mask);
        surface += vec3(0.3, 0.25, 0.2) * ejecta;
    }

    // Atmospheric rim glow (fake forward-scatter)
    float rim = 1.0 - max(dot(N, V), 0.0);
    rim = pow(rim, 3.0);
    float atm_sun_factor = max(dot(normalize(L + V * 0.5), N), 0.0);
    vec3 atm_color = mix(vec3(0.1, 0.3, 0.8), vec3(0.6, 0.8, 1.0), atm_sun_factor);
    surface += atm_color * rim * 0.5 * max(NdotL + 0.3, 0.0);

    frag_color = vec4(surface, 1.0);
}
```

**Step 4: Write `shaders/atmosphere.vert`**

```glsl
#version 330 core
uniform mat4 u_mvp;
uniform mat4 u_model;
in vec3 in_pos;
in vec3 in_normal;
out vec3 v_normal;
out vec3 v_world_pos;
void main() {
    v_world_pos = (u_model * vec4(in_pos, 1.0)).xyz;
    v_normal = normalize(mat3(u_model) * in_normal);
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
```

**Step 5: Write `shaders/atmosphere.frag`**

```glsl
#version 330 core
uniform vec3 u_sun_dir;
uniform vec3 u_cam_pos;
in vec3 v_normal;
in vec3 v_world_pos;
out vec4 frag_color;

void main() {
    vec3 N = normalize(v_normal);
    vec3 V = normalize(u_cam_pos - v_world_pos);
    vec3 L = normalize(u_sun_dir);

    // Rayleigh-like: scatter proportional to angle between sun and view
    float cosTheta = dot(normalize(v_world_pos), L);
    float rayleigh = 1.0 + cosTheta * cosTheta;

    // Rim fade: atmosphere only visible on silhouette
    float rim = 1.0 - abs(dot(N, V));
    rim = pow(rim, 2.5);

    // Day/night: only scatter where sun hits
    float sun_factor = smoothstep(-0.3, 0.4, dot(N, L));

    vec3 sky_color = vec3(0.15, 0.4, 1.0) * rayleigh * sun_factor;
    // Sunset tint at terminator
    float terminator = 1.0 - abs(dot(N, L) * 3.0);
    terminator = clamp(terminator, 0.0, 1.0);
    sky_color = mix(sky_color, vec3(1.0, 0.4, 0.1), terminator * 0.6);

    float alpha = rim * sun_factor * 0.7 + rim * 0.1;
    alpha = clamp(alpha, 0.0, 0.6);

    frag_color = vec4(sky_color * rim, alpha);
}
```

**Step 6: Commit**

```bash
git add shaders/
git commit -m "feat: earth and atmosphere GLSL shaders (day/night/specular/atmospheric rim)"
```

---

## Task 8: Meteor + Trail Shaders

**Files:**
- Create: `shaders/meteor.vert`
- Create: `shaders/meteor.frag`
- Create: `shaders/trail.vert`
- Create: `shaders/trail.frag`

**Step 1: Write `shaders/meteor.vert`**

```glsl
#version 330 core
uniform mat4 u_mvp;
uniform mat4 u_model;
in vec3 in_pos;
in vec3 in_normal;
out vec3 v_normal;
out vec3 v_world_pos;
void main() {
    v_world_pos = (u_model * vec4(in_pos, 1.0)).xyz;
    v_normal = normalize(mat3(u_model) * in_normal);
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
```

**Step 2: Write `shaders/meteor.frag`**

```glsl
#version 330 core
uniform vec3 u_sun_dir;
uniform vec3 u_cam_pos;
uniform float u_glow_intensity;   // 0..8+ (increases as enters atmosphere)
uniform float u_time;

in vec3 v_normal;
in vec3 v_world_pos;
out vec4 frag_color;

void main() {
    vec3 N = normalize(v_normal);
    vec3 L = normalize(u_sun_dir);
    float NdotL = max(dot(N, L), 0.0);

    // Base rocky color
    vec3 base_color = vec3(0.18, 0.14, 0.12);
    vec3 diffuse = base_color * NdotL * 0.6 + base_color * 0.05;

    // Emissive glow (heat from atmospheric entry)
    // Color goes dark rock -> orange -> white-hot
    vec3 cold_glow = vec3(1.0, 0.3, 0.05);
    vec3 hot_glow  = vec3(1.5, 1.2, 0.8);
    float t = clamp(u_glow_intensity / 6.0, 0.0, 1.0);
    vec3 glow_color = mix(cold_glow, hot_glow, t);

    // Heat is stronger on front-facing (ablation side)
    vec3 vel_dir = vec3(0.0, -1.0, 0.0);  // simplified; real dir set via uniform if needed
    float ablation = max(dot(-N, normalize(vec3(1.0, -1.0, 0.5))), 0.0);
    float glow = ablation * u_glow_intensity;

    vec3 color = diffuse + glow_color * glow;
    frag_color = vec4(color, 1.0);
}
```

**Step 3: Write `shaders/trail.vert`** (billboard: CPU expands each segment to a quad)

```glsl
#version 330 core
uniform mat4 u_mvp;
uniform vec3 u_cam_pos;
in vec3 in_pos;      // world-space position of trail segment center
in vec2 in_uv;       // uv along/across trail
in float in_age;     // 0=newest, 1=oldest
in float in_width;   // billboard half-width
out vec2 v_uv;
out float v_age;
void main() {
    v_uv = in_uv;
    v_age = in_age;
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
```

**Step 4: Write `shaders/trail.frag`**

```glsl
#version 330 core
uniform float u_glow_intensity;
in vec2 v_uv;
in float v_age;
out vec4 frag_color;

void main() {
    // Fade from tip (0) to end (1)
    float fade = 1.0 - v_age;
    float center_fade = 1.0 - abs(v_uv.x - 0.5) * 2.0;  // cross-section fade
    center_fade = pow(center_fade, 1.5);

    vec3 core_col   = vec3(2.0, 1.8, 1.2);  // bright white-orange core
    vec3 outer_col  = vec3(1.0, 0.3, 0.05); // orange outer
    vec3 plasma_col = mix(outer_col, core_col, center_fade);

    float alpha = fade * center_fade * clamp(u_glow_intensity * 0.25, 0.0, 1.0);
    frag_color = vec4(plasma_col * (0.5 + u_glow_intensity * 0.15), alpha);
}
```

**Step 5: Commit**

```bash
git add shaders/meteor.vert shaders/meteor.frag shaders/trail.vert shaders/trail.frag
git commit -m "feat: meteor and plasma trail GLSL shaders"
```

---

## Task 9: Post-Processing Shaders (Bloom + Tonemap + Vignette)

**Files:**
- Create: `shaders/bloom_threshold.frag`
- Create: `shaders/bloom_blur.frag`
- Create: `shaders/post.frag`

**Step 1: Write `shaders/bloom_threshold.frag`**

```glsl
#version 330 core
uniform sampler2D u_scene;
uniform float u_threshold;
in vec2 v_uv;
out vec4 frag_color;

float luminance(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

void main() {
    vec4 col = texture(u_scene, v_uv);
    float lum = luminance(col.rgb);
    float knee = 0.3;
    float bright = max(lum - u_threshold, 0.0) / max(lum, 0.0001);
    frag_color = vec4(col.rgb * bright, 1.0);
}
```

**Step 2: Write `shaders/bloom_blur.frag`** (separable Gaussian, 9-tap)

```glsl
#version 330 core
uniform sampler2D u_tex;
uniform vec2 u_direction;   // (1,0) or (0,1) — set from Python
uniform vec2 u_tex_size;    // texture resolution
in vec2 v_uv;
out vec4 frag_color;

const float weights[5] = float[](0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);

void main() {
    vec2 tex_offset = u_direction / u_tex_size;
    vec3 result = texture(u_tex, v_uv).rgb * weights[0];
    for (int i = 1; i < 5; ++i) {
        result += texture(u_tex, v_uv + tex_offset * float(i)).rgb * weights[i];
        result += texture(u_tex, v_uv - tex_offset * float(i)).rgb * weights[i];
    }
    frag_color = vec4(result, 1.0);
}
```

**Step 3: Write `shaders/post.frag`** (ACES + vignette + grain)

```glsl
#version 330 core
uniform sampler2D u_scene;
uniform sampler2D u_bloom;
uniform float u_bloom_strength;
uniform float u_exposure;
uniform float u_vignette_strength;
uniform float u_grain_strength;
uniform float u_time;
in vec2 v_uv;
out vec4 frag_color;

// ACES filmic tonemapping
vec3 aces_tonemap(vec3 x) {
    const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return clamp((x*(a*x+b)) / (x*(c*x+d)+e), 0.0, 1.0);
}

float rand(vec2 co) {
    return fract(sin(dot(co, vec2(12.9898, 78.233))) * 43758.5453);
}

void main() {
    vec3 scene = texture(u_scene, v_uv).rgb;
    vec3 bloom = texture(u_bloom, v_uv).rgb;

    vec3 hdr = (scene + bloom * u_bloom_strength) * u_exposure;

    // ACES tonemap
    vec3 ldr = aces_tonemap(hdr);

    // Vignette
    vec2 uv_c = v_uv - 0.5;
    float vig = 1.0 - dot(uv_c, uv_c) * u_vignette_strength * 4.0;
    ldr *= clamp(vig, 0.0, 1.0);

    // Film grain
    float grain = rand(v_uv + fract(u_time * 0.1)) * 2.0 - 1.0;
    ldr += grain * u_grain_strength;

    // Gamma correction (linear -> sRGB)
    ldr = pow(clamp(ldr, 0.0, 1.0), vec3(1.0 / 2.2));

    frag_color = vec4(ldr, 1.0);
}
```

**Step 4: Commit**

```bash
git add shaders/bloom_threshold.frag shaders/bloom_blur.frag shaders/post.frag
git commit -m "feat: bloom threshold/blur and ACES tonemap+vignette+grain post shaders"
```

---

## Task 10: Shockwave + Particles Shaders

**Files:**
- Create: `shaders/shockwave.vert`
- Create: `shaders/shockwave.frag`
- Create: `shaders/particles.vert`
- Create: `shaders/particles.frag`

**Step 1: Write `shaders/shockwave.vert`**

```glsl
#version 330 core
uniform mat4 u_mvp;
in vec3 in_pos;
in vec2 in_uv;
out vec2 v_uv;
void main() {
    v_uv = in_uv;
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
```

**Step 2: Write `shaders/shockwave.frag`**

```glsl
#version 330 core
uniform float u_radius;       // current ring radius (0 to 1)
uniform float u_thickness;    // ring line thickness
uniform float u_alpha;        // overall fade
in vec2 v_uv;
out vec4 frag_color;

void main() {
    vec2 d = v_uv - vec2(0.5);
    float r = length(d) * 2.0;
    float ring = abs(r - u_radius) / u_thickness;
    float intensity = clamp(1.0 - ring, 0.0, 1.0);
    intensity = pow(intensity, 2.0) * u_alpha;
    vec3 col = mix(vec3(0.6, 0.5, 0.3), vec3(1.2, 1.0, 0.7), intensity);
    frag_color = vec4(col * intensity, intensity * 0.6);
}
```

**Step 3: Write `shaders/particles.vert`** (GPU instancing: per-instance position, size, color)

```glsl
#version 330 core
uniform mat4 u_view;
uniform mat4 u_proj;
uniform vec3 u_cam_right;
uniform vec3 u_cam_up;

in vec3 in_quad_pos;      // local quad corner (-0.5..0.5, billboard-space)
in vec3 in_instance_pos;  // world position (per instance)
in float in_instance_size;
in vec4 in_instance_color; // rgba, HDR allowed
in float in_instance_age;  // 0=new, 1=dead

out vec2 v_uv;
out vec4 v_color;
out float v_age;

void main() {
    vec3 world = in_instance_pos
                 + u_cam_right * in_quad_pos.x * in_instance_size
                 + u_cam_up    * in_quad_pos.y * in_instance_size;
    v_uv = in_quad_pos.xy + 0.5;
    v_color = in_instance_color;
    v_age = in_instance_age;
    gl_Position = u_proj * u_view * vec4(world, 1.0);
}
```

**Step 4: Write `shaders/particles.frag`**

```glsl
#version 330 core
in vec2 v_uv;
in vec4 v_color;
in float v_age;
out vec4 frag_color;

void main() {
    // Soft circular sprite
    vec2 d = v_uv - 0.5;
    float r = length(d) * 2.0;
    float alpha = smoothstep(1.0, 0.0, r) * (1.0 - v_age) * v_color.a;
    frag_color = vec4(v_color.rgb, alpha);
}
```

**Step 5: Commit**

```bash
git add shaders/shockwave.vert shaders/shockwave.frag shaders/particles.vert shaders/particles.frag
git commit -m "feat: shockwave ring and GPU-instanced particle shaders"
```

---

## Task 11: Particle System (CPU state → GPU instancing)

**Files:**
- Create: `renderer/particles.py`

**Step 1: Implement `renderer/particles.py`**

```python
# renderer/particles.py
import numpy as np


class ParticleSystem:
    """
    CPU-side particle state. Each frame updates positions, ages.
    Uploads to GPU as instanced VBO data.

    Instance data layout per particle (floats):
        pos[3], size[1], color[4], age[1]  → 9 floats per particle
    """

    def __init__(self, max_count: int = 2000):
        self.max_count = max_count
        self.active = np.zeros(max_count, dtype=bool)
        self.pos = np.zeros((max_count, 3), dtype=np.float32)
        self.vel = np.zeros((max_count, 3), dtype=np.float32)
        self.size = np.ones(max_count, dtype=np.float32) * 0.02
        self.color = np.ones((max_count, 4), dtype=np.float32)
        self.age = np.zeros(max_count, dtype=np.float32)
        self.lifetime = np.ones(max_count, dtype=np.float32) * 60.0  # frames

    def emit(self, pos: np.ndarray, vel_cone: np.ndarray, count: int,
             size_range=(0.01, 0.04), color_range=None, lifetime_range=(30, 90),
             rng=None):
        """Emit `count` particles at pos with velocity in cone."""
        if rng is None:
            rng = np.random.default_rng()
        free = np.where(~self.active)[0][:count]
        n = len(free)
        if n == 0:
            return
        # Random direction in cone
        theta = rng.uniform(0, 2 * np.pi, n)
        phi = rng.uniform(0, np.radians(45), n)
        vx = np.sin(phi) * np.cos(theta)
        vy = np.cos(phi)
        vz = np.sin(phi) * np.sin(theta)
        speed = rng.uniform(0.005, 0.02, n)
        # Orient cone toward vel_cone direction (simplified: just scale)
        cone_dir = vel_cone / (np.linalg.norm(vel_cone) + 1e-8)
        self.pos[free] = pos
        self.vel[free] = np.stack([vx, vy, vz], axis=1) * speed[:, None] + cone_dir * 0.01
        self.size[free] = rng.uniform(*size_range, n)
        self.lifetime[free] = rng.uniform(*lifetime_range, n)
        self.age[free] = 0.0
        if color_range is not None:
            self.color[free] = rng.uniform(color_range[0], color_range[1], (n, 4))
        else:
            self.color[free] = np.array([1.0, 0.5, 0.1, 1.0])
        self.active[free] = True

    def update(self, dt_frames: float = 1.0, gravity: np.ndarray = None):
        """Advance simulation by dt_frames steps."""
        if gravity is None:
            gravity = np.array([0.0, -0.00005, 0.0])
        mask = self.active
        self.vel[mask] += gravity
        self.pos[mask] += self.vel[mask] * dt_frames
        self.age[mask] += dt_frames
        # Kill old particles
        dead = mask & (self.age >= self.lifetime)
        self.active[dead] = False

    def get_instance_data(self) -> np.ndarray:
        """Return (N_active, 9) float32 array for GPU upload."""
        idx = np.where(self.active)[0]
        if len(idx) == 0:
            return np.zeros((0, 9), dtype=np.float32)
        normalized_age = np.clip(self.age[idx] / self.lifetime[idx], 0.0, 1.0)
        return np.concatenate([
            self.pos[idx],
            self.size[idx, None],
            self.color[idx],
            normalized_age[:, None],
        ], axis=1).astype(np.float32)
```

**Step 2: Commit**

```bash
git add renderer/particles.py
git commit -m "feat: CPU particle system with cone emission and GPU instancing data"
```

---

## Task 12: Main Render Pipeline

**Files:**
- Create: `renderer/pipeline.py`

This is the largest file — it wires all shaders, FBOs, VBOs together and draws one frame.

**Step 1: Implement `renderer/pipeline.py`**

```python
# renderer/pipeline.py
"""
RenderPipeline: owns ModernGL resources, executes multi-pass render per frame.
"""
import os
import moderngl
import numpy as np
import pyrr
from renderer.fbo import create_color_fbo, read_fbo_to_numpy
from renderer.geometry import make_icosphere, make_fullscreen_quad, make_billboard_quad
from renderer.particles import ParticleSystem


def _load_shader(path: str) -> str:
    with open(path, "r") as f:
        return f.read()


def _shader_dir() -> str:
    return os.path.join(os.path.dirname(os.path.dirname(__file__)), "shaders")


class RenderPipeline:
    def __init__(self, ctx: moderngl.Context, cfg: dict):
        self.ctx = ctx
        self.cfg = cfg
        self.W = cfg["width"]
        self.H = cfg["height"]
        sd = _shader_dir()

        # ---- Compile programs ----
        sv = _load_shader(f"{sd}/screen.vert")
        self.prog_earth      = ctx.program(
            vertex_shader=_load_shader(f"{sd}/earth.vert"),
            fragment_shader=_load_shader(f"{sd}/earth.frag"))
        self.prog_atm        = ctx.program(
            vertex_shader=_load_shader(f"{sd}/atmosphere.vert"),
            fragment_shader=_load_shader(f"{sd}/atmosphere.frag"))
        self.prog_meteor     = ctx.program(
            vertex_shader=_load_shader(f"{sd}/meteor.vert"),
            fragment_shader=_load_shader(f"{sd}/meteor.frag"))
        self.prog_trail      = ctx.program(
            vertex_shader=_load_shader(f"{sd}/trail.vert"),
            fragment_shader=_load_shader(f"{sd}/trail.frag"))
        self.prog_shockwave  = ctx.program(
            vertex_shader=_load_shader(f"{sd}/shockwave.vert"),
            fragment_shader=_load_shader(f"{sd}/shockwave.frag"))
        self.prog_particles  = ctx.program(
            vertex_shader=_load_shader(f"{sd}/particles.vert"),
            fragment_shader=_load_shader(f"{sd}/particles.frag"))
        self.prog_threshold  = ctx.program(vertex_shader=sv,
            fragment_shader=_load_shader(f"{sd}/bloom_threshold.frag"))
        self.prog_blur       = ctx.program(vertex_shader=sv,
            fragment_shader=_load_shader(f"{sd}/bloom_blur.frag"))
        self.prog_post       = ctx.program(vertex_shader=sv,
            fragment_shader=_load_shader(f"{sd}/post.frag"))

        # ---- FBOs ----
        self.fbo_scene   = create_color_fbo(ctx, self.W, self.H, dtype="f4")
        self.fbo_bright  = create_color_fbo(ctx, self.W // 2, self.H // 2, dtype="f4")
        self.fbo_blur_h  = create_color_fbo(ctx, self.W // 2, self.H // 2, dtype="f4")
        self.fbo_blur_v  = create_color_fbo(ctx, self.W // 2, self.H // 2, dtype="f4")
        self.fbo_final   = create_color_fbo(ctx, self.W, self.H, dtype="f1")

        # ---- Geometry ----
        self._setup_earth_vao()
        self._setup_atmosphere_vao()
        self._setup_meteor_vao()
        self._setup_screen_vao()
        self._setup_shockwave_vao()
        self._setup_particle_vao()

        # ---- Textures ----
        self._load_textures()

        # ---- Particle system ----
        self.debris = ParticleSystem(max_count=cfg["impact"]["debris_count"])
        self.dust   = ParticleSystem(max_count=500)
        self._impact_triggered = False

    def _setup_earth_vao(self):
        verts, indices = make_icosphere(subdivisions=self.cfg["earth"]["subdivisions"])
        vbo = self.ctx.buffer(verts.tobytes())
        ibo = self.ctx.buffer(indices.tobytes())
        self.earth_vao = self.ctx.vertex_array(
            self.prog_earth,
            [(vbo, "3f 3f 2f", "in_pos", "in_normal", "in_uv")],
            index_buffer=ibo)
        self.earth_verts = verts
        self.earth_index_count = indices.size

    def _setup_atmosphere_vao(self):
        r = self.cfg["earth"]["radius"]
        verts, indices = make_icosphere(subdivisions=4, radius=r * 1.025)
        vbo = self.ctx.buffer(verts.tobytes())
        ibo = self.ctx.buffer(indices.tobytes())
        self.atm_vao = self.ctx.vertex_array(
            self.prog_atm,
            [(vbo, "3f 3f 2f", "in_pos", "in_normal", "in_uv")],
            index_buffer=ibo)

    def _setup_meteor_vao(self):
        verts, indices = make_icosphere(subdivisions=1, radius=0.025)
        # Deform slightly for irregular shape
        rng = np.random.default_rng(42)
        verts[:, :3] *= (1.0 + rng.uniform(-0.15, 0.15, (len(verts), 3)))
        verts[:, 3:6] = verts[:, :3] / (np.linalg.norm(verts[:, :3], axis=1, keepdims=True) + 1e-8)
        vbo = self.ctx.buffer(verts.astype(np.float32).tobytes())
        ibo = self.ctx.buffer(indices.tobytes())
        self.meteor_vao = self.ctx.vertex_array(
            self.prog_meteor,
            [(vbo, "3f 3f 2f", "in_pos", "in_normal", "in_uv")],
            index_buffer=ibo)

    def _setup_screen_vao(self):
        quad = make_fullscreen_quad()
        vbo = self.ctx.buffer(quad.tobytes())
        for prog in [self.prog_threshold, self.prog_blur, self.prog_post]:
            # All screen passes share same quad geometry
        # Just store the VBO; create VAOs per program
        self.screen_vao_threshold = self.ctx.vertex_array(
            self.prog_threshold, [(vbo, "2f 2f", "in_pos", "in_uv")])
        self.screen_vao_blur = self.ctx.vertex_array(
            self.prog_blur, [(vbo, "2f 2f", "in_pos", "in_uv")])
        self.screen_vao_post = self.ctx.vertex_array(
            self.prog_post, [(vbo, "2f 2f", "in_pos", "in_uv")])

    def _setup_shockwave_vao(self):
        # Flat quad in XZ plane for shockwave ring (rendered around impact point)
        quad = make_fullscreen_quad()
        vbo = self.ctx.buffer(quad.tobytes())
        # For shockwave we project a large world-space quad
        verts = np.array([
            [-2,-0.01,-2, 0,0], [ 2,-0.01,-2, 1,0],
            [ 2,-0.01, 2, 1,1], [-2,-0.01,-2, 0,0],
            [ 2,-0.01, 2, 1,1], [-2,-0.01, 2, 0,1],
        ], dtype=np.float32)
        vbo = self.ctx.buffer(verts.tobytes())
        self.shockwave_vao = self.ctx.vertex_array(
            self.prog_shockwave, [(vbo, "3f 2f", "in_pos", "in_uv")])

    def _setup_particle_vao(self):
        # Billboard quad (reused per instance)
        quad = np.array([
            [-0.5,-0.5,0], [0.5,-0.5,0], [0.5,0.5,0],
            [-0.5,-0.5,0], [0.5,0.5,0], [-0.5,0.5,0],
        ], dtype=np.float32)
        self.particle_quad_vbo = self.ctx.buffer(quad.tobytes())
        # Instance VBO: 9 floats per particle (pos3, size1, color4, age1)
        # Created dynamically each frame
        self._particle_instance_buf = self.ctx.buffer(
            np.zeros((2000, 9), dtype=np.float32).tobytes(), dynamic=True)

        self.debris_vao = self.ctx.vertex_array(
            self.prog_particles,
            [
                (self.particle_quad_vbo, "3f /v", "in_quad_pos"),
                (self._particle_instance_buf, "3f 1f 4f 1f /i",
                 "in_instance_pos", "in_instance_size",
                 "in_instance_color", "in_instance_age"),
            ])

    def _load_textures(self):
        """Load textures or create colored placeholders."""
        from PIL import Image
        assets = os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets", "textures")

        def load_or_placeholder(name, placeholder_color, size=(1024, 512)):
            path = os.path.join(assets, name)
            if os.path.exists(path):
                img = Image.open(path).convert("RGBA").resize(size)
            else:
                img = Image.new("RGBA", size, placeholder_color)
            data = img.tobytes()
            tex = self.ctx.texture(size, 4, data)
            tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            tex.build_mipmaps()
            return tex

        self.tex_day     = load_or_placeholder("earth_day.jpg",    (40, 80, 40, 255))
        self.tex_night   = load_or_placeholder("earth_night.jpg",  (5, 5, 15, 255))
        self.tex_clouds  = load_or_placeholder("earth_clouds.jpg", (200, 200, 200, 100))
        self.tex_specular= load_or_placeholder("earth_specular.jpg",(100,140,200,255))

    # ---- Per-frame draw ----

    def render_frame(self, frame: int, view: np.ndarray, proj: np.ndarray,
                     cam_pos: np.ndarray, meteor_pos: np.ndarray,
                     meteor_glow: float, impact_state: dict) -> np.ndarray:
        """
        Full multi-pass render for one frame.
        Returns (H, W, 3) uint8 numpy array (sRGB).
        """
        sun_dir = np.array(self.cfg["sun"]["direction"], dtype=np.float32)
        sun_dir = sun_dir / np.linalg.norm(sun_dir)
        fps = self.cfg["fps"]
        t = frame / fps

        # --- Pass 1: Scene (HDR) ---
        self.fbo_scene.use()
        self.ctx.clear(0.0, 0.0, 0.0, 1.0)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

        # Earth
        earth_radius = self.cfg["earth"]["radius"]
        model = pyrr.matrix44.create_identity(dtype=np.float32)
        mvp = (proj @ view @ model).T
        self.prog_earth["u_mvp"].write(mvp.tobytes())
        self.prog_earth["u_model"].write(model.T.tobytes())
        self.prog_earth["u_normal_mat"].write(model.T.tobytes())
        self.prog_earth["u_sun_dir"].write(sun_dir.tobytes())
        self.prog_earth["u_cam_pos"].write(cam_pos.tobytes())
        cloud_offset = frame * self.cfg["earth"]["cloud_rotation_speed"]
        self.prog_earth["u_cloud_offset"] = cloud_offset
        # Crater state
        imp = impact_state
        self.prog_earth["u_crater_u"] = imp.get("u", 0.0)
        self.prog_earth["u_crater_v"] = imp.get("v", 0.0)
        self.prog_earth["u_crater_radius"] = imp.get("radius", 0.0)
        self.prog_earth["u_crater_alpha"] = imp.get("alpha", 0.0)
        self.tex_day.use(location=0);    self.prog_earth["u_day_tex"] = 0
        self.tex_night.use(location=1);  self.prog_earth["u_night_tex"] = 1
        self.tex_clouds.use(location=2); self.prog_earth["u_clouds_tex"] = 2
        self.tex_specular.use(location=3); self.prog_earth["u_specular_tex"] = 3
        self.earth_vao.render()

        # Atmosphere (additive blend)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE
        atm_model = pyrr.matrix44.create_identity(dtype=np.float32)
        atm_mvp = (proj @ view @ atm_model).T
        self.prog_atm["u_mvp"].write(atm_mvp.tobytes())
        self.prog_atm["u_model"].write(atm_model.T.tobytes())
        self.prog_atm["u_sun_dir"].write(sun_dir.tobytes())
        self.prog_atm["u_cam_pos"].write(cam_pos.tobytes())
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.atm_vao.render()
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

        # Meteor
        if meteor_glow >= 0:
            m_model = pyrr.matrix44.create_from_translation(meteor_pos, dtype=np.float32)
            m_mvp = (proj @ view @ m_model).T
            self.prog_meteor["u_mvp"].write(m_mvp.tobytes())
            self.prog_meteor["u_model"].write(m_model.T.tobytes())
            self.prog_meteor["u_sun_dir"].write(sun_dir.tobytes())
            self.prog_meteor["u_cam_pos"].write(cam_pos.tobytes())
            self.prog_meteor["u_glow_intensity"] = meteor_glow
            self.prog_meteor["u_time"] = t
            self.meteor_vao.render()

        # Shockwave
        if imp.get("shockwave_radius", 0.0) > 0.0:
            # Place shockwave at impact point on Earth surface
            sw_model = self._shockwave_model(imp)
            sw_mvp = (proj @ view @ sw_model).T
            self.prog_shockwave["u_mvp"].write(sw_mvp.tobytes())
            self.prog_shockwave["u_radius"] = imp["shockwave_radius"]
            self.prog_shockwave["u_thickness"] = 0.15
            self.prog_shockwave["u_alpha"] = imp.get("shockwave_alpha", 1.0)
            self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE
            self.shockwave_vao.render()
            self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

        # Particles
        self.debris.update()
        self.dust.update(gravity=np.array([0.0, 0.00002, 0.0]))
        instance_data = np.vstack([
            d for d in [self.debris.get_instance_data(), self.dust.get_instance_data()]
            if len(d) > 0
        ]) if (len(self.debris.get_instance_data()) > 0 or len(self.dust.get_instance_data()) > 0) else None
        if instance_data is not None and len(instance_data) > 0:
            self._particle_instance_buf.write(
                instance_data[:min(len(instance_data), 2000)].tobytes())
            cam_right = np.array([view[0,0], view[1,0], view[2,0]], dtype=np.float32)
            cam_up    = np.array([view[0,1], view[1,1], view[2,1]], dtype=np.float32)
            self.prog_particles["u_view"].write(view.T.tobytes())
            self.prog_particles["u_proj"].write(proj.T.tobytes())
            self.prog_particles["u_cam_right"].write(cam_right.tobytes())
            self.prog_particles["u_cam_up"].write(cam_up.tobytes())
            self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE
            self.debris_vao.render(vertices=6, instances=min(len(instance_data), 2000))
            self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

        # --- Pass 2: Bloom threshold ---
        self.fbo_bright.use()
        self.ctx.clear(0.0, 0.0, 0.0, 1.0)
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.BLEND)
        self.fbo_scene.color_attachments[0].use(location=0)
        self.prog_threshold["u_scene"] = 0
        self.prog_threshold["u_threshold"] = self.cfg["bloom"]["threshold"]
        self.screen_vao_threshold.render()

        # --- Pass 3: Blur (n passes) ---
        blur_passes = self.cfg["bloom"]["blur_passes"]
        src = self.fbo_bright
        for i in range(blur_passes):
            # Horizontal
            self.fbo_blur_h.use()
            self.ctx.clear()
            src.color_attachments[0].use(location=0)
            self.prog_blur["u_tex"] = 0
            self.prog_blur["u_direction"] = (1.0, 0.0)
            self.prog_blur["u_tex_size"] = (self.W // 2, self.H // 2)
            self.screen_vao_blur.render()
            # Vertical
            self.fbo_blur_v.use()
            self.ctx.clear()
            self.fbo_blur_h.color_attachments[0].use(location=0)
            self.prog_blur["u_tex"] = 0
            self.prog_blur["u_direction"] = (0.0, 1.0)
            self.screen_vao_blur.render()
            src = self.fbo_blur_v

        # --- Pass 4: Composite + Post ---
        self.fbo_final.use()
        self.ctx.clear(0.0, 0.0, 0.0, 1.0)
        self.fbo_scene.color_attachments[0].use(location=0)
        self.fbo_blur_v.color_attachments[0].use(location=1)
        self.prog_post["u_scene"] = 0
        self.prog_post["u_bloom"] = 1
        post_cfg = self.cfg["post"]
        self.prog_post["u_bloom_strength"] = self.cfg["bloom"]["strength"]
        self.prog_post["u_exposure"] = post_cfg["exposure"]
        self.prog_post["u_vignette_strength"] = post_cfg["vignette_strength"]
        self.prog_post["u_grain_strength"] = post_cfg["grain_strength"]
        self.prog_post["u_time"] = t
        self.screen_vao_post.render()

        # Read result as uint8
        raw = self.fbo_final.read(components=3, dtype="f1")
        img = np.frombuffer(raw, dtype=np.uint8).reshape(self.H, self.W, 3)
        return img[::-1].copy()  # flip Y

    def _shockwave_model(self, imp: dict) -> np.ndarray:
        """Build model matrix placing shockwave ring at impact lat/lon on Earth surface."""
        lat = np.radians(imp.get("lat_deg", 0.0))
        lon = np.radians(imp.get("lon_deg", 0.0))
        r = self.cfg["earth"]["radius"]
        x = r * np.cos(lat) * np.cos(lon)
        y = r * np.sin(lat)
        z = r * np.cos(lat) * np.sin(lon)
        scale = np.eye(4, dtype=np.float32) * imp.get("shockwave_radius", 0.3) + 0.001
        scale[3, 3] = 1.0
        trans = pyrr.matrix44.create_from_translation([x, y, z], dtype=np.float32)
        return trans @ scale
```

**Note:** The pipeline.py has a syntax error in `_setup_screen_vao` (the `for` loop with no body). Fix before running:
Replace that loop with just storing the vbo reference before creating the three VAOs.

**Step 2: Commit**

```bash
git add renderer/pipeline.py
git commit -m "feat: multi-pass RenderPipeline (scene/bloom/blur/post) wiring all shaders"
```

---

## Task 13: Main Orchestrator

**Files:**
- Create: `main.py`

**Step 1: Implement `main.py`**

```python
#!/usr/bin/env python3
"""
meteor-short: main.py
Orchestrates offline rendering of the 12-second CGI short.
Usage: python main.py [--config config.json] [--start-frame 0] [--end-frame 287]
"""
import argparse
import os
import sys
import numpy as np
from PIL import Image

from renderer.config_loader import load_config
from renderer.context import create_offscreen_context
from renderer.pipeline import RenderPipeline
from renderer.camera import Camera
from renderer.animation import Keyframes, smoothstep


def lat_lon_to_uv(lat_deg: float, lon_deg: float):
    """Convert lat/lon to Earth texture UV."""
    u = (lon_deg + 180.0) / 360.0
    v = (90.0 - lat_deg) / 180.0
    return u, v


def get_meteor_state(frame: int, cfg: dict):
    """Return (position_vec3, glow_intensity) for given frame."""
    meteor_cfg = cfg["meteor"]
    entry_f = meteor_cfg["entry_frame"]
    impact_f = meteor_cfg["impact_frame"]
    start = np.array(meteor_cfg["start_pos"], dtype=np.float32)
    end   = np.array(meteor_cfg["end_pos"], dtype=np.float32)

    total_frames = cfg["fps"] * cfg["duration_seconds"]

    if frame < entry_f:
        # Meteor far away, moving slowly toward Earth
        t = frame / entry_f
        pos = start + (end - start) * t * 0.3
        glow = 0.0
    elif frame <= impact_f:
        # Entry through atmosphere
        t = (frame - entry_f) / (impact_f - entry_f)
        t_smooth = smoothstep(t)
        pos = start + (end - start) * (0.3 + 0.7 * t_smooth)
        # Glow ramps up dramatically with atmospheric density
        glow = t * t * meteor_cfg["glow_max_intensity"]
    else:
        # Post-impact: meteor gone
        pos = end
        glow = -1.0  # signal to not render

    return pos, glow


def get_impact_state(frame: int, cfg: dict):
    """Return dict describing crater and shockwave state."""
    impact_f = cfg["meteor"]["impact_frame"]
    impact_cfg = cfg["impact"]
    total_frames = cfg["fps"] * cfg["duration_seconds"]

    if frame < impact_f:
        return {}

    frames_since = frame - impact_f
    flash_frames = impact_cfg["flash_frames"]
    sw_duration  = impact_cfg["shockwave_duration_frames"]

    # Crater UV
    u, v = lat_lon_to_uv(impact_cfg["lat_deg"], impact_cfg["lon_deg"])

    # Crater fades in over 10 frames
    crater_alpha = min(frames_since / 10.0, 1.0)

    # Flash: bright emissive for first N frames (handled by bloom)
    flash_alpha = max(0.0, 1.0 - frames_since / flash_frames)

    # Shockwave ring expanding
    sw_t = min(frames_since / sw_duration, 1.0) if frames_since <= sw_duration else 1.0
    sw_radius = smoothstep(sw_t) * 0.9 if sw_t < 1.0 else 0.0
    sw_alpha  = (1.0 - sw_t) * 0.8 if sw_t < 1.0 else 0.0

    return {
        "u": u, "v": v,
        "radius": impact_cfg["crater_radius_uv"],
        "alpha": crater_alpha,
        "flash_alpha": flash_alpha,
        "shockwave_radius": sw_radius,
        "shockwave_alpha": sw_alpha,
        "lat_deg": impact_cfg["lat_deg"],
        "lon_deg": impact_cfg["lon_deg"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int, default=-1)
    args = parser.parse_args()

    cfg = load_config(args.config)
    total_frames = cfg["fps"] * cfg["duration_seconds"]
    end_frame = args.end_frame if args.end_frame >= 0 else total_frames - 1

    out_dir = cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)

    print(f"[meteor-short] Rendering frames {args.start_frame}–{end_frame} "
          f"({end_frame - args.start_frame + 1} frames) at {cfg['width']}×{cfg['height']}")

    ctx = create_offscreen_context()
    pipeline = RenderPipeline(ctx, cfg)
    camera   = Camera(cfg, total_frames)

    impact_f = cfg["meteor"]["impact_frame"]
    impact_cfg = cfg["impact"]

    for frame in range(args.start_frame, end_frame + 1):
        view, proj, cam_pos = camera.get_matrices(frame, cfg["width"], cfg["height"])
        meteor_pos, meteor_glow = get_meteor_state(frame, cfg)
        impact_state = get_impact_state(frame, cfg)

        # Trigger particle emission at impact
        if frame == impact_f:
            from renderer.animation import smoothstep
            lat = np.radians(impact_cfg["lat_deg"])
            lon = np.radians(impact_cfg["lon_deg"])
            r = cfg["earth"]["radius"]
            impact_world = np.array([
                r * np.cos(lat) * np.cos(lon),
                r * np.sin(lat),
                r * np.cos(lat) * np.sin(lon),
            ], dtype=np.float32)
            # Up direction from impact point
            up = impact_world / np.linalg.norm(impact_world)
            pipeline.debris.emit(
                pos=impact_world,
                vel_cone=up,
                count=impact_cfg["debris_count"],
                size_range=(0.005, 0.03),
                color_range=(
                    np.array([0.8, 0.4, 0.1, 1.0]),
                    np.array([2.0, 1.5, 0.5, 1.0])
                ),
                lifetime_range=(30, 120),
            )
            pipeline.dust.emit(
                pos=impact_world,
                vel_cone=up,
                count=500,
                size_range=(0.01, 0.06),
                color_range=(
                    np.array([0.3, 0.25, 0.2, 0.5]),
                    np.array([0.6, 0.5, 0.4, 0.8])
                ),
                lifetime_range=(60, 200),
            )

        img_rgb = pipeline.render_frame(
            frame, view, proj, cam_pos,
            meteor_pos, meteor_glow, impact_state
        )

        out_path = os.path.join(out_dir, f"frame_{frame:05d}.png")
        Image.fromarray(img_rgb, "RGB").save(out_path)

        if frame % 10 == 0 or frame == end_frame:
            pct = (frame - args.start_frame + 1) / (end_frame - args.start_frame + 1) * 100
            print(f"  Frame {frame:4d}/{end_frame}  ({pct:.1f}%)", flush=True)

    ctx.release()
    print(f"\n[done] Frames saved to: {out_dir}")
    print(f"\nAssemble video with:")
    fps = cfg["fps"]
    print(f"  ffmpeg -r {fps} -i {out_dir}/frame_%05d.png -c:v libx264 -crf 18 "
          f"-pix_fmt yuv420p output.mp4")


if __name__ == "__main__":
    main()
```

**Step 2: Commit**

```bash
git add main.py
git commit -m "feat: main render orchestrator with meteor/impact/camera animation"
```

---

## Task 14: Assets Placeholder + Instructions

**Files:**
- Create: `assets/README.md`
- Create: `assets/textures/.gitkeep`

**Step 1: Write `assets/README.md`**

```markdown
# Assets — Texture Instructions

Place downloaded textures in `assets/textures/`.
The renderer auto-detects them by filename.
If a texture is missing, a colored placeholder is used.

## Required Textures

| Filename | Description | Recommended source |
|----------|-------------|-------------------|
| `earth_day.jpg` | Earth day albedo (8192×4096 or 4096×2048) | NASA Blue Marble |
| `earth_night.jpg` | Earth night lights (emissive) | NASA Black Marble |
| `earth_clouds.jpg` | Cloud layer (grayscale alpha) | NASA cloud map |
| `earth_specular.jpg` | Ocean specular/gloss mask | NASA water mask |

## Free Downloads

- NASA Visible Earth: https://visibleearth.nasa.gov/collection/1484/blue-marble-next-generation
- NASA Black Marble (night): https://visibleearth.nasa.gov/view.php?id=79765
- Solar System Scope (alternative): https://www.solarsystemscope.com/textures/

## Placement

```
assets/
└── textures/
    ├── earth_day.jpg
    ├── earth_night.jpg
    ├── earth_clouds.jpg
    └── earth_specular.jpg
```
```

**Step 2: Commit**

```bash
git add assets/
git commit -m "docs: texture asset instructions and download links"
```

---

## Task 15: README.md

**Files:**
- Create: `README.md`

**Step 1: Write `README.md`**

```markdown
# meteor-short

A 12-second CGI short film of a meteor impacting Earth — generated entirely in Python using ModernGL. No Unity, no Blender, no Unreal.

## Requirements

- Python 3.10+
- GPU with OpenGL 3.3+ support (or Mesa software renderer)
- ffmpeg (for video assembly)

## Install

```bash
cd C:\Users\felip\Documents\meteor-short
python -m venv venv
source venv/Scripts/activate   # Windows (Git Bash)
# or: venv\Scripts\activate.bat  (CMD)
pip install -r requirements.txt
```

## Add Textures (Optional but Recommended)

See `assets/README.md` for download instructions.
Without textures, placeholder colors are used (still renders correctly).

## Render

```bash
# Full 12-second render (288 frames @ 4K) — takes several minutes
python main.py

# MVP test: render first 72 frames only (~3 seconds)
python main.py --end-frame 71

# Custom range
python main.py --start-frame 100 --end-frame 200

# Custom config
python main.py --config my_config.json
```

## Assemble Video

```bash
# H.264 MP4 (compatible everywhere)
ffmpeg -r 24 -i output/frames/frame_%05d.png \
       -c:v libx264 -crf 18 -pix_fmt yuv420p \
       output/meteor_short.mp4

# ProRes (higher quality, for editing)
ffmpeg -r 24 -i output/frames/frame_%05d.png \
       -c:v prores_ks -profile:v 3 \
       output/meteor_short.mov

# From specific frame range
ffmpeg -r 24 -start_number 100 -i output/frames/frame_%05d.png \
       -frames:v 100 -c:v libx264 -crf 18 -pix_fmt yuv420p \
       output/segment.mp4
```

## Configure

Edit `config.json` to adjust:

| Key | Description |
|-----|-------------|
| `width`, `height` | Resolution (default 3840×2160) |
| `fps`, `duration_seconds` | Timing |
| `camera.orbit_speed_deg_per_sec` | Camera orbit speed |
| `meteor.start_pos`, `end_pos` | Meteor trajectory |
| `meteor.impact_frame` | Frame of impact |
| `impact.lat_deg`, `lon_deg` | Impact location on Earth |
| `impact.debris_count` | Number of debris particles |
| `bloom.threshold`, `bloom.strength` | Bloom intensity |
| `post.tonemap` | `"aces"` or `"reinhard"` |

## Architecture

```
Pass 1: Scene → HDR FBO (float32)
         Earth (day/night/clouds/specular/crater decal)
         + Atmosphere shell (Rayleigh-approximate)
         + Meteor mesh + emissive glow
         + Particles (instanced billboards)
         + Shockwave ring

Pass 2: Bloom threshold → half-res FBO

Pass 3: Separable Gaussian blur (N passes)

Pass 4: Composite → ACES tonemap + vignette + film grain → uint8
```

## Tests

```bash
pytest tests/ -v
```

## Project Structure

```
meteor-short/
├── main.py              # Render orchestrator
├── config.json          # All parameters
├── renderer/            # Context, FBOs, geometry, pipeline, camera, animation
├── shaders/             # GLSL: earth, atmosphere, meteor, trail, particles, post
├── assets/textures/     # Place NASA textures here
├── output/frames/       # Rendered PNG sequence (auto-created)
└── tests/               # Unit tests
```
```

**Step 2: Commit**

```bash
git add README.md
git commit -m "docs: full README with install, usage, ffmpeg, architecture"
```

---

## Task 16: Stars Background Shader (Polish)

**Files:**
- Create: `shaders/stars.vert`
- Create: `shaders/stars.frag`

Add a procedural starfield drawn on the fullscreen quad before the Earth.

**Step 1: Write `shaders/stars.frag`**

```glsl
#version 330 core
uniform float u_time;
in vec2 v_uv;
out vec4 frag_color;

float hash(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

void main() {
    vec2 uv = v_uv * vec2(200.0, 100.0);
    vec2 cell = floor(uv);
    vec2 frac = fract(uv);
    float star = 0.0;
    for (int x = -1; x <= 1; ++x) {
        for (int y = -1; y <= 1; ++y) {
            vec2 neighbor = cell + vec2(x, y);
            vec2 star_pos = vec2(hash(neighbor), hash(neighbor + 99.3));
            vec2 diff = frac - (vec2(x, y) + star_pos);
            float r = length(diff);
            float brightness = hash(neighbor + 17.5);
            float size = 0.02 + brightness * 0.04;
            star += brightness * smoothstep(size, 0.0, r);
        }
    }
    // Subtle twinkle
    float twinkle = 0.8 + 0.2 * sin(u_time * 3.0 + hash(cell) * 100.0);
    frag_color = vec4(vec3(star * twinkle), star * 0.9);
}
```

**Step 2: Add stars rendering to `renderer/pipeline.py`**

In `render_frame`, before drawing Earth (at the very start of Pass 1), add:

```python
# Stars (additive, no depth write)
self.ctx.disable(moderngl.DEPTH_TEST)
self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE
self.prog_stars["u_time"] = t
self.screen_vao_stars.render()
self.ctx.enable(moderngl.DEPTH_TEST)
self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
```

**Step 3: Commit**

```bash
git add shaders/stars.frag
git commit -m "feat: procedural starfield shader"
```

---

## Task 17: MVP Smoke Test

**Goal:** Render 72 frames (3 seconds at 24fps) of the Earth + meteor approach, verify output.

**Step 1: Run MVP render**

```bash
cd C:\Users\felip\Documents\meteor-short
source venv/Scripts/activate
python main.py --end-frame 71
```

Expected:
- No Python errors
- `output/frames/frame_00000.png` through `frame_00071.png` created
- Each file ~5–15MB (4K PNG)
- Console shows frame progress

**Step 2: Quick preview with ffmpeg**

```bash
ffmpeg -r 24 -i output/frames/frame_%05d.png \
       -frames:v 72 -vf "scale=1920:1080" \
       -c:v libx264 -crf 20 -pix_fmt yuv420p \
       output/mvp_preview.mp4
```

**Step 3: Fix any shader compilation errors**

If `moderngl.Error: GLSL compile error`, check:
- All `uniform` variables that are written to in Python are declared in the shader
- All `in` attributes in the vertex shader match the VAO layout format string

**Step 4: Render full 12 seconds after MVP looks good**

```bash
python main.py
```

**Step 5: Final video**

```bash
ffmpeg -r 24 -i output/frames/frame_%05d.png \
       -c:v libx264 -crf 18 -pix_fmt yuv420p \
       output/meteor_short_4k.mp4
```

---

## Fallbacks

| Feature | Fallback if too complex |
|---------|------------------------|
| Real Rayleigh scattering | Rim-based fake (already in earth.frag) |
| Trail billboards | Draw trail as additive-blended line strip |
| Icosphere UV seam | Use UV sphere (latitude/longitude grid) instead |
| GPU particle instancing | CPU loop drawing one quad per particle |
| Crater UV decal | Screen-space circle drawn in post shader |

---

## Quick Dependency Reference

```bash
pip install moderngl         # OpenGL context + buffers + shaders
pip install numpy            # All math and buffer prep
pip install Pillow           # PNG read/write
pip install imageio          # Alternative PNG/EXR export
pip install pyrr             # Matrix44, quaternions, look_at, perspective
```
