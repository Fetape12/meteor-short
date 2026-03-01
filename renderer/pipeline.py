"""
RenderPipeline: owns all ModernGL resources and executes the 4-pass render per frame.

Pass 1  — Scene (HDR float32 FBO):  stars, Earth, atmosphere, meteor, trail, particles, shockwave
Pass 2  — Bloom threshold  (half-res FBO)
Pass 3a/b — Separable Gaussian blur  (repeated N times)
Pass 4  — Composite: scene + bloom, ACES tonemap, vignette, grain → uint8
"""
import os
import numpy as np
import moderngl
import pyrr

from renderer.fbo import create_color_fbo, read_fbo_to_numpy
from renderer.geometry import make_icosphere, make_fullscreen_quad
from renderer.particles import ParticleSystem


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sd() -> str:
    """Absolute path to the shaders/ directory."""
    return os.path.join(os.path.dirname(os.path.dirname(__file__)), "shaders")


def _load(name: str) -> str:
    with open(os.path.join(_sd(), name)) as f:
        return f.read()


def _prog(ctx, vert: str, frag: str) -> moderngl.Program:
    return ctx.program(vertex_shader=_load(vert), fragment_shader=_load(frag))


def _identity() -> np.ndarray:
    return np.eye(4, dtype=np.float32)


# ---------------------------------------------------------------------------
# RenderPipeline
# ---------------------------------------------------------------------------

class RenderPipeline:
    def __init__(self, ctx: moderngl.Context, cfg: dict):
        self.ctx = ctx
        self.cfg = cfg
        self.W   = cfg["width"]
        self.H   = cfg["height"]

        self._compile_programs()
        self._create_fbos()
        self._setup_geometry()
        self._load_textures()

        # Particle systems
        self.debris = ParticleSystem(max_count=cfg["impact"]["debris_count"])
        self.dust   = ParticleSystem(max_count=600)

    # ------------------------------------------------------------------ #
    #  Shader programs                                                     #
    # ------------------------------------------------------------------ #

    def _compile_programs(self):
        ctx = self.ctx
        sv  = "screen.vert"

        self.prog_stars     = _prog(ctx, "stars.vert",       "stars.frag")
        self.prog_earth     = _prog(ctx, "earth.vert",       "earth.frag")
        self.prog_atm       = _prog(ctx, "atmosphere.vert",  "atmosphere.frag")
        self.prog_meteor    = _prog(ctx, "meteor.vert",       "meteor.frag")
        self.prog_trail     = _prog(ctx, "trail.vert",        "trail.frag")
        self.prog_shock     = _prog(ctx, "shockwave.vert",    "shockwave.frag")
        self.prog_particles = _prog(ctx, "particles.vert",    "particles.frag")
        self.prog_threshold = _prog(ctx, sv, "bloom_threshold.frag")
        self.prog_blur      = _prog(ctx, sv, "bloom_blur.frag")
        self.prog_post      = _prog(ctx, sv, "post.frag")

    # ------------------------------------------------------------------ #
    #  FBOs                                                                #
    # ------------------------------------------------------------------ #

    def _create_fbos(self):
        W, H = self.W, self.H
        ctx  = self.ctx
        hw, hh = W // 2, H // 2

        self.fbo_scene  = create_color_fbo(ctx, W,  H,  dtype="f4")
        self.fbo_bright = create_color_fbo(ctx, hw, hh, dtype="f4")
        self.fbo_blur_h = create_color_fbo(ctx, hw, hh, dtype="f4")
        self.fbo_blur_v = create_color_fbo(ctx, hw, hh, dtype="f4")
        self.fbo_final  = create_color_fbo(ctx, W,  H,  dtype="f4")

    # ------------------------------------------------------------------ #
    #  Geometry / VAOs                                                     #
    # ------------------------------------------------------------------ #

    def _setup_geometry(self):
        ctx = self.ctx
        cfg = self.cfg

        # ---- Earth ----
        e_verts, e_idx = make_icosphere(subdivisions=cfg["earth"]["subdivisions"])
        e_vbo = ctx.buffer(e_verts.tobytes())
        e_ibo = ctx.buffer(e_idx.tobytes())
        self.earth_vao = ctx.vertex_array(
            self.prog_earth,
            [(e_vbo, "3f 3f 2f", "in_pos", "in_normal", "in_uv")],
            index_buffer=e_ibo,
        )

        # ---- Atmosphere shell (slightly larger sphere) ----
        r_atm = cfg["earth"]["radius"] * 1.022
        a_verts, a_idx = make_icosphere(subdivisions=4, radius=r_atm)
        a_vbo = ctx.buffer(a_verts.tobytes())
        a_ibo = ctx.buffer(a_idx.tobytes())
        self.atm_vao = ctx.vertex_array(
            self.prog_atm,
            [(a_vbo, "3f 3f 8x", "in_pos", "in_normal")],  # skip 8-byte UV
            index_buffer=a_ibo,
        )

        # ---- Meteor (deformed icosphere) ----
        m_verts, m_idx = make_icosphere(subdivisions=1, radius=0.028)
        rng = np.random.default_rng(77)
        m_verts[:, :3] *= (1.0 + rng.uniform(-0.18, 0.18, (len(m_verts), 3)).astype(np.float32))
        norms = m_verts[:, :3] / (np.linalg.norm(m_verts[:, :3], axis=1, keepdims=True) + 1e-8)
        m_verts[:, 3:6] = norms
        m_vbo = ctx.buffer(m_verts.astype(np.float32).tobytes())
        m_ibo = ctx.buffer(m_idx.tobytes())
        self.meteor_vao = ctx.vertex_array(
            self.prog_meteor,
            [(m_vbo, "3f 3f 8x", "in_pos", "in_normal")],  # skip 8-byte UV
            index_buffer=m_ibo,
        )
        self._meteor_idx_count = m_idx.size

        # ---- Fullscreen quad (shared across post passes) ----
        quad = make_fullscreen_quad()
        q_vbo = ctx.buffer(quad.tobytes())
        self.stars_vao     = ctx.vertex_array(self.prog_stars,     [(q_vbo, "2f 2f", "in_pos", "in_uv")])
        self.thresh_vao    = ctx.vertex_array(self.prog_threshold,  [(q_vbo, "2f 2f", "in_pos", "in_uv")])
        self.blur_vao      = ctx.vertex_array(self.prog_blur,       [(q_vbo, "2f 2f", "in_pos", "in_uv")])
        self.post_vao      = ctx.vertex_array(self.prog_post,       [(q_vbo, "2f 2f", "in_pos", "in_uv")])

        # ---- Shockwave (flat quad around impact point) ----
        # World-space quad, 2 units wide, in XZ plane — model matrix places it
        sw = np.array([
            [-1.0, 0.0, -1.0, 0.0, 0.0],
            [ 1.0, 0.0, -1.0, 1.0, 0.0],
            [ 1.0, 0.0,  1.0, 1.0, 1.0],
            [-1.0, 0.0, -1.0, 0.0, 0.0],
            [ 1.0, 0.0,  1.0, 1.0, 1.0],
            [-1.0, 0.0,  1.0, 0.0, 1.0],
        ], dtype=np.float32)
        sw_vbo = ctx.buffer(sw.tobytes())
        self.shock_vao = ctx.vertex_array(
            self.prog_shock,
            [(sw_vbo, "3f 2f", "in_pos", "in_uv")],
        )

        # ---- Particle billboard quad ----
        p_quad = np.array([
            [-0.5, -0.5, 0.0],
            [ 0.5, -0.5, 0.0],
            [ 0.5,  0.5, 0.0],
            [-0.5, -0.5, 0.0],
            [ 0.5,  0.5, 0.0],
            [-0.5,  0.5, 0.0],
        ], dtype=np.float32)
        self._p_quad_vbo = ctx.buffer(p_quad.tobytes())

        max_p = self.cfg["impact"]["debris_count"] + 600
        self._p_inst_buf = ctx.buffer(
            np.zeros((max_p, 9), dtype=np.float32).tobytes(),
            dynamic=True,
        )
        self.particle_vao = ctx.vertex_array(
            self.prog_particles,
            [
                (self._p_quad_vbo,  "3f /v", "in_quad_pos"),
                (self._p_inst_buf,  "3f 1f 4f 1f /i",
                 "in_instance_pos", "in_instance_size",
                 "in_instance_color", "in_instance_age"),
            ],
        )

        # ---- Trail billboard segments ----
        # Built dynamically each frame; stored as a simple dynamic VBO
        self._trail_max_segs = 40
        self._trail_vbo = ctx.buffer(
            np.zeros((self._trail_max_segs * 6, 6), dtype=np.float32).tobytes(),
            dynamic=True,
        )
        self.trail_vao = ctx.vertex_array(
            self.prog_trail,
            [(self._trail_vbo, "3f 2f 1f", "in_pos", "in_uv", "in_age")],
        )
        self._trail_history: list = []   # list of (pos, glow) tuples

    # ------------------------------------------------------------------ #
    #  Textures  (procedural — no external files required)                 #
    # ------------------------------------------------------------------ #

    def _load_textures(self):
        """
        Try to load textures from assets/textures/.
        Fall back to procedurally generated textures if files are absent.
        """
        assets = os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets", "textures")

        tex_size = (1024, 512)   # internal GPU texture size (keep VRAM reasonable)
        self.tex_day      = self._tex_or_proc(assets, "earth_day.jpg",      self._gen_day,      tex_size)
        self.tex_night    = self._tex_or_proc(assets, "earth_night.jpg",     self._gen_night,    tex_size)
        self.tex_clouds   = self._tex_or_proc(assets, "earth_clouds.jpg",    self._gen_clouds,   tex_size)
        self.tex_specular = self._tex_or_proc(assets, "earth_specular.jpg",  self._gen_specular, tex_size)

    def _tex_or_proc(self, assets_dir, filename, generator_fn, size):
        path = os.path.join(assets_dir, filename)
        if os.path.exists(path):
            from PIL import Image
            Image.MAX_IMAGE_PIXELS = None   # allow large NASA textures
            img = Image.open(path).convert("RGB")
            img.thumbnail(size, Image.LANCZOS)   # efficient in-place downsample
            img = img.convert("RGBA").resize(size)
            data = img.tobytes()
        else:
            data = generator_fn(size)
        tex = self.ctx.texture(size, 4, data)
        tex.filter    = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        tex.repeat_x  = True
        tex.repeat_y  = False
        tex.build_mipmaps()
        return tex

    # ---- Procedural texture generators -------------------------------- #

    @staticmethod
    def _gen_day(size) -> bytes:
        """Procedural Earth: continents (green/brown) on blue ocean."""
        W, H = size
        rng  = np.random.default_rng(1)

        # Simple fractal noise: sum of sine waves at multiple frequencies
        x = np.linspace(0, 2 * np.pi, W, endpoint=False)
        y = np.linspace(0, np.pi,     H, endpoint=False)
        xx, yy = np.meshgrid(x, y)

        noise = np.zeros((H, W), dtype=np.float32)
        for freq, amp in [(1, 0.5), (2, 0.25), (4, 0.15), (8, 0.07), (16, 0.03)]:
            phase = rng.uniform(0, 2 * np.pi, (3, 2))
            noise += amp * (
                np.sin(freq * xx + phase[0, 0]) * np.cos(freq * yy + phase[0, 1]) +
                np.sin(freq * xx * 1.3 + phase[1, 0]) * np.sin(freq * yy * 0.8 + phase[1, 1]) +
                np.cos(freq * xx * 0.7 + phase[2, 0]) * np.cos(freq * yy * 1.2 + phase[2, 1])
            )

        # Normalise noise to [0,1]
        noise = (noise - noise.min()) / (noise.max() - noise.min() + 1e-8)

        # Latitude weight: less land near poles
        lat_mask = np.sin(yy) ** 0.4
        threshold = 0.52 + 0.08 * lat_mask

        land = noise > threshold

        # Colours
        img = np.zeros((H, W, 4), dtype=np.uint8)
        # Ocean: deep blue
        img[~land] = [18, 60, 130, 255]
        # Shallow water near coast
        coast = ~land & (noise > threshold - 0.06)
        img[coast] = [35, 100, 160, 255]
        # Land: green
        img[land]  = [45, 100, 40, 255]
        # High elevation: brown/grey mountains
        mountain = land & (noise > threshold + 0.15)
        img[mountain] = [110, 90, 65, 255]
        # Ice caps at poles
        poles = (yy < 0.22) | (yy > np.pi - 0.22)
        img[poles] = [230, 235, 245, 255]

        return img.tobytes()

    @staticmethod
    def _gen_night(size) -> bytes:
        """Night-side city lights: bright clusters over land areas."""
        W, H = size
        rng  = np.random.default_rng(2)

        # Reuse the same land mask logic as day texture
        x  = np.linspace(0, 2 * np.pi, W, endpoint=False)
        y  = np.linspace(0, np.pi,     H, endpoint=False)
        xx, yy = np.meshgrid(x, y)

        noise = np.zeros((H, W), dtype=np.float32)
        rng2  = np.random.default_rng(1)  # same seed as _gen_day for matching land
        for freq, amp in [(1, 0.5), (2, 0.25), (4, 0.15), (8, 0.07), (16, 0.03)]:
            phase = rng2.uniform(0, 2 * np.pi, (3, 2))
            noise += amp * (
                np.sin(freq * xx + phase[0, 0]) * np.cos(freq * yy + phase[0, 1]) +
                np.sin(freq * xx * 1.3 + phase[1, 0]) * np.sin(freq * yy * 0.8 + phase[1, 1]) +
                np.cos(freq * xx * 0.7 + phase[2, 0]) * np.cos(freq * yy * 1.2 + phase[2, 1])
            )
        noise = (noise - noise.min()) / (noise.max() - noise.min() + 1e-8)
        lat_mask = np.sin(yy) ** 0.4
        threshold = 0.52 + 0.08 * lat_mask
        land = noise > threshold

        # Scatter city lights over land
        lights = np.zeros((H, W), dtype=np.float32)
        n_cities = 2200
        cx = rng.integers(0, W, n_cities)
        cy = rng.integers(0, H, n_cities)
        brightness = rng.uniform(0.3, 1.0, n_cities)
        # Only keep cities on land
        for i in range(n_cities):
            if land[cy[i], cx[i]]:
                lights[cy[i], cx[i]] = brightness[i]

        # Blur with repeated uniform filter (approximates Gaussian), pure numpy
        def box_blur(a, r=4, passes=3):
            k = np.ones(r, dtype=np.float32) / r
            for _ in range(passes):
                a = np.apply_along_axis(lambda x: np.convolve(x, k, mode='same'), 0, a)
                a = np.apply_along_axis(lambda x: np.convolve(x, k, mode='same'), 1, a)
            return a
        lights = box_blur(lights, r=7, passes=3)
        lights = np.clip(lights * 20.0, 0.0, 1.0)

        img = np.zeros((H, W, 4), dtype=np.uint8)
        # Warm yellowish-white city glow
        img[:, :, 0] = (lights * 255).astype(np.uint8)
        img[:, :, 1] = (lights * 220).astype(np.uint8)
        img[:, :, 2] = (lights * 140).astype(np.uint8)
        img[:, :, 3] = 255

        return img.tobytes()

    @staticmethod
    def _gen_clouds(size) -> bytes:
        """Procedural cloud cover: fractal noise, alpha in R channel."""
        W, H = size
        rng  = np.random.default_rng(3)

        x  = np.linspace(0, 2 * np.pi, W, endpoint=False)
        y  = np.linspace(0, np.pi,     H, endpoint=False)
        xx, yy = np.meshgrid(x, y)

        cloud = np.zeros((H, W), dtype=np.float32)
        for freq, amp in [(2, 0.4), (4, 0.3), (8, 0.2), (16, 0.1)]:
            ph = rng.uniform(0, 2 * np.pi, 4)
            cloud += amp * (
                np.sin(freq * xx + ph[0]) * np.cos(freq * yy * 0.6 + ph[1]) +
                np.cos(freq * xx * 1.1 + ph[2]) * np.sin(freq * yy + ph[3])
            )
        cloud = (cloud - cloud.min()) / (cloud.max() - cloud.min() + 1e-8)
        # Threshold: only show dense cloud regions
        cloud = np.clip((cloud - 0.45) * 4.0, 0.0, 1.0)

        img = np.zeros((H, W, 4), dtype=np.uint8)
        img[:, :, 0] = (cloud * 255).astype(np.uint8)  # R used as alpha in shader
        img[:, :, 1] = img[:, :, 0]
        img[:, :, 2] = img[:, :, 0]
        img[:, :, 3] = 255

        return img.tobytes()

    @staticmethod
    def _gen_specular(size) -> bytes:
        """Specular / gloss mask: ocean = bright, land = dark."""
        W, H = size
        rng  = np.random.default_rng(1)  # same land mask as day

        x  = np.linspace(0, 2 * np.pi, W, endpoint=False)
        y  = np.linspace(0, np.pi,     H, endpoint=False)
        xx, yy = np.meshgrid(x, y)

        noise = np.zeros((H, W), dtype=np.float32)
        for freq, amp in [(1, 0.5), (2, 0.25), (4, 0.15), (8, 0.07), (16, 0.03)]:
            phase = rng.uniform(0, 2 * np.pi, (3, 2))
            noise += amp * (
                np.sin(freq * xx + phase[0, 0]) * np.cos(freq * yy + phase[0, 1]) +
                np.sin(freq * xx * 1.3 + phase[1, 0]) * np.sin(freq * yy * 0.8 + phase[1, 1]) +
                np.cos(freq * xx * 0.7 + phase[2, 0]) * np.cos(freq * yy * 1.2 + phase[2, 1])
            )
        noise = (noise - noise.min()) / (noise.max() - noise.min() + 1e-8)
        lat_mask = np.sin(yy) ** 0.4
        threshold = 0.52 + 0.08 * lat_mask
        ocean = noise <= threshold

        img = np.zeros((H, W, 4), dtype=np.uint8)
        img[ocean]  = [210, 210, 230, 255]   # reflective ocean
        img[~ocean] = [15,  15,  10,  255]   # matte land
        return img.tobytes()

    # ------------------------------------------------------------------ #
    #  Trail geometry builder                                              #
    # ------------------------------------------------------------------ #

    def _update_trail(self, meteor_pos: np.ndarray, glow: float, cam_pos: np.ndarray):
        """Push new position onto history, rebuild trail VBO."""
        if glow > 0.1:
            self._trail_history.append((meteor_pos.copy(), glow))
        # Keep only last N segments
        max_h = self._trail_max_segs
        if len(self._trail_history) > max_h:
            self._trail_history = self._trail_history[-max_h:]

        if len(self._trail_history) < 2:
            return 0  # no geometry to draw

        # Build billboard quads: each pair of consecutive positions → one quad
        history = self._trail_history
        n_segs  = len(history) - 1
        verts   = []

        for i in range(n_segs):
            p0, g0 = history[i]
            p1, g1 = history[i + 1]
            age0   = 1.0 - (i / max_h)
            age1   = 1.0 - ((i + 1) / max_h)

            # Width based on glow and position in trail
            width  = 0.008 * ((g0 + g1) * 0.5) * (1.0 - i / max_h * 0.5)

            # Perpendicular direction (camera-facing)
            seg_dir = p1 - p0
            to_cam  = cam_pos - (p0 + p1) * 0.5
            perp    = np.cross(seg_dir, to_cam)
            plen    = np.linalg.norm(perp)
            if plen < 1e-8:
                continue
            perp = (perp / plen) * width

            # 2 triangles per segment (6 vertices), each vertex: pos(3) uv(2) age(1)
            tl = p0 + perp;  tr = p0 - perp
            bl = p1 + perp;  br = p1 - perp

            verts += [
                list(tl) + [0.0, age0] + [age0],
                list(tr) + [1.0, age0] + [age0],
                list(br) + [1.0, age1] + [age1],
                list(tl) + [0.0, age0] + [age0],
                list(br) + [1.0, age1] + [age1],
                list(bl) + [0.0, age1] + [age1],
            ]

        if not verts:
            return 0

        arr = np.array(verts, dtype=np.float32)
        # Pad to buffer size
        buf = np.zeros((self._trail_max_segs * 6, 6), dtype=np.float32)
        n   = min(len(arr), self._trail_max_segs * 6)
        buf[:n] = arr[:n]
        self._trail_vbo.write(buf.tobytes())
        return n  # number of vertices to draw

    # ------------------------------------------------------------------ #
    #  Per-frame render                                                    #
    # ------------------------------------------------------------------ #

    def render_frame(
        self,
        frame: int,
        view: np.ndarray,
        proj: np.ndarray,
        cam_pos: np.ndarray,
        meteor_pos: np.ndarray,
        meteor_glow: float,
        impact_state: dict,
    ) -> np.ndarray:
        """
        Render one frame through all 4 passes.
        Returns uint8 RGB numpy array (H, W, 3).
        """
        ctx = self.ctx
        cfg = self.cfg
        t   = frame / cfg["fps"]

        sun_raw = np.array(cfg["sun"]["direction"], dtype=np.float32)
        sun_dir = sun_raw / (np.linalg.norm(sun_raw) + 1e-8)

        # Camera basis vectors (for billboard alignment)
        # view is column-major from pyrr: view[row, col]
        cam_right = np.array([view[0, 0], view[1, 0], view[2, 0]], dtype=np.float32)
        cam_up    = np.array([view[0, 1], view[1, 1], view[2, 1]], dtype=np.float32)

        # ============================================================== #
        # Pass 1 — Scene (HDR)                                           #
        # ============================================================== #

        self.fbo_scene.use()
        ctx.viewport = (0, 0, self.W, self.H)
        ctx.clear(0.0, 0.0, 0.0, 1.0)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

        # -- Stars (additive, no depth) --
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE
        self.prog_stars["u_time"] = t
        self.stars_vao.render()
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

        # -- Earth --
        model  = _identity()
        mvp    = (proj @ view @ model)
        n_mat  = model  # uniform scale only, so normal matrix == model

        self.prog_earth["u_mvp"].write(mvp.T.tobytes())
        self.prog_earth["u_model"].write(model.T.tobytes())
        self.prog_earth["u_normal_mat"].write(n_mat.T.tobytes())
        self.prog_earth["u_sun_dir"].write(sun_dir.tobytes())
        self.prog_earth["u_cam_pos"].write(cam_pos.tobytes())
        self.prog_earth["u_cloud_offset"] = frame * cfg["earth"]["cloud_rotation_speed"]

        imp = impact_state
        self.prog_earth["u_crater_u"]      = float(imp.get("u",      0.0))
        self.prog_earth["u_crater_v"]      = float(imp.get("v",      0.0))
        self.prog_earth["u_crater_radius"] = float(imp.get("radius", 0.0))
        self.prog_earth["u_crater_alpha"]  = float(imp.get("alpha",  0.0))

        self.tex_day.use(location=0);      self.prog_earth["u_day_tex"]      = 0
        self.tex_night.use(location=1);    self.prog_earth["u_night_tex"]    = 1
        self.tex_clouds.use(location=2);   self.prog_earth["u_clouds_tex"]   = 2
        self.tex_specular.use(location=3); self.prog_earth["u_specular_tex"] = 3

        self.earth_vao.render()

        # -- Atmosphere (additive blend, no depth write) --
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE
        ctx.disable(moderngl.DEPTH_TEST)

        self.prog_atm["u_mvp"].write(mvp.T.tobytes())
        self.prog_atm["u_model"].write(model.T.tobytes())
        self.prog_atm["u_sun_dir"].write(sun_dir.tobytes())
        self.prog_atm["u_cam_pos"].write(cam_pos.tobytes())
        self.atm_vao.render()

        ctx.enable(moderngl.DEPTH_TEST)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

        # -- Meteor --
        if meteor_glow >= 0.0:
            vel_dir = np.array(cfg["meteor"]["end_pos"]) - np.array(cfg["meteor"]["start_pos"])
            vel_dir = (vel_dir / (np.linalg.norm(vel_dir) + 1e-8)).astype(np.float32)

            m_model = pyrr.matrix44.create_from_translation(meteor_pos, dtype=np.float32)
            m_mvp   = proj @ view @ m_model

            self.prog_meteor["u_mvp"].write(m_mvp.T.tobytes())
            self.prog_meteor["u_model"].write(m_model.T.tobytes())
            self.prog_meteor["u_sun_dir"].write(sun_dir.tobytes())
            self.prog_meteor["u_glow_intensity"] = float(meteor_glow)
            self.prog_meteor["u_velocity_dir"].write(vel_dir.tobytes())
            self.meteor_vao.render()

            # -- Trail (additive) --
            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE
            n_trail = self._update_trail(meteor_pos, meteor_glow, cam_pos)
            if n_trail > 0:
                self.prog_trail["u_mvp"].write((proj @ view @ _identity()).T.tobytes())
                self.prog_trail["u_glow_intensity"] = float(meteor_glow)
                self.trail_vao.render(vertices=n_trail)
            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

        # -- Shockwave --
        sw_radius = float(imp.get("shockwave_radius", 0.0))
        if sw_radius > 0.0:
            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE
            ctx.disable(moderngl.DEPTH_TEST)
            sw_model = self._shockwave_model(imp)
            sw_mvp   = proj @ view @ sw_model
            self.prog_shock["u_mvp"].write(sw_mvp.T.tobytes())
            self.prog_shock["u_radius"]    = sw_radius
            self.prog_shock["u_thickness"] = 0.18
            self.prog_shock["u_alpha"]     = float(imp.get("shockwave_alpha", 1.0))
            self.shock_vao.render()
            ctx.enable(moderngl.DEPTH_TEST)
            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

        # -- Particles (additive) --
        self.debris.update()
        self.dust.update(gravity=np.array([0.0, 0.000025, 0.0], dtype=np.float32), drag=0.98)

        d_data  = self.debris.get_instance_data()
        du_data = self.dust.get_instance_data()
        all_data = []
        if len(d_data) > 0:  all_data.append(d_data)
        if len(du_data) > 0: all_data.append(du_data)

        if all_data:
            combined = np.concatenate(all_data, axis=0)
            max_p    = self.cfg["impact"]["debris_count"] + 600
            count    = min(len(combined), max_p)
            buf      = np.zeros((max_p, 9), dtype=np.float32)
            buf[:count] = combined[:count]
            self._p_inst_buf.write(buf.tobytes())

            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE
            ctx.disable(moderngl.DEPTH_TEST)
            self.prog_particles["u_view"].write(view.T.tobytes())
            self.prog_particles["u_proj"].write(proj.T.tobytes())
            self.prog_particles["u_cam_right"].write(cam_right.tobytes())
            self.prog_particles["u_cam_up"].write(cam_up.tobytes())
            self.particle_vao.render(vertices=6, instances=count)
            ctx.enable(moderngl.DEPTH_TEST)
            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

        ctx.disable(moderngl.BLEND)
        ctx.disable(moderngl.DEPTH_TEST)

        # ============================================================== #
        # Pass 2 — Bloom threshold                                        #
        # ============================================================== #

        hw, hh = self.W // 2, self.H // 2
        self.fbo_bright.use()
        ctx.viewport = (0, 0, hw, hh)
        ctx.clear(0.0, 0.0, 0.0, 1.0)
        self.fbo_scene.color_attachments[0].use(location=0)
        self.prog_threshold["u_scene"]     = 0
        self.prog_threshold["u_threshold"] = float(cfg["bloom"]["threshold"])
        self.thresh_vao.render()

        # ============================================================== #
        # Pass 3 — Separable Gaussian blur                                #
        # ============================================================== #

        blur_passes = cfg["bloom"]["blur_passes"]
        src = self.fbo_bright

        for _ in range(blur_passes):
            # Horizontal
            self.fbo_blur_h.use()
            ctx.clear(0.0, 0.0, 0.0, 1.0)
            src.color_attachments[0].use(location=0)
            self.prog_blur["u_tex"]       = 0
            self.prog_blur["u_direction"] = (1.0, 0.0)
            self.prog_blur["u_tex_size"]  = (float(hw), float(hh))
            self.blur_vao.render()

            # Vertical
            self.fbo_blur_v.use()
            ctx.clear(0.0, 0.0, 0.0, 1.0)
            self.fbo_blur_h.color_attachments[0].use(location=0)
            self.prog_blur["u_tex"]       = 0
            self.prog_blur["u_direction"] = (0.0, 1.0)
            self.blur_vao.render()

            src = self.fbo_blur_v

        # ============================================================== #
        # Pass 4 — Composite + post-process                              #
        # ============================================================== #

        self.fbo_final.use()
        ctx.viewport = (0, 0, self.W, self.H)
        ctx.clear(0.0, 0.0, 0.0, 1.0)

        self.fbo_scene.color_attachments[0].use(location=0)
        self.fbo_blur_v.color_attachments[0].use(location=1)

        post = cfg["post"]
        self.prog_post["u_scene"]            = 0
        self.prog_post["u_bloom"]            = 1
        self.prog_post["u_bloom_strength"]   = float(cfg["bloom"]["strength"])
        self.prog_post["u_exposure"]         = float(post["exposure"])
        self.prog_post["u_vignette_strength"]= float(post["vignette_strength"])
        self.prog_post["u_grain_strength"]   = float(post["grain_strength"])
        self.prog_post["u_time"]             = t
        self.post_vao.render()

        # ============================================================== #
        # Read back as uint8 RGB                                          #
        # ============================================================== #

        raw   = self.fbo_final.read(components=3, dtype="f4")
        img_f = np.frombuffer(raw, dtype=np.float32).reshape(self.H, self.W, 3)
        img   = np.clip(img_f * 255.0, 0, 255).astype(np.uint8)
        return img[::-1].copy()   # flip Y (GL origin = bottom-left)

    # ------------------------------------------------------------------ #
    #  Shockwave model matrix                                              #
    # ------------------------------------------------------------------ #

    def _shockwave_model(self, imp: dict) -> np.ndarray:
        """
        Place the shockwave ring flat on the Earth's surface at impact lat/lon,
        tangent to the sphere.
        """
        lat = np.radians(imp.get("lat_deg", 0.0))
        lon = np.radians(imp.get("lon_deg", 0.0))
        r   = self.cfg["earth"]["radius"]

        # Surface point
        sx = r * np.cos(lat) * np.cos(lon)
        sy = r * np.sin(lat)
        sz = r * np.cos(lat) * np.sin(lon)

        # Outward normal = up direction at impact point
        nx, ny, nz = sx / r, sy / r, sz / r
        surface_normal = np.array([nx, ny, nz], dtype=np.float32)

        # Build rotation from world Y to surface normal
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        axis = np.cross(world_up, surface_normal)
        axis_len = np.linalg.norm(axis)
        if axis_len > 1e-6:
            axis /= axis_len
            angle = np.arccos(np.clip(np.dot(world_up, surface_normal), -1, 1))
            rot = pyrr.matrix44.create_from_axis_rotation(axis, angle, dtype=np.float32)
        else:
            rot = _identity()

        # Scale by ring world-space size
        sw_radius = imp.get("shockwave_radius", 0.0)
        scale = pyrr.matrix44.create_from_scale([sw_radius, sw_radius, sw_radius], dtype=np.float32)

        trans = pyrr.matrix44.create_from_translation([sx, sy, sz], dtype=np.float32)

        return trans @ rot @ scale
