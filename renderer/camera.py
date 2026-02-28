"""Orbital camera with dolly, handheld jitter, and animated distance."""
import numpy as np
import pyrr
from renderer.animation import Keyframes


class Camera:
    def __init__(self, cfg: dict, total_frames: int):
        cam = cfg.get("camera", {})
        self.fov_deg = cam.get("fov_deg", 45.0)
        self.near = 0.1
        self.far = 100.0
        self.handheld = cam.get("handheld_strength", 0.0008)
        fps = cfg.get("fps", 24)

        start_dist = cam.get("start_distance", 3.5)
        end_dist = cam.get("end_distance", 2.8)
        orbit_speed_dps = cam.get("orbit_speed_deg_per_sec", 8.0)
        self.orbit_speed_rps = np.radians(orbit_speed_dps) / fps  # radians per frame

        impact_f = cfg.get("meteor", {}).get("impact_frame", 215)
        # Distance: zoom in toward Earth, then pull back dramatically after impact
        self.dist_kf = Keyframes([
            (0,               start_dist),
            (impact_f,        end_dist),
            (total_frames - 1, end_dist + 1.2),
        ])

    def get_matrices(
        self, frame: int, width: int, height: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Return (view, proj, eye_pos) as float32 numpy arrays.
        view and proj are column-major (ready for OpenGL upload via .T).
        """
        angle = frame * self.orbit_speed_rps
        dist = self.dist_kf.evaluate(frame)

        # Deterministic handheld jitter per frame
        rng = np.random.default_rng(frame * 9973 + 1)
        jitter_az = rng.uniform(-self.handheld, self.handheld)
        jitter_el = rng.uniform(-self.handheld * 0.5, self.handheld * 0.5)

        az = angle + jitter_az
        el = 0.18 + jitter_el  # slight elevation above equator

        eye = np.array([
            np.cos(el) * np.cos(az) * dist,
            np.sin(el) * dist,
            np.cos(el) * np.sin(az) * dist,
        ], dtype=np.float32)

        target = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        up     = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        view = pyrr.matrix44.create_look_at(eye, target, up, dtype=np.float32)
        proj = pyrr.matrix44.create_perspective_projection(
            self.fov_deg, width / height, self.near, self.far, dtype=np.float32
        )
        return view, proj, eye
