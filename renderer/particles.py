"""
CPU-side particle system.
State is updated each frame on the CPU; GPU upload happens via instanced VBO.

Instance data layout per particle (9 floats):
    pos[3], size[1], color[4], age_norm[1]
"""
import numpy as np


class ParticleSystem:
    def __init__(self, max_count: int = 2000):
        self.max_count = max_count
        self._alloc()

    def _alloc(self):
        n = self.max_count
        self.active   = np.zeros(n, dtype=bool)
        self.pos      = np.zeros((n, 3), dtype=np.float32)
        self.vel      = np.zeros((n, 3), dtype=np.float32)
        self.size     = np.ones(n, dtype=np.float32) * 0.02
        self.color    = np.ones((n, 4), dtype=np.float32)
        self.age      = np.zeros(n, dtype=np.float32)
        self.lifetime = np.ones(n, dtype=np.float32) * 60.0

    def emit(
        self,
        pos: np.ndarray,
        vel_dir: np.ndarray,
        count: int,
        speed_range: tuple = (0.004, 0.018),
        cone_angle_deg: float = 55.0,
        size_range: tuple = (0.008, 0.035),
        color_lo: np.ndarray = None,
        color_hi: np.ndarray = None,
        lifetime_range: tuple = (30, 100),
        rng: np.random.Generator = None,
    ):
        """Emit `count` particles at `pos` in a cone around `vel_dir`."""
        if rng is None:
            rng = np.random.default_rng()

        free = np.where(~self.active)[0][:count]
        n = len(free)
        if n == 0:
            return

        # Build orthonormal basis around vel_dir
        d = vel_dir / (np.linalg.norm(vel_dir) + 1e-8)
        perp = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        right = np.cross(d, perp); right /= np.linalg.norm(right)
        up    = np.cross(right, d)

        # Random cone directions
        theta    = rng.uniform(0.0, 2.0 * np.pi, n)
        phi      = rng.uniform(0.0, np.radians(cone_angle_deg), n)
        speed    = rng.uniform(*speed_range, n)

        vx = np.sin(phi) * np.cos(theta)
        vy = np.cos(phi)
        vz = np.sin(phi) * np.sin(theta)

        # Rotate into world frame
        dirs = (vx[:, None] * right + vy[:, None] * d + vz[:, None] * up)
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-8

        self.pos[free]      = pos
        self.vel[free]      = dirs * speed[:, None]
        self.size[free]     = rng.uniform(*size_range, n).astype(np.float32)
        self.lifetime[free] = rng.uniform(*lifetime_range, n).astype(np.float32)
        self.age[free]      = 0.0

        if color_lo is None:
            color_lo = np.array([0.8, 0.4, 0.1, 1.0])
        if color_hi is None:
            color_hi = np.array([2.0, 1.4, 0.5, 1.0])
        t = rng.random((n, 1)).astype(np.float32)
        self.color[free] = color_lo + (color_hi - color_lo) * t

        self.active[free] = True

    def update(self, gravity: np.ndarray = None, drag: float = 0.985):
        """Advance simulation by one frame."""
        if gravity is None:
            gravity = np.array([0.0, -0.00003, 0.0], dtype=np.float32)

        mask = self.active
        if not np.any(mask):
            return

        self.vel[mask] = self.vel[mask] * drag + gravity
        self.pos[mask] += self.vel[mask]
        self.age[mask] += 1.0

        # Kill particles that have exceeded their lifetime
        dead = mask & (self.age >= self.lifetime)
        self.active[dead] = False

    def get_instance_data(self) -> np.ndarray:
        """
        Return float32 array of shape (N_active, 9) for GPU upload.
        Layout: pos(3), size(1), color(4), age_norm(1)
        """
        idx = np.where(self.active)[0]
        if len(idx) == 0:
            return np.zeros((0, 9), dtype=np.float32)

        age_norm = np.clip(self.age[idx] / self.lifetime[idx], 0.0, 1.0)
        return np.concatenate([
            self.pos[idx],
            self.size[idx, None],
            self.color[idx],
            age_norm[:, None],
        ], axis=1).astype(np.float32)

    @property
    def active_count(self) -> int:
        return int(np.sum(self.active))
