"""Keyframe animation utilities: interpolation, easing functions."""
import numpy as np
from typing import Any, List, Tuple


def lerp(a: float, b: float, t: float) -> float:
    """Linear interpolation between a and b by factor t."""
    return a + (b - a) * t


def smoothstep(t: float) -> float:
    """Smooth Hermite interpolation: 3t²-2t³, clamped to [0,1]."""
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def smootherstep(t: float) -> float:
    """Ken Perlin's smootherstep: 6t⁵-15t⁴+10t³."""
    t = max(0.0, min(1.0, t))
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


class Keyframes:
    """
    Linear keyframe interpolator supporting scalar and numpy array values.

    Usage:
        kf = Keyframes([(0.0, 0.0), (1.0, 10.0), (2.0, 5.0)])
        value = kf.evaluate(0.75)   # → 7.5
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
