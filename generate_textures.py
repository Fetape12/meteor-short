#!/usr/bin/env python3
"""
generate_textures.py — Pre-generate all procedural Earth textures and save as PNG.

Run this once before rendering to avoid regenerating textures every render:
    python generate_textures.py

Textures are saved to assets/textures/. The renderer auto-detects them.
You can also replace any file with a real NASA texture of the same name.
"""
import os
import time
import numpy as np
from PIL import Image

TEXTURE_DIR = os.path.join(os.path.dirname(__file__), "assets", "textures")
os.makedirs(TEXTURE_DIR, exist_ok=True)

SIZE = (4096, 2048)   # change to (2048, 1024) for faster generation


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def land_mask(W: int, H: int, rng: np.random.Generator):
    """Generate a boolean land/ocean mask using fractal sine noise."""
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
    lat_w = np.sin(yy) ** 0.4
    threshold = 0.52 + 0.08 * lat_w
    return noise, noise > threshold, yy


def gen_day(size: tuple) -> np.ndarray:
    W, H  = size
    rng   = np.random.default_rng(1)
    noise, land, yy = land_mask(W, H, rng)

    img = np.zeros((H, W, 4), dtype=np.uint8)
    # Deep ocean
    img[~land] = [18, 62, 135, 255]
    # Shallow coastal water
    coast = ~land & (noise > 0.46)
    img[coast] = [30, 100, 165, 255]
    # Lowland (green)
    img[land]  = [42, 98, 38, 255]
    # Highland / mountains (brown)
    mountain = land & (noise > 0.68)
    img[mountain] = [108, 88, 62, 255]
    # Snow peaks
    peak = land & (noise > 0.78)
    img[peak] = [210, 215, 220, 255]
    # Polar ice caps
    poles = (yy < 0.20) | (yy > np.pi - 0.20)
    img[poles] = [228, 234, 244, 255]
    # Desert band (~Sahara latitude band on land)
    desert = land & (yy > 1.1) & (yy < 1.7) & (noise > 0.52) & (noise < 0.68)
    img[desert] = [195, 170, 100, 255]

    return img


def gen_night(size: tuple) -> np.ndarray:
    W, H  = size
    rng_land  = np.random.default_rng(1)   # same seed → same land mask
    noise, land, yy = land_mask(W, H, rng_land)

    rng = np.random.default_rng(2)
    lights = np.zeros((H, W), dtype=np.float32)

    n_cities  = int(W * H * 0.0018)   # density proportional to resolution
    cx = rng.integers(0, W, n_cities)
    cy = rng.integers(0, H, n_cities)
    bright = rng.uniform(0.3, 1.0, n_cities)

    for i in range(n_cities):
        if land[cy[i], cx[i]] and not ((yy[cy[i], cx[i]] < 0.25) or (yy[cy[i], cx[i]] > np.pi - 0.25)):
            lights[cy[i], cx[i]] = bright[i]

    # Spread glow with a simple box-blur approximation
    k = np.ones(9, dtype=np.float32) / 9
    for _ in range(4):
        lights = np.apply_along_axis(lambda r: np.convolve(r, k, mode='same'), 0, lights)
        lights = np.apply_along_axis(lambda r: np.convolve(r, k, mode='same'), 1, lights)
    lights = np.clip(lights * 25.0, 0.0, 1.0)

    img = np.zeros((H, W, 4), dtype=np.uint8)
    img[:, :, 0] = (lights * 255).astype(np.uint8)         # R
    img[:, :, 1] = (lights * 218).astype(np.uint8)         # G
    img[:, :, 2] = (lights * 130).astype(np.uint8)         # B  (warm orange)
    img[:, :, 3] = 255
    return img


def gen_clouds(size: tuple) -> np.ndarray:
    W, H = size
    rng  = np.random.default_rng(3)

    x  = np.linspace(0, 2 * np.pi, W, endpoint=False)
    y  = np.linspace(0, np.pi,     H, endpoint=False)
    xx, yy = np.meshgrid(x, y)

    cloud = np.zeros((H, W), dtype=np.float32)
    for freq, amp in [(2, 0.38), (4, 0.28), (8, 0.20), (16, 0.10), (32, 0.04)]:
        ph = rng.uniform(0, 2 * np.pi, 4)
        cloud += amp * (
            np.sin(freq * xx + ph[0]) * np.cos(freq * yy * 0.55 + ph[1]) +
            np.cos(freq * xx * 1.15 + ph[2]) * np.sin(freq * yy + ph[3])
        )
    cloud = (cloud - cloud.min()) / (cloud.max() - cloud.min() + 1e-8)
    cloud = np.clip((cloud - 0.42) * 4.5, 0.0, 1.0)

    img = np.zeros((H, W, 4), dtype=np.uint8)
    c   = (cloud * 255).astype(np.uint8)
    img[:, :, 0] = c
    img[:, :, 1] = c
    img[:, :, 2] = c
    img[:, :, 3] = 255
    return img


def gen_specular(size: tuple) -> np.ndarray:
    W, H = size
    rng  = np.random.default_rng(1)   # same land seed
    _, land, _ = land_mask(W, H, rng)

    img = np.zeros((H, W, 4), dtype=np.uint8)
    img[~land] = [205, 215, 232, 255]   # ocean: reflective
    img[land]  = [12,  12,  8,   255]   # land: matte
    return img


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

GENERATORS = [
    ("earth_day.jpg",      gen_day,      "day albedo (continents + ocean)"),
    ("earth_night.jpg",    gen_night,    "night city lights"),
    ("earth_clouds.jpg",   gen_clouds,   "cloud cover (grayscale)"),
    ("earth_specular.jpg", gen_specular, "ocean specular mask"),
]


def main():
    print(f"Generating {len(GENERATORS)} procedural textures at {SIZE[0]}×{SIZE[1]}...")
    print(f"Output directory: {TEXTURE_DIR}\n")

    for filename, generator, desc in GENERATORS:
        path = os.path.join(TEXTURE_DIR, filename)
        t0   = time.time()
        print(f"  {filename:30s}  ({desc}) ...", end="", flush=True)

        arr = generator(SIZE)
        img = Image.fromarray(arr, "RGBA").convert("RGB")
        img.save(path, quality=95)

        print(f" {time.time()-t0:.1f}s  ->  {path}")

    print(f"\nAll textures generated. Re-run the renderer to use them."  )
    print("To use real NASA textures, replace the files in assets/textures/")


if __name__ == "__main__":
    main()
