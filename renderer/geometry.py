"""Procedural geometry generation: icosphere, quads, billboards."""
import numpy as np
from typing import Tuple


def make_icosphere(subdivisions: int = 4, radius: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate an icosphere with given subdivision level.

    Returns:
        verts:   float32 array (N, 8) — [x, y, z, nx, ny, nz, u, v]
        indices: uint32 array (M, 3) — triangle face indices
    """
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    base = np.array([
        [-1,  phi,  0], [ 1,  phi,  0], [-1, -phi,  0], [ 1, -phi,  0],
        [ 0, -1,  phi], [ 0,  1,  phi], [ 0, -1, -phi], [ 0,  1, -phi],
        [ phi,  0, -1], [ phi,  0,  1], [-phi,  0, -1], [-phi,  0,  1],
    ], dtype=np.float64)
    base /= np.linalg.norm(base[0])

    faces = np.array([
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ], dtype=np.int32)

    verts_list = list(base)
    mid_cache: dict = {}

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
            new_faces += [[f[0], a, c], [f[1], b, a], [f[2], c, b], [a, b, c]]
        faces = np.array(new_faces, dtype=np.int32)

    positions = np.array(verts_list, dtype=np.float32) * radius
    normals = positions / np.linalg.norm(positions, axis=1, keepdims=True)

    # Spherical UV mapping
    u = 0.5 + np.arctan2(normals[:, 2], normals[:, 0]) / (2.0 * np.pi)
    v = 0.5 - np.arcsin(np.clip(normals[:, 1], -1.0, 1.0)) / np.pi
    uvs = np.stack([u, v], axis=1).astype(np.float32)

    verts = np.concatenate([positions, normals, uvs], axis=1).astype(np.float32)
    return verts, faces.astype(np.uint32)


def make_fullscreen_quad() -> np.ndarray:
    """
    Two-triangle fullscreen quad covering NDC [-1,1]x[-1,1] with UVs [0,1].
    Returns float32 array (6, 4): [x, y, u, v]
    """
    return np.array([
        [-1.0, -1.0, 0.0, 0.0],
        [ 1.0, -1.0, 1.0, 0.0],
        [ 1.0,  1.0, 1.0, 1.0],
        [-1.0, -1.0, 0.0, 0.0],
        [ 1.0,  1.0, 1.0, 1.0],
        [-1.0,  1.0, 0.0, 1.0],
    ], dtype=np.float32)


def make_billboard_quad() -> np.ndarray:
    """
    Unit billboard quad centered at origin.
    Returns float32 array (6, 4): [x, y, u, v]
    """
    return np.array([
        [-0.5, -0.5, 0.0, 0.0],
        [ 0.5, -0.5, 1.0, 0.0],
        [ 0.5,  0.5, 1.0, 1.0],
        [-0.5, -0.5, 0.0, 0.0],
        [ 0.5,  0.5, 1.0, 1.0],
        [-0.5,  0.5, 0.0, 1.0],
    ], dtype=np.float32)
