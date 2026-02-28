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
