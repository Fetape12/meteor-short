import numpy as np
import pytest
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
    kf = Keyframes([(0.0, np.array([0., 0., 0.])), (1.0, np.array([1., 2., 3.]))])
    result = kf.evaluate(0.5)
    np.testing.assert_allclose(result, [0.5, 1.0, 1.5])
