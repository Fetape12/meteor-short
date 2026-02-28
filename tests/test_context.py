import numpy as np
import pytest


def test_create_offscreen_context():
    from renderer.context import create_offscreen_context
    ctx = create_offscreen_context()
    assert ctx is not None
    ctx.release()


def test_fbo_creation_and_clear():
    from renderer.context import create_offscreen_context
    from renderer.fbo import create_color_fbo
    ctx = create_offscreen_context()
    fbo = create_color_fbo(ctx, 64, 64, dtype="f4")
    assert fbo is not None
    fbo.use()
    ctx.clear(0.0, 0.0, 0.0, 1.0)
    ctx.release()


def test_fbo_read_returns_correct_shape():
    from renderer.context import create_offscreen_context
    from renderer.fbo import create_color_fbo, read_fbo_to_numpy
    ctx = create_offscreen_context()
    fbo = create_color_fbo(ctx, 64, 64, dtype="f4")
    fbo.use()
    ctx.clear(0.0, 0.0, 0.0, 1.0)
    img = read_fbo_to_numpy(fbo, 64, 64, dtype="f4")
    assert img.shape == (64, 64, 4)
    ctx.release()


def test_fbo_read_half_res():
    from renderer.context import create_offscreen_context
    from renderer.fbo import create_color_fbo, read_fbo_to_numpy
    ctx = create_offscreen_context()
    fbo = create_color_fbo(ctx, 32, 16, dtype="f4")
    fbo.use()
    ctx.clear(0.0, 0.0, 0.0, 1.0)
    img = read_fbo_to_numpy(fbo, 32, 16, dtype="f4")
    assert img.shape == (16, 32, 4)
    ctx.release()
