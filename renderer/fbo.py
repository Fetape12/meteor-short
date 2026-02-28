"""Framebuffer object helpers."""
import moderngl
import numpy as np


def create_color_fbo(
    ctx: moderngl.Context,
    width: int,
    height: int,
    dtype: str = "f4",
    components: int = 4,
) -> moderngl.Framebuffer:
    """Create an FBO with one color texture attachment + depth renderbuffer."""
    color_tex = ctx.texture((width, height), components=components, dtype=dtype)
    color_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    depth_buf = ctx.depth_renderbuffer((width, height))
    return ctx.framebuffer(color_attachments=[color_tex], depth_attachment=depth_buf)


def read_fbo_to_numpy(
    fbo: moderngl.Framebuffer,
    width: int,
    height: int,
    dtype: str = "f4",
    attachment: int = 0,
) -> np.ndarray:
    """
    Read an FBO color attachment into a (H, W, 4) float32 numpy array.
    Flips Y axis (OpenGL origin is bottom-left).
    """
    raw = fbo.read(components=4, attachment=attachment, dtype=dtype)
    arr = np.frombuffer(raw, dtype=np.float32).reshape(height, width, 4)
    return arr[::-1].copy()
