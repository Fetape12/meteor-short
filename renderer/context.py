"""ModernGL standalone (offscreen) context creation."""
import moderngl


def create_offscreen_context() -> moderngl.Context:
    """Create a ModernGL standalone context (no window required)."""
    return moderngl.create_standalone_context()
