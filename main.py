#!/usr/bin/env python3
"""
meteor-short — main.py
Orchestrates offline rendering of the CGI short film.

Usage:
    python main.py [--config config.json] [--start-frame 0] [--end-frame 287]
"""
import argparse
import os
import sys
import time
import numpy as np
from PIL import Image

from renderer.config_loader import load_config
from renderer.context import create_offscreen_context
from renderer.pipeline import RenderPipeline
from renderer.camera import Camera
from renderer.animation import Keyframes, smoothstep


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def lat_lon_to_uv(lat_deg: float, lon_deg: float) -> tuple[float, float]:
    """Convert geographic lat/lon to Earth texture UV coordinates."""
    u = (lon_deg + 180.0) / 360.0
    v = (90.0 - lat_deg) / 180.0
    return float(u), float(v)


def get_meteor_state(frame: int, cfg: dict) -> tuple[np.ndarray, float]:
    """
    Return (world_pos, glow_intensity) for the meteor at the given frame.
    glow_intensity = -1 signals the meteor should not be rendered (post-impact).
    """
    m = cfg["meteor"]
    entry_f  = m["entry_frame"]
    impact_f = m["impact_frame"]
    start    = np.array(m["start_pos"], dtype=np.float32)
    end      = np.array(m["end_pos"],   dtype=np.float32)
    max_glow = m["glow_max_intensity"]

    if frame < entry_f:
        # Approaching from far space, barely moving
        t   = frame / max(entry_f, 1)
        pos = start + (end - start) * t * 0.25
        return pos, 0.0

    if frame <= impact_f:
        # Atmospheric entry: smooth acceleration
        t        = (frame - entry_f) / max(impact_f - entry_f, 1)
        t_smooth = smoothstep(t)
        pos      = start + (end - start) * (0.25 + 0.75 * t_smooth)
        # Glow ramps up quadratically as it enters denser atmosphere
        glow = t * t * max_glow
        return pos, glow

    # Post-impact: don't render the meteor
    return np.array(m["end_pos"], dtype=np.float32), -1.0


def get_impact_state(frame: int, cfg: dict) -> dict:
    """
    Return a dict describing crater decal, shockwave, and flash state.
    Empty dict if impact hasn't happened yet.
    """
    impact_f   = cfg["meteor"]["impact_frame"]
    impact_cfg = cfg["impact"]

    if frame < impact_f:
        return {}

    frames_since  = frame - impact_f
    flash_frames  = impact_cfg["flash_frames"]
    sw_duration   = impact_cfg["shockwave_duration_frames"]

    crater_u, crater_v = lat_lon_to_uv(impact_cfg["lat_deg"], impact_cfg["lon_deg"])

    # Crater burns in over first 12 frames
    crater_alpha = float(min(frames_since / 12.0, 1.0))

    # Shockwave expands over sw_duration frames then disappears
    if frames_since <= sw_duration:
        sw_t      = frames_since / sw_duration
        sw_radius = smoothstep(sw_t) * 0.88
        sw_alpha  = (1.0 - sw_t) ** 1.5
    else:
        sw_radius = 0.0
        sw_alpha  = 0.0

    return {
        "u":               crater_u,
        "v":               crater_v,
        "radius":          float(impact_cfg["crater_radius_uv"]),
        "alpha":           crater_alpha,
        "shockwave_radius": sw_radius,
        "shockwave_alpha":  sw_alpha,
        "lat_deg":         impact_cfg["lat_deg"],
        "lon_deg":         impact_cfg["lon_deg"],
    }


def trigger_impact_particles(pipeline: RenderPipeline, cfg: dict):
    """Emit debris and dust particles at the impact point."""
    impact_cfg = cfg["impact"]
    r          = cfg["earth"]["radius"]
    lat        = np.radians(impact_cfg["lat_deg"])
    lon        = np.radians(impact_cfg["lon_deg"])

    # Surface world position
    surface = np.array([
        r * np.cos(lat) * np.cos(lon),
        r * np.sin(lat),
        r * np.cos(lat) * np.sin(lon),
    ], dtype=np.float32)

    up = surface / np.linalg.norm(surface)   # outward normal = ejection direction
    rng = np.random.default_rng(12345)

    # Hot glowing debris
    pipeline.debris.emit(
        pos=surface,
        vel_dir=up,
        count=impact_cfg["debris_count"],
        speed_range=(0.004, 0.022),
        cone_angle_deg=65.0,
        size_range=(0.005, 0.032),
        color_lo=np.array([1.0, 0.4, 0.08, 1.0]),
        color_hi=np.array([2.5, 1.8, 0.6,  1.0]),
        lifetime_range=(25, 110),
        rng=rng,
    )

    # Slower dust / smoke column
    pipeline.dust.emit(
        pos=surface,
        vel_dir=up,
        count=550,
        speed_range=(0.001, 0.008),
        cone_angle_deg=35.0,
        size_range=(0.018, 0.07),
        color_lo=np.array([0.28, 0.22, 0.16, 0.55]),
        color_hi=np.array([0.55, 0.45, 0.35, 0.80]),
        lifetime_range=(70, 220),
        rng=rng,
    )


# ---------------------------------------------------------------------------
# Main render loop
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="meteor-short CGI renderer")
    parser.add_argument("--config",      default="config.json",
                        help="Path to config.json")
    parser.add_argument("--start-frame", type=int, default=0,
                        help="First frame to render (inclusive)")
    parser.add_argument("--end-frame",   type=int, default=-1,
                        help="Last frame to render (inclusive, -1 = all)")
    args = parser.parse_args()

    cfg          = load_config(args.config)
    fps          = cfg["fps"]
    total_frames = fps * cfg["duration_seconds"]
    end_frame    = args.end_frame if args.end_frame >= 0 else total_frames - 1

    out_dir = cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)

    W, H     = cfg["width"], cfg["height"]
    n_frames = end_frame - args.start_frame + 1
    impact_f = cfg["meteor"]["impact_frame"]

    print(f"[meteor-short] {W}×{H} @ {fps}fps  |  frames {args.start_frame}–{end_frame}  ({n_frames} total)")
    print(f"               Output -> {out_dir}")

    # ---- Setup ----
    ctx      = create_offscreen_context()
    pipeline = RenderPipeline(ctx, cfg)
    camera   = Camera(cfg, total_frames)

    # If we're starting after the impact frame we still need particles emitted
    # (they won't be visible but state must be consistent)
    if args.start_frame > impact_f:
        trigger_impact_particles(pipeline, cfg)
        # Fast-forward particle simulation to start_frame
        frames_to_skip = args.start_frame - impact_f
        for _ in range(frames_to_skip):
            pipeline.debris.update()
            pipeline.dust.update(
                gravity=np.array([0.0, 0.000025, 0.0], dtype=np.float32),
                drag=0.98,
            )

    impact_triggered = args.start_frame > impact_f

    # ---- Render loop ----
    t_render_start = time.time()
    for frame in range(args.start_frame, end_frame + 1):

        t_frame_start = time.time()

        view, proj, cam_pos = camera.get_matrices(frame, W, H)
        meteor_pos, meteor_glow = get_meteor_state(frame, cfg)
        impact_state            = get_impact_state(frame, cfg)

        # Trigger particles exactly at impact frame
        if frame == impact_f and not impact_triggered:
            trigger_impact_particles(pipeline, cfg)
            impact_triggered = True

        # Render
        img_rgb = pipeline.render_frame(
            frame, view, proj, cam_pos,
            meteor_pos, meteor_glow, impact_state,
        )

        # Save PNG
        out_path = os.path.join(out_dir, f"frame_{frame:05d}.png")
        Image.fromarray(img_rgb, "RGB").save(out_path, optimize=False)

        # Progress
        elapsed   = time.time() - t_frame_start
        done      = frame - args.start_frame + 1
        pct       = done / n_frames * 100.0
        total_eta = (time.time() - t_render_start) / done * (n_frames - done)

        print(f"  [{pct:5.1f}%] frame {frame:4d}/{end_frame}  "
              f"{elapsed:.2f}s/frame  ETA {total_eta:.0f}s",
              flush=True)

    ctx.release()

    total_time = time.time() - t_render_start
    print(f"\n[done] {n_frames} frames in {total_time:.1f}s  "
          f"({total_time/n_frames:.2f}s/frame avg)")
    print(f"       Frames saved to: {out_dir}")
    print()
    print("Assemble video:")
    print(f"  ffmpeg -r {fps} -i {out_dir}/frame_%05d.png "
          f"-c:v libx264 -crf 18 -pix_fmt yuv420p output/meteor_short.mp4")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
