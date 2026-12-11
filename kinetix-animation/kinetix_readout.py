#!/usr/bin/env python3
"""Render an idealized FJ readout vignette from the KINETIX C trajectories."""

import argparse
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image

import kinetix_motion as motion

OPTICAL = "#247d61"
PRODUCT = "#b72c85"
SCENE_OFFSET = np.array([-274, -38])
EVENT_RADIUS = motion.TURNOVER_RADIUS


def event_example(trajectory, enzymes, optical):
    """Choose an illustrative encounter in the near-glass observation region."""
    distance = np.linalg.norm(trajectory[:, None] - enzymes[None], axis=-1)
    choices = []
    for site, values in enumerate(distance.T):
        boundaries = np.flatnonzero(np.diff(np.r_[False, values < EVENT_RADIUS, False]))
        for arrival, departure in boundaries.reshape(-1, 2):
            if 240 <= arrival <= 590 and departure - arrival >= 12:
                event = arrival + (departure - arrival) * 2 // 3
                choices.append((optical[event], site, arrival, event, departure))
    if not choices:
        raise ValueError("This seed has no suitably timed observation-window encounter.")
    _, site, arrival, process, departure = max(choices)
    return site, arrival, process, departure


def chart_background(draw, rect, name, description, color):
    x0, y0, x1, y1 = rect
    motion.label(draw, (x0, y0 - 82), name, 33, color, True)
    motion.label(draw, (x0, y0 - 36), description, 21, motion.MUTED)
    for fraction in (0, .5, 1):
        y = y1 - fraction * (y1 - y0)
        motion.draw_line(draw, [(x0, y), (x1, y)], motion.LINE if fraction == 0 else motion.GRID, 2)
        motion.label(draw, (x0 - 14, y), f"{fraction:g}", 20, motion.MUTED, anchor="rm")
    motion.draw_line(draw, [(x0, y0), (x0, y1)], motion.LINE, 2)
    for time in range(0, motion.SECONDS + 1, 2):
        x = x0 + (x1 - x0) * time / motion.SECONDS
        motion.draw_line(draw, [(x, y1), (x, y1 + 6)], motion.LINE, 2)
        if y0 > 400:
            motion.label(draw, (x, y1 + 15), str(time), 20, motion.MUTED, anchor="mt")


def plot_trace(draw, rect, values, step, color, discrete=False):
    x0, y0, x1, y1 = rect
    indices = np.r_[np.arange(0, step, 4), step]
    if discrete:
        changes = np.flatnonzero(np.diff(values)) + 1
        indices = np.union1d(indices, changes[changes <= step])
    pts = np.column_stack((x0 + (x1 - x0) * indices / (len(values) - 1),
                           y1 - (y1 - y0) * values[indices]))
    if discrete and len(pts) > 1:
        # Insert a horizontal segment before the event's jump.
        previous_y = pts[:-1, 1]
        corners = np.column_stack((pts[1:, 0], previous_y))
        stairs = np.empty((len(pts) * 2 - 1, 2))
        stairs[::2], stairs[1::2] = pts, corners
        pts = stairs
    if len(pts) > 1:
        motion.draw_line(draw, pts, color, 4)
    motion.dot(draw, pts[-1], 6.5, color)


def make_renderer(seed):
    model = motion.simulate(seed)
    track, tracers = model[2:4]
    rng = np.random.default_rng(np.random.SeedSequence([seed, 82]).spawn(8)[7])
    cargo = motion.diffusing_track_cargo(track, tracers[2], rng)
    tracer = cargo[:, 0]
    focal = model[1][1][0]
    enzymes = motion.shared_enzyme_sites(track, focal)
    angle = np.arctan2(focal[2], focal[1]) + motion.PATCH_ARC_OFFSET / motion.BODY_RADIUS
    patch_center = motion.surface(focal[0], angle)
    enzymes = enzymes[motion.on_planar_patch(motion.unwrap_membrane(enzymes, patch_center))]
    optical = np.exp(-(tracer[:, 2] + motion.BODY_RADIUS + motion.GLASS_GAP) / motion.DECAY_DEPTH)
    index, arrival, processing, departure = event_example(tracer, enzymes, optical)
    enzyme = enzymes[index:index + 1]
    product = (np.arange(len(tracer)) >= processing).astype(float)
    events = np.zeros((len(tracer), 1), dtype=int)
    events[processing, 0] = 1

    def camera(xyz):
        return motion.alpha_projection(xyz) + SCENE_OFFSET

    scale = motion.ALPHA_SIZE[0] / motion.SIZE[0]
    scene = Image.new("RGBA", motion.ALPHA_SIZE)
    motion.draw_cell(scene, motion.ScaledDrawing(scene), track, motion.alpha_projection)
    crop = (432, 275, 1190, 668)
    box = tuple(round(value * scale) for value in crop)
    destination = tuple(round(value * scale) for value in np.array(crop[:2]) + SCENE_OFFSET)
    base = Image.new("RGBA", motion.ALPHA_SIZE)
    base.alpha_composite(scene.crop(box), destination)
    draw = motion.ScaledDrawing(base)
    motion.label(draw, (514, 198), "A tracked cargo passes a fixed enzyme", 31, motion.TEXT, True, "mt")
    green_rect = (1020, 218, 1515, 393)
    product_rect = (1020, 521, 1515, 696)
    chart_background(draw, green_rect, "Cargo fluorescence", "Height-dependent intensity, I / I(0)", OPTICAL)
    chart_background(draw, product_rect, "Product readout", "Idealized signal, 0 or 1", PRODUCT)
    motion.label(draw, (1267, 745), "Model time", 22, motion.MUTED, anchor="mt")

    # The three states are identified once, then the current state is highlighted.
    milestones = ((230, "Track motion"), (488, "Arrival at enzyme"), (768, "Processing event"))
    motion.draw_line(draw, [(230, 687), (768, 687)], motion.LINE, 2)
    for x, label in milestones:
        motion.dot(draw, (x, 687), 8, "#ffffff", motion.MUTED, 2)
        motion.label(draw, (x, 713), label, 21, motion.TEXT, anchor="mt")
    motion.label(draw, (800, 816), "Conceptual simulation", 21, motion.MUTED, anchor="mt")

    playback_knots = [0, 328, 430, 482, 848]
    model_knots = [0, arrival, processing, departure, len(tracer) - 1]
    # Expand the encounter for viewing. Both traces still report model time.
    def render_frame(visual_step):
        step = round(np.interp(visual_step, playback_knots, model_knots))
        frame = base.copy()
        draw = motion.ScaledDrawing(frame)
        others = cargo[step, 1:]
        for xyz, front in zip(camera(others), motion.from_spine(others) @ motion.CELL_VIEW > 0):
            motion.dot(draw, xyz, 4.0 if front else 2.8, "#87a79c" if front else "#a7b8b5")
        site = camera(enzyme[0])
        draw.regular_polygon((tuple(site), 10), n_sides=6, fill=motion.ORANGE, outline="#ffffff")
        if arrival <= step < processing:
            motion.dot(draw, site, 15, None, motion.CYAN, 3)
        phase = visual_step - playback_knots[2]
        if 0 <= phase < motion.CATALYSIS_FLASH_STEPS:
            motion.draw_catalysis_flashes(draw, camera, enzyme, events, processing + phase)
        motion.draw_tracer(draw, camera, tracer, step, optical[step], tail_steps=64)

        plot_trace(draw, green_rect, optical, step, OPTICAL)
        plot_trace(draw, product_rect, product, step, PRODUCT, discrete=True)
        for rect in (green_rect, product_rect):
            x0, y0, x1, y1 = rect
            x = x0 + (x1 - x0) * step / (len(tracer) - 1)
            motion.dashed(draw, [(x, y0), (x, y1)], "#aab9c0", 1, 4, 4)

        active = 0 if step < arrival else 1 if step < processing else 2
        marker, _ = milestones[active]
        if active == 2:
            motion.dot(draw, (marker, 687), 8, PRODUCT)
        else:
            motion.dot(draw, (marker, 687), 8, motion.CYAN)
        return frame

    return render_frame, (arrival, processing, departure)


def export_gif(mov, gif):
    ffmpeg = motion.ffmpeg_executable()
    filters = "fps=10,scale=1600:900:flags=lanczos"
    with tempfile.TemporaryDirectory() as directory:
        palette = Path(directory) / "palette.png"
        subprocess.run([ffmpeg, "-v", "error", "-y", "-i", str(mov), "-vf",
                        f"{filters},palettegen=reserve_transparent=1:stats_mode=diff",
                        "-frames:v", "1", str(palette)], check=True)
        subprocess.run([ffmpeg, "-v", "error", "-y", "-i", str(mov), "-i", str(palette),
                        "-lavfi", f"{filters}[scaled];[scaled][1:v]paletteuse=dither=bayer:alpha_threshold=128",
                        "-loop", "0", str(gif)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    parser.add_argument("--seed", type=int, default=2027)
    options = parser.parse_args()
    render, timing = make_renderer(options.seed)
    movie = options.out / "kinetix_C_readout_alpha.mov"
    motion.write_alpha_video(movie, render, animate_hold=True)
    export_gif(movie, movie.with_suffix(".gif"))
    print("Illustrative arrival, processing and departure steps:", timing)
