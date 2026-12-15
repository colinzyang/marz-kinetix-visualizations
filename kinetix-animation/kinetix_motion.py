#!/usr/bin/env python3
"""Render the KINETIX slide animation. See README.md for model and dependencies."""

import argparse
from contextlib import contextmanager
from functools import lru_cache, partial
from pathlib import Path
from types import SimpleNamespace
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SIZE = (1600, 900)
GIF_SIZE = (1120, 630)
ALPHA_SIZE = (2560, 1440)
FPS = 25
STEPS_PER_FRAME = 4
SECONDS = 8
DT = 1 / (FPS * STEPS_PER_FRAME)
N = 48
REACTION_RADIUS = 0.34
REACTION_RATE = 3.5
ROI_RADIUS = 0.55
VISIT_RADIUS = 0.22
BOX = 1.35
BODY_RADIUS = 0.48
BODY_HALF_LENGTH = 1.37
PATCH_HALF_DEPTH = 1.25
PATCH_ARC_OFFSET = .60
MATCHED_BULK_BOUNDS = (BODY_HALF_LENGTH, PATCH_HALF_DEPTH, BOX)
GLASS_GAP = 0.045
DECAY_DEPTH = 0.185
LOOP_TIME = 6.8
REFERENCE_LEAD_FRACTION = .08
TURNOVER_RADIUS = .20
DIRECTED_PRODUCTIVE_FRACTION = .12
DIRECTED_ENZYME_RESET_TIME = .29
TRACK_DIFFUSION = .003
TRACK_LATERAL_DIFFUSION = .0015
TRACK_LATERAL_RELAXATION = 3.0
CATALYSIS_FLASH_STEPS = 29

BG = "#ffffff"
LINE = "#b9c4c9"
GRID = "#dfe5e8"
SURFACE_GRID_INK = (49, 74, 87, 60)
SURFACE_GRID_AXIAL_CELLS = 10
SURFACE_GRID_RADIAL_CELLS = 14
TEXT = "#19242b"
MUTED = "#475760"
GREEN = "#247d61"
ORANGE = "#b34d26"
CYAN = "#126e9b"
PANELS = (65, 500, 1045)
CELL_CENTERS = ((744, 313), (1289, 313))
EXPORT_CENTER = (920, 450)
ALPHA_CENTER = (800, 429)
CELL_PROJECTION = np.array([[123, -35, 0], [21, -42, -171]])
CELL_VIEW = -np.cross(*CELL_PROJECTION).astype(float)
CELL_VIEW /= np.linalg.norm(CELL_VIEW)
EXPORT_RIGHT = CELL_PROJECTION[0] / np.linalg.norm(CELL_PROJECTION[0])
EXPORT_DOWN = np.cross(EXPORT_RIGHT, CELL_VIEW)
EXPORT_PROJECTION = 155 * np.stack((EXPORT_RIGHT, EXPORT_DOWN))
PLANE_TILT = np.deg2rad(41)
PLANE_PROJECTION = EXPORT_PROJECTION @ np.array([
    [1, 0, 0],
    [0, np.cos(PLANE_TILT), -np.sin(PLANE_TILT)],
    [0, np.sin(PLANE_TILT), np.cos(PLANE_TILT)],
])
CELL_LIGHT = np.array([-.38, -.43, .82])
CELL_LIGHT /= np.linalg.norm(CELL_LIGHT)


def reflected(values, bounds):
    """Reflect the sampled endpoint at either face, including overshoots."""
    return bounds - np.abs((values + bounds) % (4 * bounds) - 2 * bounds)


def closed_track():
    """Two helical arms with rounded pole returns, resampled in arc length."""
    t = np.linspace(0.0, 1.0, 420)
    angle = 0.55 - 2 * np.pi * 1.6 * t
    x = BODY_HALF_LENGTH * (2 * t - 1)
    radial = BODY_RADIUS * np.column_stack((np.cos(angle), np.sin(angle)))
    out = np.column_stack((x, radial))
    back = np.column_stack((x[::-1], -radial[::-1]))
    phi = np.linspace(0, np.pi, 130)

    def cap(sign, end):
        offsets = np.outer(np.cos(phi), end)
        return np.column_stack((sign * (BODY_HALF_LENGTH + BODY_RADIUS * np.sin(phi)), offsets))

    points = np.concatenate((out, cap(1, radial[-1])[1:], back[1:], cap(-1, -radial[0])[1:]))
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    return points, length


def surface(axial, azimuth, radius=BODY_RADIUS):
    return np.stack((axial, radius * np.cos(azimuth), radius * np.sin(azimuth)), axis=-1)


def passive_step(previous, noise):
    point = previous + np.sqrt(2 * .012 * DT) * noise
    point[..., 0] = reflected(point[..., 0], BODY_HALF_LENGTH)
    return point


def in_depletion_region(points, site):
    azimuth = np.arctan2(points[..., 2], points[..., 1])
    site_angle = np.arctan2(site[2], site[1])
    angle_delta = (azimuth - site_angle + np.pi) % (2 * np.pi) - np.pi
    return np.hypot(points[..., 0] - site[0], BODY_RADIUS * angle_delta) < ROI_RADIUS


def shared_enzyme_sites(track, focal_site):
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(track, axis=0), axis=1))]
    along_track = track[np.searchsorted(distance, distance[-1] * np.array([.10, .27, .42, .59, .67, .76, .90]))]
    off_track = surface(np.array([-1.15, -.88, -.46, .18, .52, .87, 1.14]),
                        np.deg2rad([162, 223, 126, 157, 236, 179, 118]))
    return np.vstack((focal_site, along_track, off_track))


def enzyme_distances(positions, enzymes):
    return np.linalg.norm(positions[:, :, None, :] - enzymes[None, None, :, :], axis=-1)


def reaction_deaths(distance, rng, radius=REACTION_RADIUS):
    contacts = np.count_nonzero(distance < radius, axis=-1)
    reactions = rng.random(contacts.shape) < -np.expm1(-REACTION_RATE * contacts * DT)
    reactions[0] = False
    return np.where(reactions.any(axis=0), reactions.argmax(axis=0), len(reactions))


def distributed_membrane_deaths(positions, enzymes, seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 43]))
    return reaction_deaths(enzyme_distances(positions, enzymes), rng)


def simulate(seed):
    steps = SECONDS * FPS * STEPS_PER_FRAME + 1
    time = np.arange(steps) * DT
    bulk_rng, membrane_rng, track_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    bulk = np.zeros((steps, N, 3))
    membrane_coordinates = np.zeros((steps, N, 2))
    bulk[0] = bulk_rng.uniform(-BOX, BOX, (N, 3))
    bounds = (BODY_HALF_LENGTH, np.pi * BODY_RADIUS)
    membrane_coordinates[0] = membrane_rng.uniform(-np.asarray(bounds), bounds, (N, 2))
    enz = np.zeros((steps, 3))
    enz[0] = (0.12, -0.04, 0.16)
    for i in range(1, steps):
        bulk[i] = reflected(bulk[i - 1] + np.sqrt(2 * .19 * DT) * bulk_rng.normal(size=(N, 3)), BOX)
        enz[i] = reflected(enz[i - 1] + np.sqrt(2 * .065 * DT) * bulk_rng.normal(size=3), BOX)
        membrane_coordinates[i] = passive_step(membrane_coordinates[i - 1], membrane_rng.normal(size=(N, 2)))
    axial, arc = membrane_coordinates.transpose(2, 0, 1)
    membrane = surface(axial, arc / BODY_RADIUS)

    path, distance = closed_track()

    def along(s):
        arc = np.asarray(s) % distance[-1]
        point = np.stack([np.interp(arc, distance, column) for column in path.T], axis=-1)
        axis = np.zeros_like(point)
        axis[..., 0] = np.clip(point[..., 0], -BODY_HALF_LENGTH, BODY_HALF_LENGTH)
        radial = point - axis
        return axis + BODY_RADIUS * radial / np.linalg.norm(radial, axis=-1, keepdims=True)

    speed = distance[-1] / LOOP_TIME
    active = along(track_rng.uniform(0, distance[-1], N) + speed * time[:, None])
    # Choose the front-facing crossing closest to the center of the outbound arm.
    candidates = np.where((path[:420, 1] < -.42) & (np.abs(path[:420, 0]) < .75))[0]
    site_arc = distance[candidates[np.argmin(np.abs(path[candidates, 0] - .26))]]
    track_site = along(site_arc)
    active_tracer = along(site_arc - REFERENCE_LEAD_FRACTION * distance[-1] + speed * time)
    passive_tracer_coordinates = np.empty((steps, 2))
    initial = active_tracer[0]
    passive_tracer_coordinates[0] = (initial[0], BODY_RADIUS * np.arctan2(initial[2], initial[1]))
    reference_rng = np.random.default_rng(np.random.SeedSequence([seed, 42]))
    for i in range(1, steps):
        passive_tracer_coordinates[i] = passive_step(passive_tracer_coordinates[i - 1], reference_rng.normal(size=2))
    passive_tracer = surface(passive_tracer_coordinates[:, 0], passive_tracer_coordinates[:, 1] / BODY_RADIUS)
    fixed_site = np.broadcast_to(track_site, enz.shape)
    site = (enz, fixed_site, fixed_site)
    freeze = []
    positions = (bulk, membrane, active)
    for points, enzyme, rng in zip(positions, site, (bulk_rng, membrane_rng, track_rng)):
        contact = np.linalg.norm(points - enzyme[:, None, :], axis=2) < REACTION_RADIUS
        reacts = contact & (rng.random(contact.shape) < -np.expm1(-REACTION_RATE * DT))
        reacts[0] = False
        freeze.append(np.where(reacts.any(axis=0), reacts.argmax(axis=0), steps))
    alive = np.arange(steps)[None, :, None] < np.asarray(freeze)[:, None, :]
    local = in_depletion_region(membrane, track_site)
    local_count = (alive[1] & local).sum(axis=1)
    intact = alive.sum(axis=-1)
    outside_count = intact[1] - local_count
    area = 4 * np.pi * BODY_RADIUS * BODY_HALF_LENGTH
    roi_area = np.pi * ROI_RADIUS**2
    density = np.array([local_count / roi_area, outside_count / (area - roi_area)]) / (N / area)
    height = active_tracer[:, 2] + BODY_RADIUS + GLASS_GAP
    emission = np.exp(-height / DECAY_DEPTH)
    return positions, site, path, (None, passive_tracer, active_tracer), np.asarray(freeze), intact, density, emission


@lru_cache
def font(size, weight=""):
    names = ("Arial Bold.ttf", "DejaVuSans-Bold.ttf", "Arialbd.ttf") if weight else (
        "Arial.ttf", "DejaVuSans.ttf", "Arial.ttf"
    )
    candidates = (
        Path("/System/Library/Fonts/Supplemental") / names[0],
        Path("/usr/share/fonts/truetype/dejavu") / names[1],
        Path("C:/Windows/Fonts") / names[2],
        *names,
    )
    for file in candidates:
        try:
            return ImageFont.truetype(str(file), size)
        except OSError:
            continue
    raise RuntimeError("Install Arial or DejaVu Sans to render the slide.")


class ScaledDrawing(ImageDraw.ImageDraw):
    """Rasterize the slide's layout coordinates at the target export resolution."""

    def __init__(self, img):
        super().__init__(img)
        self.scale = img.width / SIZE[0]

    def point(self, xy):
        return tuple(value * self.scale for value in xy)

    def text(self, xy, text, **kwargs):
        super().text(self.point(xy), text, **kwargs)

    def line(self, xy, fill=None, width=1, joint=None):
        super().line([self.point(p) for p in xy], fill, max(1, round(width * self.scale)), joint)

    def ellipse(self, xy, fill=None, outline=None, width=1):
        super().ellipse(self.point(xy), fill, outline, max(1, round(width * self.scale)))

    def polygon(self, xy, fill=None, outline=None, width=1):
        super().polygon([self.point(p) for p in xy], fill, outline, max(1, round(width * self.scale)))


def label(draw, xy, value, size, fill=TEXT, bold=False, anchor="lt"):
    scaled_size = round(size * getattr(draw, "scale", 1))
    draw.text(xy, value, font=font(scaled_size, "bold" if bold else ""), fill=fill, anchor=anchor)


def dot(draw, xy, radius, fill=None, outline=None, width=1):
    x, y = xy
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill, outline, width)


def draw_line(draw, xy, fill, width=1):
    draw.line([tuple(p) for p in xy], fill=fill, width=width, joint="curve")


def dashed(draw, xy, color, width=2, dash=7, gap=6):
    pattern = dash + gap
    offset = 0.
    for a, b in zip(xy[:-1], xy[1:]):
        delta = np.asarray(b) - a
        length = np.linalg.norm(delta)
        t = 0.
        while t < length:
            phase = (offset + t) % pattern
            run = min(length - t, (dash if phase < dash else pattern) - phase)
            if phase < dash:
                draw_line(draw, [a + delta * (t / length), a + delta * ((t + run) / length)], color, width)
            if run < 1e-8:
                break
            t += run
        offset = (offset + length) % pattern


def project(which, xyz):
    if which:
        return np.einsum("...j,ij->...i", xyz, CELL_PROJECTION) + CELL_CENTERS[which - 1]
    x, y, z = np.moveaxis(np.asarray(xyz), -1, 0)
    return np.stack((248 + 104 * x - 31 * y, 342 + 19 * x + 33 * y - 63 * z), axis=-1)


def from_spine(points):
    normal = np.array(points, copy=True)
    normal[..., 0] -= np.clip(normal[..., 0], -BODY_HALF_LENGTH, BODY_HALF_LENGTH)
    return normal


def standalone_projection(xyz):
    return np.einsum("...j,ij->...i", xyz, EXPORT_PROJECTION) + EXPORT_CENTER


def alpha_projection(xyz):
    return np.einsum("...j,ij->...i", xyz, EXPORT_PROJECTION) + ALPHA_CENTER


def plane_projection(xyz):
    return np.einsum("...j,ij->...i", xyz, PLANE_PROJECTION) + ALPHA_CENTER


def unwrap_membrane(points, center):
    axial, y, z = np.moveaxis(np.asarray(points), -1, 0)
    center_angle = np.arctan2(center[2], center[1])
    azimuth = (np.arctan2(z, y) - center_angle + np.pi) % (2 * np.pi) - np.pi
    return np.stack((axial, BODY_RADIUS * azimuth, np.zeros_like(axial)), axis=-1)


def on_planar_patch(points):
    return (np.abs(points[..., 0]) <= BODY_HALF_LENGTH) & (np.abs(points[..., 1]) <= PATCH_HALF_DEPTH)


def draw_planar_membrane(img, draw, emphasize=False):
    x, y = BODY_HALF_LENGTH, PATCH_HALF_DEPTH
    corners = np.array([[-x, -y, 0], [x, -y, 0], [x, y, 0], [-x, y, 0]])
    base = corners - [0, 0, .06]
    for side, fill in ((0, "#cbdbe1"), (3, "#d5e2e7")):
        next_side = (side + 1) % 4
        edge = plane_projection([corners[side], corners[next_side], base[next_side], base[side]])
        draw.polygon(edge, fill=fill, outline=LINE)
    draw.polygon(plane_projection(corners), fill="#edf4f6", outline="#a7bac3",
                 width=2 if emphasize else 1)
    # Use the same spacing as the mesh on C's barrel, measured along its surface.
    mesh = Image.new("RGBA", img.size)
    mesh_draw = ScaledDrawing(mesh)
    for axial in np.linspace(-x, x, SURFACE_GRID_AXIAL_CELLS + 1)[1:-1]:
        draw_surface_mesh_line(mesh_draw, plane_projection([(axial, -y, 0), (axial, y, 0)]),
                               emphasize)
    spacing = 2 * np.pi * BODY_RADIUS / SURFACE_GRID_RADIAL_CELLS
    for transverse in np.arange(-y + spacing, y, spacing):
        draw_surface_mesh_line(mesh_draw, plane_projection([(-x, transverse, 0), (x, transverse, 0)]),
                               emphasize)
    img.alpha_composite(mesh)


def figure_labels(draw):
    titles = ("3D bulk", "Passive membrane", "FJ helical trafficking")
    for x, letter, title in zip(PANELS, "ABC", titles):
        label(draw, (x, 104), letter, 32, TEXT, True)
        label(draw, (x + 43, 104), title, 31, TEXT, True)
    label(draw, (PANELS[0] + 43, 151), "Volume diffusion", 18, MUTED)
    label(draw, (PANELS[1] + 43, 151), "Local diffusion along the curved membrane", 18, MUTED)
    label(draw, (PANELS[2] + 43, 151), "PMF-driven cargo delivery hypothesis", 18, MUTED)
    draw.line((500, 72, 757, 72), fill=LINE, width=2)
    draw.line((1259, 72, 1530, 72), fill=LINE, width=2)
    label(draw, (1008, 72), "Matched scale, reference start and enzyme position", 18, MUTED, anchor="mm")

    draw.line((82, 535, 1518, 535), fill=LINE)
    draw.line((82, 811, 1518, 811), fill=LINE)
    label(draw, (82, 845), "Conceptual simulation", 19, TEXT, True, "lm")
    label(draw, (1518, 845), "KINETIX", 19, TEXT, True, "rm")

    dot(draw, (101, 617), 5, GREEN)
    label(draw, (121, 617), "Intact fluorescent substrate / cargo", 18, TEXT, anchor="lm")
    draw.regular_polygon(((101, 659), 8), n_sides=6, fill=ORANGE)
    label(draw, (121, 659), "Processing enzyme", 18, TEXT, anchor="lm")
    dot(draw, (101, 701), 8, None, CYAN, 2)
    label(draw, (121, 701), "Intact reference cargo", 18, TEXT, anchor="lm")
    label(draw, (82, 759), "Processing removes the green label.", 17, MUTED)


def draw_bulk(draw, camera=None, bounds=(BOX, BOX, BOX), emphasize=False):
    camera = camera or partial(project, 0)
    x, y, z = bounds
    near_edge, far_edge = ("#8fa3ae", "#becbd2") if emphasize else (LINE, "#ced8dc")
    floor_grid = "#c8d4da" if emphasize else GRID
    for axis in range(3):
        other = [i for i in range(3) if i != axis]
        for a in (-bounds[other[0]], bounds[other[0]]):
            for b in (-bounds[other[1]], bounds[other[1]]):
                points = np.zeros((2, 3))
                points[:, axis] = [-bounds[axis], bounds[axis]]
                points[:, other] = [a, b]
                draw_line(draw, camera(points), near_edge if b < 0 else far_edge,
                          3 if emphasize else 2)
    for rx, ry in zip(np.linspace(-x, x, 7)[1:-1], np.linspace(-y, y, 7)[1:-1]):
        draw_line(draw, camera([(rx, -y, -z), (rx, y, -z)]), floor_grid, 2 if emphasize else 1)
        draw_line(draw, camera([(-x, ry, -z), (x, ry, -z)]), floor_grid, 2 if emphasize else 1)


def depletion_perimeter(site):
    theta = np.linspace(0, 2 * np.pi, 241)
    azimuth = np.arctan2(site[2], site[1]) + ROI_RADIUS * np.sin(theta) / BODY_RADIUS
    return surface(site[0] + ROI_RADIUS * np.cos(theta), azimuth, BODY_RADIUS + .003)


def draw_depletion(draw, site, camera=None):
    camera = camera or partial(project, 1)
    offset = camera((0, 0, 0)) - CELL_CENTERS[0]
    points = camera(depletion_perimeter(site))
    dashed(draw, points, "#cd8062", 2)
    leader = points[np.argmax(points[:, 1])]
    draw_line(draw, [leader, offset + (727, 469), offset + (727, 481)], ORANGE)
    label(draw, offset + (727, 493), "Local substrate depletion", 18, ORANGE, anchor="mt")


@lru_cache
def shaded_body(standalone=False, scale=1):
    """Shade a capped cylinder by intersecting parallel rays with its surface."""
    projection = scale * (EXPORT_PROJECTION if standalone else CELL_PROJECTION)
    width, height = np.ceil(
        BODY_HALF_LENGTH * np.abs(projection[:, 0])
        + BODY_RADIUS * np.linalg.norm(projection, axis=1)
    ).astype(int) + 2
    y, x = np.mgrid[-2 * height:2 * height, -2 * width:2 * width] / 2 + .25
    rays = np.einsum("...j,ij->...i", np.stack((x, y), axis=-1), np.linalg.pinv(projection))

    # Intersect the barrel and the two spherical end caps, then take the nearest hit.
    radial = CELL_VIEW[1:]
    a = np.sum(radial**2)
    b = np.sum(rays[..., 1:] * radial, axis=-1)
    c = np.sum(rays[..., 1:] ** 2, axis=-1) - BODY_RADIUS**2
    disc = b**2 - a * c
    hit = (-b + np.sqrt(np.maximum(disc, 0))) / a
    hit_x = rays[..., 0] + hit * CELL_VIEW[0]
    depth = np.where((disc >= 0) & (np.abs(hit_x) <= BODY_HALF_LENGTH), hit, -np.inf)
    for end in (-BODY_HALF_LENGTH, BODY_HALF_LENGTH):
        offset = rays - np.array([end, 0, 0])
        b = np.sum(offset * CELL_VIEW, axis=-1)
        disc = b**2 + BODY_RADIUS**2 - np.sum(offset**2, axis=-1)
        hit = -b + np.sqrt(np.maximum(disc, 0))
        depth = np.maximum(depth, np.where(disc >= 0, hit, -np.inf))

    inside = np.isfinite(depth)
    point = rays + np.where(inside, depth, 0)[..., None] * CELL_VIEW
    normal = from_spine(point) / BODY_RADIUS
    diffuse = np.clip(np.sum(normal * CELL_LIGHT, axis=-1), 0, 1)
    halfway = CELL_LIGHT + CELL_VIEW
    highlight = np.clip(np.sum(normal * halfway, axis=-1) / np.linalg.norm(halfway), 0, 1) ** 18
    rim = (1 - np.clip(np.sum(normal * CELL_VIEW, axis=-1), 0, 1)) ** 5
    color = (
        np.array([148, 166, 176])
        + diffuse[..., None] * np.array([85, 77, 70])
        + 14 * highlight[..., None]
        - 13 * rim[..., None]
    )
    rgba = np.concatenate((np.clip(color, 0, 255), 255 * inside[..., None]), axis=-1)
    image = Image.fromarray(rgba.astype(np.uint8)).resize((2 * width, 2 * height), Image.Resampling.LANCZOS)
    return image, width, height


def draw_body(img, which, camera=None, emphasize=False):
    camera = camera or partial(project, which)
    scale = img.width / SIZE[0]
    body, half_width, half_height = shaded_body(camera in (standalone_projection, alpha_projection), scale)
    x, y = np.rint(scale * camera((0, 0, 0))).astype(int)
    origin = (x - half_width, y - half_height)
    if img.mode == "RGBA":
        img.alpha_composite(body, origin)
        grid = Image.new("RGBA", img.size)
        draw_surface_grid(ScaledDrawing(grid), camera, emphasize)
        img.alpha_composite(grid)
    else:
        img.paste(body, origin, body)
        draw_surface_grid(ImageDraw.Draw(img, "RGBA"), camera)


def draw_surface_mesh_line(draw, points, emphasize):
    ink = (49, 74, 87, 100) if emphasize else SURFACE_GRID_INK
    draw_line(draw, points, ink, 3 if emphasize else 2)


def draw_surface_grid(draw, camera, emphasize=False):
    """Project a grid on the visible barrel and hemispherical caps."""
    half = BODY_HALF_LENGTH
    radius = BODY_RADIUS

    def visible_line(points):
        visible = np.sum(from_spine(points) * CELL_VIEW, axis=-1) >= 0
        boundaries = np.flatnonzero(np.diff(np.r_[False, visible, False]))
        for start, end in boundaries.reshape(-1, 2):
            if end - start > 1:
                draw_surface_mesh_line(draw, camera(points[start:end]), emphasize)

    azimuth = np.linspace(0, 2 * np.pi, 241)
    cap_rings = np.deg2rad([22.5, 45, 67.5])
    for axial in np.linspace(-half, half, SURFACE_GRID_AXIAL_CELLS + 1):
        visible_line(surface(np.full_like(azimuth, axial), azimuth))
    for side in (-1, 1):
        for angle in cap_rings:
            axial = side * (half + radius * np.sin(angle))
            visible_line(surface(np.full_like(azimuth, axial), azimuth, radius * np.cos(angle)))

    cap = np.linspace(0, np.pi / 2, 81)
    axial = np.r_[-half - radius * np.sin(cap[:0:-1]), np.linspace(-half, half, 181),
                  half + radius * np.sin(cap[1:])]
    radial = radius * np.r_[np.cos(cap[:0:-1]), np.ones(181), np.cos(cap[1:])]
    for angle in np.linspace(0, 2 * np.pi, SURFACE_GRID_RADIAL_CELLS, endpoint=False):
        visible_line(surface(axial, np.full_like(axial, angle), radial))


def draw_cell(img, draw, track, camera=None):
    camera = camera or partial(project, 2)
    offset = camera((0, 0, 0)) - CELL_CENTERS[1]
    cx = PANELS[2]
    floor = -BODY_RADIUS - GLASS_GAP
    corners = np.array([[-1.96, .62, floor], [1.85, .62, floor],
                        [1.85, -.73, floor], [-1.96, -.73, floor]])
    projected = camera(corners)
    draw.polygon([tuple(p) for p in projected], fill="#e6eff2", outline="#a2b4bb")
    for h in np.linspace(0, DECAY_DEPTH * 2.8, 18):
        alpha = np.exp(-h / DECAY_DEPTH)
        color = tuple(np.rint(255 - alpha * np.array([122, 64, 43])).astype(int))
        draw_line(draw, camera(corners[[3, 2]] + [0, 0, h]), color, 2)
    guide = camera(corners[[3, 2]] + [0, 0, DECAY_DEPTH])
    dashed(draw, guide, CYAN, 2, 6, 4)

    draw_body(img, 2, camera)
    draw_helical_track(draw, track, camera)
    target = .32 * guide[0] + .68 * guide[1]
    glass = .12 * projected[3] + .88 * projected[2]
    draw_line(draw, [target, offset + (cx + 317, 483), offset + (cx + 317, 492)], CYAN)
    label(draw, offset + (cx + 317, 502), "TIRF depth d (1/e)", 18, CYAN, anchor="mt")
    draw_line(draw, [glass, offset + (cx + 443, 483), offset + (cx + 443, 492)], MUTED)
    label(draw, offset + (cx + 443, 502), "Glass", 17, MUTED, anchor="mt")


def draw_helical_track(draw, track, camera, emphasize=False):
    coords = camera(track)
    front = np.sum(from_spine(track) * CELL_VIEW, axis=-1) > 0
    for i, (a, b) in enumerate(zip(coords[:-1], coords[1:])):
        if front[i]:
            draw_line(draw, (a, b), "#31596b" if emphasize else "#3e6475", 4.5 if emphasize else 3)
        elif i % 12 < 7:
            draw_line(draw, (a, b), "#849ca8", 1.8 if emphasize else 1)
    for i in (110, 236, 368, 511, 666, 790, 932, 1038):
        tip = coords[i]
        direction = coords[i + 4] - coords[i - 4]
        unit = direction / np.linalg.norm(direction)
        normal = np.array([-unit[1], unit[0]])
        head_length, head_width = (16, 6.5) if emphasize else (12, 5)
        base = tip - head_length * unit
        draw.polygon([tuple(tip), tuple(base + head_width * normal),
                      tuple(base - head_width * normal)],
                     fill="#3e6475" if front[i] else "#849ca8")


def particle_color(gain):
    return tuple(np.rint(255 - gain * np.array([219, 130, 158])).astype(int))


def particle_layer(draw, which, step, position, site, death, tracer, emission, camera=None,
                   show_loss_flash=True):
    depth_sort = which or camera is not None
    camera = camera or partial(project, which)
    current = position[step]
    still_alive = step < death
    is_active = which == 2
    sample = np.arange(max(0, step - 48), step + 1, 6)
    for idx in (0, 5, 13, 21, 39):
        if still_alive[idx] and len(sample) > 1:
            trail = position[sample, idx]
            draw_line(draw, camera(trail), "#8d9ba3" if is_active else "#85afa2", 2)
    depth = np.sum(current * CELL_VIEW, axis=-1) if depth_sort else -current[:, 1]
    for idx in np.argsort(depth):
        if still_alive[idx]:
            p = current[idx]
            if is_active:
                excitation = np.exp(-(p[2] + BODY_RADIUS + GLASS_GAP) / DECAY_DEPTH)
                gain = 0.32 + 0.68 * excitation
                if from_spine(p) @ CELL_VIEW < 0:
                    gain *= .72
            elif which == 0:
                gain = np.clip(.68 - .16 * p[1], .32, .98)
            else:
                gain = .9 if from_spine(p) @ CELL_VIEW > 0 else .56
            xy = camera(p)
            dot(draw, xy, 4.3 if is_active else 4.6, particle_color(gain))
        elif show_loss_flash and 0 <= step - death[idx] < 23:
            xy = camera(position[death[idx], idx])
            fraction = (step - death[idx]) / 23
            dot(draw, xy, 4 + 8 * fraction, None, "#c37051" if fraction < .47 else "#e5bcae", 2)
    if site is not None:
        xy = camera(site[step])
        draw.regular_polygon((tuple(xy), 9), n_sides=6, fill=ORANGE, outline=BG)
        dot(draw, xy, 2.2, BG)
    if tracer is not None:
        draw_tracer(draw, camera, tracer, step, emission[step] if is_active else .93)


def draw_tracer(draw, camera, trajectory, step, brightness, tail_steps=130):
    recent = np.arange(max(0, step - tail_steps), step + 1, 4)
    if len(recent) > 1:
        draw_line(draw, camera(trajectory[recent]), "#2888aa", 3)
    xy = camera(trajectory[step])
    dot(draw, xy, 11, BG, CYAN, 2)
    dot(draw, xy, 6, particle_color(brightness))


def draw_planar_trace(draw, trajectory, color, width):
    visible = on_planar_patch(trajectory)
    boundaries = np.flatnonzero(np.diff(np.r_[False, visible, False]))
    for start, end in boundaries.reshape(-1, 2):
        if end - start > 1:
            draw_line(draw, plane_projection(trajectory[start:end]), color, width)


def draw_planar_particles(draw, step, positions, death, tracer, center, show_loss_flash=True):
    current = positions[step]
    alive = step < death
    in_region = np.linalg.norm(current - center, axis=-1) < ROI_RADIUS
    for idx in (0, 5, 13, 21, 39):
        if alive[idx]:
            draw_planar_trace(draw, positions[max(0, step - 48):step + 1:4, idx], "#85afa2", 2)
    for idx in np.flatnonzero(alive & on_planar_patch(current)):
        dot(draw, plane_projection(current[idx]), 7 if in_region[idx] else 5, GREEN)
    if show_loss_flash:
        for idx in np.flatnonzero((0 <= step - death) & (step - death < 23)):
            point = positions[death[idx], idx]
            if on_planar_patch(point):
                age = (step - death[idx]) / 23
                dot(draw, plane_projection(point), 4 + 8 * age, None,
                    "#c37051" if age < .47 else "#e5bcae", 2)

    draw_planar_trace(draw, tracer[max(0, step - 130):step + 1:4], "#2888aa", 3)
    if on_planar_patch(tracer[step]):
        xy = plane_projection(tracer[step])
        dot(draw, xy, 11, BG, CYAN, 2)
        dot(draw, xy, 6, particle_color(.93))


def trace(draw, rect, series, step, ymax, color, width=2):
    x1, y1, x2, y2 = rect
    indices = np.r_[np.arange(0, step, STEPS_PER_FRAME), step]
    x = x1 + (x2 - x1) * indices / (len(series) - 1)
    y = y2 - (y2 - y1) * np.clip(series[indices] / ymax, 0, 1)
    if len(indices) > 1:
        draw_line(draw, np.column_stack((x, y)), color, width)
    dot(draw, (x[-1], y[-1]), 3, color)


def chart(draw, rect, ymax, marks):
    x1, y1, x2, y2 = rect
    for value in marks:
        y = y2 - (y2 - y1) * value / ymax
        draw.line((x1, y, x2, y), fill=LINE if value == 0 else GRID)
        label(draw, (x1 - 10, y), f"{value:g}", 16, MUTED, anchor="rm")
    draw.line((x1, y1, x1, y2), fill=LINE)
    for value in (0, 4, SECONDS):
        x = x1 + (x2 - x1) * value / SECONDS
        draw.line((x, y2, x, y2 + 5), fill=LINE)
        label(draw, (x, y2 + 9), str(value), 16, MUTED, anchor="mt")
    label(draw, ((x1 + x2) / 2, y2 + 37), "Model time", 16, MUTED, anchor="mt")


def static_frame(model, density_top):
    img = Image.new("RGB", SIZE, BG)
    draw = ImageDraw.Draw(img)
    figure_labels(draw)
    draw_bulk(draw)
    draw_body(img, 1)
    draw_depletion(draw, model[1][1][0])
    draw_cell(img, draw, model[2])

    label(draw, (500, 563), "Relative substrate density", 23, TEXT, True)
    draw.line((500, 603, 520, 603), fill=ORANGE, width=3)
    label(draw, (528, 603), "Near enzyme", 16, MUTED, anchor="lm")
    draw.line((663, 603, 683, 603), fill="#697a83", width=3)
    label(draw, (691, 603), "Rest of membrane", 16, MUTED, anchor="lm")
    chart(draw, (547, 633, 979, 735), density_top, range(density_top + 1))

    label(draw, (1045, 563), "TIRF fluorescence of reference cargo", 23, TEXT, True)
    label(draw, (1045, 603), "Relative intensity  I(z) / I(0)", 16, MUTED, anchor="lm")
    draw_line(draw, [(1313, 598), (1313, 608)], ORANGE, 2)
    label(draw, (1322, 603), "Reference passes enzyme", 16, MUTED, anchor="lm")
    chart(draw, (1092, 633, 1524, 735), 1, (0, .5, 1))
    return img


def render(base, model, step, density_top):
    positions, sites, _, tracer, death, _, density, emission = model
    img = base.copy()
    draw = ImageDraw.Draw(img)
    for i, points in enumerate(positions):
        particle_layer(draw, i, step, points, sites[i], death[i], tracer[i], emission)
    left = (547, 633, 979, 735)
    trace(draw, left, density[1], step, density_top, "#697a83", 2)
    trace(draw, left, density[0], step, density_top, ORANGE, 3)
    right = (1092, 633, 1524, 735)
    time = step * DT
    for passage in np.arange(REFERENCE_LEAD_FRACTION * LOOP_TIME, time + DT / 2, LOOP_TIME):
        x = right[0] + (right[2] - right[0]) * passage / SECONDS
        dashed(draw, [(x, right[1]), (x, right[3])], ORANGE, 1, 4, 4)
    trace(draw, right, emission, step, 1, CYAN, 3)
    return img


@contextmanager
def h264_writer(path):
    """Use FFmpeg when available, or the platform's OpenCV H.264 encoder."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        try:
            from imageio_ffmpeg import get_ffmpeg_exe
        except ImportError:
            pass
        else:
            ffmpeg = get_ffmpeg_exe()
    if ffmpeg:
        command = [
            ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{SIZE[0]}x{SIZE[1]}", "-r", str(FPS), "-i", "-", "-an",
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(path),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            try:
                yield lambda frame: encoder.stdin.write(frame.tobytes())
            finally:
                encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("FFmpeg failed to encode the H.264 video.")
        return

    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Install imageio-ffmpeg to encode the H.264 video.") from exc
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"), FPS, SIZE)
    if not video.isOpened():
        raise RuntimeError("Install imageio-ffmpeg or use an OpenCV build with H.264 support.")
    try:
        yield lambda frame: video.write(cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2BGR))
    finally:
        video.release()


def draw_axes(draw):
    origin = np.array([230, 609])
    for axis, vector, align in zip("xyz", EXPORT_PROJECTION.T, ("lm", "rb", "mb")):
        tangent = vector / np.linalg.norm(vector)
        normal = np.array([-tangent[1], tangent[0]])
        tick = origin + vector
        end = origin + 1.20 * vector
        draw_line(draw, (origin, end), MUTED, 2)
        draw_line(draw, (tick - 5 * normal, tick + 5 * normal), MUTED, 2)
        arrow_base = end - 10 * tangent
        draw.polygon([tuple(end), tuple(arrow_base + 4.5 * normal),
                      tuple(arrow_base - 4.5 * normal)], fill=MUTED)
        label(draw, end + 8 * tangent, axis, 21, TEXT, True, align)
    label(draw, (230, 634), "Tick = 1 model length unit", 16, MUTED, anchor="mt")


def standalone_frame(which, model):
    titles = ("3D bulk", "Passive 2D membrane", "FJ helical trafficking")
    captions = ("Volume diffusion", "Lateral diffusion on the cell surface",
                "PMF-driven cargo delivery hypothesis")
    img = Image.new("RGB", SIZE, BG)
    draw = ImageDraw.Draw(img)
    label(draw, (82, 73), "ABC"[which], 36, TEXT, True)
    label(draw, (130, 73), titles[which], 38, TEXT, True)
    label(draw, (130, 125), captions[which], 20, MUTED)
    draw_axes(draw)
    dot(draw, (108, 706), 5, GREEN)
    label(draw, (130, 706), "Fluorescent substrate / cargo", 18, TEXT, anchor="lm")
    draw.regular_polygon(((108, 744), 8), n_sides=6, fill=ORANGE)
    label(draw, (130, 744), "Processing enzyme", 18, TEXT, anchor="lm")
    if which:
        dot(draw, (108, 782), 8, None, CYAN, 2)
        label(draw, (130, 782), "Intact reference cargo", 18, TEXT, anchor="lm")
    draw.line((82, 817, 1518, 817), fill=LINE)
    label(draw, (82, 848), "Conceptual simulation", 18, TEXT, True, "lm")
    label(draw, (1518, 848), "KINETIX", 18, TEXT, True, "rm")
    if which == 0:
        draw_bulk(draw, standalone_projection)
    elif which == 1:
        draw_body(img, which, standalone_projection)
        draw_depletion(draw, model[1][1][0], standalone_projection)
    else:
        draw_cell(img, draw, model[2], standalone_projection)
    return img


def write_separate_videos(output, seed):
    output.mkdir(parents=True, exist_ok=True)
    model = simulate(seed)
    positions, sites, _, tracers, death, _, _, emission = model
    names = ("kinetix_A_3d_bulk", "kinetix_B_passive_membrane", "kinetix_C_fj_helical")
    for which, name in enumerate(names):
        base = standalone_frame(which, model)
        with h264_writer(output / f"{name}.mp4") as write_video:
            for frame in range(SECONDS * FPS + 1):
                image = base.copy()
                particle_layer(ImageDraw.Draw(image), which, frame * STEPS_PER_FRAME,
                               positions[which], sites[which], death[which], tracers[which],
                               emission, standalone_projection)
                write_video(image)
            for _ in range(FPS - 1):
                write_video(image)


def draw_model_axes(draw, which, unit_label=True, matched=False, axis_labels=True, emphasize=False):
    camera, matrix = alpha_projection, EXPORT_PROJECTION
    if which == 0:
        bounds = np.array(MATCHED_BULK_BOUNDS if matched else (BOX, BOX, BOX))
        world_origin = -bounds
        lengths = 2 * bounds + .25
    elif which == 1:
        camera, matrix = plane_projection, PLANE_PROJECTION
        world_origin = np.array([-BODY_HALF_LENGTH, -PATCH_HALF_DEPTH, 0])
        lengths = (2 * BODY_HALF_LENGTH + .24, 2 * PATCH_HALF_DEPTH + .20, 1.12)
    else:
        floor = -BODY_RADIUS if matched else -BODY_RADIUS - GLASS_GAP
        world_origin = np.array([-1.96, -.73, floor])
        lengths = (4.15, 1.6, 1.3)
    origin = camera(world_origin)
    for axis, vector, length, align in zip("xyz", matrix.T, lengths, ("lm", "rb", "mb")):
        tangent = vector / np.linalg.norm(vector)
        normal = np.array([-tangent[1], tangent[0]])
        end = origin + length * vector
        draw_line(draw, (origin, end), MUTED, 4.4 if emphasize else 3)
        for unit in range(1, int(length) + 1):
            tick = origin + unit * vector
            tick_half = (6.5 if emphasize else 5) * normal
            draw_line(draw, (tick - tick_half, tick + tick_half), MUTED, 3 if emphasize else 2)
        base = end - (16 if emphasize else 12) * tangent
        head_half = (6.5 if emphasize else 5) * normal
        draw.polygon([tuple(end), tuple(base + head_half), tuple(base - head_half)], fill=MUTED)
        if axis_labels:
            label(draw, end + 8 * tangent, axis, 25, TEXT, True, align)
    dot(draw, origin, 5 if emphasize else 4, MUTED)
    if unit_label:
        label(draw, origin + (0, 26), "1 tick = 1 model length unit", 19, MUTED, anchor="mt")


def transparent_frame(which, model, compact=False):
    titles = ("3D bulk diffusion", "Passive 2D membrane diffusion", "FJ helical trafficking")
    img = Image.new("RGBA", ALPHA_SIZE)
    draw = ScaledDrawing(img)
    if not compact:
        label(draw, (SIZE[0] / 2, 55), titles[which], 34, TEXT, True, "mt")
        if which:
            caption = ("Substrates diffuse among fixed enzymes" if which == 1 else
                       "One marked product on the proposed PMF-driven track")
            label(draw, (SIZE[0] / 2, 99), caption, 19, MUTED, anchor="mt")
    if which == 0:
        draw_bulk(draw, alpha_projection)
    elif which == 1:
        draw_planar_membrane(img, draw)
    else:
        draw_cell(img, draw, model[2], alpha_projection)
    draw_model_axes(draw, which, unit_label=not compact)
    if not compact:
        if which:
            draw.regular_polygon(((618, 768), 7), n_sides=6, fill=ORANGE, outline=BG)
            label(draw, (633, 768), "Fixed enzyme", 18, TEXT, anchor="lm")
            dot(draw, (797, 768), 7, BG, CYAN, 2)
            label(draw, (812, 768), "Tracked molecule", 18, TEXT, anchor="lm")
        label(draw, (SIZE[0] / 2, 825), "Conceptual simulation", 20, MUTED, anchor="mt")
    return img


def site_overlay(img, perimeter, description, visited, total, fade=0, planar=False, compact=False,
                 show_readout=True, emphasize=False):
    tint = Image.new("RGBA", img.size)
    ScaledDrawing(tint).polygon(perimeter, fill=(245, 153, 97, round(22 + 67 * fade)))
    img.alpha_composite(tint)
    draw = ScaledDrawing(img)
    width, dash, gap = (4.4, 12, 7) if emphasize else (3, 9, 6)
    dashed(draw, perimeter, ORANGE, width, dash, gap)
    if not show_readout:
        return
    leader = perimeter[np.argmax(perimeter[:, 1])]
    anchor = (773 if compact else 830 if planar else 658, 636)
    draw_line(draw, [leader, (anchor[0], 608), (anchor[0], 625)], ORANGE, 2)
    if not compact:
        label(draw, anchor, "Shared observation region", 24, ORANGE, True, "mt")
    label(draw, (anchor[0], 640 if compact else 672), description, 24 if compact else 21, TEXT, anchor="mt")
    suffix = "visible sites visited" if planar else "sites visited"
    prefix = "" if compact else "Tracked molecule: "
    label(draw, (anchor[0], 673 if compact else 701), f"{prefix}{visited} / {total} {suffix}",
          23 if compact else 21, CYAN, anchor="mt")


def site_visits(trajectory, enzymes):
    nearby = np.linalg.norm(trajectory[:, None, :] - enzymes[None, :, :], axis=-1) < VISIT_RADIUS
    return nearby, np.count_nonzero(np.maximum.accumulate(nearby, axis=0), axis=1)


def draw_membrane_enzymes(draw, enzymes, nearby=None, camera=alpha_projection, curved=True):
    ax = camera(enzymes)
    depth = np.sum(from_spine(enzymes) * CELL_VIEW, axis=-1) if curved and camera is alpha_projection else np.ones(len(enzymes))
    for i in np.argsort(depth):
        xy = ax[i]
        fill = ORANGE if depth[i] > 0 else "#af907e"
        draw.regular_polygon((tuple(xy), 10 if i == 0 else 8), n_sides=6, fill=fill, outline=BG)
        if nearby is not None and nearby[i]:
            dot(draw, xy, 15, None, CYAN, 3)


def ffmpeg_executable():
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
    except ImportError as exc:
        raise RuntimeError("Install ffmpeg or imageio-ffmpeg to export transparent MOVs.") from exc
    return get_ffmpeg_exe()


def transparent_panel_renderer(which, model, enzymes, seed, compact=False):
    positions, sites, _, tracers, death, _, _, emission = model
    base = transparent_frame(which, model, compact)
    focal = enzymes[0]
    if which == 1:
        angle = np.arctan2(focal[2], focal[1]) + PATCH_ARC_OFFSET / BODY_RADIUS
        patch_center = surface(focal[0], angle)
        planar_positions = unwrap_membrane(positions[1], patch_center)
        planar_tracer = unwrap_membrane(tracers[1], patch_center)
        planar_enzymes = unwrap_membrane(enzymes, patch_center)
        shown = on_planar_patch(planar_enzymes)
        planar_enzymes = planar_enzymes[shown]
        nearby, _ = site_visits(tracers[1], enzymes[shown])
        nearby &= on_planar_patch(planar_tracer)[:, None]
        visited = np.count_nonzero(np.maximum.accumulate(nearby, axis=0), axis=1)
        perimeter = plane_projection(unwrap_membrane(depletion_perimeter(focal), patch_center))
        passive_death = distributed_membrane_deaths(positions[1], enzymes, seed)
        local = in_depletion_region(positions[1], focal)
        counts = np.count_nonzero(local & (np.arange(len(local))[:, None] < passive_death), axis=1)
    elif which == 2:
        nearby, visited = site_visits(tracers[2], enzymes)
        present = in_depletion_region(tracers[2], focal)
        perimeter = alpha_projection(depletion_perimeter(focal))

    def render_panel(step):
        image = base.copy()
        draw = ScaledDrawing(image)
        if which == 0:
            particle_layer(draw, 0, step, positions[0], sites[0], death[0], None,
                           emission, alpha_projection)
        elif which == 1:
            description = f"{counts[step]} intact substrates  ·  {counts[0]} at start"
            fade = max(0, 1 - counts[step] / max(counts[0], 1))
            site_overlay(image, perimeter, description, visited[step], len(planar_enzymes),
                         fade, planar=True, compact=compact)
            draw_planar_particles(draw, step, planar_positions, passive_death,
                                  planar_tracer, planar_enzymes[0])
            active = nearby[max(0, step - 14):step + 1].any(axis=0)
            draw_membrane_enzymes(draw, planar_enzymes, active, plane_projection)
        else:
            description = f"{int(present[step])} / 1 marked product in region"
            site_overlay(image, perimeter, description, visited[step], len(enzymes), compact=compact)
            active = nearby[max(0, step - 14):step + 1].any(axis=0)
            draw_membrane_enzymes(draw, enzymes, active)
            draw_tracer(draw, alpha_projection, tracers[2], step, emission[step])
        return image

    return render_panel


def write_alpha_video(path, render_frame, still_path=None, animate_hold=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        candidate = Path(staging) / path.name
        args = [
            ffmpeg_executable(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
            "-s", f"{ALPHA_SIZE[0]}x{ALPHA_SIZE[1]}", "-r", str(FPS), "-i", "-", "-an",
            "-c:v", "prores_ks", "-profile:v", "4", "-pix_fmt", "yuva444p10le",
            "-alpha_bits", "16", str(candidate),
        ]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as encoder:
            try:
                for frame in range(SECONDS * FPS + 1):
                    rendered = render_frame(frame * STEPS_PER_FRAME)
                    if still_path and frame == round(3.68 * FPS):
                        rendered.save(Path(staging) / still_path.name)
                    encoded_frame = rendered.tobytes()
                    encoder.stdin.write(encoded_frame)
                for frame in range(SECONDS * FPS + 1, (SECONDS + 1) * FPS):
                    if animate_hold:
                        encoded_frame = render_frame(frame * STEPS_PER_FRAME).tobytes()
                    encoder.stdin.write(encoded_frame)
            finally:
                encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError(f"Could not encode {path.name}.")
        candidate.replace(path)
        if still_path:
            (Path(staging) / still_path.name).replace(still_path)


def write_transparent_videos(output, seed, panels=(0, 1, 2)):
    model = simulate(seed)
    enzymes = shared_enzyme_sites(model[2], model[1][1][0])
    names = ("kinetix_A_3d_bulk_alpha", "kinetix_B_passive_membrane_alpha", "kinetix_C_fj_helical_alpha")
    for which in panels:
        render_frame = transparent_panel_renderer(which, model, enzymes, seed)
        write_alpha_video(output / f"{names[which]}.mov", render_frame)


def diffusing_positions(initial, bounds, coefficient, steps, rng):
    points = np.empty((steps, *initial.shape))
    points[0] = initial
    increments = rng.normal(size=(steps - 1, *initial.shape)) * np.sqrt(2 * coefficient * DT)
    for step, increment in enumerate(increments, start=1):
        points[step] = reflected(points[step - 1] + increment, bounds)
    return points


def contact_flash_steps(distance, death, radius=REACTION_RADIUS, duration=24):
    """Record new contacts for each fixed enzyme, with brief re-entry suppression."""
    close = distance < radius
    entered = close & ~np.concatenate((np.zeros_like(close[:1]), close[:-1]))
    entered &= np.arange(len(close))[:, None, None] <= death[None, :, None]
    flashes = np.full((len(close), close.shape[-1]), -100, dtype=int)
    for site in range(close.shape[-1]):
        for step in np.flatnonzero(entered[:, :, site].any(axis=1)):
            if step - flashes[step, site] >= duration:
                flashes[step:, site] = step
    return flashes


def draw_contact_flashes(draw, camera, enzymes, age, duration=24):
    for i in np.flatnonzero((age >= 0) & (age < duration)):
        phase = age[i] / duration
        xy = camera(enzymes[i])
        color = "#d98b17" if phase < .55 else "#edbe6a"
        dot(draw, xy, 11 + 11 * phase, None, color, 3)
        if phase < .5:
            dot(draw, xy, 5.5, "#ffe4a0")


def catalytic_sites_at_loss(distance, losses):
    """Attribute a consumed label to its nearest eligible enzyme at the event."""
    count = np.zeros((len(distance), distance.shape[-1]), dtype=int)
    particles = np.flatnonzero(losses < len(distance))
    steps = losses[particles]
    enzymes = np.argmin(distance[steps, particles], axis=-1)
    np.add.at(count, (steps, enzymes), 1)
    return count


def directed_catalysis(distance, rng):
    """Sample productive arrivals of the membrane cargo at fixed enzymes."""
    productive = rng.random(distance.shape) < DIRECTED_PRODUCTIVE_FRACTION
    inside = distance[0] < TURNOVER_RADIUS
    last = np.full(distance.shape[-1], -100)
    count = np.zeros((len(distance), distance.shape[-1]), dtype=int)
    reset_steps = round(DIRECTED_ENZYME_RESET_TIME / DT)
    for step in range(1, len(distance)):
        close = distance[step] < TURNOVER_RADIUS
        arrivals = close & ~inside
        ready = step - last >= reset_steps
        active = (arrivals & productive[step]).any(axis=0) & ready
        count[step, active] = 1
        last[active] = step
        # Hysteresis keeps a small diffusion step at the boundary from counting as re-entry.
        inside = close | (inside & (distance[step] < TURNOVER_RADIUS + .025))
    return count


def draw_catalysis_flashes(draw, camera, enzymes, events, step, emphasize=False):
    window = max(0, step - CATALYSIS_FLASH_STEPS + 1)
    for offset, enzyme in np.argwhere(events[window:step + 1] > 0):
        age = step - (window + offset)
        phase = age / CATALYSIS_FLASH_STEPS
        x, y = camera(enzymes[enzyme])
        radius = (17 if emphasize else 14) + 9 * phase
        fill = "#faedf9" if phase < .42 else None
        ink = "#b72c85" if phase < .58 else "#d486bb"
        # Keep the filled diamond legible when the video is placed on a slide.
        draw.polygon([(x, y - radius), (x + radius, y), (x, y + radius), (x - radius, y)],
                     fill=fill, outline=ink, width=4.5 if emphasize else 3)
        if phase < .48:
            dot(draw, (x, y), 6 if emphasize else 5, "#b72c85")


def diffusing_track_cargo(track, reference, rng):
    """Propel membrane-bound cargo along the track with small thermal fluctuations."""
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(track, axis=0), axis=1))]
    length = distance[-1]
    first = np.argmin(np.linalg.norm(track - reference[0], axis=-1))
    starting_arc = np.r_[distance[first], rng.uniform(0, length, N - 1)]
    steps = len(reference)
    noise = np.sqrt(2 * TRACK_DIFFUSION * DT) * rng.normal(size=(steps - 1, N))
    shift = np.vstack((np.zeros(N), np.cumsum(noise, axis=0)))
    arc = starting_arc + np.arange(steps)[:, None] * DT * (length / LOOP_TIME) + shift

    def point_at(s):
        return np.stack([np.interp(s % length, distance, axis) for axis in track.T], axis=-1)

    centerline = point_at(arc)
    tangent = point_at(arc + .025) - point_at(arc - .025)
    lateral_direction = np.cross(from_spine(centerline), tangent)
    lateral_direction /= np.linalg.norm(lateral_direction, axis=-1, keepdims=True)
    lateral_noise = np.sqrt(2 * TRACK_LATERAL_DIFFUSION * DT) * rng.normal(size=(steps - 1, N))
    lateral = np.zeros_like(arc)
    for step in range(1, steps):
        lateral[step] = (1 - TRACK_LATERAL_RELAXATION * DT) * lateral[step - 1] + lateral_noise[step - 1]

    perturbed = centerline + lateral[..., None] * lateral_direction
    radial = from_spine(perturbed)
    position = perturbed - radial + BODY_RADIUS * radial / np.linalg.norm(radial, axis=-1, keepdims=True)
    position[0, 0] = reference[0]
    return position


def draw_track_cargo(draw, positions):
    facing = np.sum(from_spine(positions) * CELL_VIEW, axis=-1) > 0
    pixels = alpha_projection(positions)
    for i in np.argsort(positions @ CELL_VIEW):
        dot(draw, pixels[i], 6.3 if facing[i] else 5.1, GREEN if facing[i] else "#488a72")


def matched_panels_data(model, seed, model_only=False):
    """Simulate the matched A/B/C comparison panels without drawing.

    The returned namespace carries every trajectory and event series that
    the panel renderer needs, so the event counts quoted in README.md can
    be re-checked without fonts, FFmpeg, or image output.
    """
    track, tracers = model[2:4]
    curved = shared_enzyme_sites(track, model[1][1][0])
    focal = curved[0]
    angle = np.arctan2(focal[2], focal[1]) + PATCH_ARC_OFFSET / BODY_RADIUS
    patch_center = surface(focal[0], angle)
    flat = unwrap_membrane(curved, patch_center)
    show = on_planar_patch(flat)
    curved, flat = curved[show], flat[show]
    rngs = [np.random.default_rng(s) for s in np.random.SeedSequence([seed, 82]).spawn(8)]
    depth = rngs[0].uniform(-BOX, BOX, len(flat))
    bulk = flat.copy()
    bulk[:, 2] = depth

    steps = len(tracers[2])
    bounds = np.array(MATCHED_BULK_BOUNDS)
    initial_xy = rngs[0].uniform(-bounds[:2], bounds[:2], (N, 2))
    initial_xyz = np.column_stack((initial_xy, rngs[0].uniform(-BOX, BOX, N)))
    separated = diffusing_positions(initial_xyz, bounds, .19, steps, rngs[1])
    flat_diffusion = diffusing_positions(initial_xy, bounds[:2], .012, steps, rngs[2])
    planar = np.concatenate((flat_diffusion, np.zeros((steps, N, 1))), axis=-1)
    initial_tracer = unwrap_membrane(tracers[2][0], patch_center)
    tracer_xy = diffusing_positions(initial_tracer[:2], bounds[:2], .012, steps, rngs[3])
    planar_tracer = np.column_stack((tracer_xy, np.zeros(steps)))
    cargo = diffusing_track_cargo(track, tracers[2], rngs[7]) if model_only else tracers[2][:, None]
    directed = cargo[:, 0]

    bulk_distance = enzyme_distances(separated, bulk)
    planar_distance = enzyme_distances(planar, flat)
    radius = TURNOVER_RADIUS if model_only else REACTION_RADIUS
    bulk_death = reaction_deaths(bulk_distance, rngs[4], radius)
    planar_death = reaction_deaths(planar_distance, rngs[5], radius)
    planar_reference_distance = enzyme_distances(planar_tracer[:, None], flat)
    directed_distance = enzyme_distances(cargo, curved)
    if model_only:
        catalysis = (
            catalytic_sites_at_loss(bulk_distance, bulk_death),
            catalytic_sites_at_loss(planar_distance, planar_death),
            directed_catalysis(directed_distance, rngs[6]),
        )
    else:
        flashes = (
            contact_flash_steps(bulk_distance, bulk_death),
            contact_flash_steps(np.concatenate((planar_distance, planar_reference_distance), axis=1),
                                np.r_[planar_death, steps]),
            contact_flash_steps(directed_distance, np.full(cargo.shape[1], steps)),
        )
    visits = [
        np.maximum.accumulate(distance[:, 0] < REACTION_RADIUS, axis=0).sum(axis=1)
        for distance in (planar_reference_distance, directed_distance)
    ]
    local = np.linalg.norm(planar - flat[0], axis=-1) < ROI_RADIUS
    counts = (local & (np.arange(steps)[:, None] < planar_death)).sum(axis=1)
    present = in_depletion_region(directed, focal)
    region = depletion_perimeter(focal)
    planar_perimeter = plane_projection(unwrap_membrane(region, patch_center))
    cell_perimeter = alpha_projection(region)
    return SimpleNamespace(
        track=track, steps=steps, bulk=bulk, flat=flat, curved=curved,
        separated=separated, planar=planar, planar_tracer=planar_tracer,
        cargo=cargo, directed=directed, bulk_death=bulk_death,
        planar_death=planar_death, visits=visits, counts=counts, present=present,
        planar_perimeter=planar_perimeter, cell_perimeter=cell_perimeter,
        catalysis=catalysis if model_only else None,
        flashes=None if model_only else flashes,
    )


def matched_group_panels(model, seed, model_only=False):
    data = matched_panels_data(model, seed, model_only)
    track = data.track
    steps, bulk, flat, curved = data.steps, data.bulk, data.flat, data.curved
    separated, planar, planar_tracer = data.separated, data.planar, data.planar_tracer
    cargo, directed = data.cargo, data.directed
    bulk_death, planar_death = data.bulk_death, data.planar_death
    catalysis, flashes = data.catalysis, data.flashes
    visits, counts, present = data.visits, data.counts, data.present
    planar_perimeter, cell_perimeter = data.planar_perimeter, data.cell_perimeter

    bases = [Image.new("RGBA", ALPHA_SIZE) for _ in range(3)]
    draw_bulk(ScaledDrawing(bases[0]), alpha_projection, MATCHED_BULK_BOUNDS, emphasize=model_only)
    draw_planar_membrane(bases[1], ScaledDrawing(bases[1]), emphasize=model_only)
    draw_body(bases[2], 2, alpha_projection, emphasize=model_only)
    draw_helical_track(ScaledDrawing(bases[2]), track, alpha_projection, emphasize=model_only)
    for i, base in enumerate(bases):
        draw_model_axes(ScaledDrawing(base), i, unit_label=False, matched=True,
                        axis_labels=not model_only, emphasize=model_only)

    def render_panel(which, visual_step):
        step = min(visual_step, steps - 1)
        image = bases[which].copy()
        draw = ScaledDrawing(image)
        camera = plane_projection if which == 1 else alpha_projection
        sites = (bulk, flat, curved)[which]
        if which == 0:
            particle_layer(draw, 0, step, separated, None, bulk_death, None, None, alpha_projection,
                           show_loss_flash=not model_only)
            draw_membrane_enzymes(draw, bulk, curved=False)
        elif which == 1:
            description = f"{counts[step]} intact substrates  ·  {counts[0]} at start"
            fade = max(0, 1 - counts[step] / max(counts[0], 1))
            site_overlay(image, planar_perimeter, description, visits[0][step], len(flat),
                         fade, planar=True, compact=True, show_readout=not model_only,
                         emphasize=model_only)
            draw_planar_particles(draw, step, planar, planar_death, planar_tracer, flat[0],
                                  show_loss_flash=not model_only)
            draw_membrane_enzymes(draw, flat, camera=plane_projection)
        else:
            description = f"{int(present[step])} / 1 marked product in region"
            site_overlay(image, cell_perimeter, description, visits[1][step], len(curved),
                         compact=True, show_readout=not model_only, emphasize=model_only)
            if model_only:
                draw_track_cargo(draw, cargo[step, 1:])
            draw_membrane_enzymes(draw, curved)
        if model_only:
            draw_catalysis_flashes(draw, camera, sites, catalysis[which], visual_step, emphasize=True)
        else:
            draw_contact_flashes(draw, camera, sites, visual_step - flashes[which][step])
        if which == 2:
            draw_tracer(draw, alpha_projection, directed, step, .93, tail_steps=73 if model_only else 130)
        return image

    return render_panel, len(flat)


def group_renderer(model, seed):
    render_panel, enzyme_count = matched_group_panels(model, seed)
    base = Image.new("RGBA", ALPHA_SIZE)
    draw = ScaledDrawing(base)
    crop = (440, 132, 1190, 747)
    scale = draw.scale
    crop_pixels = tuple(round(coordinate * scale) for coordinate in crop)
    width = 514
    ratio = width / (crop[2] - crop[0])
    size = (round(width * scale), round((crop[3] - crop[1]) * ratio * scale))
    x_positions = (19, 545, 1071)
    columns = [round(x * scale) for x in x_positions]
    top = round(179 * scale)
    titles = ("3D bulk diffusion", "Passive 2D membrane", "FJ helical trafficking")
    for i, (x, title) in enumerate(zip(x_positions, titles)):
        label(draw, (x + 41, 127), "ABC"[i], 32, TEXT, True, "lm")
        label(draw, (x + 81, 127), title, 29, TEXT, True, "lm")

    draw_line(draw, [(130, 657), (1470, 657)], LINE)
    dot(draw, (143, 697), 6, GREEN)
    label(draw, (159, 697), "Fluorescent substrate", 20, TEXT, anchor="lm")
    draw.regular_polygon(((413, 697), 9), n_sides=6, fill=ORANGE, outline=BG)
    label(draw, (430, 697), "Fixed enzyme", 20, TEXT, anchor="lm")
    dot(draw, (630, 697), 9, BG, CYAN, 2)
    label(draw, (648, 697), "Tracked molecule", 20, TEXT, anchor="lm")
    dot(draw, (889, 697), 10, "#ffe4a0", "#d98b17", 2)
    label(draw, (908, 697), "Contact flash", 20, TEXT, anchor="lm")
    dashed(draw, [(1126, 697), (1166, 697)], ORANGE, 3, 7, 5)
    label(draw, (1178, 697), "Observation region", 20, TEXT, anchor="lm")
    label(draw, (800, 755), f"{enzyme_count} fixed enzymes per matched reference area  ·  1 tick = 1 model length unit",
          21, MUTED, anchor="mm")
    label(draw, (800, 793), "Conceptual simulation  ·  PMF-driven product transport in C is a hypothesis",
          21, MUTED, anchor="mm")

    def render_group(step):
        frame = base.copy()
        for which, x in enumerate(columns):
            content = render_panel(which, step).crop(crop_pixels).resize(size, Image.Resampling.LANCZOS)
            frame.alpha_composite(content, (x, top))
        return frame

    return render_group


def write_transparent_group(output, seed):
    stem = "kinetix_ABC_group_alpha"
    write_alpha_video(output / f"{stem}.mov", group_renderer(simulate(seed), seed),
                      output / f"{stem}.png")


def write_models(output, seed, panels):
    render_panel, _ = matched_group_panels(simulate(seed), seed, model_only=True)
    names = ("kinetix_A_3d_bulk_model", "kinetix_B_passive_membrane_model", "kinetix_C_fj_helical_model")
    for which in panels:
        write_alpha_video(output / f"{names[which]}.mov", partial(render_panel, which), animate_hold=True)


def write_animation(output, seed):
    output.mkdir(parents=True, exist_ok=True)
    model = simulate(seed)
    _, _, _, _, _, intact, density, emission = model
    assert np.all(intact[:, 0] == N) and np.all(np.diff(intact, axis=-1) <= 0)
    assert np.all((emission > 0) & (emission <= 1))
    density_top = max(2, int(np.ceil(density.max())))
    base = static_frame(model, density_top)
    name = "kinetix_motion"
    gif_frames = []
    # Each output includes both initial and final states, with a short hold at the end.
    frame_count = SECONDS * FPS + 1
    hold_frames = 24
    with h264_writer(output / f"{name}.mp4") as write_video:
        for i in range(frame_count):
            image = render(base, model, i * STEPS_PER_FRAME, density_top)
            write_video(image)
            if i % 2 == 0:
                gif_frames.append(image.resize(GIF_SIZE, Image.Resampling.LANCZOS))
            if i == int(5.8 * FPS):
                image.save(output / f"{name}.png")
        for _ in range(hold_frames):
            write_video(image)

    # Sample animation states for a stable global palette, avoiding frame-to-frame palette flicker.
    sample = Image.new("RGB", (280, 160 * 8))
    for n, f in enumerate(gif_frames[::14]):
        sample.paste(f.resize((280, 158)), (0, 160 * n))
    palette = sample.quantize(colors=256)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in gif_frames]
    frames[0].save(output / f"{name}.gif", save_all=True, append_images=frames[1:],
                   duration=[80] * (len(frames) - 1) + [1000], loop=0, optimize=False)
    print(f"Intact labels at start/end: {intact[:, 0].tolist()} → {intact[:, -1].tolist()}")
    print(f"TIRF reference brightness range: {emission.min():.3f} to {emission.max():.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    parser.add_argument("--seed", type=int, default=2027)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--separate", action="store_true", help="Export three videos with shared scale and no charts.")
    mode.add_argument("--transparent", action="store_true", help="Export three alpha MOVs with axes around the models.")
    mode.add_argument("--group", action="store_true", help="Export one transparent triptych and matching PNG.")
    mode.add_argument("--models", action="store_true", help="Export three caption-free transparent matched models.")
    parser.add_argument("--panel", choices=("A", "B", "C"), help="Export only this transparent panel.")
    args = parser.parse_args()
    if args.panel and not (args.transparent or args.models):
        parser.error("--panel requires --transparent or --models")
    panels = ("ABC".index(args.panel),) if args.panel else (0, 1, 2)
    if args.models:
        write_models(args.out, args.seed, panels)
    elif args.transparent:
        write_transparent_videos(args.out, args.seed, panels)
    elif args.group:
        write_transparent_group(args.out, args.seed)
    else:
        export = write_separate_videos if args.separate else write_animation
        export(args.out, args.seed)
