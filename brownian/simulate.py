"""Reproduce the KINETIX diffusion and hopping figures and free-diffusion MSD checks."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
import numpy as np

SEED, N, STEPS, DT = 2027, 10000, 240, 0.01
D, D_SLOW = 0.20, 0.05  # Illustrative µm²/s
HOP_D, RELEASE_HEIGHT, OFF_RATE = 0.65, 0.16, 2.2  # µm²/s, µm, 1/s
PAPER, INK, MUTED = "#f6f7fb", "#152637", "#506377"
BLUE, TEAL, GOLD = "#345ac4", "#007c79", "#a24e12"
TARGET = "#952c70"


def simulate():
    rng = np.random.default_rng(SEED)
    increments = rng.standard_normal((STEPS, N, 3)) * np.sqrt(2 * D * DT)
    bulk = np.concatenate((np.zeros((1, N, 3)), increments.cumsum(axis=0)))
    xy = bulk[..., :2]
    slow = xy * np.sqrt(D_SLOW / D)
    return bulk, xy, slow


def measure(paths, d, diffusion, time):
    squared = np.einsum("tni,tni->tn", paths, paths)
    msd = squared.mean(axis=1)
    theory = 2 * d * diffusion * time
    sem = theory * np.sqrt(2 / (d * N))
    slope = (time @ msd) / (time @ time)
    estimate = slope / (2 * d)
    endpoint_z = (msd[-1] - theory[-1]) / sem[-1]
    if abs(endpoint_z) > 4 or abs(estimate / diffusion - 1) > 0.03:
        raise RuntimeError(f"MSD check failed for d={d}, D={diffusion}")
    return dict(msd=msd, theory=theory, sem=sem, estimate=estimate, z=endpoint_z)


def simulate_hops(surface_steps, off_rate=OFF_RATE):
    rng = np.random.default_rng(SEED + 1)
    paths = np.zeros((STEPS + 1, surface_steps.shape[1], 3))
    detach_probability = -np.expm1(-off_rate * DT)
    bulk_scale = np.sqrt(2 * HOP_D * DT)
    for step, lateral in enumerate(surface_steps, start=1):
        previous = paths[step - 1]
        on_surface = previous[:, 2] == 0
        detach = on_surface & (rng.random(len(previous)) < detach_probability)
        paths[step, on_surface, :2] = previous[on_surface, :2] + lateral[on_surface]
        paths[step, detach, 2] = RELEASE_HEIGHT

        start = previous[~on_surface]
        jumps = rng.normal(0, bulk_scale, size=start.shape)
        end = start + jumps
        landed = end[:, 2] <= 0
        fraction = -start[landed, 2] / jumps[landed, 2]
        end[landed, :2] = start[landed, :2] + fraction[:, None] * jumps[landed, :2]
        end[landed, 2] = 0
        paths[step, ~on_surface] = end
    return paths


def compare_lateral_msd(xy, hops):
    hop_xy = hops[..., :2]
    hop_squared = np.einsum("tni,tni->tn", hop_xy, hop_xy)
    surface_squared = np.einsum("tni,tni->tn", xy, xy)
    difference = hop_squared - surface_squared
    return {
        "pure_2d_msd_um2": surface_squared.mean(axis=1),
        "hopping_xy_msd_um2": hop_squared.mean(axis=1),
        "paired_difference_um2": difference.mean(axis=1),
        "paired_difference_se_um2": difference.std(axis=1, ddof=1) / np.sqrt(xy.shape[1]),
    }


def draw_domain(ax, limit, membrane):
    # Place the bilayer below the z = 0 surface used by the model.
    bottom, top = (-0.18 * limit, 0) if membrane else (-limit, limit)
    corners = [(-limit, -limit), (limit, -limit), (limit, limit), (-limit, limit)]
    lower = [(x, y, bottom) for x, y in corners]
    upper = [(x, y, top) for x, y in corners]
    sides = [
        [lower[i - 1], lower[i], upper[i], upper[i - 1]]
        for i in range(len(corners))
    ]
    if membrane:
        ax.add_collection3d(Poly3DCollection(
            [lower, *sides], facecolor="#54bcb3", edgecolor=TEAL,
            alpha=.22, linewidth=1, zorder=1,
        ))
    edge = TEAL if membrane else BLUE
    for face in (lower, upper):
        loop = [*face, face[0]]
        ax.plot(*zip(*loop), color=edge, lw=1.25, alpha=.78 if membrane else .52)
    for low, high in zip(lower, upper):
        ax.plot(*zip(low, high), color=edge, lw=1.25, alpha=.70 if membrane else .52)
    span = np.linspace(-limit, limit, 9)
    x, y = np.meshgrid(span, span)
    ax.plot_wireframe(x, y, np.zeros_like(x), color=edge,
                      alpha=.38 if membrane else .16, linewidth=.72)


def render(output, time, bulk, xy, hopping, comparison, cases, animate):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
        "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": "#adbac8", "axes.spines.top": False,
        "axes.spines.right": False, "svg.fonttype": "none",
    })
    fig = plt.figure(figsize=(12, 10), facecolor=PAPER)
    grid = fig.add_gridspec(2, 2, left=.095, right=.95, top=.84, bottom=.135,
                           hspace=.54, wspace=.30, height_ratios=(1.65, 1))
    scenes = grid[0, :].subgridspec(1, 3, wspace=.11)
    fig.text(.075, .954, "KINETIX  /  PASSIVE DIFFUSION", color=TEAL,
             fontsize=11, weight="bold")
    fig.text(.075, .90, "From bulk to membrane", fontsize=31, weight="bold")
    clock = fig.text(.95, .956, "", ha="right", color=MUTED, fontsize=11)
    fig.text(.075, .079,
             "Free diffusion: theory lines and simulation markers   ·   "
             f"{N:,} particles per ensemble", color=MUTED)
    fig.text(.075, .053, "Bilayer thickness is schematic. Model parameters are "
             "illustrative, not FJ measurements.",
             color=MUTED, fontsize=10)
    fig.text(.95, .897, "+  Stationary target sites", ha="right",
             color=TARGET, fontsize=10, weight="bold")

    membrane = np.concatenate((xy[:, :3], np.zeros_like(xy[:, :3, :1])), axis=2)
    examples = (bulk[:, :3], membrane, hopping[:, :3])
    limit = np.ceil(max(np.abs(paths).max() for paths in examples) * 2) / 2
    target_xy = np.array([[-1.60, -.85], [-1.30, .68], [-.62, -.38],
                          [.38, 1.23], [.58, -.53], [1.17, .38], [1.63, -.91]])
    target_heights = np.array([-1.40, 1.35, -.58, .83, .37, -1.10, 1.55])
    tracks = []
    height_guides = []
    hop_tracks = []
    event_marks = []
    titles = ("A   3D bulk", "B   2D membrane", "C   Hopping")
    details = ("Free motion along x, y and z", "Lateral motion on the bilayer",
               "Surface diffusion, release and return")
    for col, (paths, color, title, detail) in enumerate(zip(
        examples, (BLUE, TEAL, TEAL), titles, details
    )):
        ax = fig.add_subplot(scenes[0, col], projection="3d", facecolor=PAPER)
        ax.text2D(0, 1.08, title, transform=ax.transAxes, fontsize=16, weight="bold")
        ax.text2D(0, 1.015, detail, transform=ax.transAxes, fontsize=9.5, color=MUTED)
        ax.view_init(elev=22, azim=-55)
        ax.set_proj_type("ortho")
        ax.set_box_aspect((1, 1, 1), zoom=1.08)
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), zlim=(-limit, limit))
        ax.set_axis_off()
        draw_domain(ax, limit, membrane=col != 0)
        z = target_heights if col == 0 else np.zeros(len(target_xy))
        ax.plot(*target_xy.T, z, linestyle="none", marker="P",
                markerfacecolor=TARGET, markeredgecolor="white",
                markeredgewidth=.9, markersize=6.7, zorder=6)
        if col == 2:
            for x, label, ink in ((0, "●  On membrane", TEAL), (.52, "●  In solution", GOLD)):
                ax.text2D(x, -.035, label, transform=ax.transAxes, fontsize=9, color=ink)
            for x, label, ink in ((0, "△  Release", GOLD), (.52, "◇  Return", TEAL)):
                ax.text2D(x, -.09, label, transform=ax.transAxes, fontsize=9, color=ink)
        else:
            ax.text2D(0, -.035, f"Footprint: {2 * limit:g} × {2 * limit:g} µm",
                      transform=ax.transAxes, fontsize=9, color=MUTED)
        ax.plot([0], [0], [0], marker="o", color=INK, markersize=4)
        for i in range(paths.shape[1]):
            if col == 2:
                path = paths[:, i]
                segments = np.stack((path[:-1], path[1:]), axis=1)
                in_solution = path[:, 2] > 0
                segment_colors = np.where(in_solution[1:] | in_solution[:-1], GOLD, TEAL)
                trace = Line3DCollection(segments[:1], linewidth=1.75, alpha=.81)
                ax.add_collection3d(trace)
                dot, = ax.plot([], [], [], "o", markersize=7, markeredgecolor="white",
                               markeredgewidth=.9, zorder=8)
                hop_tracks.append((trace, dot, path, segments, segment_colors, in_solution))
                changes = np.diff(in_solution.astype(int), prepend=0)
                for value, marker, ink in ((1, "^", GOLD), (-1, "D", TEAL)):
                    indices = np.flatnonzero(changes == value)
                    locations = path[indices].copy()
                    locations[:, 2] = 0
                    marks, = ax.plot([], [], [], linestyle="none", marker=marker,
                                     markerfacecolor=PAPER, markeredgecolor=ink,
                                     markeredgewidth=1.5, markersize=7, zorder=9)
                    event_marks.append((marks, locations, indices))
                continue
            history, = ax.plot([], [], [], color=color, lw=.9, alpha=.29)
            tail, = ax.plot([], [], [], color=color, lw=2.25 if i < 3 else 1.3,
                            alpha=.94 if i < 3 else .61)
            dot, = ax.plot([], [], [], "o", color=color, markersize=7 if i < 3 else 5,
                           markeredgecolor="white", markeredgewidth=.9, zorder=8)
            tracks.append((history, tail, dot, paths[:, i]))
            if col == 0 and i < 3:
                guide, = ax.plot([], [], [], "--", color=BLUE, alpha=.49, lw=1.05)
                height_guides.append((guide, paths[:, i]))

    markers = []
    for col, (title, subtitle, series) in enumerate((
        ("D   Change the dimension", "Free diffusion at D = 0.20 µm²/s",
         (("3D total", "bulk", BLUE, "o"), ("2D total = 3D x–y", "membrane", TEAL, "s"))),
        ("E   Compare lateral spreading", f"Same on-membrane D = {D:.2f} µm²/s",
         (("Pure 2D", "membrane", TEAL, "s"),)),
    )):
        ax = fig.add_subplot(grid[1, col], facecolor="white")
        ax.text(0, 1.23, title, transform=ax.transAxes, fontsize=15, weight="bold")
        ax.text(0, 1.11, subtitle, transform=ax.transAxes, fontsize=10, color=MUTED)
        ax.set(xlabel="Elapsed time (s)", ylabel="MSD (µm²)",
               xlim=(0, time[-1]), ylim=(0, cases["bulk"]["theory"][-1] * 1.05))
        ax.grid(axis="y", color="#e0e7ef", linewidth=.8)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        for name, key, color, marker in series:
            ax.plot(time, cases[key]["theory"], color=color, lw=1.4, alpha=.75,
                    label=name)
            points, = ax.plot([], [], linestyle="none", marker=marker, markersize=4.3,
                              markerfacecolor="white", markeredgecolor=color)
            head, = ax.plot([], [], "o", color=color, markersize=7,
                            markeredgecolor="white", markeredgewidth=1, clip_on=False)
            markers.append((points, head, cases[key]["msd"]))
        if col == 1:
            lateral = comparison["hopping_xy_msd_um2"]
            ax.set(ylabel="Lateral MSD (µm²)", ylim=(0, max(lateral) * 1.13))
            trail, = ax.plot([], [], color=GOLD, lw=2, label="Hopping")
            hop_head, = ax.plot([], [], "o", color=GOLD, markersize=7,
                               markeredgecolor="white", markeredgewidth=1)
        ax.legend(loc="upper left", frameon=False, fontsize=10)

    def update(step):
        clock.set_text(f"t = {time[step]:.2f} s")
        for history, tail, dot, path in tracks:
            history.set_data_3d(*path[:step + 1].T)
            tail.set_data_3d(*path[max(0, step - 32):step + 1].T)
            dot.set_data_3d(*path[step:step + 1].T)
        for guide, path in height_guides:
            x, y, z = path[step]
            guide.set_data_3d([x, x], [y, y], [0, z])
        for trace, dot, path, segments, colors, in_solution in hop_tracks:
            trace.set_segments(segments[:step])
            trace.set_color(colors[:step])
            dot.set_data_3d(*path[step:step + 1].T)
            dot.set_color(GOLD if in_solution[step] else TEAL)
        for marks, locations, indices in event_marks:
            visible = (indices <= step) & (indices >= step - 48)
            marks.set_data_3d(*locations[visible].T)
        trail.set_data(time[:step + 1], lateral[:step + 1])
        hop_head.set_data([time[step]], [lateral[step]])
        for points, head, msd in markers:
            points.set_data(time[:step + 1:20], msd[:step + 1:20])
            head.set_data([time[step]], [msd[step]])

    update(STEPS)
    fig.savefig(output / "bulk_vs_membrane.png", dpi=240)
    fig.savefig(output / "bulk_vs_membrane.svg")
    if animate:
        frames = [*range(0, STEPS + 1, 4), *([STEPS] * 12)]
        animation = FuncAnimation(fig, update, frames=frames, repeat=True)
        animation.save(output / "bulk_vs_membrane.gif", writer=PillowWriter(fps=12),
                       dpi=110)
        animation.save(output / "bulk_vs_membrane_hd.gif", writer=PillowWriter(fps=12),
                       dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "output")
    parser.add_argument("--no-animation", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    time = np.arange(STEPS + 1) * DT
    bulk, xy, slow = simulate()
    surface_steps = np.diff(xy, axis=0)
    np.testing.assert_allclose(simulate_hops(surface_steps[:, :3], off_rate=0)[..., :2],
                               xy[:, :3], atol=1e-12)
    hopping = simulate_hops(surface_steps)
    airborne = hopping[..., 2] > 0
    if np.any(hopping[..., 2] < 0) or not np.any(airborne[:-1] & ~airborne[1:]):
        raise RuntimeError("Expected membrane returns and no membrane penetration")
    comparison = compare_lateral_msd(xy, hopping)
    with (args.out / "lateral_msd.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time_s", *comparison])
        writer.writerows(zip(time, *comparison.values()))
    for key, values in comparison.items():
        print(f"{key}: {values[-1]:.6f} at {time[-1]:.2f} s")
    cases = {
        "bulk": measure(bulk, 3, D, time),
        "bulk_xy": measure(bulk[..., :2], 2, D, time),
        "membrane": measure(xy, 2, D, time),
        "slow": measure(slow, 2, D_SLOW, time),
    }
    np.testing.assert_array_equal(cases["bulk_xy"]["msd"], cases["membrane"]["msd"])
    np.testing.assert_allclose(cases["slow"]["msd"],
                               (D_SLOW / D) * cases["membrane"]["msd"])
    with (args.out / "msd.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        columns = ("msd", "theory", "sem")
        writer.writerow(["time_s", *(f"{key}_{col}_um2" for key in cases for col in columns)])
        writer.writerows(zip(time, *(case[col] for case in cases.values() for col in columns)))
    for key, case in cases.items():
        print(f"{key:10} D_fit={case['estimate']:.5f} µm²/s   "
              f"MSD(T)={case['msd'][-1]:.5f} / {case['theory'][-1]:.5f} µm²   "
              f"endpoint z={case['z']:+.2f}")
    render(args.out, time, bulk, xy, hopping, comparison, cases, not args.no_animation)


if __name__ == "__main__":
    main()
