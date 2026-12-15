"""Draw a schematic of three transport modes in one F. johnsoniae cell."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyBboxPatch
import numpy as np

from fj_contact import (
    BG, BLUE, D, DT, GOLD, INK, MUTED, N, RADIUS, START, T, TEAL,
    TARGET as TARGET_POSITION, TARGET_COLOR as TARGET, compare,
)



def project(x, y, z):
    x, y, z = np.broadcast_arrays(x, y, z)
    return np.array((x + .42 * y, z + .32 * y))


def line(ax, xyz, color, **style):
    ax.plot(*project(*xyz), color=color, **style)


def cell(ax):
    # Approximate proportions from the cell schematic of Liu et al. (2026),
    # Sci. Adv. 12, eaef5514, Fig. 3A (the GldJKN belt study).
    half_length, cap_center = 9.5, 8.5
    angle = np.linspace(0, 2 * np.pi, 180)
    x = np.linspace(-half_length, half_length, 360)
    r = np.sqrt(np.maximum(0, 1 - np.maximum(abs(x) - cap_center, 0)**2))
    outline = np.sqrt(1 + .32**2) * r
    ax.fill_between(x, -outline, outline, color="#e1ebf5", zorder=0)
    for theta in np.linspace(0, 2 * np.pi, 16, endpoint=False):
        line(ax, (x, r*np.cos(theta), r*np.sin(theta)), "#568ba1",
             lw=.62, alpha=.38)
    for station in np.linspace(-half_length + .15, half_length - .15, 32):
        radius = np.sqrt(1 - max(abs(station) - cap_center, 0)**2)
        line(ax, (station, radius*np.cos(angle), radius*np.sin(angle)),
             "#568ba1", lw=.62, alpha=.38)
    phase = np.linspace(0, 4 * np.pi, 461)
    hx = np.linspace(-cap_center, cap_center, phase.size)
    helix = project(hx, .95*np.cos(phase), .95*np.sin(phase))
    ax.plot(helix[0], np.where(np.cos(phase) >= 0, helix[1], np.nan),
            color=GOLD, lw=2.1, alpha=.78, ls=(0, (4, 2)))
    ax.plot(helix[0], np.where(np.cos(phase) < 0, helix[1], np.nan),
            color=GOLD, lw=2.7)
    # Equal-phase points delimit complete turns along the cell axis.
    for i in (0, 230, 460):
        ax.plot(*helix[:, i], marker="o", mfc=BG, mec=GOLD, ms=3.8, mew=1.2)
    phase_x = helix[0, [0, 230, 460]]
    for turn, (left, right) in enumerate(zip(phase_x[:-1], phase_x[1:]), start=1):
        ax.plot([left, right], [1.17, 1.17], color=GOLD, lw=.75)
        ax.text((left+right)/2, 1.25, f"Turn {turn}", color=GOLD,
                fontsize=8, ha="center", va="bottom")
    return project(hx[-75], .95*np.cos(phase[-75]), .95*np.sin(phase[-75]))


def access_panel(ax, mode, color, demo):
    depth = 1.10
    q = np.linspace(-1.55, 1.55, 7)
    if mode == 0:
        for z in (-.68, 1.25):
            line(ax, ([-1.55,1.55,1.55,-1.55,-1.55],
                      [-depth,-depth,depth,depth,-depth], z), color, alpha=.37)
        for x in (-1.55, 1.55):
            for y in (-depth, depth):
                line(ax, (x, y, [-.68, 1.25]), color, alpha=.37)
        line(ax, (q, np.zeros_like(q), 0), TEAL, ls="--", lw=.7, alpha=.55)
    else:
        for x in q:
            line(ax, (x, [-depth, depth], 0), TEAL, alpha=.25, lw=.8)
        for y in np.linspace(-depth, depth, 6):
            line(ax, (q, y, 0), TEAL, alpha=.25, lw=.8)
    start = np.r_[START, 0.]
    finish = np.array([1.10, .11, .83 if mode == 0 else 0])
    contact_time = np.inf
    if mode == 0:
        rng = np.random.default_rng(76)
        raw_xy = demo[0][2]
        z = np.r_[0, rng.normal(0, np.sqrt(2*D*DT), len(raw_xy)-1).cumsum()]
        path = project(*raw_xy.T, z)
    else:
        points, contact_time, _ = demo[mode-1]
        start, finish = np.r_[START, 0], np.r_[TARGET_POSITION, 0]
        path = project(*points.T, 0)
        angle = np.linspace(0, 2*np.pi, 90)
        ring = TARGET_POSITION[:, None] + RADIUS*np.array([np.cos(angle), np.sin(angle)])
        ax.plot(*project(*ring, 0), color=TARGET, lw=1.4)
        if mode == 2:
            line(ax, ([-1.55, 1.55], 0, 0), GOLD, lw=1.3, ls="--", alpha=.55)
    ax.plot([.66, 1.66], [1.58, 1.58], color=INK, lw=1.5,
            solid_capstyle="butt")
    ax.text(1.16, 1.64, "1 µm", ha="center", va="bottom", fontsize=8, color=INK)
    flash, = ax.plot([], [], marker="*", linestyle="none", color=TARGET,
                     mec="white", mew=.6, ms=12, zorder=8)
    trace, = ax.plot([], [], color=color, lw=2)
    head, = ax.plot([], [], "o", color=color, mec="white", mew=.8, ms=6.5,
                    zorder=6)
    arrow = ax.annotate("", xy=(0, 0), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="-|>", lw=1.5, color=color),
                        zorder=5) if mode == 2 else None
    ax.plot(*project(*start), 'o', mfc="white", mec=color, ms=5)
    ax.plot(*project(*finish), marker="P", color=TARGET, ms=9)
    ax.set(xlim=(-2.12, 2.12), ylim=(-1.08, 1.86), aspect="equal")
    ax.axis("off")
    return path, trace, head, arrow, flash, contact_time


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": MUTED, "svg.fonttype": "none"})
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "fj-first-contact",
                        help="Output directory for the figure, GIF, and CSVs.")
    args = parser.parse_args()
    output = args.out
    output.mkdir(parents=True, exist_ok=True)
    demo, time, curves = compare(output)
    fig = plt.figure(figsize=(13.5, 8), facecolor=BG)
    fig.text(.06, .94, "KINETIX  /  TRANSPORT GEOMETRY", color=TEAL, weight="bold")
    fig.text(.06, .875, "Cargo transport in F. johnsoniae", fontsize=30, weight="bold")
    fig.text(.06, .83, "Cell schematic and matched model views", fontsize=12, color=MUTED)
    overview = fig.add_axes([.14, .53, .72, .24])
    helix_site = cell(overview)
    overview.set(xlim=(-10, 10), ylim=(-1.3, 1.3), aspect="equal")
    fig.text(.5, .763, "Cell overview ~9.5:1 after Liu et al. 2026, Fig. 3A   ·   "
             "Filament model pitch 436 nm (cf. Fig. 1D; separate scale)",
             ha="center", color=MUTED, fontsize=9)
    overview.axis("off")
    topics = [
        ("3D bulk", "Paired x–y steps with free z diffusion.", BLUE, (-5.2, 0)),
        ("2D membrane", "Same x–y steps, confined to z = 0.", TEAL, (.0, -.88)),
        ("Track-guided transport", "Paired x steps plus drift along the track.", GOLD, helix_site),
    ]
    panels = []
    for i, (title, desc, color, site) in enumerate(topics):
        left = .06 + i*.30
        center = left + .14
        overview.plot(*site, "o", ms=7, mfc="white", mec=color, mew=1.5)
        overview.annotate("", xy=site, xycoords="data", xytext=(center, .475),
                          textcoords=fig.transFigure, annotation_clip=False,
                          arrowprops=dict(arrowstyle="-", color=color, lw=1.2))
        fig.add_artist(FancyBboxPatch((left, .125), .28, .35, transform=fig.transFigure,
                       boxstyle="round,pad=0.008,rounding_size=0.015",
                       fc="white", ec="#d9e4ee", zorder=-1))
        fig.text(left+.014, .435, f"{chr(65 + i)}   {title}", color=color,
                 fontsize=15, weight="bold")
        fig.text(left+.014, .398, desc, color=MUTED, fontsize=10)
        ax = fig.add_axes([left+.016, .15, .248, .235], facecolor="none")
        panels.append(access_panel(ax, i, color, demo))
    status = [fig.text(x, .146, "", fontsize=9, color=color)
              for x, color in ((.374, TEAL), (.674, GOLD))]
    clock = fig.text(.94, .83, "", ha="right", color=MUTED, fontsize=11)
    fig.text(.06, .073, "+  Target    ★  First contact", color=TARGET, fontsize=10, weight="bold")
    fig.text(.38, .073, f"One paired example shown · fractions from {N:,} trials per group.",
             color=MUTED, fontsize=10)
    fig.text(.06, .038, "All zooms share model scale and projection. Parameters are illustrative. The membrane target lies on the track.",
             color=MUTED, fontsize=9)

    def update(frame):
        t = min(frame/60, 1)*T
        clock.set_text(f"Model time  {t:.2f} s")
        for k, (path, trace, head, arrow, flash, contact_time) in enumerate(panels):
            i = int(t/DT + 1e-8)
            hit = t >= contact_time
            if hit:
                i = min(i+1, path.shape[1]-1, int(np.ceil(contact_time/DT)))
            trace.set_data(*path[:, :i+1])
            head.set_data(*path[:, i:i+1])
            flash.set_data(*path[:, i:i+1] if hit else ([], []))
            if arrow is not None:
                arrow.set_visible(i >= 9 and not hit)
                arrow.xy = tuple(path[:, i])
                arrow.set_position(tuple(path[:, max(0, i-9)]))
            if k:
                fraction = curves[k-1][min(int(t/DT + 1e-8), len(time)-1)]
                event = f"  ·  Example hit {contact_time:.2f} s" if hit else ""
                status[k-1].set_text(f"Contacted: {fraction:.1%}{event}")

    update(60)
    for extension in ("png", "svg"):
        fig.savefig(output / f"fj_transport.{extension}", dpi=220)
    movie = FuncAnimation(fig, update, frames=[0]*5 + list(range(61)) + [60]*15)
    movie.save(output / "fj_transport.gif", writer=PillowWriter(fps=12), dpi=112)


if __name__ == "__main__":
    main()
