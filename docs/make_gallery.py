#!/usr/bin/env python3
"""Regenerate the README gallery assets in docs/ (deterministic, seed 2027).

Usage from the repository root after installing the module requirements:

    python3 docs/make_gallery.py                 # everything
    python3 docs/make_gallery.py --only kinetix  # one section at a time

Each section reuses the committed scripts and the committed digitized CSVs,
so the gallery always matches the code and data in the repository. The
images are committed because they are documentation; regenerate them with
this script instead of editing them by hand.
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DOCS = Path(__file__).resolve().parent
SEED = 2027
GIF_WIDTH = 1280


def run_module(script, *args):
    command = [sys.executable, str(ROOT / script), *args]
    print("Running:", " ".join(command[1:]))
    subprocess.run(command, check=True, cwd=ROOT)


def copy_asset(source, name):
    target = DOCS / name
    shutil.copyfile(source, target)
    print(f"  wrote {target.name} ({target.stat().st_size / 1e6:.2f} MB)")


def brownian_gallery():
    with tempfile.TemporaryDirectory() as scratch:
        out = Path(scratch)
        run_module("brownian/simulate.py", "--out", str(out))
        copy_asset(out / "bulk_vs_membrane.png", "brownian_bulk_vs_membrane.png")
        copy_asset(out / "bulk_vs_membrane.gif", "brownian_bulk_vs_membrane.gif")


def fj_gallery():
    with tempfile.TemporaryDirectory() as scratch:
        out = Path(scratch)
        run_module("brownian/fj_story.py", "--out", str(out))
        copy_asset(out / "fj_transport.gif", "fj_transport.gif")
        copy_asset(out / "contact_cdf.png", "fj_first_contact.png")


def on_white(frame):
    base = Image.new("RGBA", frame.size, (255, 255, 255, 255))
    base.alpha_composite(frame)
    return base.convert("RGB")


def kinetix_gallery():
    sys.path.insert(0, str(ROOT / "kinetix-animation"))
    import kinetix_motion as motion

    render_group = motion.group_renderer(motion.simulate(SEED), SEED)

    # Still at model time 3.68 s, matching the transparent group still.
    still = on_white(render_group(round(3.68 * motion.FPS)))
    still.resize((1600, 900), Image.Resampling.LANCZOS).save(DOCS / "kinetix_abc_group.png")
    print(f"  wrote kinetix_abc_group.png "
          f"({(DOCS / 'kinetix_abc_group.png').stat().st_size / 1e6:.2f} MB)")

    frames = [on_white(render_group(frame_index))
              for frame_index in range(0, motion.SECONDS * motion.FPS + 1, 2)]
    frames = [frame.resize((GIF_WIDTH, round(GIF_WIDTH * frame.height / frame.width)),
                           Image.Resampling.LANCZOS) for frame in frames]

    # One global palette sampled across the animation avoids palette flicker.
    sample = Image.new("RGB", (320, 180 * 8))
    for n, frame in enumerate(frames[::14]):
        sample.paste(frame.resize((320, 178)), (0, 180 * n))
    palette = sample.quantize(colors=256)
    quantized = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    quantized.extend([quantized[-1]] * 12)
    quantized[0].save(DOCS / "kinetix_abc_group.gif", save_all=True,
                      append_images=quantized[1:], duration=[80] * (len(quantized) - 1) + [1200],
                      loop=0, optimize=False)
    print(f"  wrote kinetix_abc_group.gif ({len(quantized)} frames, "
          f"{(DOCS / 'kinetix_abc_group.gif').stat().st_size / 1e6:.2f} MB)")

    # The white-background single-enzyme slide figure at model time 5.8 s.
    model = motion.simulate(SEED)
    density_top = max(2, int(np.ceil(model[6].max())))
    base = motion.static_frame(model, density_top)
    image = motion.render(base, model, round(5.8 * motion.FPS) * motion.STEPS_PER_FRAME, density_top)
    image.save(DOCS / "kinetix_motion_panels.png")
    print(f"  wrote kinetix_motion_panels.png "
          f"({(DOCS / 'kinetix_motion_panels.png').stat().st_size / 1e6:.2f} MB)")


def kinetics_gallery():
    source = ROOT / "kinetix-kinetics"
    membrane = np.genfromtxt(source / "bai_fig2A_passive_2d_digitized.csv", delimiter=",", names=True)
    bulk = np.genfromtxt(source / "bai_fig2C_bulk_3d_digitized.csv", delimiter=",", names=True)
    scenarios = np.genfromtxt(source / "c_conditional_scenarios.csv", delimiter=",", names=True)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2))
    fig.subplots_adjust(left=.09, right=.96, top=.80, bottom=.22, wspace=.34)

    b_starts = membrane["interval_start_s"][:24]
    b_edges = np.r_[b_starts, 120]
    left.stairs(membrane["approx_substrates_per_enzyme_s"][:24], b_edges, baseline=None,
                color="#167d70", linewidth=2, label="B  Passive 2D membrane (Fig. 2A)")
    left.hlines(bulk["approx_substrates_per_enzyme_s"][0], 0, 120, color="#4d5a68",
                linewidth=1.8, linestyle=(0, (5, 3)), label="A  3D bulk, 0–120 s mean (Fig. 2C)")
    left.set(title="Digitized Bai et al. (2025) Fig. 2",
             xlabel="Time after reaction start (s)",
             ylabel="Substrates cleaved per enzyme per s", xlim=(0, 120), ylim=(0, .71))
    left.set_yticks([0, .15, .30, .45, .60])
    left.legend(loc="upper right", frameon=False, fontsize=9)

    c_starts = scenarios["interval_start_s_on_B_reference_clock"]
    c_edges = np.r_[c_starts, 120]
    right.stairs(scenarios["B_relative_reactivity"], c_edges, baseline=None,
                 color="#167d70", linewidth=2, label="B  Passive 2D reference")
    right.stairs(scenarios["C_scenario_productive_delivery"], c_edges, baseline=None,
                 color="#3d5bb3", linewidth=2, linestyle="--", label="C  Productive delivery")
    right.stairs(scenarios["C_scenario_weak_engagement"], c_edges, baseline=None,
                 color="#9a566e", linewidth=1.7, linestyle=":", label="C  Weak engagement")
    right.set(title="Conditional C scenarios", xlabel="B reference time (s)",
              ylabel="Rate relative to B's first 5 s", xlim=(0, 120), ylim=(0, 1.04))
    right.legend(loc="upper right", frameon=False, fontsize=9)

    for ax in (left, right):
        ax.set_xticks([0, 30, 60, 90, 120])
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dfe7e9", linewidth=.7)
        ax.title.set_weight("bold")
        ax.title.set_ha("left")
        ax.title.set_position((0, 1.0))
        for spine in ("bottom", "left"):
            ax.spines[spine].set_color("#b3bec4")
    fig.text(.09, .055, "Rendered from the committed digitized CSVs. The C curves are "
             "illustrative scenarios, not data.", fontsize=8.5, color="#54646e")
    fig.savefig(DOCS / "kinetix_turnover_overview.png", dpi=200, facecolor="white")
    plt.close(fig)
    print(f"  wrote kinetix_turnover_overview.png "
          f"({(DOCS / 'kinetix_turnover_overview.png').stat().st_size / 1e6:.2f} MB)")


SECTIONS = {
    "brownian": brownian_gallery,
    "fj": fj_gallery,
    "kinetix": kinetix_gallery,
    "kinetics": kinetics_gallery,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=(*SECTIONS, "all"), default="all",
                        help="Regenerate one section (default: all).")
    args = parser.parse_args()
    for name, section in SECTIONS.items():
        if args.only in (name, "all"):
            print(f"[{name}]")
            section()
    print("Gallery assets are up to date in", DOCS)


if __name__ == "__main__":
    main()
