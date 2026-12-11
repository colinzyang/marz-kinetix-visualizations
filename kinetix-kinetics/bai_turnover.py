#!/usr/bin/env python3
"""Digitize Bai et al. Fig. 2 and plot conditional KINETIX scenarios."""

import argparse
import csv
from io import BytesIO
from pathlib import Path

import fitz
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np
from PIL import Image

FIGURE_PAGE = 3  # Zero-based page in the 12-page journal PDF.


def figure_pixels(pdf):
    with fitz.open(pdf) as document:
        images = document[FIGURE_PAGE].get_images()
        embedded = document.extract_image(max(images, key=lambda x: x[2] * x[3])[0])
    image = Image.open(BytesIO(embedded["image"])).convert("RGB")
    if image.size != (1917, 1533):
        raise ValueError("This calibration requires the 1917 × 1533 Figure 2 raster in the journal PDF.")
    return np.asarray(image, dtype=np.int16)


def membrane_rates(pixels):
    # Fig. 2A bottom. x = 321 px at 0 s, 0.706 px/s from the x-axis ticks.
    # The 0–0.2 and 0.5–0.7 branches are separately calibrated.
    red, green, blue = np.moveaxis(pixels, -1, 0)
    bars = (red - green > 24) & (red - blue > 22) & (red > 75)
    starts = np.arange(0, 570, 5)
    rates = []
    for t in starts:
        left, right = np.rint(321 + .706 * (t + np.array([1, 4]))).astype(int)
        columns = [np.flatnonzero(bars[1109:1433, x]) for x in range(left, right + 1)]
        top = 1109 + np.median([y[0] for y in columns if len(y)])
        rate = .7 - (top - 1109) / 795 if top < 1260 else (1434 - top) / 790
        rates.append(rate)
    return starts, np.asarray(rates)


def bulk_rates():
    # Fig. 2C middle. Approximate centers of plotted blue cleavage markers in
    # original raster coordinates. Axis ticks: 0% y=991.7, 100% y=693.1.
    minutes = np.array([0, 2, 4, 8, 16, 32, 60, 90, 120])
    y = np.array([991.7, 938.1, 903.1, 860.2, 798.2, 731.2, 698.1, 693.1, 693.1])
    fraction = np.clip((991.7 - y) / (991.7 - 693.1), 0, 1)
    times = 60 * minutes
    # Initial [substrate]/[TEV] = 50. Differentiate the cumulative fraction
    # over each observed gel interval, rather than interpolate artificial samples.
    rate = 50 * np.diff(fraction) / np.diff(times)
    return times, fraction, rate


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def productive_delivery(reference):
    return .85 * (.70 * reference + .30)


def generate_individual(pdf, output, panel=None):
    output.mkdir(parents=True, exist_ok=True)
    starts, membrane = membrane_rates(figure_pixels(pdf))
    bulk_time, _, bulk = bulk_rates()
    early = starts < 120
    edges = np.r_[starts[early], 120]
    normalized_b = membrane[early] / membrane[0]
    measured_time = "Time since reaction start (s)"
    plots = (
        ("A", "A_bulk", bulk_time[:2], bulk[:1] / membrane[0], "#4d5a68", "-",
         "A · 3D bulk (Fig. 2C, 0–120 s mean)", measured_time),
        ("B", "B_passive_membrane", edges, normalized_b, "#247d61", "-",
         "B · 2D membrane (digitized)", measured_time),
        ("C", "C_directed_transport", edges, productive_delivery(normalized_b), "#126e9b", "--",
         "C · Directed delivery (scenario)", "Reference time from B (s)"),
    )
    axis_color = "#475760"
    slide_width_in = 11 / 2.54
    arrow = dict(arrowstyle="-|>", linewidth=1.55, color=axis_color,
                 mutation_scale=9, shrinkA=0, shrinkB=0)
    for letter, name, bins, values, color, style, legend, xlabel in plots:
        if panel and panel != letter:
            continue
        fig = plt.figure(figsize=(slide_width_in, slide_width_in * 9 / 16))
        ax = fig.add_axes([.245, .24, .719, .57])
        ax.set(xlim=(0, 125), ylim=(0, 1.10))
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xticks(np.arange(0, 121, 30))
        ax.set_yticks(np.arange(5) * .25)
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.tick_params(direction="out", length=3.5, width=1.35, colors=axis_color,
                       labelsize=11.5, pad=3)
        ax.set_xlabel(xlabel, fontsize=12.5, color=axis_color, labelpad=5)
        ax.set_ylabel("Relative turnover (–)\nB at 0–5 s = 1",
                      fontsize=12.5, color=axis_color, labelpad=5)
        ax.annotate("", xy=(124, 0), xytext=(0, 0), arrowprops=arrow)
        ax.annotate("", xy=(0, 1.075), xytext=(0, 0), arrowprops=arrow)
        ax.stairs(values, bins, baseline=None, color=color, linewidth=3, linestyle=style,
                  label=legend, zorder=4)
        ax.legend(loc="upper left", bbox_to_anchor=(-.025, 1.275), frameon=False,
                  fontsize=11.5, handlelength=1.7, handletextpad=.55,
                  borderaxespad=0, labelcolor="#19242b")
        fig.savefig(output / f"kinetix_{name}_curve.png", dpi=2560 / slide_width_in, transparent=True)
        plt.close(fig)


def generate(pdf, output):
    output.mkdir(parents=True, exist_ok=True)
    b_time, b = membrane_rates(figure_pixels(pdf))
    a_time, a_fraction, a = bulk_rates()
    write_csv(output / "bai_fig2A_passive_2d_digitized.csv",
              ("interval_start_s", "interval_end_s", "approx_substrates_per_enzyme_s"),
              zip(b_time, b_time + 5, np.round(b, 4)))
    write_csv(output / "bai_fig2C_bulk_3d_digitized.csv",
              ("interval_start_s", "interval_end_s", "approx_fraction_cleaved_at_end",
               "approx_substrates_per_enzyme_s"),
              zip(a_time[:-1], a_time[1:], np.round(a_fraction[1:], 4), np.round(a, 5)))

    # Conditional scenarios relative to B's first sampled window.
    # rho recovers a fraction of B's rate loss. q is a relative productivity factor.
    early = b_time < 120
    time = b_time[early]
    observed = b[early] / b[0]
    favorable = productive_delivery(observed)
    weak = .20 * (.90 * observed + .10)
    write_csv(output / "c_conditional_scenarios.csv",
              ("interval_start_s_on_B_reference_clock", "interval_end_s_on_B_reference_clock",
               "B_relative_reactivity", "C_scenario_productive_delivery", "C_scenario_weak_engagement"),
              zip(time, time + 5, np.round(observed, 4), np.round(favorable, 4), np.round(weak, 4)))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#233541", "xtick.color": "#435560",
                         "ytick.color": "#435560", "text.color": "#182b37"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.1))
    fig.subplots_adjust(left=.095, right=.96, top=.79, bottom=.24, wspace=.37)
    fig.text(.095, .93, "Membrane reactivity depends on substrate replenishment", fontsize=20, weight="bold")
    fig.text(.095, .867, "Bai et al. TEV cleavage data and conditional scenarios for KINETIX", color="#54646e")
    c_a, c_b, c_c = "#4d5a68", "#167d70", "#3d5bb3"

    edges = np.r_[time, 120]
    left.stairs(b[early], edges, baseline=None, color=c_b, linewidth=2, label="B  Passive 2D membrane")
    left.hlines(a[0], 0, 120, color=c_a, linewidth=1.8, linestyle=(0, (5, 3)),
                label="A  3D bulk, one 120 s bin")
    left.set(title="A/B  ·  Digitized Fig. 2", xlabel="Time after reaction start (s)",
             ylabel="Substrates cleaved per enzyme per s", xlim=(0, 120), ylim=(0, .71))
    left.set_yticks([0, .15, .30, .45, .60])
    left.legend(loc="upper right", frameon=False, fontsize=9)

    right.stairs(observed, edges, baseline=None, color=c_b, linewidth=2, label="B  Passive 2D reference")
    right.stairs(favorable, edges, baseline=None, color=c_c, linewidth=2, linestyle="--",
                 label="C  Productive delivery")
    right.stairs(weak, edges, baseline=None, color="#9a566e", linewidth=1.7, linestyle=":",
                 label="C  Weak engagement")
    right.set(title="C  ·  Conditional scenarios", xlabel="B reference time (s)",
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

    fig.text(.095, .095,
             "A uses gel cleavage fractions (Fig. 2C). B uses plotted rate bars (Fig. 2A). Both are image-derived estimates.",
             fontsize=8.5, color="#54646e")
    fig.text(.095, .055,
             "C uses assumed recovery and productivity factors on B's reference clock. FJ measurements are needed to calibrate them.",
             fontsize=8.5, color="#54646e")
    fig.savefig(output / "kinetix_turnover_guide.png", dpi=220, facecolor="white")
    fig.savefig(output / "kinetix_turnover_guide.svg", facecolor="white")
    print(f"A 0–120 s ≈ {a[0]:.4f}; B 0–120 s mean ≈ {b[early].mean():.4f}; B first bin ≈ {b[0]:.4f}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path,
                        default=root.parent / "sources" / "Enzymatic Reactions Dictated by the 2D Membrane Environment.pdf")
    parser.add_argument("--out", type=Path, default=root)
    parser.add_argument("--individual", action="store_true", help="Export separate transparent plots.")
    parser.add_argument("--panel", choices=("A", "B", "C"), help="Select one individual plot.")
    args = parser.parse_args()
    if args.panel and not args.individual:
        parser.error("--panel requires --individual")
    if args.individual:
        generate_individual(args.pdf, args.out, args.panel)
    else:
        generate(args.pdf, args.out)
