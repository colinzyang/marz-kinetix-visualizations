"""Illustrative first-passage comparison on an unwrapped membrane patch."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DT, T, N, SEED = .01, 4., 20000, 2027
D, SPEED, RADIUS = .20, .80, .18
START = np.array([-1.10, 0.])
TARGET = np.array([1.10, 0.])
INK, BG, MUTED = "#17283c", "#f5f7fb", "#506478"
BLUE, TEAL, GOLD, TARGET_COLOR = "#345ac4", "#087b75", "#af551d", "#952c70"


def first_contact(paths):
    relative = paths[:-1] - TARGET
    delta = np.diff(paths, axis=0)
    a = np.sum(delta**2, axis=2)
    b = np.sum(relative * delta, axis=2)
    c = np.sum(relative**2, axis=2) - RADIUS**2
    disc = b**2 - a*c
    entry = np.divide(-b - np.sqrt(np.maximum(disc, 0)), a,
                      out=np.full_like(a, np.inf), where=a > 0)
    hit = (disc >= 0) & (entry >= 0) & (entry <= 1)
    step = hit.argmax(axis=0)
    columns = np.arange(paths.shape[1])
    fraction = entry[step, columns]
    observed = hit.any(axis=0)
    times = np.where(observed, DT * (step + fraction), np.inf)
    return times, step, fraction


def compare(output):
    steps = round(T / DT)
    time = np.arange(steps + 1) * DT
    rng = np.random.default_rng(SEED)
    noise = rng.normal(0, np.sqrt(2*D*DT), size=(steps, N, 2))
    np.testing.assert_allclose(
        first_contact(np.array([[[-1.10, 0]], [[1.30, 0]]]))[0],
        [DT * (2.2-RADIUS)/2.4],
    )
    paths = np.empty((steps + 1, N, 2))
    paths[0] = START
    arrays, clipped = [], []
    for guided in (False, True):
        if guided:
            noise[..., 0] += SPEED*DT
            noise[..., 1] = 0
        np.cumsum(noise, axis=0, out=paths[1:])
        paths[1:] += START
        times, indices, fractions = first_contact(paths)
        arrays.append(times)
        clipped.append((indices, fractions))
    candidates = np.flatnonzero(np.isfinite(arrays[0]) & np.isfinite(arrays[1]))
    # A paired realization with two observable contacts illustrates both markers.
    pair = 0
    if candidates.size:
        paired_times = arrays[0][candidates]
        pair = candidates[np.argmin(abs(paired_times - np.median(paired_times)))]
    demo = []
    curves = []
    for guided, (times, (indices, fractions)) in enumerate(zip(arrays, clipped)):
        points = paths[:, pair].copy()
        if not guided:
            generator = np.random.default_rng(SEED)
            increments = generator.normal(0, np.sqrt(2*D*DT), size=(steps, N, 2))
            points[1:] = START + increments[:, pair].cumsum(axis=0)
        j, f = indices[pair], fractions[pair]
        raw = points.copy()
        if np.isfinite(times[pair]):
            points[j+1:] = points[j] + f*(points[j+1]-points[j])
        demo.append((points, times[pair], raw))
        curves.append(np.searchsorted(np.sort(times), time, side="right") / N)
    with (output / "contact_cdf.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time_s", "pure_2d_fraction", "guided_fraction"])
        writer.writerows(zip(time, *curves))
    with (output / "first_contact_trials.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["pair_id", "pure_2d_first_contact_s", "guided_first_contact_s"])
        for i, (pure, guided) in enumerate(zip(*arrays), start=1):
            writer.writerow([i, pure if np.isfinite(pure) else "",
                             guided if np.isfinite(guided) else ""])
    fig, ax = plt.subplots(figsize=(7.5, 4.6), facecolor=BG)
    fig.subplots_adjust(left=.13, right=.95, bottom=.20, top=.77)
    fig.text(.13, .93, "KINETIX  /  FIRST CONTACT", color=TEAL,
             fontsize=9, weight="bold")
    fig.text(.13, .835, "First contact on the membrane", color=INK,
             fontsize=20, weight="bold")
    for cdf, color, label in zip(curves, (TEAL, GOLD), ("Pure 2D", "Track guided")):
        ax.plot(time, cdf, color=color, lw=2.2, label=f"{label} · {cdf[-1]:.1%} by {T:g} s")
    ax.set(xlabel="Elapsed model time (s)", ylabel="Fraction with first contact",
           xlim=(0, T), ylim=(0, 1))
    ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.2)
    ax.legend(loc="upper left", frameon=False)
    fig.text(.13, .045, f"Illustrative parameters  ·  {N:,} trajectories per condition",
             color=MUTED, fontsize=9)
    fig.savefig(output / "contact_cdf.png", dpi=220)
    plt.close(fig)
    for times, curve in zip(arrays, curves):
        median = np.sort(times)[N//2-1]
        print(f"{np.isfinite(times).sum()}/{N}, {curve[-1]:.6f}, median={median}")
    return demo, time, curves
