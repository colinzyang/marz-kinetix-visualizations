"""Self-checks for the Fig. 2 digitization and conditional scenarios."""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kinetix-kinetics"))

import numpy as np

import bai_turnover as kinetics

MODULE_DIR = Path(kinetics.__file__).resolve().parent


def test_scenario_equations():
    reference = np.array([1.0, 0.65, 0.3, 0.05, 0.0])
    np.testing.assert_allclose(kinetics.productive_delivery(reference),
                               .85 * (.70 * reference + .30))
    np.testing.assert_allclose(kinetics.weak_engagement(reference),
                               .20 * (.90 * reference + .10))


def test_bulk_rates_follow_the_gel_fractions():
    times, fraction, rate = kinetics.bulk_rates()
    assert times[0] == 0.0 and times[-1] == 7200.0
    assert fraction[0] == 0.0 and fraction[-1] == 1.0
    assert np.all(np.diff(fraction) >= 0.0)
    np.testing.assert_allclose(rate, 50.0 * np.diff(fraction) / np.diff(times))


def test_membrane_rates_read_synthetic_figure():
    """Bars of known pixel height must digitize back to the calibrated rates."""
    height, width = 1533, 1917
    pixels = np.full((height, width, 3), 255, dtype=np.int16)
    starts = np.arange(0, 570, 5)
    # Upper axis branch (0.5-0.7) for the first bins, lower branch (0-0.2) after.
    tops = 1276 + (np.arange(len(starts)) * 7) % 130
    tops[:6] = [1109, 1145, 1189, 1225, 1259, 1260]
    tops[6] = 1276
    for t, top in zip(starts, tops):
        left = int(np.rint(321 + .706 * (t + 1)))
        right = int(np.rint(321 + .706 * (t + 4)))
        pixels[top:1433, left:right + 1] = (255, 0, 0)
    digitized_starts, rates = kinetics.membrane_rates(pixels)
    np.testing.assert_array_equal(digitized_starts, starts)
    expected = np.where(tops < 1260, .7 - (tops - 1109) / 795, (1434 - tops) / 790)
    np.testing.assert_allclose(rates, expected, atol=1e-12)
    # Hand-checked calibration anchors, including the axis-break boundary.
    assert abs(rates[0] - 0.7) < 1e-12
    assert abs(rates[5] - (1434 - 1260) / 790) < 1e-12
    assert abs(rates[6] - 0.2) < 1e-12


def test_committed_digitized_csvs_are_internally_consistent():
    problems = kinetics.check_reference_csvs(MODULE_DIR)
    assert problems == [], problems
