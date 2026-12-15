"""Self-checks for the first-contact geometry and population CDFs."""

import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "brownian"))

import numpy as np

from fj_contact import DT, RADIUS, T, compare, first_contact


def test_straight_line_first_contact_is_exact():
    """One straight step toward the target must cross at the analytic fraction."""
    path = np.array([[[-1.10, 0.0]], [[1.30, 0.0]]])
    times, _, _ = first_contact(path)
    expected = DT * (2.2 - RADIUS) / 2.4
    assert abs(times[0] - expected) < 1e-12, (times[0], expected)


def test_path_missing_the_target_never_contacts():
    path = np.array([[[-1.10, 5.0]], [[1.30, 5.0]]])
    times, _, _ = first_contact(path)
    assert np.isinf(times[0])


def test_population_cdfs_are_ordered_and_bounded():
    with tempfile.TemporaryDirectory() as scratch:
        _, time, curves = compare(Path(scratch))
    for curve in curves:
        assert curve[0] == 0.0
        assert np.all(np.diff(curve) >= 0.0)
        assert np.all((curve >= 0.0) & (curve <= 1.0))
    # At this seed, track guidance contacts the target more often within T.
    assert curves[1][-1] > curves[0][-1], (curves[0][-1], curves[1][-1])
