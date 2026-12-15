"""Self-checks for the KINETIX A/B/C motion model."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kinetix-animation"))

import numpy as np

import kinetix_motion as motion


def test_reflection_is_identity_inside_and_bounded_outside():
    rng = np.random.default_rng(11)
    values = rng.uniform(-3.0, 3.0, 5000)
    bounds = 1.35
    result = motion.reflected(values, bounds)
    assert np.all(np.abs(result) <= bounds)
    inside = np.abs(values) <= bounds
    np.testing.assert_allclose(result[inside], values[inside])


def test_surface_maps_onto_the_cylinder():
    axial = np.linspace(-1.0, 1.0, 9)
    azimuth = np.linspace(0.0, 2 * np.pi, 9)
    points = motion.surface(axial, azimuth)
    np.testing.assert_allclose(points[:, 0], axial)
    np.testing.assert_allclose(np.linalg.norm(points[:, 1:], axis=-1), motion.BODY_RADIUS)


def test_diffusing_positions_respect_reflecting_bounds():
    rng = np.random.default_rng(5)
    bounds = np.array([1.0, 1.0, 1.0])
    points = motion.diffusing_positions(np.full((4, 3), 0.9), bounds, .19, 60, rng)
    assert points.shape == (60, 4, 3)
    assert np.all(np.abs(points) <= bounds + 1e-12)


def test_documented_model_event_counts_at_seed_2027():
    """The event counts quoted in kinetix-animation/README.md must reproduce.

    The README states 6/18/7 catalytic events in the first two model-time
    units, 3/2/12 in the last two, and totals of 18/31/32 over the eight
    model-time units of the --models export.
    """
    data = motion.matched_panels_data(motion.simulate(2027), 2027, model_only=True)
    time = np.arange(data.steps) * motion.DT
    catalysis = data.catalysis
    early = [int(catalysis[i][time < 2.0].sum()) for i in range(3)]
    late = [int(catalysis[i][time >= 6.0].sum()) for i in range(3)]
    totals = [int(catalysis[i].sum()) for i in range(3)]
    assert early == [6, 18, 7], early
    assert late == [3, 2, 12], late
    assert totals == [18, 31, 32], totals
