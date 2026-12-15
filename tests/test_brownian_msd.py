"""Statistical self-checks for the Brownian-motion and hopping model."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "brownian"))

import numpy as np

import simulate


def test_free_diffusion_matches_analytic_msd():
    """Each ensemble must meet the chi-square tolerance enforced by measure()."""
    time = np.arange(simulate.STEPS + 1) * simulate.DT
    bulk, xy, slow = simulate.simulate()
    for path, dimensions, coefficient in (
        (bulk, 3, simulate.D),
        (bulk[..., :2], 2, simulate.D),
        (xy, 2, simulate.D),
        (slow, 2, simulate.D_SLOW),
    ):
        case = simulate.measure(path, dimensions, coefficient, time)
        assert abs(case["z"]) <= 4.0, (dimensions, coefficient, case["z"])
        assert abs(case["estimate"] / coefficient - 1) <= 0.03, (dimensions, coefficient)


def test_projection_identity_and_diffusion_scaling():
    """Shared x-y increments: the 3D projection equals the 2D ensemble exactly."""
    time = np.arange(simulate.STEPS + 1) * simulate.DT
    bulk, xy, slow = simulate.simulate()
    bulk_xy = simulate.measure(bulk[..., :2], 2, simulate.D, time)
    membrane = simulate.measure(xy, 2, simulate.D, time)
    slow_case = simulate.measure(slow, 2, simulate.D_SLOW, time)
    np.testing.assert_array_equal(bulk_xy["msd"], membrane["msd"])
    np.testing.assert_allclose(slow_case["msd"], (simulate.D_SLOW / simulate.D) * membrane["msd"])


def test_zero_off_rate_recovers_paired_surface_tracks():
    _, xy, _ = simulate.simulate()
    hops = simulate.simulate_hops(np.diff(xy, axis=0)[:, :3], off_rate=0)
    np.testing.assert_allclose(hops[..., :2], xy[:, :3], atol=1e-12)


def test_hopping_stays_above_the_membrane_and_returns():
    _, xy, _ = simulate.simulate()
    hops = simulate.simulate_hops(np.diff(xy, axis=0))
    airborne = hops[..., 2] > 0
    assert np.all(hops[..., 2] >= 0)
    assert np.any(airborne[:-1] & ~airborne[1:]), "expected at least one membrane return"
