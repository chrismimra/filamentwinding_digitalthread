"""Ply mode (notebook 02, P5), landing "extend": the circuits of a helical ply land
edge to edge.

The plan of the full ply (43 circuits at 30 deg) on the short open cylinder (the
session fixture: r 50, L 150 along +Y, 2 mm planning mesh; mu 1.0), built once: the second turnaround of each circuit holds alpha = 90 deg for the extension
that lands the next circuit at the next free multiple of b = w / cos(alpha) on the
start cross-section (secant iteration). On a cylinder the extension moves the
landing along by about its length.

The ply is planned with angle priority and with geodesic priority (the default).
With geodesic priority alpha drifts on the built-up surface (30 to 25.3 deg over
the 43 circuits), so the turnarounds grow longer, but every circuit lands (P5
Specs, Testing decisions, ticket 3).
"""

import json

import numpy as np
import pytest

from digital_thread.planning.plies import EXTENSION, LEG, TURNAROUND, plan_plies
from digital_thread.planning.viewer import Viewer
from digital_thread.planning.viewer_layers import add_plan

EXTEND = {
    "start": [50.0, 70.0, 0.0],
    "mu": [1.0, 1.0],
    "plies": [
        {"type": "helical", "alpha": 30, "landing": "extend", "priority": "angle"}
    ],
}
GEODESIC = json.loads(json.dumps(EXTEND))
GEODESIC["plies"][0]["priority"] = "geodesic"
N = 43  # ceil(2 pi r cos(30) / 6.35)


@pytest.fixture(scope="module")
def cylinder(short_cylinder):
    return short_cylinder


@pytest.fixture(scope="module")
def extended(cylinder):
    """The helical ply at 30 deg with landing extend, planned once."""
    return plan_plies(cylinder, EXTEND)


@pytest.fixture(scope="module")
def extended_geodesic(cylinder):
    """The same ply with geodesic priority, planned once."""
    return plan_plies(cylinder, GEODESIC)


@pytest.mark.parametrize("ply", ["extended", "extended_geodesic"])
def test_landings_are_the_multiples_of_the_band_width_each_once(ply, request):
    plan = request.getfixturevalue(ply)
    assert plan.failure is None, plan.failure
    assert plan.circuits.tolist() == [N] and len(plan.circuit_ply) == N
    b, perimeter = plan.band[0], plan.perimeter[0]
    assert b == pytest.approx(7.33, abs=0.005)
    # Each landing within 0.5 mm of its multiple k b (around the section).
    k = np.rint(plan.landing / b) % N
    miss = (plan.landing - k * b + perimeter / 2) % perimeter - perimeter / 2
    assert np.abs(miss).max() <= 0.5
    assert sorted(k.astype(int).tolist()) == list(range(N))
    # The last circuit closes the ply at its first start.
    assert k[-1] == 0
    assert np.isnan(plan.landing_miss).all()
    assert np.isnan(plan.landing_miss).all() and plan.unwound.tolist() == [0]
    assert f"landing none flagged, all {N} positions wound" in plan.summary()
    assert not plan.path.slips.any() and not (plan.path.shortfall > 0).any()


def test_second_turnaround_of_each_circuit_is_extended(extended):
    plan, p = extended, extended.path
    extension = plan.role == EXTENSION
    assert set(plan.role.tolist()) == {LEG, TURNAROUND, EXTENSION}
    # In turnarounds only, one stretch per circuit, at the near end (y < 70).
    assert p.in_turnaround[extension].all()
    np.testing.assert_array_equal(extension, p.in_extension)
    starts = np.flatnonzero(np.diff(extension.astype(int)) == 1) + 1
    assert len(starts) == N
    assert (plan.circuit[starts] == np.arange(N)).all()
    assert (p.points[extension, 1] < 70).all()
    # Held at 90 deg (on a cylinder the hoop is a geodesic).
    assert np.abs(np.abs(p.alpha[extension]) - 90).max() < 2.0
    # The extension lengths: about b plus the free landing's shortfall.
    assert (plan.extension > 0).all() and (plan.extension < 2 * plan.band[0]).all()
    assert (plan.landing_steps >= 1).all() and (plan.landing_steps <= 10).all()
    assert not p.slips.any()


def test_plan_in_the_viewer_highlights_the_extensions(extended, cylinder):
    v = Viewer(cylinder, off_screen=True)
    add_plan(v, extended)
    assert "plan extensions" in v.layers
    v.step(0)
    outline = v.layers["plan extensions"].actors[0]
    outline.mapper.Update()
    one = outline.mapper.dataset.n_lines
    v.step(N - 1)
    outline.mapper.Update()
    assert 0 < one < outline.mapper.dataset.n_lines
    v.plotter.close()
