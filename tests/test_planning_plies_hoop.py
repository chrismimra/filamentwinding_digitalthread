"""Ply mode (notebook 02, P5): a hoop ply after a helical one, joined by a connector.

The plan of two plies on the short open cylinder (the session fixture: r 50, L 150
along +Y, 2 mm planning mesh; mu 1.0), built once: two circuits of the
helical ply at 30 deg (landing free) from y = 70, which end there heading +y; the
connector turns at |lambda| = mu to the hoop angle, tan(alpha) = 2 pi r / w; the
hoop ply runs from the end of its range nearer the helical ply's end (y = 125) to
the other one (y = 145), one tow width along the axis per revolution.

On a cylinder of radius r the connector's turn from 30 deg to the hoop angle runs
(r / mu) (1 / sin 30 - 1 / sin alpha) = 50 mm along the axis and sweeps
(1 / mu) ln(tan(alpha / 2) / tan 15) = 74 deg of body angle; it continues the
helical ply's course for the last 5 mm to the range end (its lead-in).
"""

import numpy as np
import pytest

from digital_thread.planning.plies import CONNECTOR, plan_plies
from digital_thread.planning.viewer import Viewer
from digital_thread.planning.viewer_layers import add_plan
from digital_thread.touch_down import body_angle

R, W = 50.0, 6.35  # mm: the cylinder's radius, the tow width
RANGE = [125.0, 145.0]  # mm along the axis
HOOP = {
    "start": [R, 70.0, 0.0],
    "mu": [1.0, 1.0],
    "plies": [
        {"type": "helical", "alpha": 30, "landing": "free", "circuits": 2},
        {"type": "hoop", "range": RANGE},
    ],
}


@pytest.fixture(scope="module")
def cylinder(short_cylinder):
    return short_cylinder


@pytest.fixture(scope="module")
def plan(cylinder):
    """The helical ply (2 circuits) and the hoop ply, planned once."""
    return plan_plies(cylinder, HOOP)


def test_plan_lays_both_plies_joined_by_a_connector(plan):
    p = plan.path
    assert plan.failure is None, plan.failure
    # 2 circuits, then ceil(20 / 6.35) = 4 revolutions
    assert plan.circuits.tolist() == [2, 4]
    assert plan.circuit_ply.tolist() == [0, 0, 1, 1, 1, 1]
    assert (np.diff(plan.ply) >= 0).all() and set(plan.ply.tolist()) == {0, 1}
    connector = plan.role == CONNECTOR
    # The connector is the first part of ply 2, right after the helical ply.
    first = np.flatnonzero(plan.ply == 1)[0]
    assert connector[first] and plan.circuit[first] == 0
    assert not connector[plan.ply == 0].any()
    run = np.flatnonzero(connector)
    assert (np.diff(run) == 1).all()  # one stretch
    # One continuous path: no step longer than P3's own, the arc length running on.
    steps = np.linalg.norm(np.diff(p.points, axis=0), axis=1)
    assert steps.max() <= 3.01 and (np.diff(p.arc_length) > 0).all()
    assert "connector" in plan.summary() and "hoop" in plan.summary()


def test_connector_turns_within_half_a_revolution_without_slipping(plan, cylinder):
    p = plan.path
    connector = plan.role == CONNECTOR
    swept = body_angle(p.points[connector], cylinder.axis_point, cylinder.axis_dir)
    assert abs(swept[-1] - swept[0]) < 180.0
    assert plan.connector_sweep[1] == pytest.approx(abs(swept[-1] - swept[0]), abs=2)
    assert np.isnan(plan.connector_sweep[0])
    assert not p.slips[connector].any()
    assert np.nanmax(p.ratio[connector]) <= 1.02
    # It turns at the friction limit (as a P4 turnaround) from the course the
    # helical ply ended with (geodesic: about 30 deg) to the hoop angle, the body
    # angle decreasing.
    end = abs(p.alpha[plan.ply == 0][-1])
    assert end == pytest.approx(30.0, abs=2.0)
    assert abs(p.alpha[connector][0]) == pytest.approx(end, abs=0.5)
    assert abs(p.alpha[connector][-1]) == pytest.approx(plan.alpha[1], abs=1.0)
    assert np.nanmax(p.ratio[connector]) > 0.9
    turned = np.diff(body_angle(p.points, cylinder.axis_point, cylinder.axis_dir))
    assert (turned[connector[1:]] <= 1e-6).all()
    assert "FLAGGED" not in plan.summary()


def test_hoop_advances_one_tow_width_per_revolution(plan, cylinder):
    p = plan.path
    hoop = (plan.ply == 1) & (plan.role != CONNECTOR)
    # tan(alpha) = P / w with P the section's perimeter (2 pi r)
    assert plan.alpha[1] == pytest.approx(
        np.degrees(np.arctan(2 * np.pi * R / W)), abs=0.01
    )
    assert np.abs(np.abs(p.alpha[hoop]) - plan.alpha[1]).max() < 0.5
    # From the range end nearer the helical ply's end to the other one, and no further.
    y = p.points[hoop, 1]
    assert y[0] == pytest.approx(RANGE[0], abs=0.5)
    assert y[-1] == pytest.approx(RANGE[1], abs=1e-6)
    assert y.max() <= RANGE[1] + 1e-6
    # The revolutions: each starts one tow width further along the axis (the last
    # one is cut at the range end), within 0.1 mm (measured: 0.065 mm).
    starts = y[np.flatnonzero(np.diff(plan.circuit[hoop])) + 1]
    assert len(starts) == 3
    np.testing.assert_allclose(np.diff(np.append(y[0], starts)), W, atol=0.1)
    # Along the axis by about a tow width per revolution of body angle anywhere:
    # within 0.15 mm (measured 0.10 mm, over the helical ply's turnarounds; on the
    # bare cylinder 0.04 mm, without build-up 0.001 mm).
    angle = -body_angle(p.points[hoop], cylinder.axis_point, cylinder.axis_dir)
    angle -= angle[0]
    assert (np.diff(angle) > 0).all()
    turn = angle[angle <= angle[-1] - 360.0]
    advance = np.interp(turn + 360.0, angle, y) - np.interp(turn, angle, y)
    assert len(turn) > 100
    assert np.abs(advance - W).max() < 0.15
    assert not p.slips[hoop].any()


def test_coverage_per_ply_sums_to_the_tow_count(plan):
    np.testing.assert_array_equal(plan.coverage.sum(axis=0), plan.tow_count)
    assert plan.coverage.shape[0] == 2 and (plan.coverage[1] > 0).any()


def test_plan_in_the_viewer_highlights_the_connector(plan, cylinder):
    v = Viewer(cylinder, off_screen=True)
    add_plan(v, plan)
    assert "plan connectors" in v.layers
    assert v.n_steps == 6
    v.step(2)
    title = v.step_text.GetText(2)
    assert f"Ply 2 hoop {plan.alpha[1]:.1f}°: circuit 1 of 4" in title
    v.step(1)
    assert "Ply 1 helical ±30°: circuit 2 of 2" in v.step_text.GetText(2)
    outline = v.layers["plan connectors"].actors[0]
    outline.mapper.Update()
    assert outline.mapper.dataset.n_lines == 0
    v.step(2)
    outline.mapper.Update()
    assert outline.mapper.dataset.n_lines > 0
    v.plotter.close()


def test_connector_over_half_a_revolution_is_flagged_but_laid(cylinder):
    # A hoop over [20, 40] from y = 20, then a hoop over [55, 65]: the connector
    # takes the second hoop's course at once and runs on it (its lead-in) for the
    # 15 mm along the axis to y = 55, about 2.4 revolutions of body angle.
    winding = {
        "start": [R, 20.0, 0.0],
        "mu": [1.0, 1.0],
        "plies": [
            {"type": "hoop", "range": [20.0, 40.0]},
            {"type": "hoop", "range": [55.0, 65.0]},
        ],
    }
    plan = plan_plies(cylinder, winding)
    assert plan.failure is None, plan.failure
    connector = plan.role == CONNECTOR
    assert connector.any() and (plan.ply[connector] == 1).all()
    assert plan.connector_sweep[1] > 720.0
    assert abs(plan.start_offset[1]) <= 0.5
    assert plan.circuit_ply.tolist() == [0] * 4 + [1] * 2
    assert "FLAGGED: over half a revolution" in plan.summary()
