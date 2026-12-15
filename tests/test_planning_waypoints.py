"""Waypoint mode (notebook 02, P6): the smoothest curve through waypoints.

Tests go from a waypoints CSV through `plan_waypoints` on the cylinder (r 50, 2 mm
mesh) and compare the path with the helix through the waypoints (planning_reference).
One plan per known answer, shared by its tests.
"""

from dataclasses import replace

import numpy as np
import planning_reference as ref
import pytest
import pyvista as pv

from digital_thread.planning import plan_waypoints, waypoints
from digital_thread.planning.viewer import Viewer
from digital_thread.planning.viewer_layers import AUXILIARY_COLOUR, add_waypoints
from digital_thread.touch_down import body_angle

R = 50.0


@pytest.fixture(scope="module")
def cylinder():
    return ref.surface("cylinder", mesh_size=2.0)


def on_cylinder(phi, y):
    """The point at body angle phi (deg) and axial position y (mm) on the cylinder
    (body angle as `body_angle`: counter-clockwise about +Y from +X)."""
    a = np.radians(phi)
    return np.array([R * np.cos(a), y, -R * np.sin(a)])


def write_csv(folder, rows, header="X,Y,Z,turnaround"):
    file = folder / "waypoints.csv"
    lines = [header] + [",".join(f"{v:g}" for v in row) for row in rows]
    file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return file


def helix_points(alpha, heading, arcs, phi0=30.0, y0=100.0):
    """Points on the helix at the winding angle alpha (deg) from (phi0, y0), the body
    angle decreasing, at the arc lengths `arcs` (mm)."""
    a = np.radians(alpha)
    return [
        on_cylinder(phi0 - np.degrees(s * np.sin(a) / R), y0 + heading * s * np.cos(a))
        for s in arcs
    ]


def helix_errors(surface, path, first, last, turns=0.0):
    """The largest deviation of |alpha| from the helix's and the largest distance
    (mm) of the path from the helix from the first to the last waypoint (point
    (3,)) with `turns` extra revolutions."""
    axis = surface.axis_point, surface.axis_dir
    phi = body_angle(path.points, *axis)
    phi_a, phi_b = body_angle(np.array([first, last]), *axis)
    drop = np.mod(phi_a - phi_b, 360.0) + 360.0 * turns  # deg, decreasing
    dy = last[1] - first[1]
    alpha = np.degrees(np.arctan2(np.radians(drop) * R, abs(dy)))
    helix = phi[0] - drop * (path.points[:, 1] - first[1]) / dy
    around = R * np.radians(phi - helix)
    radial = np.hypot(path.points[:, 0], path.points[:, 2]) - R
    return np.abs(np.abs(path.alpha) - alpha).max(), np.hypot(around, radial).max()


@pytest.fixture(scope="module")
def two(cylinder, tmp_path_factory):
    ends = helix_points(45.0, 1, [0.0, 150.0])
    file = write_csv(tmp_path_factory.mktemp("two"), [[*p, 0] for p in ends])
    return ends, plan_waypoints(cylinder, file)


@pytest.fixture(scope="module")
def three(cylinder, tmp_path_factory):
    points = helix_points(30.0, -1, [0.0, 70.0, 160.0], y0=300.0)
    file = write_csv(tmp_path_factory.mktemp("three"), [[*p, 0] for p in points])
    return points, plan_waypoints(cylinder, file)


@pytest.fixture(scope="module")
def wrapped(cylinder, tmp_path_factory):
    ends = helix_points(45.0, 1, [0.0, 150.0])
    rows = [[*ends[0], 0, 1], [*ends[1], 0, 0]]
    folder = tmp_path_factory.mktemp("wrapped")
    return ends, plan_waypoints(
        cylinder, write_csv(folder, rows, "X,Y,Z,turnaround,wraps")
    )


def test_two_waypoints_give_the_helix_through_them(cylinder, two):
    ends, path = two
    alpha_error, distance = helix_errors(cylinder, path, *ends)
    assert alpha_error < 0.1
    assert distance < 0.2
    assert np.abs(np.abs(path.alpha) - 45.0).max() < 0.1
    np.testing.assert_allclose(path.points[[0, -1]], ends, atol=0.01)
    assert path.arc_length[-1] == pytest.approx(150.0, abs=0.2)
    assert path.waypoints.converged


def test_the_body_angle_decreases(cylinder, two, three):
    for _, path in (two, three):
        phi = body_angle(path.points, cylinder.axis_point, cylinder.axis_dir)
        assert (np.diff(phi) < 0).all()


def test_waypoints_on_one_helix_give_that_helix(cylinder, three):
    points, path = three
    alpha_error, distance = helix_errors(cylinder, path, points[0], points[-1])
    assert alpha_error < 0.1
    assert distance < 0.2
    w = path.waypoints
    np.testing.assert_allclose(path.points[w.samples], points, atol=0.01)
    np.testing.assert_allclose(w.points, points, atol=0.01)
    assert w.samples[0] == 0 and w.samples[-1] == len(path.points) - 1


def test_one_extra_wrap_gives_one_more_revolution(cylinder, two, wrapped):
    ends, path = wrapped
    alpha_error, distance = helix_errors(cylinder, path, *ends, turns=1)
    assert alpha_error < 0.1
    assert distance < 0.2
    phi = body_angle(path.points, cylinder.axis_point, cylinder.axis_dir)
    plain = body_angle(two[1].points, cylinder.axis_point, cylinder.axis_dir)
    assert (phi[0] - phi[-1]) - (plain[0] - plain[-1]) == pytest.approx(360.0, abs=0.1)
    np.testing.assert_array_equal(path.waypoints.wraps, [1])


def test_summary_lists_the_waypoints(two):
    text = two[1].summary()
    assert "2 waypoints (0 turnaround), 0 auxiliary" in text
    assert "iterations" in text
    assert "segments grew by up to 0.0 %" in text


def test_csv_errors_name_the_row_or_column(cylinder, tmp_path):
    a, b = helix_points(45.0, 1, [0.0, 100.0])
    off = a * (R + 6.0) / R  # 6 mm off the surface
    cases = [
        ([[*a, 0], [*off, 0]], "X,Y,Z,turnaround", "row 3.*6.00 mm"),
        ([[*a, 0]], "X,Y,Z,turnaround", "at least two waypoints"),
        ([[*a], [*b]], "X,Y,Z", "column 'turnaround'"),
        ([[*a, 2], [*b, 0]], "X,Y,Z,turnaround", "row 2.*turnaround"),
        ([[*a, 0, -1], [*b, 0, 0]], "X,Y,Z,turnaround,wraps", "row 2.*wraps"),
    ]
    for rows, header, message in cases:
        with pytest.raises(ValueError, match=message):
            plan_waypoints(cylinder, write_csv(tmp_path, rows, header))
    file = write_csv(tmp_path, [[*a, 0], [*b, 0]])
    file.write_text(file.read_text().replace(f"{b[1]:g}", "y"), encoding="utf-8")
    with pytest.raises(ValueError, match="row 3.*'Y'"):
        plan_waypoints(cylinder, file)
    centroids = cylinder.vertices[cylinder.faces].mean(axis=1)
    fenced = replace(cylinder, nonwind=centroids[:, 1] > 180.0)
    with pytest.raises(ValueError, match="row 3.*non-wind area"):
        plan_waypoints(
            fenced, write_csv(tmp_path, [[*a, 0], [*on_cylinder(0, 190), 0]])
        )


# The turn of a turnaround waypoint at mu 1.0: at 0.2 it would be 2 r / mu = 500 mm
# long (alpha 45 to 135 deg of course at kappa_g = mu sin^2(alpha) / r), more than the
# test cylinder gives (as P5's tests). On the cylinder it ends at the station where
# it started, 2 r / mu = 100 mm on, the body angle lower by 2 ln(cot 22.5 deg) / mu.
MU = 1.0
TURN = 2 * R / MU
TURN_DROP = np.degrees(2 * np.log(1 / np.tan(np.radians(22.5))) / MU)


@pytest.fixture(scope="module")
def there_and_back(cylinder, tmp_path_factory):
    """Up the helix at 45 deg to a turnaround waypoint, the turn, and back to the
    last waypoint, 5 mm round from the mirrored helix (so that the curve after the
    turn is no geodesic and has to bend to join it without a kink)."""
    a, b = helix_points(45.0, 1, [0.0, 120.0])
    phi_b = 30.0 - np.degrees(120.0 * np.sin(np.radians(45.0)) / R)
    phi_c = phi_b - TURN_DROP - np.degrees(120.0 * np.sin(np.radians(45.0)) / R)
    c = on_cylinder(
        phi_c + np.degrees(5.0 / R), b[1] - 120.0 * np.cos(np.radians(45.0))
    )
    rows = [[*a, 0], [*b, 1], [*c, 0]]
    file = write_csv(tmp_path_factory.mktemp("back"), rows)
    return [a, b, c], plan_waypoints(cylinder, file, {"mu": [MU, MU]})


def test_turnaround_waypoint_turns_there_and_comes_back(cylinder, there_and_back):
    points, path = there_and_back
    w = path.waypoints
    np.testing.assert_allclose(w.points, points, atol=0.01)
    np.testing.assert_allclose(path.points[w.samples], points, atol=0.01)
    assert w.samples[0] == 0 and w.samples[-1] == len(path.points) - 1
    np.testing.assert_array_equal(w.turnaround, [False, True, False])
    # The P4 turn starts at the turnaround waypoint and is 2 r / mu long.
    assert len(path.turnarounds) == 1
    start, end = path.turnarounds[0]
    assert start == w.samples[1]
    np.testing.assert_array_equal(
        np.flatnonzero(path.in_turnaround), np.r_[start : end + 1]
    )
    assert path.arc_length[end] - path.arc_length[start] == pytest.approx(
        TURN, rel=0.02
    )
    # Out on the helix at 45 deg, the turn ends on the mirrored course (alpha 45
    # deg, heading reversed), the body angle decreasing throughout.
    assert np.abs(np.abs(path.alpha[: start - 2]) - 45.0).max() < 0.2
    assert abs(path.alpha[end] + path.alpha[start]) < 0.2
    phi = body_angle(path.points, cylinder.axis_point, cylinder.axis_dir)
    assert (np.diff(phi) < 0).all()
    assert "3 waypoints (1 turnaround)" in path.summary()


def test_no_kink_at_the_turns_end(there_and_back):
    # Without the G1 condition (the start direction free) the kink is 1.9 deg.
    path = there_and_back[1]
    end = path.turnarounds[0, 1]
    after = path.alpha[end + 1 : end + 3]  # the curve after, extrapolated back
    kink = abs(path.alpha[end] - (2 * after[0] - after[1]))
    assert kink < 0.1


def test_turnaround_on_the_first_or_last_waypoint_is_refused(cylinder, tmp_path):
    a, b = helix_points(45.0, 1, [0.0, 100.0])
    for rows, row in (([[*a, 1], [*b, 0]], 2), ([[*a, 0], [*b, 1]], 3)):
        with pytest.raises(ValueError, match=f"row {row}.*turnaround"):
            plan_waypoints(cylinder, write_csv(tmp_path, rows))


# A non-wind circle on the mantle. P1's non-wind area (within r_nonwind of the axis,
# outside an axial range) cannot make one, so the test sets its own: the faces in
# the circle as the surface's non-wind mask and the circle (radius 10 mm in the
# unrolled cylinder) as `waypoints.nonwind_area`, the seam of the non-wind area.
HALF = 6.35 / 2
BUFFER = HALF + 5.0
CIRCLE = 10.0


def circle_area(phi_c, y_c):
    """`nonwind_area` of a circle of radius CIRCLE about (phi_c deg, y_c mm) in the
    unrolled cylinder: its boundary segments and its inside test; and the distance
    (mm, unrolled, negative inside) of points from it."""

    def distance(points):
        phi = body_angle(np.asarray(points).reshape(-1, 3), np.zeros(3), [0, 1, 0])
        around = R * np.radians(np.mod(phi - phi_c + 180.0, 360.0) - 180.0)
        return np.hypot(around, np.asarray(points).reshape(-1, 3)[:, 1] - y_c) - CIRCLE

    t = np.linspace(0.0, 2 * np.pi, 721)
    ring = np.array(
        [
            on_cylinder(
                phi_c + np.degrees(CIRCLE * np.cos(a) / R), y_c + CIRCLE * np.sin(a)
            )
            for a in t
        ]
    )
    segments = np.stack([ring[:-1], ring[1:]], axis=1)
    return (lambda surface: (segments, lambda p: distance(p) < 0)), distance


def plan_around(cylinder, folder, ends, centre):
    """The plan from ends[0] to ends[1] with the non-wind circle at centre (phi, y)."""
    area, distance = circle_area(*centre)
    centroids = cylinder.vertices[cylinder.faces].mean(axis=1)
    fenced = replace(cylinder, nonwind=distance(centroids) < 0)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(waypoints, "nonwind_area", area)
        path = plan_waypoints(fenced, write_csv(folder, [[*p, 0] for p in ends]))
    return path, distance


@pytest.fixture(scope="module")
def around(cylinder, tmp_path_factory):
    """Two waypoints on the helix at 45 deg, the circle in the middle, 3 mm to the
    side of the helix (so that the curve goes round on the other side)."""
    ends = helix_points(45.0, 1, [0.0, 150.0])
    a = np.radians(45.0)
    phi_m = 30.0 - np.degrees(75.0 * np.sin(a) / R)
    y_m = 100.0 + 75.0 * np.cos(a)
    centre = (phi_m + np.degrees(3.0 * np.cos(a) / R), y_m + 3.0 * np.sin(a))
    path, distance = plan_around(
        cylinder, tmp_path_factory.mktemp("around"), ends, centre
    )
    return ends, path, distance


def test_a_non_wind_circle_gives_one_auxiliary_waypoint(around):
    ends, path, distance = around
    w = path.waypoints
    assert len(w.auxiliary) == 1
    assert not w.failed
    # The centre line keeps half a tow width from the circle, the auxiliary waypoint
    # is the buffer away from it and on the path, the waypoints are passed.
    assert distance(path.points).min() >= HALF
    assert w.clearance >= HALF
    assert distance(w.auxiliary)[0] == pytest.approx(BUFFER, abs=0.05)
    assert np.linalg.norm(path.points - w.auxiliary[0], axis=1).min() < 0.05
    np.testing.assert_allclose(path.points[w.samples], ends, atol=0.01)
    assert "1 auxiliary" in path.summary()


def test_a_waypoint_too_close_to_the_non_wind_area_is_flagged(cylinder, tmp_path):
    # The circle 2 mm beyond the last waypoint, on the helix: no auxiliary waypoint
    # can help (only the waypoint is too close), the path is kept and failed.
    ends = helix_points(45.0, 1, [0.0, 60.0])
    a = np.radians(45.0)
    s = 60.0 + 2.0 + CIRCLE
    centre = (30.0 - np.degrees(s * np.sin(a) / R), 100.0 + s * np.cos(a))
    path, _ = plan_around(cylinder, tmp_path, ends, centre)
    assert path.waypoints.failed
    assert path.failure == "closer than half a tow width to the non-wind area"
    assert path.waypoints.clearance == pytest.approx(2.0, abs=0.1)
    assert "FAILED" in path.summary()


# Slip: three waypoints, the middle one D mm to the side of the helix at 45 deg
# through the outer two, SPAN mm along it from each. The smoothest curve is about
# the natural cubic spline of the unrolled cylinder: kappa_g peaks at the middle
# waypoint at 3 D / SPAN^2, and kappa_n = -sin^2(45 deg) / r, so the largest
# |lambda| is 3 D r / (SPAN^2 sin^2 45 deg) = 0.141 (a circular arc would need only
# 2/3 of it). At mu 0.11 the bend reaches mu = 1; at 0.07 not even the arc helps.
SPAN, D = 80.0, 3.0
PEAK = 3 * D * R / (SPAN**2 * np.sin(np.radians(45.0)) ** 2)


def plan_slip(cylinder, folder, mu):
    a = np.radians(45.0)
    first, _, last = helix_points(45.0, 1, [0.0, SPAN, 2 * SPAN])
    middle = on_cylinder(
        30.0 - np.degrees((SPAN * np.sin(a) + D * np.cos(a)) / R),
        100.0 + SPAN * np.cos(a) - D * np.sin(a),
    )
    points = [first, middle, last]
    file = write_csv(folder, [[*p, 0] for p in points])
    return points, plan_waypoints(cylinder, file, {"mu": [mu, mu]})


def test_slip_optimisation_brings_lambda_within_mu(cylinder, tmp_path):
    points, path = plan_slip(cylinder, tmp_path, 0.11)
    w = path.waypoints
    assert w.slip_start == pytest.approx(PEAK / 0.11, rel=0.05)
    assert w.rounds >= 1
    assert w.slip_end <= 1.0
    assert np.nanmax(path.ratio) <= 1.0
    assert not path.slips.any()
    assert (w.growth >= 0).all() and w.growth.max() <= 0.10
    np.testing.assert_allclose(path.points[w.samples], points, atol=0.01)
    assert "rounds" in path.summary()


def test_too_small_mu_keeps_the_best_curve_and_warns(cylinder, tmp_path):
    points, path = plan_slip(cylinder, tmp_path, 0.07)
    w = path.waypoints
    assert w.slip_start == pytest.approx(PEAK / 0.07, rel=0.05)
    assert 1.0 < w.slip_end < w.slip_start
    assert path.slips.any()  # the slippage warning (|lambda| > 1.02 mu)
    assert w.growth.max() <= 0.10
    np.testing.assert_allclose(path.points[w.samples], points, atol=0.01)
    # No curve within 10 % growth reaches mu here (even the circular arc through the
    # waypoints needs 2/3 of PEAK), and the least-squares penalty settles short of
    # the growth limit: the rounds stop as they stall, long before the backstop.
    assert w.stalled and not w.capped and not w.limited
    assert 1 <= w.rounds <= 10
    assert "no longer improved" in path.summary()
    assert "ROUNDS CAPPED" not in path.summary()


def test_the_growth_limit_stops_the_rounds(cylinder, tmp_path):
    # The middle waypoint 4 mm off the helix at 45 deg, 60 mm from the first and 8 mm
    # from the last: |lambda|/mu starts at about 66 at mu 0.1 and the rounds bend
    # the first segment longer until the next round would take it past 10 % (before
    # they stall; 80 mm from the first, they stall first).
    a = np.radians(45.0)
    first, _, last = helix_points(45.0, 1, [0.0, 60.0, 68.0])
    middle = on_cylinder(
        30.0 - np.degrees((60.0 * np.sin(a) + 4.0 * np.cos(a)) / R),
        100.0 + 60.0 * np.cos(a) - 4.0 * np.sin(a),
    )
    points = [first, middle, last]
    file = write_csv(tmp_path, [[*p, 0] for p in points])
    path = plan_waypoints(cylinder, file, {"mu": [0.1, 0.1]})
    w = path.waypoints
    assert w.limited and not w.capped and not w.stalled
    assert 1 <= w.rounds < waypoints.MAX_ROUNDS
    assert 1.0 < w.slip_end < w.slip_start
    assert 0.05 < w.growth.max() <= 0.10
    np.testing.assert_allclose(path.points[w.samples], points, atol=0.01)
    assert "growth or non-wind limit" in path.summary()


def test_viewer_shows_the_auxiliary_waypoint_hollow(cylinder, around):
    _, path, _ = around
    v = Viewer(cylinder, off_screen=True)
    add_waypoints(v, path)
    (actor,) = v.layers["path auxiliary waypoints"].actors
    assert actor.prop.style == "Wireframe"  # hollow
    assert actor.prop.color == pv.Color(AUXILIARY_COLOUR)
    actor.mapper.Update()
    centre = actor.mapper.dataset.points.mean(axis=0)
    np.testing.assert_allclose(centre, path.waypoints.auxiliary[0], atol=0.05)
    assert len(v.layers["path waypoints"].actors) == 1  # no turnaround waypoint
    v.plotter.close()
