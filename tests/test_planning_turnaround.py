"""Turnarounds (notebook 02, P4): paths that turn around before the non-wind area
or a surface edge.

Tests go from a mandrel file through `build_surface` to `march(..., turnarounds=
True)` and compare where and how the path turns with the exact answer of the
mandrel (planning_reference). Planning mesh 1 mm on the cylinder (P0 convention;
at 5 mm its fitted curvature is 0.8 % too large and alpha 0.55 deg off at the end of
a turnaround), 5 mm on the vessel (shared with the viewer tests).
"""

from dataclasses import replace

import numpy as np
import planning_reference as ref
import pytest

from digital_thread.planning import march
from digital_thread.planning.turnaround import (
    SEARCH_TOL,
    Attempt,
    densify,
    latest_start,
)
from digital_thread.touch_down import body_angle

HALF = 6.35 / 2  # mm: half a tow width, the distance the centre line keeps
MU = 0.2


def _cot(alpha):
    return 1 / np.tan(np.radians(alpha))


@pytest.mark.parametrize(("alpha", "heading"), [(60, 1), (45, -1)])
def test_cylinder_turnaround_is_semi_geodesic_and_returns_mirrored(alpha, heading):
    s, r = ref.surface("cylinder"), ref.load("cylinder").r
    y, end = (250.0, 400.0) if heading == 1 else (150.0, 0.0)
    path = march(s, [r, y, 0.0], alpha, heading, 700.0, mu=(MU, MU), turnarounds=True)
    assert path.failure is None and path.arc_length[-1] == pytest.approx(700.0)
    assert len(path.turnarounds) == 1 and (path.shortfall == 0).all()
    a, b = path.turnarounds[0]
    np.testing.assert_array_equal(np.flatnonzero(path.in_turnaround), np.r_[a : b + 1])
    # Before: the geodesic. In it: cot(alpha) linear by lambda / r per mm, from the
    # incoming to the mirrored alpha (Fu et al. 2017, eq. 7, on the cylinder).
    # After: the geodesic at the mirrored alpha.
    assert np.abs(path.alpha[: a + 1] - heading * alpha).max() < 0.5
    turned = path.arc_length[a : b + 1] - path.arc_length[a]
    cot = heading * (_cot(alpha) - MU * turned / r)
    error = (path.alpha[a : b + 1] - np.degrees(np.arctan2(1.0, cot)) + 90) % 180 - 90
    assert np.abs(error).max() < 0.5
    assert cot[-1] == pytest.approx(-heading * _cot(alpha), abs=0.02)
    assert np.abs(path.alpha[b:] + heading * alpha).max() < 0.5
    inner = path.in_turnaround & (path.arc_length > path.arc_length[a] + 4)
    inner &= path.arc_length < path.arc_length[b] - 4
    np.testing.assert_allclose(path.ratio[inner], 1.0, atol=0.02)
    assert not path.slips.any()
    # As late as possible: the outermost point half a tow width from the end.
    outermost = path.points[:, 1].max() if heading == 1 else path.points[:, 1].min()
    assert abs(outermost - end) == pytest.approx(HALF, abs=0.5)
    phi = body_angle(path.points, s.axis_point, s.axis_dir)
    assert (np.diff(phi) <= 1e-6).all()  # the mandrel turns one way only
    assert "1 turnarounds" in path.summary()


def test_turnaround_over_earlier_tows_turns_at_their_mu_without_slip_flags():
    # A ring of tows (4 mm wide, at y = 385) across the turnaround (y about 358
    # to 397): there it turns at the tow-tow mu (0.15), elsewhere at 0.2. lambda is
    # averaged over a tow width and lags behind the change; so the slip flag and
    # |lambda|/mu compare it with mu averaged over the same window (P3 Specs).
    s, r = ref.surface("cylinder"), ref.load("cylinder").r
    s = replace(s, thickness=s.thickness.copy(), tow_count=s.tow_count.copy())
    t = np.linspace(0, 2 * np.pi, 400)
    s.add_tow(np.stack([r * np.cos(t), 0 * t + 385, r * np.sin(t)], 1), 4.0, 0.0)
    path = march(s, [r, 250.0, 0.0], 60, 1, 700.0, mu=(0.2, 0.15), turnarounds=True)
    assert len(path.turnarounds) == 1
    on_tows = path.in_turnaround & (path.mu == 0.15)
    assert on_tows.sum() >= 2
    assert (np.abs(path.lam) / path.mu)[path.in_turnaround].max() > 1.02  # local mu
    inner = path.in_turnaround & (
        path.arc_length > path.arc_length[path.turnarounds[0, 0]] + 4
    )
    inner &= path.arc_length < path.arc_length[path.turnarounds[0, 1]] - 4
    np.testing.assert_allclose(path.ratio[inner], 1.0, atol=0.02)
    assert not path.slips.any()
    assert (path.mu_window[on_tows] > 0.15).any()  # the window reaches past the ring


def test_vessel_geodesic_reversing_on_the_dome_gets_no_turnaround():
    # Clairaut: it reverses at r sin(45) = 35.4 mm from the axis, clear of the
    # non-wind area (20 mm) by more than half a tow width.
    s, m = ref.surface("vessel", 20.0, 5.0), ref.load("vessel")
    turning = march(s, [m.r, 150.0, 0.0], 45, 1, 1000.0, turnarounds=True)
    plain = march(s, [m.r, 150.0, 0.0], 45, 1, 1000.0)
    assert len(turning.turnarounds) == 0 and not turning.in_turnaround.any()
    # Its legs end where it reverses (the heading kept per leg), so the march is
    # restarted there: the same path but for rounding.
    np.testing.assert_allclose(turning.points, plain.points, rtol=0, atol=1e-9)
    assert "turnaround" not in turning.summary()


def test_vessel_geodesic_turns_around_before_the_non_wind_area():
    # Clairaut: at 15 deg it would reach r sin(15) = 12.9 mm from the axis, into the
    # non-wind area (20 mm): without turnarounds it fails there.
    s, m = ref.surface("vessel", 20.0, 5.0), ref.load("vessel")
    assert march(s, [m.r, 150.0, 0.0], 15, 1, 1000.0).failure == "non-wind area"
    path = march(s, [m.r, 150.0, 0.0], 15, 1, 1000.0, turnarounds=True)
    assert path.failure is None and path.arc_length[-1] == pytest.approx(1000.0)
    assert len(path.turnarounds) == 2  # one at each dome
    # Distance of the centre line from the non-wind circles on the domes: kept, and
    # the turnarounds as late as that allows.
    rho = np.hypot(path.points[:, 0], path.points[:, 2])
    height = np.sqrt(m.r**2 - 20.0**2)
    for y in (-height, m.cyl + height):
        distance = np.hypot(rho - 20.0, path.points[:, 1] - y)
        assert HALF - 0.05 < distance.min() < HALF + 0.5
    for a, b in path.turnarounds:  # mirrored where it started, on the cylinder
        assert path.alpha[b] == pytest.approx(-path.alpha[a], abs=0.5)
    assert np.nanmax(path.ratio) < 1.02 and not path.slips.any()
    phi = body_angle(path.points, s.axis_point, s.axis_dir)
    assert (np.diff(phi) <= 1e-6).all()


def test_two_runs_with_turnarounds_are_identical():
    s, m = ref.surface("vessel", 20.0, 5.0), ref.load("vessel")
    paths = [march(s, [m.r, 250.0, 0.0], 25, 1, 400.0, turnarounds=True)]
    paths.append(march(s, [m.r, 250.0, 0.0], 25, 1, 400.0, turnarounds=True))
    assert len(paths[0].turnarounds) == 1
    for name in ("points", "alpha", "lam", "in_turnaround", "turnarounds", "shortfall"):
        np.testing.assert_array_equal(getattr(paths[0], name), getattr(paths[1], name))


def test_cylinder_turnaround_without_room_flags_its_shortfall():
    # At 30 deg and mu = 0.4 a turnaround runs r / mu (1 / sin(alpha) - 1) = 125 mm
    # along the axis (cot(alpha) linear by mu / r per mm): from y = 273 no start
    # leaves half a tow width to the open end (400). The latest workable start
    # keeps the centre line 0.5 mm (DENSE) off the end, found to 0.5 mm of arc
    # (0.43 mm along the axis at 30 deg).
    s, r = ref.surface("cylinder"), ref.load("cylinder").r
    path = march(s, [r, 273.0, 0.0], 30, 1, 470.0, mu=(0.4, 0.4), turnarounds=True)
    assert path.failure is None and path.arc_length[-1] == pytest.approx(470.0)
    assert len(path.turnarounds) == 1
    shortfall = path.shortfall[0]
    assert HALF - 0.5 - 0.45 < shortfall <= HALF - 0.5
    # The flag is the path's: its outermost centre-line point.
    assert 400.0 - path.points[:, 1].max() == pytest.approx(HALF - shortfall, abs=0.05)
    assert np.abs(path.alpha[path.turnarounds[0, 1] :] + 30).max() < 0.5  # mirrored
    assert f"1 SHORT of half a tow width by up to {shortfall:.2f} mm" in path.summary()


def test_cylinder_without_a_workable_turnaround_ends_before_the_edge():
    # From y = 330 the 125 mm turnaround does not fit before the end at 400 at all:
    # the path ends where it would come closer than half a tow width to it.
    s, r = ref.surface("cylinder"), ref.load("cylinder").r
    path = march(s, [r, 330.0, 0.0], 30, 1, 470.0, mu=(0.4, 0.4), turnarounds=True)
    assert path.failure == "no room to turn around" and len(path.turnarounds) == 0
    assert HALF - 0.05 < 400.0 - path.points[:, 1].max() < HALF + 0.5
    assert "FAILED: no room to turn around" in path.summary()


def test_cylinder_without_room_at_its_start_ends_there():
    # A start within half a tow width of the open end (at 400) runs into the edge:
    # no turnaround fits, and no point of the leg keeps the distance, so the path
    # ends at its start, not at the edge.
    s, r = ref.surface("cylinder"), ref.load("cylinder").r
    path = march(s, [r, 398.0, 0.0], 30, 1, 100.0, turnarounds=True)
    assert path.failure == "no room to turn around"
    assert path.arc_length[-1] == 0.0 and path.points[-1, 1] == pytest.approx(398.0)


def test_start_search_tries_the_starts_between_the_doubled_step_and_the_leg_start():
    # The search steps back from the hit (87 mm along the leg) by 0.5, 1, 2, ... 64
    # mm; the step of 128 mm would pass the leg's start. A synthetic leg: starts
    # after 20 mm turn too late (their turnaround runs off the surface), those
    # before 5 mm are not workable (their check runs into the other end), those
    # between keep the distance. Jumping to the leg's start (P5, the 8th circuit
    # of the geodesic ply) found none; halfway to it finds the window.
    tried = []

    def attempt(s):
        tried.append(s)
        if s > 20.0:
            return Attempt(None, "surface edge", 0.1, finished=False)
        return Attempt(None, None, 4.0 if s >= 5.0 else 0.1, finished=True)

    s, kept = latest_start(attempt, 87.0, HALF)
    assert 20.0 - SEARCH_TOL <= s <= 20.0 and kept.closest == 4.0
    assert 0.0 not in tried and min(tried) == pytest.approx(23.0 / 2)


def test_path_ending_in_a_turnaround_marks_it_unfinished():
    # Its length ends halfway through the turnaround of the first test: the same
    # start, cut there, and flagged instead of counted as keeping the distance.
    s, r = ref.surface("cylinder"), ref.load("cylinder").r
    args = [r, 250.0, 0.0], 60, 1
    full = march(s, *args, 700.0, mu=(MU, MU), turnarounds=True)
    a, b = full.turnarounds[0]
    length = (full.arc_length[a] + full.arc_length[b]) / 2
    path = march(s, *args, length, mu=(MU, MU), turnarounds=True)
    assert path.failure is None and path.arc_length[-1] == pytest.approx(length)
    assert not full.unfinished.any() and path.unfinished.tolist() == [True]
    assert path.turnarounds.tolist() == [[a, len(path.points) - 1]]
    assert "the last UNFINISHED" in path.summary()


def test_vessel_angle_priority_reversing_on_the_dome_reverses_its_heading():
    # Near the geodesic (Clairaut: r sin(45) = 35.4 mm, clear of the non-wind area)
    # the path reverses on the dome by itself: no turnaround, and back on the
    # cylinder it holds the set alpha with the heading reversed (not the old one,
    # which steered it back towards the pole).
    s, m = ref.surface("vessel", 20.0, 5.0), ref.load("vessel")
    path = march(s, [m.r, 240.0, 0.0], 45, 1, 400.0, "angle", turnarounds=True)
    assert path.failure is None and len(path.turnarounds) == 0
    top = np.argmax(path.points[:, 1])
    assert path.points[top, 1] > m.cyl  # on the dome
    back = (np.arange(len(path.points)) > top) & (path.points[:, 1] < m.cyl - 30)
    assert back.sum() > 20
    assert np.abs(path.alpha[back] + 45).max() < 0.5


def test_turnarounds_exclude_a_set_slip():
    with pytest.raises(ValueError, match="turnarounds"):
        march(
            ref.surface("cylinder", None, 5.0),
            [50.0, 200.0, 0.0],
            45,
            1,
            50.0,
            slip=0.1,
            turnarounds=True,
        )


def _legs(path):
    """Mask of the samples on the legs, outside the turnarounds and a tow width
    away from them (lambda is averaged over a tow width)."""
    near = np.zeros(len(path.arc_length), dtype=bool)
    for a, b in path.turnarounds:
        s0, s1 = path.arc_length[a] - 6.35, path.arc_length[b] + 6.35
        near |= (path.arc_length > s0) & (path.arc_length < s1)
    return ~near


@pytest.mark.parametrize("heading", [1, -1])
def test_cylinder_angle_priority_returns_to_its_alpha(heading):
    # Two turnarounds of 289 mm each (cot 60 deg to its negative at mu / r per mm).
    s, r, alpha = ref.surface("cylinder"), ref.load("cylinder").r, 60
    y = 350.0 if heading == 1 else 50.0
    path = march(
        s, [r, y, 0.0], alpha, heading, 1400.0, "angle", mu=(MU, MU), turnarounds=True
    )
    assert path.failure is None and path.arc_length[-1] == pytest.approx(1400.0)
    assert len(path.turnarounds) == 2 and (path.shortfall == 0).all()
    # Leg by leg (the turnarounds' start and end samples belong to them): the set
    # alpha (P3's tolerance), the heading reversed each time.
    bounds = [0, *path.turnarounds.ravel(), len(path.arc_length) - 1]
    for k, (a, b) in enumerate(zip(bounds[::2], bounds[1::2])):
        leg = np.r_[a : b + 1][~path.in_turnaround[a : b + 1]]
        assert len(leg) > (5 if k == 0 else 80)
        assert np.abs(path.alpha[leg] - heading * (-1) ** k * alpha).max() < 0.1
    assert not path.slips.any()
    phi = body_angle(path.points, s.axis_point, s.axis_dir)
    assert (np.diff(phi) <= 1e-6).all()


def test_cylinder_geodesic_legs_stay_geodesic():
    s, r = ref.surface("cylinder"), ref.load("cylinder").r
    path = march(s, [r, 350.0, 0.0], 60, 1, 1400.0, mu=(MU, MU), turnarounds=True)
    assert len(path.turnarounds) == 2
    assert np.abs(path.lam[_legs(path)]).max() < 0.01


# Banana2 (gmsh) -----------------------------------------------------------------


def test_banana2_angle_priority_without_room_ends_before_the_non_wind_area(
    banana2_surface,
):
    # From (0, 50, 20) at 30 deg towards -y the path turns at the -y end; its leg
    # back runs over the flat side of the body (no turning there) to the +y end,
    # where no turnaround start is workable: it ends before the 25 mm circle
    # instead of running into it (geodesic priority turns there normally).
    s = banana2_surface
    path = march(s, [0, 50, 20], 30, -1, 2000.0, "angle", turnarounds=True)
    assert path.failure == "no room to turn around"
    assert len(path.turnarounds) == 1 and (path.shortfall == 0).all()
    rho = np.hypot(path.points[:, 0], path.points[:, 2])
    beyond = (path.points[:, 1] < -97.5) | (path.points[:, 1] > 697.5)
    assert (rho[beyond] - 25.0).min() > HALF - 0.5


def test_banana2_angle_priority_returns_to_its_alpha(banana2_surface):
    # Banana2 has no exact answer, and P3's own angle-priority path leaves the set
    # alpha where friction limits it (here by up to 13 deg). Its turnarounds lie on
    # the rounded edge of the end faces, where alpha is not defined (the normal
    # along the spine). So, from its first sample back on the body, the return leg
    # is P3's angle-priority path at the set alpha with the heading reversed.
    s = banana2_surface
    path = march(s, [0, 550, 20], 45, 1, 700.0, "angle", turnarounds=True)
    assert path.failure is None and path.arc_length[-1] == pytest.approx(700.0)
    assert len(path.turnarounds) == 1 and (path.shortfall == 0).all()
    b = path.turnarounds[0, 1] + 1  # the turnaround's end sample belongs to it
    first = b + np.argmax(np.abs(path.normals[b:, 1]) < 0.5)  # back on the body
    rest = path.arc_length[-1] - path.arc_length[first]
    p3 = march(s, path.points[first], 45, -1, rest, "angle")
    n = len(path.points) - first
    assert len(p3.points) == n > 100
    assert np.linalg.norm(p3.points - path.points[first:], axis=1).max() < 0.2
    assert np.abs(p3.alpha - path.alpha[first:]).max() < 0.5


# Several circuits on Banana2 (P4 ticket 4; conftest.BANANA2_CIRCUITS).
ENDS = (-100.0, 700.0)  # mm: Banana2's end faces, with the 25 mm circles


def test_banana2_circuits_keep_half_a_tow_width_from_the_circles(banana2_circuits):
    _, path, _ = banana2_circuits
    assert path.failure is None and path.arc_length[-1] == pytest.approx(7000.0)
    assert len(path.turnarounds) == 3 and (path.shortfall == 0).all()
    ends = path.points[path.turnarounds.mean(axis=1).astype(int), 1]
    assert (ends > 300).any() and (ends < 300).any()  # at both ends
    # The centre line (at most 0.5 mm apart) from the circles on the end faces.
    points = densify(path.points)[0]
    rho = np.hypot(points[:, 0], points[:, 2])
    distance = np.min([np.hypot(rho - 25.0, points[:, 1] - y) for y in ENDS], axis=0)
    assert distance.min() > HALF - 0.1


def test_banana2_circuits_do_not_slip_and_wind_one_way(banana2_circuits):
    s, path, _ = banana2_circuits
    inside = path.in_turnaround & ~path.bridges
    assert path.ratio[inside].max() <= 1.02  # at most mu (2 % for the averaging)
    assert not path.slips.any()
    phi = body_angle(path.points, s.axis_point, s.axis_dir)
    assert (np.diff(phi) <= 1e-6).all()  # the touch-down point: E1 only decreases


def test_banana2_circuits_repeat(banana2_circuits):
    s, path, inputs = banana2_circuits
    again = march(s, *inputs, turnarounds=True)
    for name in ("points", "alpha", "lam", "mu_window", "turnarounds", "shortfall"):
        np.testing.assert_array_equal(getattr(path, name), getattr(again, name))
