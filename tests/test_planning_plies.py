"""Ply mode (notebook 02, P5): a winding of plies as one path.

Tests go from a `winding.json` (or the same dict) through `plan_plies` to the plan
and check it against the exact answers of a short open cylinder (r 50, L 150 along
+Y, 2 mm planning mesh, no non-wind area: the turnarounds keep half a tow width
from its open ends). The plan is built once per module.

At the default mu 0.2 a turnaround at 30 deg on r 50 runs r / mu (1 / sin(alpha) -
1) = 250 mm along the axis, more than the cylinder's length; the tests use mu 1.0
(50 mm), so that both turnarounds of a circuit stay clear of the start
cross-section at y = 70.

Each circuit is marched on the surface built up by the circuits before it (0.25 mm
per tow): the build-up tests rebuild the record from the circuits' footprints. On
the built-up surface free circuits stack on the tows before them (each returns
within a few mm of the first start), so the ply of 43 circuits has no room to turn
around at the 12th, on a ridge 3 mm high: the plan lays 10 of them (`circuits`).
The viewer is checked off screen on the same plan.
"""

import json
from dataclasses import fields
from functools import partial

import numpy as np
import pytest

from digital_thread.planning import plies
from digital_thread.planning.buildup import band_faces, vertex_thickness
from digital_thread.planning.curvature import face_areas
from digital_thread.planning.engine import SPACING
from digital_thread.planning.plies import (
    LEG,
    TURNAROUND,
    Plan,
    Ply,
    circuit_count,
    plan_plies,
    read_winding,
)
from digital_thread.planning.viewer import Viewer
from digital_thread.planning.viewer_layers import add_plan
from digital_thread.touch_down import body_angle

R, LENGTH = 50.0, 150.0  # mm
FREE = {
    "start": [R, 70.0, 0.0],
    "mu": [1.0, 1.0],
    "plies": [{"type": "helical", "alpha": 30, "landing": "free"}],
}
CIRCUITS = 10  # laid of the ply's 43 (free circuits stack on the build-up, see below)


@pytest.fixture(scope="module")
def cylinder(short_cylinder):
    return short_cylinder


@pytest.fixture(scope="module")
def free_ply(cylinder):
    """The helical ply at 30 deg with landing free, CIRCUITS of its 43, planned once."""
    winding = json.loads(json.dumps(FREE))
    winding["plies"][0]["circuits"] = CIRCUITS
    return plan_plies(cylinder, winding)


@pytest.fixture(scope="module")
def footprints(free_ply, cylinder):
    """(c, m) bool: the faces of the bare cylinder in each circuit's band."""
    plan, p = free_ply, free_ply.path
    return np.array(
        [
            band_faces(
                cylinder.vertices, cylinder.faces, p.points[plan.circuit == c], 6.35
            )
            for c in range(len(plan.circuit_ply))
        ]
    )


def test_free_helical_ply_lays_n_circuits_without_landing_flags(free_ply):
    plan = free_ply
    # n = ceil(2 pi r cos(30) / 6.35) = ceil(42.85) = 43, CIRCUITS of them laid
    assert circuit_count(plan.p_max, 6.35, 30) == 43
    assert plan.circuits.tolist() == [CIRCUITS]
    assert plan.p_max == pytest.approx(2 * np.pi * R, rel=1e-3)
    assert plan.band[0] == pytest.approx(6.35 / np.cos(np.radians(30)))
    assert plan.failure is None and plan.path.failure is None
    assert plan.circuit_ply.tolist() == [0] * CIRCUITS
    assert np.isnan(plan.landing_miss).all()
    assert f"{CIRCUITS} of {CIRCUITS} circuits" in plan.summary()
    assert "landing none flagged" in plan.summary()


def test_free_ply_is_one_continuous_path_of_circuits_in_order(free_ply, cylinder):
    plan, p = free_ply, free_ply.path
    # No gap between the circuits: no step longer than P3's own (a spline piece
    # ends with a step of up to 1.5 spacings), the arc length running on.
    steps = np.linalg.norm(np.diff(p.points, axis=0), axis=1)
    assert steps.max() <= 1.5 * SPACING + 0.01
    assert (np.diff(p.arc_length) > 0).all()
    junctions = np.flatnonzero(np.diff(plan.circuit))
    np.testing.assert_allclose(np.diff(p.arc_length)[junctions], steps[junctions])
    assert (steps[junctions] <= SPACING).all()
    assert (plan.ply == 0).all()
    assert (np.diff(plan.circuit) >= 0).all()
    assert np.unique(plan.circuit).tolist() == list(range(CIRCUITS))
    # Two turnarounds per circuit, one at each end, keeping half a tow width.
    assert len(p.turnarounds) == 2 * CIRCUITS and (p.shortfall == 0).all()
    ends = p.points[p.turnarounds.mean(axis=1).astype(int), 1]
    assert ((ends > 70) == np.tile([True, False], CIRCUITS)).all()
    assert 3.175 - 0.05 < p.points[:, 1].min() and p.points[:, 1].max() < LENGTH - 3.1
    # Roles: legs and turnarounds only (no landing extension, no connector).
    np.testing.assert_array_equal(plan.role == TURNAROUND, p.in_turnaround)
    assert set(plan.role.tolist()) == {LEG, TURNAROUND}
    assert not p.slips.any()
    # The body angle only decreases; where a circuit starts, carried onto the tows
    # laid there along the vertex normals, by up to 0.01 deg (4 um) back.
    turned = np.diff(body_angle(p.points, cylinder.axis_point, cylinder.axis_dir))
    assert (np.delete(turned, junctions) <= 1e-6).all()
    assert (turned[junctions] <= 0.01).all()


def test_free_ply_heads_to_the_far_end_and_circuits_return_to_the_start_section(
    free_ply,
):
    plan, p = free_ply, free_ply.path
    assert p.points[0] == pytest.approx([R, 70.0, 0.0], abs=1e-6)
    assert p.points[5, 1] > 70.0  # the far end is +y (80 mm away, -y 70 mm)
    assert plan.section.tolist() == pytest.approx([70.0])
    assert plan.perimeter[0] == pytest.approx(2 * np.pi * R, rel=1e-3)
    first = np.flatnonzero(np.diff(plan.circuit)) + 1  # each circuit's first sample
    # On the tows laid there (carried along the vertex normals): within 0.01 mm.
    assert np.abs(p.points[first, 1] - 70.0).max() < 0.01
    # Each circuit ends exactly where it crosses the start cross-section, the plan too.
    last = np.append(first - 1, len(p.points) - 1)
    np.testing.assert_allclose(p.points[last, 1], 70.0, atol=1e-9)
    # On the bare cylinder every circuit would advance by the same arc (P5 Specs,
    # ticket 1: 0.6 to 1.6 mm short of a full turn); on the built-up surface each
    # one stacks on the tows before it, returning within a few mm of the first start.
    assert np.isfinite(plan.landing).all()
    assert ((plan.landing >= 0) & (plan.landing < plan.perimeter[0])).all()
    behind = (plan.landing + 10.0) % plan.perimeter[0] - 10.0  # mm, about 0
    assert np.abs(behind).max() < 10.0


def test_circuits_override_and_heading_towards_the_far_end(cylinder):
    # From y = 80 the far end is -y; one circuit instead of n.
    winding = json.loads(json.dumps(FREE))
    winding["start"] = [R, 80.0, 0.0]
    winding["plies"][0]["circuits"] = 1
    plan = plan_plies(cylinder, winding)
    assert plan.circuits.tolist() == [1] and plan.circuit_ply.tolist() == [0]
    assert plan.path.points[5, 1] < 80.0
    assert len(plan.path.turnarounds) == 2


def test_tow_counts_sum_to_the_circuits_footprints(free_ply, footprints):
    plan = free_ply
    np.testing.assert_array_equal(plan.tow_count, footprints.sum(axis=0))
    np.testing.assert_array_equal(plan.coverage, plan.tow_count[None])  # one ply
    np.testing.assert_allclose(plan.thickness, 0.25 * plan.tow_count)


def test_later_circuits_lie_on_the_offset_surface(free_ply, cylinder, footprints):
    """A circuit's distance from the bare cylinder is the build-up thickness of the
    circuits before it (smoothed over a tow width, interpolated on the face), the
    last tow width of the circuit just before left out: the circuit continues that
    tow and does not lie on its end."""
    plan, p, s = free_ply, free_ply.path, cylinder
    for c in (1, 5, CIRCUITS - 1):
        on = plan.circuit == c
        last = plan.circuit == c - 1
        head = p.arc_length[last] <= p.arc_length[last][-1] - 6.35
        head = band_faces(s.vertices, s.faces, p.points[last][head], 6.35)
        before = 0.25 * (footprints[: c - 1].sum(axis=0) + head)
        t = vertex_thickness(s.vertices, s.faces, before, 6.35)
        points, faces = p.points[on], s.faces[p.faces[on]]
        a, b, d = (s.vertices[faces[:, k]] for k in range(3))
        # Barycentric coordinates of the points on the bare face (projected).
        n = np.cross(b - a, d - a)
        area = np.sum(n * n, axis=1)
        u = np.sum(np.cross(d - b, points - b) * n, axis=1) / area
        v = np.sum(np.cross(a - d, points - d) * n, axis=1) / area
        expected = u * t[faces[:, 0]] + v * t[faces[:, 1]]
        expected += (1 - u - v) * t[faces[:, 2]]
        radial = np.hypot(points[:, 0], points[:, 2]) - R
        assert expected.max() >= 0.2  # on earlier tows
        # Within 0.05 mm (rms 0.02 mm); P3's smooth path leaves the facets by up
        # to 0.06 mm at a few samples on the tows' flanks (measured 0.054 mm).
        error = radial - expected
        assert np.sqrt(np.mean(error**2)) < 0.02 and np.abs(error).max() < 0.06
        assert np.mean(np.abs(error) < 0.05) > 0.99


def test_coverage_shares_are_in_the_summary(free_ply, cylinder):
    plan = free_ply
    area = face_areas(cylinder.vertices, cylinder.faces)
    count = np.minimum(plan.coverage[0], 2)
    shares = np.array([area[count == k].sum() for k in range(3)]) / area.sum()
    np.testing.assert_allclose(plan.coverage_shares[0], shares)
    assert plan.coverage_shares[0].sum() == pytest.approx(1.0)
    zero, one, more = (f"{100 * x:.1f} %" for x in shares)
    assert f"coverage {zero} no tow, {one} 1 tow, {more} 2+ tows" in plan.summary()


def test_mu_per_point_from_the_tow_count_and_the_winding_tow_width(cylinder):
    # Two circuits of a 10 mm tow at mu 1.0 on the mandrel and 0.9 on tows (the
    # turnarounds 56 mm long, still clear of the start cross-section).
    winding = json.loads(json.dumps(FREE))
    winding.update(tow_width=10.0, mu=[1.0, 0.9])
    winding["plies"][0]["circuits"] = 2
    plan = plan_plies(cylinder, winding)
    p = plan.path
    assert plan.failure is None and plan.band[0] == pytest.approx(
        10 / np.cos(np.radians(30))
    )
    # The turnarounds keep half the 10 mm tow from the open ends.
    assert 5.0 - 0.05 < p.points[:, 1].min() and p.points[:, 1].max() < LENGTH - 4.95
    # The second circuit continues the first one's tow where it starts (on the
    # mandrel, not on its own end) and then lies on it, laid 10 mm wide (tow-tow
    # also where a 6.35 mm tow would not reach).
    first, second = p.mu[plan.circuit == 0], p.mu[plan.circuit == 1]
    assert first[0] == 1.0 and second[0] == 1.0
    assert set(second.tolist()) == {1.0, 0.9}
    footprint, narrow = (
        band_faces(cylinder.vertices, cylinder.faces, p.points[plan.circuit == 0], w)
        for w in (10.0, 6.35)
    )
    faces = p.faces[plan.circuit == 1]
    arc = p.arc_length[plan.circuit == 1]
    on = footprint[faces] & (arc > arc[0] + 20)
    assert (second[on] == 0.9).all() and (on & ~narrow[faces]).any()
    assert (plan.tow_count >= footprint).all() and plan.tow_count.max() == 2


def test_plan_in_the_viewer_steps_circuit_by_circuit(free_ply, cylinder):
    plan = free_ply
    v = Viewer(cylinder, off_screen=True)
    add_plan(v, plan)
    assert {"plan", "plan turnarounds", "ply 1 coverage", "build-up thickness"} <= set(
        v.layers
    )
    assert v.n_steps == CIRCUITS
    ribbon = v.layers["plan"].actors[0]
    last = np.flatnonzero(np.diff(np.append(plan.circuit, CIRCUITS)))  # their ends
    for i in (0, 5, CIRCUITS - 1):
        v.step(i)
        ribbon.mapper.Update()
        assert ribbon.mapper.dataset.n_cells == 2 * last[i]
        title = v.step_text.GetText(2)
        assert f"Ply 1 helical ±30°: circuit {i + 1} of {CIRCUITS}" in title
    coverage = v.layers["ply 1 coverage"].actors[0]
    coverage.mapper.Update()
    np.testing.assert_array_equal(
        coverage.mapper.dataset.cell_data["ply 1 coverage"],
        np.minimum(plan.coverage[0], 2),
    )
    thickness = v.layers["build-up thickness"].actors[0]
    thickness.mapper.Update()
    np.testing.assert_allclose(
        thickness.mapper.dataset.cell_data["build-up thickness"], plan.thickness
    )
    assert v.screenshot().std() > 0
    v.plotter.close()


def test_save_and_load_give_the_same_plan(free_ply, tmp_path):
    file = free_ply.save(tmp_path)
    assert file == tmp_path / "plan.npz"
    for source in (tmp_path, file):
        loaded = Plan.load(source)
        for owner, again in ((free_ply, loaded), (free_ply.path, loaded.path)):
            for f in fields(owner):
                if f.name == "path":
                    continue
                a, b = getattr(owner, f.name), getattr(again, f.name)
                if isinstance(a, np.ndarray):
                    assert a.dtype == b.dtype
                    np.testing.assert_array_equal(a, b)
                else:
                    assert a == b
        assert loaded.summary() == free_ply.summary()


def test_winding_json_is_read_with_its_defaults(tmp_path):
    (tmp_path / "winding.json").write_text(json.dumps(FREE), encoding="utf-8")
    for source in (tmp_path, tmp_path / "winding.json", FREE):
        w = read_winding(source)
        assert w["tow_width"] == 6.35 and w["tow_thickness"] == 0.25
        assert w["mu"] == [1.0, 1.0]
        assert w["plies"] == [Ply("helical", 30.0, "geodesic", "free", None)]
    hoop = read_winding(
        {"start": [0, 0, 0], "plies": [{"type": "hoop", "range": [1, 2]}]}
    )
    assert hoop["mu"] == [0.2, 0.15] and hoop["plies"][0].range == (1.0, 2.0)
    assert hoop["plies"][0].to_json() == {"type": "hoop", "range": [1.0, 2.0]}


@pytest.mark.parametrize(
    ("change", "key"),
    [
        (lambda w: w.pop("start"), "'start'"),
        (lambda w: w.pop("plies"), "'plies'"),
        (lambda w: w.update(speed=3), "'speed'"),
        (lambda w: w["plies"][0].pop("alpha"), "'alpha'"),
        (lambda w: w["plies"][0].pop("type"), "'type'"),
        (lambda w: w["plies"][0].update(angle=30), "'angle'"),
        (lambda w: w["plies"].append({"type": "hoop"}), "'range'"),
        (
            lambda w: w["plies"].append({"type": "hoop", "range": [0, 1], "alpha": 89}),
            "'alpha'",
        ),
    ],
)
def test_winding_json_missing_or_unknown_key_is_named(change, key):
    winding = json.loads(json.dumps(FREE))
    change(winding)
    with pytest.raises(ValueError, match=key):
        read_winding(winding)


def test_flagged_landing_leaves_its_position_open(cylinder, monkeypatch):
    # Landing "extend" with a secant that cannot reach its target (within 1 um in
    # two landings): each circuit lands free, its miss flagged; the ply still lays
    # its 2 circuits (no extra one), and position k = 1 stays open, flagged.
    monkeypatch.setattr(
        plies, "landing_secant", partial(plies.landing_secant, tol=1e-6, steps=2)
    )
    winding = json.loads(json.dumps(FREE))
    winding["plies"][0].update(landing="extend", priority="angle", circuits=2)
    plan = plan_plies(cylinder, winding)
    assert plan.failure is None and len(plan.circuit_ply) == 2
    assert np.isfinite(plan.landing_miss).all() and (plan.extension == 0).all()
    assert plan.unwound.tolist() == [1]
    summary = plan.summary()
    assert "landing 2 FLAGGED, 1 of 2 positions OPEN, FLAGGED" in summary


def test_no_room_to_turn_around_is_flagged_in_its_ply(cylinder):
    # At mu 0.2 a 30 deg turnaround runs 250 mm along the axis: no room on the
    # 150 mm cylinder, the plan ends in its first circuit.
    winding = json.loads(json.dumps(FREE))
    winding["mu"] = [0.2, 0.2]
    plan = plan_plies(cylinder, winding)
    assert plan.failure == "no room to turn around"
    assert "FAILED here: no room to turn around" in plan.summary().splitlines()[2]
