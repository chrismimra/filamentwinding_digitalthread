"""Mandrel analysis (notebook 02, P2) from the synthetic STL mandrels.

Tests go from a mandrel file through the P1 surface (`build_surface`) to `analyse`
and check only what the designer sees: the class of each face and the summary.
Planning mesh 1 mm (P0 convention); the surfaces are shared with the P1 tests.
"""

import numpy as np
import planning_reference as ref
import pytest
from scipy.spatial import cKDTree

from digital_thread.planning import CLASSES, MandrelAnalysis, analyse
from digital_thread.planning.analysis import section_alpha
from digital_thread.planning.curvature import face_areas


def _classes(analysis):
    return np.asarray(CLASSES)[analysis.face_class]


@pytest.mark.parametrize("name", ["cylinder", "elliptic", "vessel"])
def test_cylinders_and_vessel_are_windable_everywhere_outside_the_non_wind_area(name):
    s = ref.surface(name)
    classes = _classes(analyse(s))
    assert (classes[~s.nonwind] == "windable").all()
    assert (classes[s.nonwind] == "non-wind area").all()


def test_faces_next_to_the_cylinder_open_ends_are_windable():
    s = ref.surface("cylinder")
    y = s.vertices[s.faces].mean(axis=1)[:, 1]
    ends = (y < 1) | (y > ref.load("cylinder").length - 1)
    assert ends.sum() > 1000
    assert (_classes(analyse(s))[ends] == "windable").all()


# The rim of the dimple is a crease, so the quadric fit (fit radius 3.175 mm at the
# 1 mm planning mesh) blurs the classes across it: measured, the cap is unwindable
# from 2.4 mm inside the rim and the cylinder windable from 2.7 mm outside. So the
# class boundary is checked one fit radius inside and outside the rim, the feature
# size the analysis states as not resolved (P2 Testing decisions).
def test_dimple_is_unwindable_inside_the_rim_and_windable_outside():
    s = ref.surface("dimple")
    m = ref.load("dimple")
    centroids = s.vertices[s.faces].mean(axis=1)
    clear = cKDTree(m.rim(4000)).query(centroids)[0] > s.settings["fit_radius"]
    cap = m._on_cap(centroids)[0]
    classes = _classes(analyse(s))
    assert (cap & clear).sum() > 10000
    assert (classes[cap & clear] == "unwindable").all()
    assert (classes[~cap & clear] == "windable").all()


def test_non_wind_faces_take_precedence_over_their_curvature():
    # The vessel's domes are convex, so its non-wind faces would be windable. (A
    # dimple masked by the non-wind area would need another 1 mm surface, about 15 s.)
    s = ref.surface("vessel")
    assert s.nonwind.sum() > 1000
    assert (s.k1[s.nonwind] <= 0.0005).all()  # windable by their curvature
    assert np.array_equal(_classes(analyse(s)) == "non-wind area", s.nonwind)


def test_summary_shows_counts_and_area_per_class_and_the_unresolved_size():
    s = ref.surface("dimple")
    analysis = analyse(s)
    text = analysis.summary()
    area = face_areas(s.vertices, s.faces)
    classes = _classes(analysis)
    for name in CLASSES:
        mask = classes == name
        assert f"{name}: {mask.sum()} faces, {area[mask].sum():.0f} mm²" in text
    assert (classes == "unwindable").sum() > 0
    assert "features smaller than 3.2 mm (the fit radius) are not resolved" in text


# The torus at a 5 mm planning mesh (P2 Testing decisions): its STL's bend facets
# are longer than the 1 mm fit radius. The analytic class uses the same flatness
# tolerance as the analysis: a direction bridges where its normal curvature exceeds
# it, so the restricted side starts where the analytic k1 = -cos v / rho exceeds it
# (cos v < -tol R / (1 + tol r), about 11 degrees past the K = 0 circle v = 90 deg).
TOL = 0.0005


def _torus():
    s = ref.surface("torus", mesh_size=5.0)
    m = ref.load("torus")
    u, v, *_ = m._frame(s.vertices[s.faces].mean(axis=1))
    return s, m, u, np.abs(v)


def test_torus_is_restricted_exactly_where_it_is_saddle_shaped():
    s, m, _, v = _torus()
    boundary = np.arccos(-TOL * m.R / (1 + TOL * m.r))
    clear = (m.r * np.abs(v - boundary) > 2.0) & ~s.nonwind
    saddle = v > boundary  # analytic k1 > tol, k2 = -1 / r < 0
    classes = _classes(analyse(s))
    assert (clear & saddle).sum() > 1000 and (clear & ~saddle).sum() > 1000
    assert (classes[clear & saddle] == "restricted").all()
    assert (classes[clear & ~saddle] == "windable").all()


def _wrap(alpha):
    """Into (-90, 90] degrees: a direction and its reverse are one tow direction."""
    return alpha - 180.0 * np.ceil((alpha - 90.0) / 180.0)


def test_torus_admissible_alpha_at_the_inner_equator_matches_the_analytic_one():
    s, m, u, v = _torus()
    inner = (m.r * (np.pi - v) < 3.0) & (m.R * (m.half - np.abs(u)) > 20.0)
    inner &= ~s.nonwind
    centroids = s.vertices[s.faces].mean(axis=1)[inner]
    k1, k2, d1, _ = m.principal(centroids)
    n = m.normal(centroids)
    # Analytic: Euler's formula, the direction theta from d1 bridges where
    # k1 cos^2 + k2 sin^2 > tol; alpha from the spine tangent projected on the face.
    t = s.face_tangents[inner]
    t = t - np.sum(t * n, axis=1)[:, None] * n
    phi = np.degrees(
        np.arctan2(np.sum(np.cross(t, d1) * n, axis=1), np.sum(t * d1, axis=1))
    )
    theta0 = np.degrees(np.arctan(np.sqrt((k1 - TOL) / (TOL - k2))))
    assert np.allclose(theta0, 16.62, atol=0.05) and (np.abs(phi) < 2).all()
    analysis = analyse(s)
    alpha = np.arange(-90.0, 90.0, 0.1) + 0.05
    off = np.abs(_wrap(alpha[:, None] - phi)) - theta0  # > 0: admitted
    admits = np.array([analysis.admits(a)[inner] for a in alpha])
    assert inner.sum() > 100
    assert (admits[off > 1.0]).all()
    assert not admits[off < -1.0].any()


def test_windable_faces_admit_every_alpha_and_unwindable_and_non_wind_none():
    for name in ("dimple", "vessel"):
        analysis = analyse(ref.surface(name))
        classes = _classes(analysis)
        admits = np.array([analysis.admits(a) for a in np.arange(-89.5, 90, 1.0)])
        assert admits[:, classes == "windable"].all()
        assert not admits[:, np.isin(classes, ["unwindable", "non-wind area"])].any()
    assert analysis.face_intervals(np.flatnonzero(classes == "windable")[0]) == [
        (-90.0, 90.0)
    ]
    assert analysis.face_intervals(np.flatnonzero(classes == "non-wind area")[0]) == []


def test_torus_summary_shows_the_minimum_non_bridging_angle_per_section():
    s, *_ = _torus()
    analysis = analyse(s)
    middle = analysis.section_min[5:-5]
    assert np.allclose(middle, 16.6, atol=1.0)
    text = analysis.summary()
    assert "[-90, -16] ∪ [16, 90]" in text and "minimum non-bridging α 16°" in text
    assert "sections without an admissible α: none" in text


# The dimple at 1 mm: the restricted faces around the rim of the cap (the fit blurs
# the crease) have their principal directions turning all the way round the rim, so
# in every section through the cap some windable or restricted face blocks each
# alpha. The unwindable cap itself is excluded from the section (P2 Specs).
def test_a_section_without_an_admissible_alpha_shows_none_and_is_listed():
    s = ref.surface("dimple")
    m = ref.load("dimple")
    analysis = analyse(s)
    empty = np.flatnonzero(np.isnan(analysis.section_min))
    assert len(empty) > 0
    lo, hi = s.spine_stations[empty.min()], s.spine_stations[empty.max() + 1]
    assert m.c[1] - m.rs < lo < hi < m.c[1] + m.rs  # within the cap's axial extent
    assert all(len(analysis.section_alpha[i]) == 0 for i in empty)
    text = analysis.summary()
    assert f"{lo:.1f} to {hi:.1f} mm: α none, minimum non-bridging α none" in text
    assert f"sections without an admissible α: {lo:.1f} to {hi:.1f} mm" in text
    assert "all α, minimum non-bridging α 0°" in text  # the plain cylinder


def test_unwindable_sections_show_none_and_non_wind_sections_are_left_out():
    # Four 10 mm sections of two faces: windable; non-wind; windable; unwindable
    # and non-wind. The non-wind section splits the table, so the two windable
    # sections stay separate rows.
    classes = np.array([0, 0, 3, 3, 0, 0, 2, 3])
    section = np.repeat(np.arange(4), 2)
    centre, half = np.zeros(8), np.where(classes == 0, 90.0, np.nan)
    sets, minimum = section_alpha(classes, centre, half, section, 4)
    assert sets[1] is None and sets[3].shape == (0, 2)
    analysis = MandrelAnalysis(
        face_class=classes.astype(np.int8),
        face_area=np.ones(8),
        alpha_centre=centre,
        alpha_half=half,
        spine_stations=np.arange(5) * 10.0,
        section_alpha=sets,
        section_min=minimum,
        regions=[],
        settings={
            "mandrel_file": "test.stl",
            "mesh_size": 1.0,
            "fit_radius": 3.0,
            "flatness_tol": 0.0005,
            "edge_margin": 2.0,
            "min_depth": 0.5,
        },
    )
    rows = [line.strip() for line in analysis.summary().splitlines()]
    assert [r for r in rows if r.endswith(("0°", "none")) and " to " in r] == [
        "0.0 to 10.0 mm: all α, minimum non-bridging α 0°",
        "20.0 to 30.0 mm: all α, minimum non-bridging α 0°",
        "30.0 to 40.0 mm: α none, minimum non-bridging α none",
    ]
    assert "sections without an admissible α: 30.0 to 40.0 mm" in rows


# Concave regions (P2 Specs, Concave regions, Per region, Recommendation rules).


@pytest.mark.parametrize("name", ["cylinder", "elliptic", "vessel"])
def test_cylinders_and_vessel_have_no_concave_region(name):
    analysis = analyse(ref.surface(name))
    assert analysis.regions == []
    assert "bend regions shallower than 0.5 mm): none" in analysis.summary()


# The depth is measured below the convex hull of the cross-section perpendicular to
# the winding axis (P2 Specs, Per region). In the plane through the dimple centre the
# hull bridges the dimple with the chord between the two rim points, which lies
# R (1 - cos beta) inside the cylinder, so the depth is 5 mm minus that: 3.654 mm
# (P2 Testing decisions; the 5 mm of truth.json is the depth below the cylinder).
def test_dimple_is_one_region_recommended_for_a_fill_with_its_depth():
    s = ref.surface("dimple")
    m = ref.load("dimple")
    distance = np.hypot(m.c[0], m.c[2])
    cos_beta = (m.r**2 + distance**2 - m.rs**2) / (2 * m.r * distance)
    hull_depth = m.r * cos_beta - (distance - m.rs)
    assert hull_depth == pytest.approx(3.654, abs=1e-3)
    analysis = analyse(s)
    assert len(analysis.regions) == 1
    region = analysis.regions[0]
    assert region.number == 1 and not region.bend
    assert region.depth == pytest.approx(hull_depth, abs=0.05)
    cap = m._on_cap(s.vertices[s.faces].mean(axis=1))[0]
    assert np.isin(np.flatnonzero(cap), region.faces).mean() > 0.99
    fill = f"fill to the convex hull (depth {region.depth:.2f} mm, area "
    assert region.text.startswith(fill)
    assert region.text.endswith(" or declare a non-wind area")
    assert region.blocked.tolist() == [[-90.0, 90.0]]
    assert m.c[1] - m.rs <= region.stations[0] < region.stations[1] <= m.c[1] + m.rs
    # The dimple faces +Z: body angle -90 deg (counter-clockwise about +Y from X).
    assert region.angles[0] < -90 < region.angles[1]
    assert f"1: stations {region.stations[0]:.1f} to " in analysis.summary()
    assert fill in analysis.summary()


def test_torus_is_one_bend_region_on_the_inner_side_wound_only_within_its_angles():
    s, m, _, v = _torus()
    analysis = analyse(s)
    assert len(analysis.regions) == 1
    region = analysis.regions[0]
    assert region.bend and region.depth < 0.5
    assert (v[region.faces] > np.pi / 2).all()  # the inner side
    # Analytic at the inner equator (v = pi, spine tangent along d1): the directions
    # within theta0 of the spine tangent bridge (normal curvature above tol).
    k1, k2 = 1 / (m.R - m.r), -1 / m.r
    theta0 = np.degrees(np.arctan(np.sqrt((k1 - TOL) / (TOL - k2))))
    assert region.blocked.shape == (1, 2)
    np.testing.assert_allclose(region.blocked[0], [-theta0, theta0], atol=1.0)
    assert region.text == (
        "wind only with α in [-90, -17] ∪ [17, 90] or declare a non-wind area"
    )
    assert "1: bend region, stations " in analysis.summary()
