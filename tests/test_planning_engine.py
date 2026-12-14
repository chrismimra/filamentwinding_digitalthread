"""Path engine (notebook 02, P3): paths marched across the planning mesh.

Tests go from a mandrel file through `build_surface` to `march` and compare the path
with the exact answer of the mandrel (planning_reference). Planning mesh 1 mm (P0
convention); the surfaces are shared with the P1 and P2 tests.
"""

from dataclasses import replace

import numpy as np
import planning_reference as ref
import pytest
from scipy.spatial import cKDTree

from digital_thread.geometry import mesh_scene
from digital_thread.planning import march
from digital_thread.planning.engine import smooth_path
from digital_thread.touch_down import body_angle

Y0 = 150.0  # mm: start of the paths on the cylinders, at +X


def _body_angle(surface, path):
    return body_angle(path.points, surface.axis_point, surface.axis_dir)


def _assert_helix(surface, path, alpha, heading, length):
    """The path is the cylinder's geodesic: it runs its length at a constant alpha,
    towards `heading`, the body angle decreasing, and ends where the helix does."""
    r = ref.load("cylinder").r
    assert path.arc_length[-1] == pytest.approx(length)
    assert np.abs(np.abs(path.alpha) - alpha).max() < 0.1
    along = heading * length * np.cos(np.radians(alpha))
    around = np.degrees(length * np.sin(np.radians(alpha)) / r)
    phi = _body_angle(surface, path)
    assert path.points[-1, 1] - path.points[0, 1] == pytest.approx(along, abs=0.1)
    assert phi[-1] - phi[0] == pytest.approx(-around, abs=0.1)
    assert (np.diff(phi) <= 1e-6).all()


@pytest.mark.parametrize("heading", [1, -1])
@pytest.mark.parametrize("alpha", [10, 45, 80])
def test_cylinder_geodesic_is_a_helix(alpha, heading):
    s = ref.surface("cylinder")
    y = Y0 if heading == 1 else 400.0 - Y0
    path = march(s, [50.0, y, 0.0], alpha, heading, 200.0)
    _assert_helix(s, path, alpha, heading, 200.0)
    assert np.abs(path.alpha - heading * alpha).max() < 0.1  # P2's sign


def test_elliptic_geodesic_is_a_straight_line_unrolled():
    m = ref.load("elliptic")
    s = ref.surface("elliptic")
    path = march(s, [m.a, 20.0, 0.0], 45, 1, np.sqrt(2) * m.perimeter)
    s_y = m.unroll(path.points)
    arc = path.arc_length / np.sqrt(2)
    around = np.mod(s_y[:, 0] - s_y[0, 0] - arc + 100, m.perimeter) - 100
    along = s_y[:, 1] - s_y[0, 1] - arc
    assert arc[-1] == pytest.approx(m.perimeter, abs=5)
    assert np.hypot(around, along).max() < 0.2


def test_vessel_geodesic_keeps_clairauts_constant():
    m = ref.load("vessel")
    path = march(ref.surface("vessel"), [m.r, Y0, 0.0], 45, 1, 1000.0)
    assert path.arc_length[-1] == pytest.approx(1000.0)
    rho = np.hypot(path.points[:, 0], path.points[:, 2])
    assert rho.min() < 1.01 * m.turnaround_radius(45)  # over the domes
    constant = rho * np.abs(np.sin(np.radians(path.alpha)))
    np.testing.assert_allclose(constant, m.turnaround_radius(45), rtol=0.005)


def test_start_is_snapped_and_its_distance_reported():
    s = ref.surface("cylinder")
    path = march(s, [53.0, Y0, 0.0], 45, 1, 50.0)
    np.testing.assert_allclose(path.points[0], [50.0, Y0, 0.0], atol=0.01)
    assert path.snap_distance == pytest.approx(3.0, abs=0.01)
    assert "3.00 mm" in path.summary()


def test_start_off_the_surface_or_in_the_non_wind_area_is_refused():
    with pytest.raises(ValueError, match="5.5. mm from the winding surface"):
        march(ref.surface("cylinder"), [55.55, Y0, 0.0], 45, 1, 50.0)
    m = ref.load("vessel")
    y = -np.sqrt(m.r**2 - 17.0**2)  # on the dome, 17 mm from the axis
    with pytest.raises(ValueError, match="non-wind area"):
        march(ref.surface("vessel"), [17.0, y, 0.0], 45, 1, 50.0)


@pytest.mark.parametrize(
    "inputs", [(-1, 1, 50.0), (91, 1, 50.0), (45, 0, 50.0), (45, 1, 0.0)]
)
def test_inputs_out_of_range_are_refused(inputs):
    with pytest.raises(ValueError):
        march(ref.surface("cylinder"), [50.0, Y0, 0.0], *inputs)


# Vertices and edges -------------------------------------------------------------


@pytest.mark.parametrize("heading", [1, -1])
@pytest.mark.parametrize("alpha", [0, 90])
def test_paths_along_edges_neither_stop_nor_loop(alpha, heading):
    # The cylinder's facets have edges along the axis and around it.
    s = ref.surface("cylinder")
    inside = np.flatnonzero(np.abs(s.vertices[:, 1] - 200) < 20)
    rng = np.random.default_rng(1)
    for v in rng.choice(inside, 3):
        path = march(s, s.vertices[v], alpha, heading, 150.0)
        _assert_helix(s, path, alpha, heading, 150.0)


def test_paths_aimed_at_vertices_neither_stop_nor_loop():
    s = ref.surface("cylinder")
    y = s.vertices[:, 1]
    inside = np.flatnonzero(np.abs(y - 100) < 20)
    rng = np.random.default_rng(2)
    for v in rng.choice(inside, 5):
        # A vertex ahead (heading +1, the body angle decreasing), in the unrolled
        # facets: equal chords, so the body angle is proportional to the distance.
        a, b = s.vertices[v], s.vertices
        turn = (np.arctan2(b[:, 2], b[:, 0]) - np.arctan2(a[2], a[0])) % (2 * np.pi)
        ahead = (y - a[1] > 2) & (y - a[1] < 10) & (turn > 0.05) & (turn < 0.3)
        w = rng.choice(np.flatnonzero(ahead))
        chord = _perimeter(s) * turn[w] / (2 * np.pi)
        alpha = np.degrees(np.arctan2(chord, y[w] - a[1]))
        path = march(s, a, alpha, 1, 150.0)
        assert _distance(s.vertices[w], path.points) < 0.1  # it meets the vertex
        _assert_helix(s, path, alpha, 1, 150.0)


def _distance(point, polyline):
    """Distance (mm) from a point to a polyline."""
    a, b = polyline[:-1], polyline[1:]
    t = np.clip(np.sum((point - a) * (b - a), 1) / np.sum((b - a) ** 2, 1), 0, 1)
    return np.linalg.norm(a + t[:, None] * (b - a) - point, axis=1).min()


def _perimeter(s):
    """Perimeter (mm) of the faceted cylinder at its open end y = 0."""
    ring = s.vertices[np.abs(s.vertices[:, 1]) < 1e-6]
    ring = ring[np.argsort(np.arctan2(ring[:, 2], ring[:, 0]))]
    return np.linalg.norm(ring - np.roll(ring, 1, axis=0), axis=1).sum()


def test_path_through_the_dome_vertices_stays_on_the_meridian():
    # Alpha 0 from a vertex of the cylinder part, over the dome to its non-wind area.
    s = ref.surface("vessel")
    v = np.argmin(np.linalg.norm(s.vertices - [50.0, 290.0, 0.0], axis=1))
    path = march(s, s.vertices[v], 0, 1, 200.0)
    normal = np.cross(s.axis_dir, s.vertices[v] - s.axis_point)
    off = (path.points - s.axis_point) @ normal / np.linalg.norm(normal)
    assert np.abs(off).max() < 0.01
    assert np.hypot(*path.points[-1, [0, 2]]) == pytest.approx(20.0, abs=1.0)


# Ends ---------------------------------------------------------------------------


@pytest.mark.parametrize("priority", ["geodesic", "angle"])
@pytest.mark.parametrize("alpha", [0, 45, 90])
def test_path_fails_at_an_open_edge(alpha, priority):
    s = ref.surface("cylinder")
    if alpha == 90:  # along the open end itself
        start = s.vertices[np.argmax(s.vertices[:, 1])]
    else:
        start = s.vertices[np.argmin(np.abs(s.vertices[:, 1] - 390))]
    path = march(s, start, alpha, 1, 50, priority=priority)
    assert path.failure == "surface edge"
    assert path.points[-1, 1] == pytest.approx(400.0, abs=1e-3)
    assert path.arc_length[-1] < 50
    x, y, z = path.points[-1]
    assert f"surface edge at ({x:.1f}, {y:.1f}, {z:.1f}) mm" in path.summary()


def test_path_fails_at_the_non_wind_area():
    s = ref.surface("vessel")
    path = march(s, [50.0, 290.0, 0.0], 10, 1, 500.0)
    assert path.failure == "non-wind area" and "non-wind area" in path.summary()
    assert np.hypot(*path.points[-1, [0, 2]]) == pytest.approx(20.0, abs=1.0)
    assert not s.nonwind[path.faces[:-1]].any()  # the last at the edge


def test_complete_path_has_no_failure():
    path = march(ref.surface("cylinder"), [50.0, Y0, 0.0], 45, 1, 50.0)
    assert path.failure is None and "complete" in path.summary()


@pytest.mark.parametrize("alpha", [20, 60, 85])
@pytest.mark.parametrize("end", [0.0, 400.0])
def test_path_runs_inward_from_a_vertex_of_the_open_edge(alpha, end):
    s = ref.surface("cylinder", None, 5.0)
    ring = s.vertices[np.abs(s.vertices[:, 1] - end) < 1e-6]
    for start in ring[::8]:
        path = march(s, start, alpha, 1 if end == 0 else -1, 30.0)
        assert path.failure is None
        assert path.arc_length[-1] == pytest.approx(30.0)


# Slippage and bridging ------------------------------------------------------------


def test_geodesic_on_the_cylinder_does_not_slip():
    path = march(ref.surface("cylinder"), [50.0, Y0, 0.0], 45, 1, 200.0)
    assert np.abs(path.lam).max() < 0.01
    assert not path.slips.any() and not path.bridges.any()
    assert (path.mu == 0.2).all()
    assert "0 slipping, 0 bridging points" in path.summary()


@pytest.mark.parametrize("heading", [1, -1])
@pytest.mark.parametrize("slip", [0.1, -0.1, 0.3])
def test_set_slip_changes_cot_alpha_linearly(slip, heading):
    s, r = ref.surface("cylinder"), ref.load("cylinder").r
    path = march(s, [50.0, 200.0, 0.0], 45, heading, 150.0, slip=slip)
    assert path.failure is None
    cot = heading + slip * path.arc_length / r  # kappa_g = lambda kappa_n
    exact = np.degrees(np.arctan2(1.0, cot))  # in (0, 180)
    error = (path.alpha - exact + 90) % 180 - 90
    assert np.abs(error).max() < 0.5
    inner = (path.arc_length > 4) & (path.arc_length < 146)
    np.testing.assert_allclose(path.lam[inner], slip, atol=0.02)
    assert (path.slips[inner] == (abs(slip) > 0.2)).all()


@pytest.mark.parametrize(("slip", "slips"), [(0.203, False), (0.206, True)])
def test_slip_flag_allows_2_percent_over_mu(slip, slips):
    # P4: the window averaging of lambda must not flag a turnaround at mu.
    path = march(ref.surface("cylinder"), [50.0, 200.0, 0.0], 45, 1, 60.0, slip=slip)
    inner = (path.arc_length > 4) & (path.arc_length < 56)
    assert (path.slips[inner] == slips).all()


def test_almost_flat_points_take_the_flatness_tolerance_as_curvature():
    # Along the cylinder kappa_n is 0: -tau is used, so the path turns by -lambda tau.
    path = march(
        ref.surface("cylinder"), [50.0, 100.0, 0.0], 0, 1, 200.0, slip=0.2, mu=(0.3, 1)
    )
    expected = -np.degrees(0.2 * 0.0005 * path.arc_length)
    np.testing.assert_allclose(path.alpha, expected, atol=0.01)
    inner = (path.arc_length > 4) & (path.arc_length < 196)
    np.testing.assert_allclose(path.lam[inner], 0.2, atol=0.01)


@pytest.mark.parametrize("slip", [None, 0.2])
def test_bridging_path_over_the_dimple(slip):
    s, m = ref.surface("dimple"), ref.load("dimple")
    start = [10.0, 175.0, np.sqrt(m.r**2 - 100)]
    path = march(s, start, 5, 1, 60.0, slip=slip)
    clear = cKDTree(m.rim(4000)).query(path.points)[0] > s.settings["fit_radius"]
    cap = m._on_cap(path.points)[0]
    assert (cap & clear).sum() > 4  # samples 2 mm apart
    np.testing.assert_array_equal(path.bridges[clear], cap[clear])
    np.testing.assert_array_equal(np.isnan(path.lam), path.bridges)
    assert not path.slips[cap & clear].any()
    # Where it bridges the path does not turn: a great circle of the cap.
    q = path.points[cap & clear] - m.c
    assert np.linalg.svd(q)[1][2] / np.sqrt(len(q)) < 0.05


def test_friction_is_tow_on_tow_on_recorded_tows():
    s = ref.surface("cylinder")
    s = replace(s, thickness=s.thickness.copy(), tow_count=s.tow_count.copy())
    t = np.linspace(0, 2 * np.pi, 200)
    s.add_tow(np.stack([50 * np.cos(t), 0 * t + 180, 50 * np.sin(t)], 1), 10.0, 0.1)
    path = march(s, [50.0, Y0, 0.0], 45, 1, 100.0, slip=0.17)
    tow = np.abs(path.points[:, 1] - 180)
    assert (path.mu[tow < 4] == 0.15).all() and (path.mu[tow > 6] == 0.2).all()
    inner = (path.arc_length > 4) & (path.arc_length < 96)
    assert path.slips[tow < 4].all() and not path.slips[(tow > 6) & inner].any()


def test_friction_is_tow_on_tow_on_a_facet_entered_again():
    s = ref.surface("cylinder")
    path = march(s, [50.0, Y0 + 0.3, 0.0], 90, 1, 500.0, mu=(0.3, 0.1))  # hoop
    around = _perimeter(s)
    assert (path.mu[path.arc_length < around - 2] == 0.3).all()
    assert (path.mu[path.arc_length > around + 2] == 0.1).all()


# Angle priority -------------------------------------------------------------------


@pytest.mark.parametrize("heading", [1, -1])
@pytest.mark.parametrize("alpha", [0, 45, 90])
def test_angle_priority_on_the_cylinder(alpha, heading):
    s = ref.surface("cylinder")
    for start in (
        [50.0, 200.0, 0.0],
        s.vertices[np.argmin(np.abs(s.vertices[:, 1] - 190))],
    ):
        path = march(s, start, alpha, heading, 180.0, priority="angle", mu=(10, 10))
        _assert_helix(s, path, alpha, heading, 180.0)
        assert np.abs(path.lam).max() < 0.01
        assert not path.slips.any()


def _torus_kappa_g(m, points, alpha, heading):
    """Exact geodesic curvature (towards n x tangent) of the path at the constant
    angle alpha to the spine of the exact torus: Liouville, d phi / ds + the term of
    the parallels, phi the angle from the parallel to the path (counter-clockwise).
    Also the path's direction."""

    def direction(p):
        n, y = m.normal(p), p[:, 1]
        t = m.section_centroid(y + 1e-3) - m.section_centroid(y - 1e-3)
        t = ref._unit(t - np.sum(t * n, 1)[:, None] * n)
        a = np.radians(alpha)
        return heading * np.cos(a) * t + np.sin(a) * np.cross(n, t), n

    def phi(p):
        d, n = direction(p)
        e = m.principal(p)[2]  # along the parallel
        return np.arctan2(np.sum(n * np.cross(e, d), 1), np.sum(e * d, 1))

    def on_torus(p):
        spine = m._frame(p)[4]
        return spine + m.r * ref._unit(p - spine)

    p = on_torus(points)
    d, _ = direction(p)
    h = 0.01  # mm
    turn = phi(on_torus(p + h * d)) - phi(on_torus(p - h * d))
    turn = (turn + np.pi) % (2 * np.pi) - np.pi
    return turn / (2 * h) + m.kappa_g_constant_angle(p, np.degrees(phi(p))), d, p


# P1's spine of the faceted torus wiggles by up to 0.14 deg (its centroids ripple by
# 0.002 mm with the STL's 7.7 mm bend facets, and the smoothing spline keeps that). A
# path holding 45 deg to it wiggles along, so its lambda is off by up to 0.044. With
# the exact spine tangents the engine meets the tolerance everywhere.
BUILT = [
    pytest.param(a, "built", marks=[pytest.mark.xfail(strict=True)] * (a == 45))
    for a in (0, 30, 45, 60, 90)
]


@pytest.mark.parametrize("heading", [1, -1])
@pytest.mark.parametrize(
    ("alpha", "spine"), [(a, "exact") for a in (0, 30, 45, 60, 90)] + BUILT
)
@pytest.mark.parametrize("side", ["outer", "inner"])  # of the bend
def test_angle_priority_on_the_torus_has_the_analytic_slippage(
    alpha, spine, heading, side
):
    m, s = ref.load("torus"), ref.surface("torus", None, 5.0)
    if spine == "exact":
        y = s.spine_stations
        t = m.section_centroid(y + 1e-3) - m.section_centroid(y - 1e-3)
        s = replace(s, spine_tangents=ref._unit(t))
    y = 200.0 - 80.0 * heading
    centre = m.section_centroid([y])[0]
    ahead = cKDTree(s.vertices).query(
        centre + np.array([30.0, 0.0, 30.0 * (-1 if side == "outer" else 1)])
    )[1]
    # Friction does not limit it: the path at the constant angle to the spine.
    path = march(
        s, s.vertices[ahead], alpha, heading, 150.0, priority="angle", mu=(10, 10)
    )
    assert path.failure is None
    if alpha == 0 and side == "inner":
        # Concave along the bend: nothing presses the tow on, the path runs as a
        # geodesic and leaves the angle; no known answer.
        assert np.abs(path.alpha).max() > 1.0
        return
    assert np.abs(np.abs(path.alpha) - alpha).max() < 1.0
    kappa_g, d, p = _torus_kappa_g(m, path.points, alpha, heading)
    kappa_n = m.kappa_n(p, d)
    steep = np.abs(kappa_n) > 0.01
    if alpha >= 45:
        assert steep.sum() > 20
    error = np.abs(path.lam - kappa_g / kappa_n)[steep]
    if steep.any():
        assert error.max() < 0.02
    sure = np.abs(kappa_n) > 0.001
    np.testing.assert_array_equal(path.bridges[sure], (kappa_n > 0.0005)[sure])


@pytest.mark.parametrize("heading", [1, -1])
def test_angle_priority_turns_only_as_far_as_friction_allows(heading):
    # Holding 45 deg to the torus's spine needs |lambda| up to about 0.15.
    s = ref.surface("torus", None, 5.0)
    start = [30.0, 200.0, ref.load("torus").section_centroid([200.0])[0, 2] - 30.0]
    free, held = (
        march(s, start, 45, heading, 250.0, priority="angle", mu=(mu, mu))
        for mu in (10, 0.05)
    )
    assert np.nanmax(np.abs(free.lam)) > 0.1
    assert np.nanpercentile(held.ratio, 95) <= 1.05
    assert np.nanmax(held.ratio) <= 1.25  # by the averaging over a tow width
    assert np.abs(np.abs(held.alpha) - 45).max() > 2  # it cannot hold the angle


def _bent_prism(folder):
    """An STL: a square tube (100 mm wide) about +Y, y = 0 ... 300, its sections
    shifted along x by y^2 / 2000, so that its top face z = 50 is flat but the spine
    bends; open ends, outward triangles."""
    y = np.arange(0.0, 301.0, 10.0)
    c = y**2 / 2000
    corners = [(-50, -50), (50, -50), (50, 50), (-50, 50)]  # (x, z) ccw about +Y
    rings = np.stack([np.stack([c + x, y, 0 * y + z], 1) for x, z in corners], 1)
    vertices = rings.reshape(-1, 3)
    triangles = []
    for i in range(len(y) - 1):
        for k in range(4):
            a, b = 4 * i + k, 4 * i + (k + 1) % 4
            triangles += [(a, a + 4, b), (b, a + 4, b + 4)]
    import open3d as o3d

    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(vertices),
        o3d.utility.Vector3iVector(np.array(triangles, dtype=np.int32)),
    )
    mesh.compute_triangle_normals()
    o3d.io.write_triangle_mesh(str(folder / "prism.stl"), mesh)
    return folder / "prism.stl"


def test_angle_priority_runs_straight_on_a_flat_face(tmp_path):
    from digital_thread.planning import build_surface

    s = build_surface(_bent_prism(tmp_path), ((0, 0, 0), (0, 1, 0)), None)
    assert np.abs(s.face_normals[s.face_normals[:, 2] > 0.9] - [0, 0, 1]).max() < 1e-9
    # 50 mm: clear of the top face's edges by more than the fit radius.
    path = march(s, [0.0, 100.0, 50.0], 30, 1, 50.0, priority="angle", mu=(10, 10))
    assert np.abs(path.points[:, 2] - 50).max() < 1e-9  # on the top face
    chord = path.points[-1] - path.points[0]
    off = np.cross(path.points - path.points[0], chord / np.linalg.norm(chord))
    assert np.linalg.norm(off, axis=1).max() < 1e-6  # straight
    # The spine (slope y / 1000) turns clockwise about +Z under it: alpha grows.
    turned = np.degrees(np.arctan(path.points[[0, -1], 1] / 1000))
    assert path.alpha[0] == pytest.approx(30.0)
    assert path.alpha[-1] == pytest.approx(30.0 + (turned[1] - turned[0]), abs=0.3)
    assert (path.lam == 0).all() and not path.slips.any()


def test_angle_priority_excludes_a_set_slip():
    s = ref.surface("cylinder")
    with pytest.raises(ValueError, match="slip"):
        march(s, [50.0, Y0, 0.0], 45, 1, 50.0, priority="angle", slip=0.1)
    with pytest.raises(ValueError, match="priority"):
        march(s, [50.0, Y0, 0.0], 45, 1, 50.0, priority="Angle")


# Banana2 ------------------------------------------------------------------------


def test_banana2_paths_run_their_length_and_repeat(banana2_surface):
    s = banana2_surface
    # Top, side and bottom of the body at y = 50; the last one meets the non-wind
    # area round the axis at the body's end face (y = 700).
    starts = [0, 50, 20], [79, 50, -93], [-80, 50, -51], [70, 50, -115]
    for start in starts:
        path, again = (march(s, start, 45, 1, 800.0) for _ in range(2))
        if path.failure:
            assert start == starts[-1] and path.points[-1, 1] > 697
            assert path.failure == "non-wind area"
        else:
            assert path.arc_length[-1] == pytest.approx(800.0)
        assert np.abs(path.alpha[0] - 45) < 0.1
        for name in ("points", "normals", "faces", "arc_length", "alpha"):
            np.testing.assert_array_equal(getattr(path, name), getattr(again, name))


@pytest.mark.xfail(
    strict=True,
    reason="P3 box open: on Banana2's rounded end (y 699 to 701) the path turns "
    "5 to 11 deg per 4 to 5 mm facet step; the 5 mm facets' sagitta there is about "
    "0.1 mm and the smooth path lies up to 0.13 mm off them",
)
def test_banana2_smooth_paths_stay_within_0_1_mm_of_the_facets(banana2_surface):
    s = banana2_surface
    scene = mesh_scene(s.vertices, s.faces)
    for start in [0, 50, 20], [79, 50, -93], [-80, 50, -51], [70, 50, -115]:
        path = march(s, start, 45, 1, 800.0)
        distance = scene.compute_distance(path.points.astype(np.float32)).numpy()
        assert distance.max() < 0.1  # the smooth path leaves the facets (Specs)


@pytest.mark.parametrize("alpha", [0, 45, 90])
@pytest.mark.parametrize("heading", [1, -1])
def test_banana2_angle_priority_runs_and_repeats(alpha, heading, banana2_surface):
    s = banana2_surface
    start = [0, 50, 20] if heading == 1 else [0, 550, 20]
    path, again = (
        march(s, start, alpha, heading, 400.0, priority="angle") for _ in range(2)
    )
    assert path.failure or path.arc_length[-1] == pytest.approx(400.0)
    assert path.failure is None or path.arc_length[-1] < 400.0
    for name in ("points", "alpha", "lam", "mu", "slips", "bridges"):
        np.testing.assert_array_equal(getattr(path, name), getattr(again, name))


def _assert_not_trapped(s, path):
    """No point is met again (further on than 1 mm) before the path has gone round
    the mandrel."""
    phi, arc = _body_angle(s, path), path.arc_length
    last = {}
    for i, point in enumerate(map(tuple, path.points.round(5))):
        j = last.get(point, i)
        assert arc[i] - arc[j] < 1 or phi[j] - phi[i] > 180
        last[point] = i


def test_usage_path_runs_its_length_without_being_trapped(banana2_surface):
    # It used to run onto the body's end face and back and forth there.
    s = banana2_surface
    path = march(s, [0, 50, 20], 45, 1, 1500.0, priority="angle")
    _assert_not_trapped(s, path)
    assert path.failure is None and path.arc_length[-1] == pytest.approx(1500.0)


@pytest.mark.parametrize("alpha", [0, 20, 45, 70, 90])
def test_angle_priority_paths_are_never_trapped(alpha, banana2_surface):
    s = banana2_surface
    rng = np.random.default_rng(alpha)
    c = s.vertices[s.faces].mean(axis=1)
    for f in rng.choice(np.flatnonzero(~s.nonwind), 6):
        path = march(s, c[f], alpha, rng.choice([1, -1]), 2000.0, priority="angle")
        _assert_not_trapped(s, path)
        assert path.failure or path.arc_length[-1] == pytest.approx(2000.0)


def test_smooth_path_keeps_a_crease():
    # Two straight legs at right angles, as over the edge of a body's end face: the
    # spline must not cut the corner.
    t = np.linspace(0, 20, 11)
    leg = np.stack([t, 0 * t, 0 * t], 1)
    points = np.concatenate([leg, [20, 0, 0] + leg[1:, [1, 0, 2]]])
    arc = np.linspace(0, 40, 21)
    samples, tangents, at = smooth_path(points, arc, 2.0, 0.015, 30.0)
    np.testing.assert_allclose(at, arc)
    np.testing.assert_allclose(samples, points, atol=1e-6)
    np.testing.assert_allclose(
        tangents[[0, 10, 11, -1]],
        [[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0]],
        atol=1e-6,
    )
