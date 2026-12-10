"""The committed synthetic mandrels of notebook 02 (P0) and their reference helper.

The dataset is checked once here, so that later known-answer tests (P1-P4) cannot
fail because of a broken mandrel. Expected values come from the notebook's
mandrel table, not from the generator.
"""

import numpy as np
import planning_reference as ref
import pytest

MANDRELS = ["cylinder", "elliptic", "vessel", "torus", "dimple"]

# Parameters every truth.json of a shape type must hold (notebook 02, P0 Specs).
REQUIRED = {
    "cylinder": {"radius", "length"},
    "elliptic": {"semi_axis_x", "semi_axis_z", "length"},
    "vessel": {"radius", "cylinder_length", "dome_radius", "polar_opening_radius"},
    "torus": {"bend_radius", "tube_radius", "sweep_deg"},
    "dimple": {"radius", "length", "sphere_radius", "depth", "centre"},
}


def _edges(faces):
    e = np.sort(
        np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1
    )
    edges, counts = np.unique(e, axis=0, return_counts=True)
    return edges, counts


@pytest.mark.parametrize("name", MANDRELS)
def test_truth_holds_every_parameter(name):
    m = ref.load(name)
    assert REQUIRED[m.shape] <= set(m.params)
    assert np.allclose(m.axis_point, [0, 0, 0])
    assert np.allclose(m.axis_dir, [0, 1, 0])
    assert m.truth["normals"] == "outward"


@pytest.mark.parametrize("name", MANDRELS)
def test_mesh_is_closed_except_at_its_open_edges(name):
    m = ref.load(name)
    vertices, faces = m.mesh()
    edges, counts = _edges(faces)
    assert counts.max() == 2  # no edge shared by more than two faces
    boundary = np.unique(edges[counts == 1])
    assert len(boundary) > 0
    assert m.on_open_edge(vertices[boundary]).all()


@pytest.mark.parametrize("name", MANDRELS)
def test_vertices_lie_on_the_exact_surface(name):
    m = ref.load(name)
    vertices, _ = m.mesh()
    assert m.distance(vertices).max() < 0.001


@pytest.mark.parametrize("name", MANDRELS)
def test_faces_point_outwards_within_half_a_degree(name):
    m = ref.load(name)
    vertices, faces = m.mesh()
    tri = vertices[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    exact = m.normal(tri.mean(axis=1))
    angle = np.degrees(np.arccos(np.clip(np.sum(n * exact, axis=1), -1, 1)))
    assert angle.max() < 0.5


def test_cylinder_clairaut_constant_is_radius_times_sin_alpha():
    m = ref.load("cylinder")
    r = 50.0  # notebook: circular cylinder r 50
    theta = np.radians([0.0, 37.0, 200.0])
    p = np.stack([r * np.cos(theta), [10.0, 150.0, 390.0], r * np.sin(theta)], axis=1)
    axial = np.array([0.0, 1.0, 0.0])
    around = np.stack([-np.sin(theta), np.zeros(3), np.cos(theta)], axis=1)
    for alpha in (0.0, 30.0, 55.0, 90.0):
        a = np.radians(alpha)
        d = np.cos(a) * axial + np.sin(a) * around
        assert np.allclose(m.clairaut(p, d), r * np.sin(a), atol=1e-9)


def test_cylinder_principal_curvatures():
    m = ref.load("cylinder")
    p = np.array([[50.0, 100.0, 0.0], [0.0, 300.0, -50.0]])
    k1, k2, d1, _ = m.principal(p)
    assert np.allclose(k1, 0.0)  # straight along the axis
    assert np.allclose(k2, -1 / 50)  # convex around: negative (concave positive)
    assert np.allclose(np.abs(d1 @ [0, 1, 0]), 1.0)


def test_elliptic_perimeter_matches_ramanujan():
    m = ref.load("elliptic")
    a, b = 60.0, 40.0  # notebook: semi-axes 60 x 40
    h = ((a - b) / (a + b)) ** 2
    ramanujan = np.pi * (a + b) * (1 + 3 * h / (10 + np.sqrt(4 - 3 * h)))
    assert abs(m.perimeter - ramanujan) < 1e-6


def test_elliptic_unrolled_line_closes_after_one_revolution():
    m = ref.load("elliptic")
    s = np.array([0.0, 17.0, 120.0, 250.0])
    y = np.array([5.0, 50.0, 200.0, 333.0])
    assert np.allclose(m.unroll(m.roll(s, y)), np.stack([s, y], -1), atol=1e-9)
    # A line at alpha to the axis advances P / tan(alpha) per revolution and
    # returns to the same place around the ellipse.
    alpha = np.radians(35.0)
    advance = m.perimeter / np.tan(alpha)
    start = m.roll(s, y)
    after = m.roll(s + m.perimeter, y + advance)
    assert np.allclose(after - start, [0.0, advance, 0.0], atol=1e-9)
    assert m.distance(start).max() < 1e-9


def test_vessel_is_open_only_at_its_two_polar_openings():
    m = ref.load("vessel")
    vertices, faces = m.mesh()
    edges, counts = _edges(faces)
    boundary = vertices[np.unique(edges[counts == 1])]
    rho = np.hypot(boundary[:, 0], boundary[:, 2])
    assert np.allclose(rho, 15.0, atol=1e-3)  # notebook: polar openings r0 15
    assert set(np.round(np.sign(boundary[:, 1] - 150.0))) == {-1.0, 1.0}  # both ends


def test_vessel_clairaut_constant_on_a_dome():
    m = ref.load("vessel")
    # Notebook: cylinder r 50, y = 0 ... 300, hemispherical domes beyond.
    for phi, centre_y, side in ((40.0, 0.0, -1.0), (65.0, 300.0, 1.0)):
        f = np.radians(phi)  # latitude on the dome, 0 at the equator
        r = 50 * np.cos(f)
        p = np.array([r, centre_y + side * 50 * np.sin(f), 0.0])
        meridian = np.array([-np.sin(f), side * np.cos(f), 0.0])  # towards the pole
        parallel = np.array([0.0, 0.0, 1.0])
        for alpha in (10.0, 45.0, 80.0):
            a = np.radians(alpha)
            d = np.cos(a) * meridian + np.sin(a) * parallel
            assert m.distance(p[None])[0] < 1e-9
            assert np.isclose(m.clairaut(p[None], d[None])[0], r * np.sin(a))


def test_vessel_turnaround_radius_carries_the_cylinder_geodesic_constant():
    """A geodesic at alpha on the cylinder turns where it runs along a parallel."""
    m = ref.load("vessel")
    for alpha in (20.0, 45.0):
        a = np.radians(alpha)
        on_cyl = np.array([[50.0, 150.0, 0.0]])
        d_cyl = np.array([[0.0, np.cos(a), np.sin(a)]])
        r = m.turnaround_radius(alpha)
        f = np.arccos(r / 50.0)  # latitude of that radius on the dome
        turn = np.array([[r, 300.0 + 50.0 * np.sin(f), 0.0]])
        along_parallel = np.array([[0.0, 0.0, 1.0]])
        assert m.distance(turn)[0] < 1e-9
        c = m.clairaut(on_cyl, d_cyl)[0]
        assert np.isclose(m.clairaut(turn, along_parallel)[0], c)


# Torus of the notebook: bend radius 400, tube 40, 60 deg sweep, chord on the Y axis
# (y = 0 ... 400), bend bulging towards -Z. u: angle along the bend (0 in the
# middle), v: angle around the tube (0 on the outer side).
R_BEND, R_TUBE = 400.0, 40.0
CENTRE = np.array([0.0, 200.0, R_BEND * np.cos(np.radians(30.0))])


def _torus(u, v):
    e_rho = np.stack(np.broadcast_arrays(0.0, np.sin(u), -np.cos(u)), -1)
    e_x = np.stack(np.broadcast_arrays(1.0, 0.0 * u, 0.0 * u), -1)
    rho = R_BEND + R_TUBE * np.cos(v)
    return CENTRE + rho[..., None] * e_rho + R_TUBE * np.sin(v)[..., None] * e_x


def _uv_grid():
    u, v = np.meshgrid(
        np.radians(np.linspace(-25, 25, 6)), np.radians(np.arange(0, 360, 30))
    )
    return u.ravel(), v.ravel()


def test_torus_chord_lies_on_the_y_axis_and_bulges_to_minus_z():
    m = ref.load("torus")
    vertices, _ = m.mesh()
    assert m.distance(_torus(np.radians([-30.0, 30.0]), np.zeros(2))).max() < 1e-9
    assert vertices[:, 2].min() < -50.0  # outer side of the bend below the chord


def test_torus_normal_curvature_matches_the_second_fundamental_form():
    m = ref.load("torus")
    u, v = _uv_grid()
    h = 1e-4
    xu = (_torus(u + h, v) - _torus(u - h, v)) / (2 * h)
    xv = (_torus(u, v + h) - _torus(u, v - h)) / (2 * h)
    xuu = (_torus(u + h, v) - 2 * _torus(u, v) + _torus(u - h, v)) / h**2
    xvv = (_torus(u, v + h) - 2 * _torus(u, v) + _torus(u, v - h)) / h**2
    xuv = (
        _torus(u + h, v + h)
        - _torus(u + h, v - h)
        - _torus(u - h, v + h)
        + _torus(u - h, v - h)
    ) / (4 * h * h)
    p = _torus(u, v)
    n = m.normal(p)
    for a, b in ((1.0, 0.0), (0.0, 1.0), (1.0, 3.0), (2.0, -1.0)):
        d = a * xu + b * xv
        two = (
            a * a * np.sum(xuu * n, -1)
            + 2 * a * b * np.sum(xuv * n, -1)
            + b * b * np.sum(xvv * n, -1)
        )
        # II / I with the outward normal: concave positive.
        direct = two / np.sum(d * d, -1)
        assert np.allclose(m.kappa_n(p, d), direct, atol=1e-6)


def test_torus_gaussian_curvature_is_negative_exactly_on_the_inner_half():
    m = ref.load("torus")
    u, v = _uv_grid()
    inner = np.cos(v) < -1e-9
    outer = np.cos(v) > 1e-9
    k = m.gaussian(_torus(u, v))
    assert (k[inner] < 0).all() and (k[outer] > 0).all()


def test_torus_clairaut_constant_about_the_torus_axis():
    m = ref.load("torus")
    u, v = _uv_grid()
    p = _torus(u, v)
    rho = R_BEND + R_TUBE * np.cos(v)
    # The parallel, i.e. the spine tangent.
    along = np.stack(np.broadcast_arrays(0.0, np.cos(u), np.sin(u)), -1)
    n = m.normal(p)
    across = np.cross(n, along)
    for alpha in (0.0, 30.0, 70.0):
        a = np.radians(alpha)
        d = np.cos(a) * along + np.sin(a) * across
        assert np.allclose(m.clairaut(p, d), rho * np.cos(a))


def test_torus_geodesic_curvature_of_a_constant_angle_path():
    """kappa_g of the path at constant alpha to the parallels, from a walked curve."""
    m = ref.load("torus")
    for v0, alpha in ((0.3, 40.0), (2.5, 65.0), (4.0, 20.0)):
        a = np.radians(alpha)

        # Walk the curve: du/ds = cos(a) / rho, dv/ds = sin(a) / r (RK4, 0.05 mm steps).
        def rate(uv, a=a):
            return np.array(
                [np.cos(a) / (R_BEND + R_TUBE * np.cos(uv[1])), np.sin(a) / R_TUBE]
            )

        uv, ds, pts = np.array([0.0, v0]), 0.05, []
        for _ in range(3):
            pts.append(_torus(*uv))
            k1 = rate(uv)
            k2 = rate(uv + ds / 2 * k1)
            k3 = rate(uv + ds / 2 * k2)
            k4 = rate(uv + ds * k3)
            uv = uv + ds / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        p0, p1, p2 = pts
        t = (p2 - p0) / (2 * ds)
        curv = (p2 - 2 * p1 + p0) / ds**2
        n = m.normal(p1[None])[0]
        kg = curv @ np.cross(n, t)  # Fu et al. 2017: b = n x t
        assert np.isclose(m.kappa_g_constant_angle(p1[None], alpha)[0], kg, atol=1e-5)


# Dimple of the notebook: cylinder r 50, sphere radius 20, depth 5, at y = 200 on +Z.
SPHERE = np.array([0.0, 200.0, 50.0 - 5.0 + 20.0])


def _cap_faces(vertices, faces):
    """Faces of the spherical cap: their vertices lie on the sphere."""
    on_sphere = np.abs(np.linalg.norm(vertices - SPHERE, axis=1) - 20.0) < 1e-3
    return on_sphere[faces].all(axis=1)


def test_dimple_cap_normals_point_towards_the_sphere_centre():
    m = ref.load("dimple")
    vertices, faces = m.mesh()
    cap = _cap_faces(vertices, faces)
    assert cap.sum() > 1000
    tri = vertices[faces[cap]]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    assert (np.sum(n * (SPHERE - tri.mean(axis=1)), axis=1) > 0).all()


def test_dimple_rim_is_an_exact_closed_edge_loop():
    m = ref.load("dimple")
    vertices, faces = m.mesh()
    cap = _cap_faces(vertices, faces)
    rim = np.intersect1d(np.unique(faces[cap]), np.unique(faces[~cap]))
    p = vertices[rim]
    assert len(rim) >= 100
    # On the cylinder and on the sphere.
    assert np.abs(np.hypot(p[:, 0], p[:, 2]) - 50.0).max() < 1e-3
    assert np.abs(np.linalg.norm(p - SPHERE, axis=1) - 20.0).max() < 1e-3
    # Closed loop: every rim vertex has exactly two rim neighbours along cap/cylinder edges.
    edges, _ = _edges(faces[cap])
    loop = edges[np.isin(edges, rim).all(axis=1)]
    assert (np.bincount(loop.ravel(), minlength=len(vertices))[rim] == 2).all()
    assert np.allclose(m.distance(m.rim(64)), 0.0, atol=1e-9)


def test_dimple_depth_is_five_millimetres():
    m = ref.load("dimple")
    vertices, _ = m.mesh()
    depth = 50.0 - np.hypot(vertices[:, 0], vertices[:, 2])
    assert abs(depth.max() - 5.0) < 1e-3
    assert np.isclose(m.depth, 5.0)
    k1, k2, _, _ = m.principal(np.array([[0.0, 200.0, 45.0]]))
    assert np.allclose([k1[0], k2[0]], 1 / 20.0)  # concave in every direction


def test_committed_dataset_stays_small():
    total = sum(f.stat().st_size for f in ref.DATA.rglob("*") if f.is_file())
    assert total < 20e6
