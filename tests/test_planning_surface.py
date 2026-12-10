"""Winding surface (notebook 02, P1) from the synthetic STL mandrels.

Tests go from a mandrel file to the `Surface` through `build_surface` and check
only what later slices rely on, against the exact values of the reference helper.
Planning mesh 1 mm (P0 convention).
"""

import json

import numpy as np
import planning_reference as ref
import pytest

from digital_thread.planning import Surface, build_surface, summary
from digital_thread.planning.spine import spine_curve

MESH = 1.0  # mm, known-answer tests
R_NONWIND = 20.0  # mm: covers the vessel's polar openings (radius 15)
SURFACES = {}


def surface(name, r_nonwind=R_NONWIND, mesh_size=MESH):
    """The surface of a synthetic mandrel, built once per test session."""
    key = (name, r_nonwind, mesh_size)
    if key not in SURFACES:
        m = ref.load(name)
        SURFACES[key] = build_surface(
            m.folder / "mesh.stl",
            (m.axis_point, m.axis_dir),
            r_nonwind,
            mesh_size=mesh_size,
        )
    return SURFACES[key]


def _rho(points):
    """Distance from the winding axis of the synthetic mandrels (+Y through 0)."""
    return np.hypot(points[..., 0], points[..., 2])


@pytest.mark.parametrize("name", ["cylinder", "elliptic", "vessel", "torus", "dimple"])
def test_planning_mesh_lies_within_0_05_mm_of_the_exact_surface(name):
    s = surface(name)
    m = ref.load(name)
    assert m.distance(s.vertices).max() < 0.05
    assert m.distance(s.vertices[s.faces].mean(axis=1)).max() < 0.05


@pytest.mark.parametrize("name", ["cylinder", "vessel", "torus"])
def test_no_edge_is_longer_than_the_mesh_size(name):
    s = surface(name)
    tri = s.vertices[s.faces]
    lengths = np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2)
    assert lengths.max() <= MESH


@pytest.mark.parametrize("name", ["vessel", "torus"])
def test_faces_still_point_outwards(name):
    s = surface(name)
    tri = s.vertices[s.faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    assert (np.sum(n * ref.load(name).normal(tri.mean(axis=1)), axis=1) > 0).all()


def test_planning_mesh_is_closed_except_at_the_open_edges():
    s = surface("cylinder")
    e = np.sort(s.faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    assert counts.max() == 2  # no T-junctions from the splitting


@pytest.mark.parametrize("name", ["cylinder", "vessel"])
@pytest.mark.parametrize("r", [20.0, 50.5])
def test_non_wind_mask_is_exact_away_from_the_radius(name, r):
    s = surface(name, r)
    rho = _rho(s.vertices[s.faces].mean(axis=1))
    clear = np.abs(rho - r) > 1.0
    assert np.array_equal(s.nonwind[clear], rho[clear] < r)


def test_no_non_wind_radius_gives_an_empty_mask():
    s = surface("cylinder", None, mesh_size=5.0)  # no known answer: coarse is enough
    assert not s.nonwind.any()


def test_cylinder_open_ends_are_surface_edges():
    s = surface("cylinder")
    m = ref.load("cylinder")
    ends = s.vertices[s.surface_edges]
    assert m.on_open_edge(ends).all()
    y = ends[..., 1]
    for end in (0.0, m.length):  # both rings, all the way round
        ring = ends[np.abs(y - end).max(axis=1) < 1e-3]
        assert np.linalg.norm(ring[:, 0] - ring[:, 1], axis=1).sum() == pytest.approx(
            2 * np.pi * m.r, rel=1e-3
        )


def test_vessel_polar_openings_inside_the_non_wind_cylinder_give_no_surface_edges():
    assert len(surface("vessel").surface_edges) == 0
    # Without the non-wind area the polar openings are surface edges.
    assert len(surface("vessel", None, mesh_size=5.0).surface_edges) > 0


def test_axis_from_a_calibration_bundle(tmp_path):
    point, direction = [1.0, 2.0, 3.0], [0.0, 2.0, 0.0]
    (tmp_path / "calibration.json").write_text(
        json.dumps({"axis_point": point, "axis_dir": direction})
    )
    m = ref.load("cylinder")
    s = build_surface(m.folder / "mesh.stl", tmp_path, None, mesh_size=20)
    assert np.allclose(s.axis_point, point)
    assert np.allclose(s.axis_dir, [0, 1, 0])


def test_no_axis_is_an_error(tmp_path):
    stl = ref.load("cylinder").folder / "mesh.stl"
    with pytest.raises(ValueError, match="axis"):
        build_surface(stl, None, None)
    with pytest.raises(FileNotFoundError, match="calibration"):
        build_surface(stl, tmp_path, None)  # folder without a calibration bundle


def test_save_load_round_trip_is_identical(tmp_path):
    s = surface("vessel")
    s.save(tmp_path / "surface.npz")
    loaded = Surface.load(tmp_path / "surface.npz")
    for name, value in vars(s).items():
        other = getattr(loaded, name)
        if isinstance(value, np.ndarray):
            assert value.dtype == other.dtype, name
            assert np.array_equal(value, other), name
        else:
            assert value == other, name


def test_input_hash_follows_the_inputs():
    m = ref.load("cylinder")
    stl, axis = m.folder / "mesh.stl", (m.axis_point, m.axis_dir)
    a = build_surface(stl, axis, 20.0, mesh_size=20)
    assert build_surface(stl, axis, 20.0, mesh_size=20).input_hash == a.input_hash
    assert build_surface(stl, axis, 25.0, mesh_size=20).input_hash != a.input_hash


def test_summary_names_faces_surface_edges_and_non_wind_share():
    text = summary(surface("cylinder"))
    assert f"{len(surface('cylinder').faces)} faces" in text
    assert "surface edges: 2 loops" in text
    assert "non-wind: 0.0 % of faces" in text
    assert f"spine: {len(surface('cylinder').spine_stations)} stations" in text


@pytest.mark.parametrize("name", ["cylinder", "elliptic", "vessel", "torus", "dimple"])
def test_visibility_keeps_every_face_of_the_synthetic_mandrels(name):
    # Dimple cap and torus inner side included: the planning mesh covers the STL.
    s = surface(name)
    v, f = ref.load(name).mesh()

    def area(vertices, faces):
        tri = vertices[faces]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        return np.linalg.norm(n, axis=1).sum() / 2

    assert area(s.vertices, s.faces) == pytest.approx(area(v, f), rel=1e-9)
    assert s.dropped == []


def _spine(s, axial):
    """Spine points and tangents of a surface at axial coordinates."""
    return spine_curve(s.spine_stations, s.spine_centroids, s.axis_point, s.axis_dir)(
        axial
    )


def _angle_deg(u, v):
    return np.degrees(np.arccos(np.clip(np.sum(u * v, axis=-1), -1, 1)))


def test_cylinder_spine_is_the_axis():
    s = surface("cylinder")
    assert s.spine_stations.min() <= 5 and s.spine_stations.max() >= 395
    y = np.linspace(-20, 420, 2000)  # beyond the end stations too (linear extension)
    points, tangents = _spine(s, y)
    assert _rho(points).max() < 0.5
    assert _rho(s.spine_centroids).max() < 0.5
    assert _angle_deg(tangents, ref.Y).max() < 0.1
    assert _angle_deg(s.face_tangents, ref.Y).max() < 0.1


def test_torus_spine_is_the_centroid_curve_of_the_sections():
    s = surface("torus")
    m = ref.load("torus")
    # Planes within r sin(sweep / 2) = 20 mm of a chord end cut the open end: skipped.
    assert s.spine_stations.min() == pytest.approx(25)
    assert s.spine_stations.max() >= 375 and s.spine_stations.max() <= 380
    y = np.linspace(s.spine_stations[0], s.spine_stations[-1], 2000)
    points, tangents = _spine(s, y)
    assert np.linalg.norm(points - m.section_centroid(y), axis=1).max() < 0.5
    assert (
        np.linalg.norm(
            s.spine_centroids - m.section_centroid(s.spine_stations), axis=1
        ).max()
        < 0.5
    )
    exact = m.section_centroid(y + 0.01) - m.section_centroid(y - 0.01)
    exact /= np.linalg.norm(exact, axis=1, keepdims=True)
    assert _angle_deg(tangents, exact).max() < 0.5


def test_faces_lie_in_their_spine_section():
    s = surface("torus")
    y = s.vertices[s.faces].mean(axis=1) @ s.axis_dir
    st = s.spine_stations
    inside = (y >= st[0]) & (y < st[-1])
    i = s.face_section[inside]
    assert ((st[i] <= y[inside]) & (y[inside] < st[i + 1])).all()
    assert set(s.face_section[y < st[0]]) == {0}
    assert set(s.face_section[y >= st[-1]]) == {len(st) - 2}
