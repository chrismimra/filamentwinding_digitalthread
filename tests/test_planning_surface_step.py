"""Winding surface (notebook 02, P1) from real STEP mandrels: visibility and spine.

Banana2 is the planning tests' real mandrel; Banana 1 is kept for one visibility
test (dowels and inner tubes dropped, body and shafts kept).

Invariant tests (no known answer) at the default 5 mm planning mesh: the parts a
tow can touch are kept, bores, pockets, inner tubes, dowels and fully enclosed
faces dropped. Checked by geometry of the kept faces, through `build_surface` only.
"""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gmsh", reason="gmsh runs on the processing station only")

from digital_thread.planning import CLASSES, Surface, analyse, build_surface

DATA = Path(__file__).parents[1] / "demoData"
BANANA = DATA / "Banana 1.STEP"
BANANA2 = DATA / "Banana2.step"
DUMMIE = DATA / "WindingDummie.step"  # not committed
MESH = 5.0  # mm
R_NONWIND = 20.0  # mm: Banana 1's shafts (radius 15.9), the dummie's top hole
R_BANANA2 = 25.0  # mm: Banana2's end caps around the axis
# mm: the bananas' bodies (end faces at y = -100 and 700) are windable within r;
# Banana 1's shafts and the rings where they meet the end faces are not. Half a
# planning mesh inside the end faces: the shaft tube's mesh does not follow the end
# face, so the ring left where its enclosed faces are dropped is jagged by 2.6 mm.
BANANA_RANGE = (-97.5, 697.5)
AXIS_Y = ([0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
SURFACES = {}


def surface(file, axis, r=R_NONWIND, nonwind_range=None):
    if file not in SURFACES:
        SURFACES[file] = build_surface(
            file, axis, r, nonwind_range=nonwind_range, mesh_size=MESH
        )
    return SURFACES[file]


def banana2():
    """Banana2 (the planning tests' real mandrel): one closed body about +Y."""
    return surface(BANANA2, AXIS_Y, R_BANANA2, BANANA_RANGE)


def dummie():
    if not DUMMIE.is_file():
        pytest.skip("WindingDummie.step is not committed")
    return surface(DUMMIE, ([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]))


def _centroids_and_areas(s):
    tri = s.vertices[s.faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return tri.mean(axis=1), np.linalg.norm(n, axis=1) / 2


# Banana 1: visibility only. Frame of the STEP, winding axis +Y through the origin.
DOWELS = [  # bounding boxes of the five dowels (xmin, ymin, zmin, xmax, ymax, zmax)
    (72, 75, -78, 78, 107, -72),
    (-78, 75, -78, -72, 107, -72),
    (72, 493, -78, 78, 525, -72),
    (-78, 493, -78, -72, 525, -72),
    (-3, 280, -188, 3, 312, -182),
]


def test_banana1_drops_dowels_and_inner_tubes_and_keeps_body_and_shafts():
    s = surface(BANANA, AXIS_Y, nonwind_range=BANANA_RANGE)
    c, area = _centroids_and_areas(s)
    for box in DOWELS:
        lo, hi = np.array(box[:3]) - 1.0, np.array(box[3:]) + 1.0
        assert not np.all((c > lo) & (c < hi), axis=1).any(), box
    # The off-axis inner tube (31.8 x 1.2 along Y at x = 0, z = -100, y = 103 to 403).
    near = (np.hypot(c[:, 0], c[:, 2] + 100) < 17) & (c[:, 1] > 102) & (c[:, 1] < 404)
    assert not near.any()
    # The 100 mm of each shaft tube (radius 15.9) inside the body, from its end face
    # to y = 0, 600: its CAD surface is kept, these faces are enclosed: dropped.
    tri = s.vertices[s.faces]
    y = tri[..., 1]
    tube = (np.abs(np.hypot(tri[..., 0], tri[..., 2]) - 15.9) < 0.1).all(axis=1)
    inside = ((y.min(1) > -99) & (y.max(1) < 1)) | ((y.min(1) > 599) & (y.max(1) < 699))
    assert not (tube & inside).any()
    (enclosed,) = [d for d in s.dropped if d.get("kind") == "enclosed"]
    assert enclosed["area"] == pytest.approx(2 * 2 * np.pi * 15.9 * 100, rel=0.05)
    assert f"; enclosed faces: {enclosed['faces']} (" in s.summary()
    # The shafts: 200 mm of each tube stick out of the body; the body whole, closed.
    for beyond in (c[:, 1] > 700.5, c[:, 1] < -100.5):
        shaft = beyond & (np.abs(np.hypot(c[:, 0], c[:, 2]) - 15.75) < 0.75)
        assert area[shaft].sum() == pytest.approx(2 * np.pi * 15.9 * 200, rel=0.02)
    assert len(s.surface_edges) == 0
    v = s.vertices[np.hypot(s.vertices[:, 0], s.vertices[:, 2]) > 20]
    np.testing.assert_allclose(v.min(axis=0), [-100, -100, -200], atol=1)
    np.testing.assert_allclose(v.max(axis=0), [100, 700, 50], atol=1)


# Banana2: one closed body, end faces at y = -100 and 700 (rounded to 0.9, 1.2 mm).


def test_banana2_is_closed_and_whole():
    s = banana2()
    assert len(s.surface_edges) == 0 and not s.dropped
    np.testing.assert_allclose(s.vertices.min(axis=0), [-100, -100, -200], atol=1.5)
    np.testing.assert_allclose(s.vertices.max(axis=0), [100, 700, 47], atol=1.5)


def test_banana2_non_wind_area_is_round_the_axis_beyond_the_range():
    # The straight axis comes within r of the body's inner side in the middle; the
    # axial range keeps the body windable.
    s = banana2()
    c, _ = _centroids_and_areas(s)
    y = c[:, 1]
    body = (y > BANANA_RANGE[0]) & (y < BANANA_RANGE[1])
    assert not s.nonwind[body].any()
    near_axis = np.hypot(c[:, 0], c[:, 2]) < R_BANANA2
    assert (near_axis & body & (y > 100) & (y < 500)).any()  # the patch now wound
    assert np.array_equal(s.nonwind[~body], near_axis[~body])
    assert "outside axial -97.5 to 697.5 mm" in s.summary()


def _assert_identical(a, b):
    for name, value in vars(a).items():
        if isinstance(value, np.ndarray):
            assert value.dtype == getattr(b, name).dtype, name
            assert np.array_equal(value, getattr(b, name)), name
        else:
            assert value == getattr(b, name), name


def test_banana2_two_runs_are_identical():
    a = banana2()
    b = build_surface(
        BANANA2,
        (a.axis_point, a.axis_dir),
        R_BANANA2,
        nonwind_range=BANANA_RANGE,
        mesh_size=MESH,
    )
    _assert_identical(a, b)


def test_banana2_save_load_round_trip_is_identical(tmp_path):
    s = banana2()
    s.save(tmp_path / "surface.npz")
    _assert_identical(s, Surface.load(tmp_path / "surface.npz"))


def test_banana2_spine_runs_through_the_body():
    s = banana2()
    st, c = s.spine_stations, s.spine_centroids
    # A closed section every 5 mm from end face to end face.
    np.testing.assert_array_equal(st, np.arange(-100.0, 700.1, 5.0))
    # The spine stays within the body cross-section.
    v = s.vertices
    for station, centroid in zip(st, c, strict=True):
        slab = v[np.abs(v[:, 1] - station) < 2.5]
        assert (centroid[[0, 2]] > slab[:, [0, 2]].min(axis=0) + 5).all(), station
        assert (centroid[[0, 2]] < slab[:, [0, 2]].max(axis=0) - 5).all(), station


# Mandrel analysis (P2) of Banana2: no known answer, invariants only.


def test_banana2_analysis_gives_every_face_one_class_and_regions_of_concave_faces():
    s = banana2()
    analysis = analyse(s)
    assert analysis.face_class.shape == (len(s.faces),)
    assert set(np.unique(analysis.face_class)) <= set(range(len(CLASSES)))
    assert analysis.regions
    for number, region in enumerate(analysis.regions, start=1):
        assert region.number == number
        names = np.asarray(CLASSES)[analysis.face_class[region.faces]]
        assert np.isin(names, ["restricted", "unwindable"]).all()
        assert region.area >= 40.0
    text = analysis.summary()
    assert all(f"    {r.number}: " in text for r in analysis.regions)


def test_banana2_analysis_two_runs_are_identical():
    s = banana2()
    a, b = analyse(s), analyse(s)
    for name, value in vars(a).items():
        if name in ("section_alpha", "regions"):
            continue
        if isinstance(value, np.ndarray):
            assert np.array_equal(value, getattr(b, name), equal_nan=True), name
        else:
            assert value == getattr(b, name), name
    for x, y in zip(a.section_alpha, b.section_alpha, strict=True):
        assert (x is None and y is None) or np.array_equal(x, y)
    assert len(a.regions) == len(b.regions)
    for x, y in zip(a.regions, b.regions, strict=True):
        for name, value in vars(x).items():
            other = getattr(y, name)
            if isinstance(value, np.ndarray):
                assert np.array_equal(value, other), name
            else:
                assert repr(value) == repr(other), name  # NaN depth too
    assert a.summary() == b.summary()


# WindingDummie: one solid about +Z; barrel R125 z 0..185, dome 185..300, bore R70
# z 0..262 closed by a plane at z = 262, four pockets in the wall, annulus at z = 0.


def test_dummie_drops_bore_end_plane_and_pockets():
    c, _ = _centroids_and_areas(dummie())
    rho, z = np.hypot(c[:, 0], c[:, 1]), c[:, 2]
    above = z > 0.5
    assert not (above & (z < 185) & (rho < 124)).any()  # bore wall, pockets
    assert not (above & (z < 275) & (rho < 80)).any()  # bore, its end plane


def test_dummie_keeps_barrel_dome_and_annulus():
    s = dummie()
    c, area = _centroids_and_areas(s)
    rho, z = np.hypot(c[:, 0], c[:, 1]), c[:, 2]
    barrel = (np.abs(rho - 125) < 0.5) & (z < 185)
    assert area[barrel].sum() == pytest.approx(2 * np.pi * 125 * 185, rel=0.01)
    assert z.max() > 299  # the dome up to its top hole
    assert (np.abs(z) < 0.01).any()  # the annulus
    # The only surface edges are the inner rims of the annulus: the barrel's top
    # (dome) and bottom (annulus) edges are closed.
    ends = s.vertices[s.surface_edges]
    assert len(ends) > 0
    assert np.abs(ends[..., 2]).max() < 0.01
    assert np.hypot(ends[..., 0], ends[..., 1]).max() < 124
