"""Winding surface (notebook 02, P1) from real STEP mandrels: visibility and spine.

Invariant tests (no known answer) at the default 5 mm planning mesh: the parts a
tow can touch are kept, bores, pockets, inner tubes and dowels dropped. Checked
by geometry of the kept faces, through `build_surface` only.
"""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gmsh", reason="gmsh runs on the processing station only")

from digital_thread.planning import CLASSES, Surface, analyse, build_surface
from digital_thread.planning.spine import spine

DATA = Path(__file__).parents[1] / "demoData"
BANANA = DATA / "Banana 1.STEP"
DUMMIE = DATA / "WindingDummie.step"  # not committed
MESH = 5.0  # mm
R_NONWIND = 20.0  # mm: the banana's shafts (radius 15.9), the dummie's top hole
# mm: the banana's body (end faces at y = -100 and 700) is windable within r, the
# shafts beyond it are not (their faces next to the end faces lie 0.03 mm beyond).
BANANA_RANGE = (-100.5, 700.5)
SURFACES = {}


def surface(file, axis, nonwind_range=None):
    if file not in SURFACES:
        SURFACES[file] = build_surface(
            file, axis, R_NONWIND, nonwind_range=nonwind_range, mesh_size=MESH
        )
    return SURFACES[file]


def banana():
    return surface(BANANA, ([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]), BANANA_RANGE)


def dummie():
    if not DUMMIE.is_file():
        pytest.skip("WindingDummie.step is not committed")
    return surface(DUMMIE, ([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]))


def _centroids_and_areas(s):
    tri = s.vertices[s.faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return tri.mean(axis=1), np.linalg.norm(n, axis=1) / 2


# Banana: frame of the STEP, winding axis +Y through the origin.
DOWELS = [  # bounding boxes of the five dowels (xmin, ymin, zmin, xmax, ymax, zmax)
    (72, 75, -78, 78, 107, -72),
    (-78, 75, -78, -72, 107, -72),
    (72, 493, -78, 78, 525, -72),
    (-78, 493, -78, -72, 525, -72),
    (-3, 280, -188, 3, 312, -182),
]


def test_banana_drops_the_dowels():
    c, _ = _centroids_and_areas(banana())
    for box in DOWELS:
        lo, hi = np.array(box[:3]) - 1.0, np.array(box[3:]) + 1.0
        assert not np.all((c > lo) & (c < hi), axis=1).any(), box


def test_banana_drops_the_off_axis_inner_tube():
    # Gal tube 31.8 x 1.2 along Y at x = 0, z = -100, y = 103 ... 403.
    c, _ = _centroids_and_areas(banana())
    near = (np.hypot(c[:, 0], c[:, 2] + 100) < 17) & (c[:, 1] > 102) & (c[:, 1] < 404)
    assert not near.any()
    assert banana().dropped  # and the dropped CAD surfaces are listed


@pytest.mark.parametrize("outside", ["y > 700.5", "y < -100.5"])
def test_banana_keeps_the_on_axis_shafts(outside):
    c, area = _centroids_and_areas(banana())
    y = c[:, 1]
    beyond = y > 700.5 if outside.startswith("y >") else y < -100.5
    shaft = beyond & (np.abs(np.hypot(c[:, 0], c[:, 2]) - 15.75) < 0.75)
    # 200 mm of each tube (radius 15.9) stick out of the body.
    assert area[shaft].sum() == pytest.approx(2 * np.pi * 15.9 * 200, rel=0.02)


def test_banana_keeps_the_body_closed_and_whole():
    s = banana()
    # No hole where a body surface was dropped. The only surface edges are the
    # shaft tube's rings (radius 15.9) where it meets the end faces (y = -100,
    # 700) and ends inside the body (y = 0, 600): the tube is a separate solid,
    # and with the axial range these rings are no longer in the non-wind area.
    mid = s.vertices[s.surface_edges].mean(axis=1)
    assert np.abs(np.hypot(mid[:, 0], mid[:, 2]) - 15.9).max() < 0.5
    ring = np.abs(mid[:, 1, None] - np.array([-100.0, 0.0, 600.0, 700.0]))
    assert ring.min(axis=1).max() < 0.01
    v = s.vertices[np.hypot(s.vertices[:, 0], s.vertices[:, 2]) > 20]
    np.testing.assert_allclose(v.min(axis=0), [-100, -100, -200], atol=1)
    np.testing.assert_allclose(v.max(axis=0), [100, 700, 50], atol=1)


def test_banana_non_wind_area_is_the_shafts_only():
    # The straight axis comes within r of the body's inner side in the middle; the
    # axial range keeps the whole body (end faces included) windable.
    s = banana()
    c, _ = _centroids_and_areas(s)
    y = c[:, 1]
    body = (y >= -100.01) & (y <= 700.01)
    assert not s.nonwind[body].any()
    near_axis = np.hypot(c[:, 0], c[:, 2]) < R_NONWIND
    assert (near_axis & body & (y > 100) & (y < 500)).any()  # the patch now wound
    shafts = (y < BANANA_RANGE[0]) | (y > BANANA_RANGE[1])
    assert np.array_equal(s.nonwind[shafts], near_axis[shafts])
    assert "outside axial -100.5 to 700.5 mm" in s.summary()


def _assert_identical(a, b):
    for name, value in vars(a).items():
        if isinstance(value, np.ndarray):
            assert value.dtype == getattr(b, name).dtype, name
            assert np.array_equal(value, getattr(b, name)), name
        else:
            assert value == getattr(b, name), name


def test_banana_two_runs_are_identical():
    a = banana()
    b = build_surface(
        BANANA,
        (a.axis_point, a.axis_dir),
        R_NONWIND,
        nonwind_range=BANANA_RANGE,
        mesh_size=MESH,
    )
    _assert_identical(a, b)


def test_banana_save_load_round_trip_is_identical(tmp_path):
    s = banana()
    s.save(tmp_path / "surface.npz")
    _assert_identical(s, Surface.load(tmp_path / "surface.npz"))


def test_summary_lists_the_dropped_cad_surfaces():
    s = banana()
    faces = sum(d["faces"] for d in s.dropped)
    area = sum(d["area"] for d in s.dropped)
    assert all(d["faces"] > 0 and d["area"] > 0 for d in s.dropped)
    text = s.summary()
    assert (
        f"dropped CAD surfaces: {len(s.dropped)} ({s.dropped[0]['surface']}, " in text
    )
    assert f"; {faces} faces, {area:.0f} mm²)" in text


def test_banana_spine_runs_through_the_body_and_the_shafts():
    s = banana()
    st, c = s.spine_stations, s.spine_centroids
    assert st.min() <= -295 and st.max() >= 895  # shaft end to shaft end
    assert np.all(np.diff(st) == 5)  # every station has a closed section
    # Shafts; a plane on the end face cuts just below it (y = -100: the shaft).
    shaft = (st <= -100) | (st > 700)
    assert np.hypot(c[shaft, 0], c[shaft, 2]).max() < 0.5
    # Over the body the spine stays within the body cross-section.
    v = s.vertices[np.hypot(s.vertices[:, 0], s.vertices[:, 2]) > 20]
    for station, centroid in zip(st[~shaft], c[~shaft], strict=True):
        slab = v[np.abs(v[:, 1] - station) < 2.5]
        assert (centroid[[0, 2]] > slab[:, [0, 2]].min(axis=0) + 5).all(), station
        assert (centroid[[0, 2]] < slab[:, [0, 2]].max(axis=0) - 5).all(), station


def test_banana_spine_ignores_the_shaft_tube_hidden_in_the_body():
    # 100 mm of each shaft tube (radius 15.9) stays inside the body, from its end
    # face (y = -100, 700) to y = 0, 600: an inner loop of those sections.
    s = banana()
    tri = s.vertices[s.faces]
    y = tri[..., 1]
    tube = (np.abs(np.hypot(tri[..., 0], tri[..., 2]) - 15.9) < 0.1).all(axis=1)
    inside = ((y.min(1) > -99.9) & (y.max(1) < 0.1)) | (
        (y.min(1) > 599.9) & (y.max(1) < 699.9)
    )
    hidden = tube & inside
    assert hidden.sum() > 1000
    without = spine(s.vertices, s.faces[~hidden], s.axis_point, s.axis_dir, 5.0)
    np.testing.assert_array_equal(without[0], s.spine_stations)
    np.testing.assert_allclose(without[1], s.spine_centroids, atol=1e-9)


# Mandrel analysis (P2) of the banana: no known answer, invariants only.


def test_banana_analysis_gives_every_face_one_class_and_regions_of_concave_faces():
    s = banana()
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


def test_banana_analysis_two_runs_are_identical():
    s = banana()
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
