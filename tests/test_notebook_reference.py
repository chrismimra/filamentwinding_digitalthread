"""Reference tests: production code gives the same results as the notebook.

The scientific code is written in the notebook. Each reference cell starts with
a marker comment; the test runs that cell on its own and compares results.
"""

import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import planning_reference as ref
import pytest

from digital_thread import (
    conversion,
    dataset,
    forward_model,
    geometry,
    mapping,
    touch_down,
    tow_matching,
)
from digital_thread.geometry import mesh_scene
from digital_thread.mapping import axis_frame
from digital_thread.planning import (
    analysis,
    buildup,
    curvature,
    engine,
    plies,
    spine,
    turnaround,
    waypoints,
)
from digital_thread.planning import cell as cell_module
from digital_thread.planning.cell import cell_transform

NOTEBOOK = Path(__file__).parents[1] / "notebooks" / "01_DigitalThreadNotebook.ipynb"
PLANNING = NOTEBOOK.with_name("02_PathPlanningNotebook.ipynb")


def notebook_cell(marker, notebook=NOTEBOOK, namespace=None):
    """Run the code cell starting with `marker` on its own, or after the cells
    whose namespace is given (a cell that uses an earlier cell's functions)."""
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    for cell in cells:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and source.startswith(marker):
            namespace = dict(namespace or {})
            # Running the repo's own notebook cell is the point of this test.
            exec(compile(source, f"notebook:{marker}", "exec"), namespace)  # noqa: S102
            return namespace
    pytest.fail(f"no notebook code cell starts with {marker!r}")


def test_forward_model_matches_notebook():
    nb = notebook_cell("# Forward model")
    rng = np.random.default_rng(1)
    points = rng.uniform(-100, 100, (200, 3)) + [0, 0, 600]
    normals = rng.normal(size=(200, 3)) + [0, 0, -2]
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    axis = np.array([0.0, 1.0, 0.0])
    rot, t = np.eye(3), np.zeros(3)
    fibre = rng.uniform(-90, 90, 200)

    for name in ("aolp_from_fibre", "fibre_from_aolp"):
        args = (fibre, points, normals, axis, rot, t)
        np.testing.assert_allclose(
            getattr(forward_model, name)(*args), nb[name](*args), atol=1e-12
        )
    args = (1000.0, 0.3, fibre, 45.0)
    np.testing.assert_allclose(
        forward_model.polariser_intensity(*args), nb["polariser_intensity"](*args)
    )
    np.testing.assert_allclose(
        forward_model.s0(0.4, normals[:, 2], 3000.0),
        nb["s0"](0.4, normals[:, 2], 3000.0),
    )
    assert forward_model.DOLP == nb["DOLP"]
    assert forward_model.ALBEDO == nb["ALBEDO"]


def test_conversion_matches_notebook():
    nb = notebook_cell("# Conversion")
    rng = np.random.default_rng(3)
    raw = rng.integers(0, 4096, (40, 60)).astype(np.uint16)  # includes saturated
    pattern = (90, 45, 135, 0)
    ours, theirs = conversion.convert(raw, pattern), nb["convert"](raw, pattern)
    for name in ("s0", "dolp", "aolp"):
        np.testing.assert_array_equal(getattr(ours, name), getattr(theirs, name))
    assert nb["AOLP_SIGN"] == conversion.AOLP_SIGN


def test_mapping_matches_notebook():
    nb = notebook_cell("# Mapping")
    rng = np.random.default_rng(5)
    h, w = 30, 40
    point = rng.uniform(-50, 50, (h, w, 3)) + [0, 0, 600]
    normal = rng.normal(size=(h, w, 3)) + [0, 0, -3]
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    point[:3] = normal[:3] = np.nan  # outside the crop
    geo = SimpleNamespace(
        point=point.astype(np.float32), normal=normal.astype(np.float32)
    )
    maps = dataset.PolarisationMaps(
        s0=np.full((h, w), 1000, np.float32),
        dolp=rng.uniform(0, 0.4, (h, w)).astype(np.float32),
        aolp=rng.uniform(-90, 90, (h, w)).astype(np.float32),
    )
    cal = SimpleNamespace(R=np.eye(3), t=np.zeros(3), axis_dir=np.array([0, 1.0, 0]))
    processing = dataset.Processing(dolp_threshold=0.1, incidence_limit_deg=30.0)
    for name in ("valid_pixels", "fibre_angles"):
        args = (maps, geo, cal, processing)
        np.testing.assert_array_equal(getattr(mapping, name)(*args), nb[name](*args))

    for axis in ([0, 0, 1.0], [1.0, 0, 0], [0.3, -0.5, 0.8]):
        args = (point.reshape(-1, 3), np.array([1.0, 2, 3]), np.array(axis), 80.0, 170)
        for ours, theirs in zip(
            mapping.flat_coordinates(*args), nb["flat_coordinates"](*args), strict=True
        ):
            np.testing.assert_array_equal(ours, theirs)
    geo.flat_pixel = rng.integers(-1, h * w, (7, 9)).astype(np.int32)
    np.testing.assert_array_equal(
        mapping.flatten(maps.aolp, geo), nb["flatten"](maps.aolp, geo)
    )


def test_touch_down_model_matches_notebook():
    nb = notebook_cell("# Touch-down model")
    rng = np.random.default_rng(2)
    angles = np.radians(np.cumsum(-rng.uniform(0, 5, 500)))
    points = np.column_stack(
        [100 * np.cos(angles), rng.uniform(0, 500, 500), 100 * np.sin(angles)]
    )
    args = (points, np.zeros(3), np.array([0.0, -1.0, 0.0]), 37.0, 12.0)
    np.testing.assert_array_equal(
        touch_down.revolution_index(*args), nb["revolution_index"](*args)
    )
    np.testing.assert_allclose(
        touch_down.mandrel_angle(*args), nb["mandrel_angle"](*args)
    )
    e1 = np.r_[0.0, np.cumsum(rng.uniform(-0.7, 5, 499))]  # with steps back
    e1_args = (e1, 151.0, 37.0, 12.0)
    np.testing.assert_array_equal(
        touch_down.revolution_from_e1(*e1_args), nb["revolution_from_e1"](*e1_args)
    )


def test_tow_matching_matches_notebook(cylinder_geometry):
    nb = notebook_cell("# Tow matching")
    run, cal, geo = cylinder_geometry
    planned = geometry.planned_path(
        cal, dataset.read_path(run.folder / run.tow_file), run.tow_width_mm
    )
    fibre = {
        f.name: mapping.fibre_angles(
            conversion.convert(dataset.read_frame(run, f.name), run.polar_pattern),
            geo,
            cal,
            run.processing,
        )
        for f in run.frames
    }
    ours = tow_matching.tow_table(run, cal, geo, planned, fibre)
    theirs = nb["tow_table"](run, cal, geo, planned, fibre)
    assert ours == theirs
    np.testing.assert_array_equal(
        tow_matching.measured_tow(fibre["rev001"], fibre["rev002"], geo),
        nb["measured_tow"](fibre["rev001"], fibre["rev002"], geo),
    )


def test_spine_matches_notebook():
    nb = notebook_cell("# Spine", PLANNING)
    vertices, faces = ref.load("torus").mesh()
    # A tilted axis, so that the frame and the cut are not aligned with the mesh.
    point, direction = np.array([1.0, -2.0, 3.0]), np.array([0.02, 1.0, -0.03])
    ours = spine.spine(vertices, faces, point, direction, 7.0)
    theirs = nb["spine"](vertices, faces, point, direction, 7.0)
    assert len(ours) == len(theirs) == 5
    for a, b in zip(ours, theirs, strict=True):
        np.testing.assert_array_equal(a, b)
    curve, nb_curve = (
        f(ours[0], ours[1], point, direction)
        for f in (spine.spine_curve, nb["spine_curve"])
    )
    axial = np.linspace(-50, 450, 101)  # beyond the end stations too
    for a, b in zip(curve(axial), nb_curve(axial), strict=True):
        np.testing.assert_array_equal(a, b)
    assert spine.PLANE_TOL == nb["PLANE_TOL"]


def test_curvature_matches_notebook():
    nb = notebook_cell("# Curvature", PLANNING)
    vertices, faces = ref.load("torus").mesh()
    for ours, theirs in zip(
        curvature.curvature(vertices, faces, 9.0),
        nb["curvature"](vertices, faces, 9.0),
        strict=True,
    ):
        np.testing.assert_array_equal(ours, theirs)
    np.testing.assert_array_equal(
        curvature.gauss_bonnet(vertices, faces, 9.0),
        nb["gauss_bonnet"](vertices, faces, 9.0),
    )
    assert curvature.CHUNK == nb["CHUNK"]


def test_build_up_matches_notebook():
    nb = notebook_cell("# Build-up", PLANNING, notebook_cell("# Curvature", PLANNING))
    vertices, faces = ref.load("torus").mesh()
    rng = np.random.default_rng(7)
    # A wavy path over the torus, and a single point (a degenerate polyline).
    u = np.linspace(0, 1, 60)
    path = vertices[rng.integers(0, len(vertices), 1)] + np.column_stack(
        [20 * np.sin(6 * u), 300 * u, 10 * np.cos(4 * u)]
    )
    m = len(faces)
    record = np.zeros(m), np.zeros(m, dtype=np.int64)
    ours, theirs = record, record
    for polyline in (path, path[:1], path[::-1]):
        ours = buildup.add_tow(*ours, vertices, faces, polyline, 6.35, 0.1)
        theirs = nb["add_tow"](*theirs, vertices, faces, polyline, 6.35, 0.1)
    for a, b in zip(ours, theirs, strict=True):
        np.testing.assert_array_equal(a, b)
    assert ours[1].max() == 2  # the reversed path lays a second tow
    normal, _, k1, k2, d1 = curvature.curvature(vertices, faces, 9.0)
    flip = np.flatnonzero(ours[0] > 0)[:10]
    k1[flip] = 1e4  # k t > 1: the order flips, k1 and k2 swap
    args = (vertices, faces, normal, k1, k2, d1, ours[0], 6.35)
    offset = buildup.offset_surface(*args)
    for a, b in zip(offset, nb["offset_surface"](*args), strict=True):
        np.testing.assert_array_equal(a, b)
    assert (offset[3][flip] < 0).all()  # swapped: k1 is the torus's k2 now


def test_windability_matches_notebook():
    nb = notebook_cell("# Windability", PLANNING)
    vertices, faces = ref.load("torus").mesh()
    rng = np.random.default_rng(11)
    m = len(faces)
    # Curvatures around the flatness tolerance, so that every class occurs; random
    # principal directions and spine tangents (not in the face plane).
    k = np.sort(rng.normal(0, 0.001, (m, 2)), axis=1)[:, ::-1]
    normals = rng.normal(size=(m, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    d1 = np.cross(normals, rng.normal(size=(m, 3)))
    d1 /= np.linalg.norm(d1, axis=1, keepdims=True)
    tangents = rng.normal(size=(m, 3))
    nonwind = rng.random(m) < 0.1
    section = rng.integers(0, 40, m)
    edges, _, counts = curvature.mesh_edges(faces)
    open_edges = edges[counts == 1]  # the torus's two open ends (7.7 mm facets)
    for edge_list in (open_edges, open_edges[:0]):
        args = (vertices, faces, k[:, 0], k[:, 1], d1, normals, tangents, nonwind)
        args += (edge_list, 0.0005, 5.0)
        ours = analysis.windability(*args)
        theirs = nb["windability"](*args)
        for a, b in zip(ours, theirs, strict=True):
            np.testing.assert_array_equal(a, b)
        classes, centre, half = ours
        assert set(np.unique(classes)) == {0, 1, 2, 3}
        restricted = classes == analysis.RESTRICTED
        assert (half[restricted] > 0).all() and (half[restricted] < 90).all()
        # Few faces per section, so that some sections admit alpha and some none.
        few = rng.random(m) < 0.002
        sets = (np.where(few, classes, analysis.NONWIND), centre, half, section, 41)
        ours = analysis.section_alpha(*sets)
        theirs = nb["section_alpha"](*sets)
        np.testing.assert_array_equal(ours[1], theirs[1])
        for a, b in zip(ours[0], theirs[0], strict=True):
            assert (a is None and b is None) or np.array_equal(a, b)
        assert ours[0][40] is None
        assert np.isnan(ours[1][:40]).any() and (~np.isnan(ours[1][:40])).any()
    # Sections: windable; non-wind only (None); unwindable and non-wind (none).
    classes = np.array([0, 3, 2, 3])
    sets = (classes, np.zeros(4), np.array([90.0, np.nan, np.nan, np.nan]))
    sets += (np.array([0, 1, 2, 2]), 3)
    ours, theirs = analysis.section_alpha(*sets), nb["section_alpha"](*sets)
    np.testing.assert_array_equal(ours[1], theirs[1])
    assert ours[0][1] is None and theirs[0][1] is None
    assert ours[0][2].shape == theirs[0][2].shape == (0, 2)
    assert analysis.near_edges(vertices, faces, open_edges, 5.0).any()  # STL facets
    assert analysis.CLASSES == nb["CLASSES"]


def test_concave_regions_match_notebook():
    namespace = notebook_cell("# Spine", PLANNING)
    namespace.update(notebook_cell("# Windability", PLANNING))
    nb = notebook_cell("# Concave regions", PLANNING, namespace)
    vertices, faces = ref.load("torus").mesh()
    rng = np.random.default_rng(13)
    m = len(faces)
    # A tilted axis; three regions of random faces and one that no plane cuts.
    point, direction = np.array([1.0, -2.0, 3.0]), np.array([0.02, 1.0, -0.03])
    region = np.where(rng.random(m) < 0.3, rng.integers(0, 3, m), -1)
    planes = np.linspace(20.0, 380.0, 37)
    args = (vertices, faces, region, 4, point, direction, planes)
    ours, theirs = analysis.region_depth(*args), nb["region_depth"](*args)
    np.testing.assert_array_equal(ours, theirs)
    assert (ours[:3] > 0).all() and np.isnan(ours[3])
    for a, b in zip(
        analysis.section_points(vertices, faces, point, direction, 200.0),
        nb["section_points"](vertices, faces, point, direction, 200.0),
        strict=True,
    ):
        np.testing.assert_array_equal(a, b)
    # Admissible sets of a few faces: all, a saddle range, none (unwindable).
    for half in ([90.0, 90.0], [40.0, 60.0], [40.0, np.nan], [10.0, 10.0]):
        centre, half = np.array([0.0, 80.0]), np.array(half)
        np.testing.assert_array_equal(
            analysis.blocked_alpha(centre, half), nb["blocked_alpha"](centre, half)
        )
        for depth in (0.1, 0.5, 3.0, np.nan):
            assert analysis.recommendation(centre, half, depth, 0.5) == nb[
                "recommendation"
            ](centre, half, depth, 0.5)
    assert analysis.recommendation(np.zeros(1), np.full(1, 30.0), 0.2, 0.5) == (
        "wind",
        "non-wind",
    )
    assert analysis.recommendation(np.zeros(1), np.full(1, np.nan), 2.0, 0.5) == (
        "fill",
        "non-wind",
    )
    assert analysis.recommendation(np.zeros(1), np.full(1, 30.0), 2.0, 0.5) == (
        "wind",
        "fill",
    )


def _path_engine():
    """The path engine cell's namespace, and a surface to march on: the torus's STL
    facets with a tilted axis, a spine with a tangent of its own at each station and
    random curvatures (some bridge)."""
    namespace = notebook_cell("# Curvature", PLANNING)
    namespace.update(notebook_cell("# Windability", PLANNING))
    nb = notebook_cell("# Path engine:", PLANNING, namespace)
    vertices, faces = ref.load("torus").mesh()
    rng = np.random.default_rng(17)
    spine_args = (np.array([1.0, -2.0, 3.0]), np.array([0.02, 1.0, -0.03]))
    spine_args += (np.linspace(0.0, 400.0, 41), rng.normal(size=(41, 3)) + [0, 5, 0])
    k = np.sort(rng.normal(0, 0.01, (len(faces), 2)), axis=1)[:, ::-1]
    normals = curvature.face_normals(vertices, faces)
    curvatures = (k[:, 0], k[:, 1], curvature.face_frames(normals)[0])
    mesh = vertices, faces, curvature.vertex_normals(vertices, faces), normals
    return nb, rng, mesh, spine_args, curvatures


def test_path_directions_and_tendencies_match_notebook():
    nb, rng, mesh, spine_args, curvatures = _path_engine()
    vertices, faces, _, normals = mesh
    centroids = vertices[faces].mean(axis=1)
    at = engine.spine_tangent(centroids, *spine_args)
    np.testing.assert_array_equal(at, nb["spine_tangent"](centroids, *spine_args))
    for f in rng.choice(len(faces), 10):
        args = (at[f], normals[f], rng.uniform(0, 90), rng.choice([-1, 1]))
        np.testing.assert_array_equal(
            engine.path_direction(*args), nb["path_direction"](*args)
        )
    assert engine.path_direction(normals[0], normals[0], 45, 1) is None
    assert nb["path_direction"](normals[0], normals[0], 45, 1) is None
    # Anywhere in the face, and at its corners.
    w = rng.dirichlet(np.ones(3), len(faces))
    w[:3] = np.eye(3)
    points = np.einsum("ki,kij->kj", w, vertices[faces])
    ids = np.arange(len(faces))
    np.testing.assert_array_equal(
        engine.interpolated_normal(*mesh[:3], points, ids),
        nb["interpolated_normal"](*mesh[:3], points, ids),
    )
    for f in rng.choice(len(faces), 10):
        args = (points[f], f, mesh, spine_args, rng.uniform(0, 90), rng.choice([-1, 1]))
        np.testing.assert_array_equal(
            engine.aimed_direction(*args), nb["aimed_direction"](*args)
        )
    directions = np.cross(normals, rng.normal(size=normals.shape))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    arc = np.append(0, np.cumsum(rng.uniform(0, 3, len(faces) - 1)))
    arc[1:500:7] = arc[:499:7] + 0.01  # some closer than 0.05 mm
    turns = rng.normal(0, 0.01, len(faces))
    mu = np.where(rng.random(len(faces)) < 0.2, 0.15, 0.2)  # tow-tow stretches
    results = []
    for get in (engine.__dict__, nb):
        kappa_n = get["normal_curvature"](directions, *curvatures)
        mean = get["window_average"](turns, arc, 6.35)
        lam = get["slippage_tendency"](turns, kappa_n, arc, 6.35, 0.0005)
        window = get["friction_window"](mu, kappa_n, arc, 6.35, 0.0005)
        # On a path of no length.
        still = get["friction_window"](mu[:3], kappa_n[:3], np.zeros(3), 6.35, 0.0005)
        alpha = get["winding_angle"](directions, at, normals)
        # A wavy line with points closer than 0.05 mm, smoothed; also split.
        smooth = get["smooth_path"](vertices[:500], arc[:500], 2.0, 0.02, 30.0)
        split = get["smooth_path"](
            vertices[:500], arc[:500], 2.0, 0.02, 30.0, arc[[0, 100, 101, 300]]
        )
        results.append((kappa_n, mean, lam, window, still, alpha, *smooth, *split))
    for a, b in zip(*results, strict=True):
        np.testing.assert_array_equal(a, b)


def test_path_engine_matches_notebook():
    nb, rng, mesh, spine_args, curvatures = _path_engine()
    vertices, faces, _, normals = mesh
    centroids = vertices[faces].mean(axis=1)
    across = engine.neighbour_faces(faces)
    np.testing.assert_array_equal(across, nb["neighbour_faces"](faces))
    assert (across == -1).any()  # the torus's open ends
    nonwind = rng.random(len(faces)) < 0.0005
    tows = (rng.random(len(faces)) < 0.3).astype(int)
    ended = set()
    middle = np.flatnonzero(np.abs(centroids[:, 1] - 200) < 50)
    for f in rng.choice(middle, 10):
        angle = rng.uniform(0, 90), rng.choice([-1, 1])
        tangent = engine.spine_tangent(centroids[f][None], *spine_args)[0]
        d = engine.path_direction(tangent, normals[f], *angle)
        # Anywhere in the face, and aimed at one of its vertices.
        aimed = vertices[faces[f][0]] - centroids[f]
        for direction in (d, aimed / np.linalg.norm(aimed)):
            args = (vertices, faces, normals, across, nonwind)
            args += (centroids[f], f, direction, 400.0)
            for steer in ("geodesic", "slippage", "angle"):
                results = []
                for get in (engine.__dict__, nb):
                    turn = None
                    if steer == "slippage":
                        turn = get["hold_slippage"](0.2, *curvatures, 0.0005)
                    elif steer == "angle":
                        turn = get["hold_angle"](
                            *angle,
                            mesh,
                            spine_args,
                            curvatures,
                            0.0005,
                            (0.2, 0.15),
                            tows,
                            6.35,
                        )
                    results.append(get["trace_path"](*args, turn))
                for a, b in zip(*results, strict=True):
                    np.testing.assert_array_equal(a, b)
                ended.add(results[0][-1])
    assert ended >= {None, "non-wind area", "surface edge"}
    assert engine.VERTEX_TOL == nb["VERTEX_TOL"]
    assert engine.SLIP_MARGIN == nb["SLIP_MARGIN"]


def test_turnarounds_match_notebook():
    namespace = notebook_cell("# Curvature", PLANNING)
    namespace.update(notebook_cell("# Windability", PLANNING))
    namespace = notebook_cell("# Path engine:", PLANNING, namespace)
    nb = notebook_cell("# Turnarounds:", PLANNING, namespace)
    s = ref.surface("vessel", 20.0, 5.0)  # with non-wind circles on its domes
    rng = np.random.default_rng(29)
    tilted = s.axis_point + [0.5, 0.0, -0.3], ref._unit(np.array([0.01, 1.0, 0.02]))
    boundaries = []
    for axis in ((s.axis_point, s.axis_dir), tilted):
        for args in ((20.0, None), (20.0, (-46.0, 340.0)), (None, None)):
            args = (s.vertices, s.faces, *axis, *args)
            ours = turnaround.nonwind_boundary(*args)
            np.testing.assert_array_equal(ours, nb["nonwind_boundary"](*args))
            boundaries.append(ours)
    # The range cuts the circle on the dome at -y: its end is the boundary there.
    assert len(boundaries[0]) > len(boundaries[1]) > 0 == len(boundaries[2])
    assert (boundaries[1][..., 1] == -46.0).any()
    points = s.vertices[rng.choice(len(s.vertices), 300)]
    for segments in boundaries[1:3]:
        np.testing.assert_array_equal(
            turnaround.boundary_clearance(segments)(points),
            nb["boundary_clearance"](segments)(points),
        )
    for a, b in zip(
        turnaround.densify(points, 0.7), nb["densify"](points, 0.7), strict=True
    ):
        np.testing.assert_array_equal(a, b)
    normals = s.face_normals[rng.choice(len(s.faces), 20)]
    directions = np.cross(normals, rng.normal(size=normals.shape))
    for d, n, t in zip(directions, normals, rng.normal(size=normals.shape)):
        assert turnaround.course(d, t, n) == nb["course"](d, t, n)
    # Whole paths with turnarounds (one at each dome) from the cylinder part.
    spine_args = s.axis_point, s.axis_dir, s.spine_stations, s.spine_tangents
    curvatures = s.k1, s.k2, s.d1
    face = int(
        np.argmin(np.linalg.norm(s.vertices[s.faces].mean(1) - [50, 150, 0], axis=1))
    )
    centroid = s.vertices[s.faces[face]].mean(axis=0)
    mesh = s.vertices, s.faces, s.vertex_normals, s.face_normals
    friction = 0.0005, (0.2, 0.15), s.tow_count, 6.35
    for priority in ("geodesic", "angle"):
        results = []
        for get, run in ((engine.__dict__, turnaround.__dict__), (namespace, nb)):
            trace = partial(
                get["trace_path"],
                s.vertices,
                s.faces,
                s.face_normals,
                get["neighbour_faces"](s.faces),
                s.nonwind,
            )
            tangent = get["spine_tangent"](centroid[None], *spine_args)[0]
            start = (
                centroid,
                face,
                get["path_direction"](tangent, s.face_normals[face], 25, 1),
            )
            target, legs = run["mirrored_course"](s.face_normals, spine_args), None
            if priority == "angle":
                target = run["set_course"](25)
                legs = run["angle_legs"](25, mesh, spine_args, curvatures, *friction)
            steering = run["hold_turnaround"](
                target, s.face_normals, spine_args, curvatures, *friction
            )
            clearance = run["boundary_clearance"](boundaries[0])
            axis = s.axis_point, s.axis_dir
            results.append(
                run["trace_turnarounds"](
                    trace, steering, clearance, 3.175, start, 1000.0, 1, legs, axis
                )
            )
        ours, theirs = results
        assert len(ours.start_end_arcs) == 2 and ours.ended is None
        for a, b in zip(ours.rows, theirs.rows, strict=True):
            np.testing.assert_array_equal(a, b)
        assert ours.ended == theirs.ended
        for name in ("start_end_arcs", "shortfall", "unfinished", "held_arcs"):
            np.testing.assert_array_equal(getattr(ours, name), getattr(theirs, name))
        # The landing extension (P5): the first turnaround (returning at -1) holds
        # 90 deg for 20 mm.
        extended = []
        for get, run in ((engine.__dict__, turnaround.__dict__), (namespace, nb)):
            trace = partial(
                get["trace_path"],
                s.vertices,
                s.faces,
                s.face_normals,
                get["neighbour_faces"](s.faces),
                s.nonwind,
            )
            tangent = get["spine_tangent"](centroid[None], *spine_args)[0]
            direction = get["path_direction"](tangent, s.face_normals[face], 25, 1)
            target, legs = run["mirrored_course"](s.face_normals, spine_args), None
            if priority == "angle":
                target = run["set_course"](25)
                legs = run["angle_legs"](25, mesh, spine_args, curvatures, *friction)
            hold = run["angle_legs"](90.0, mesh, spine_args, curvatures, *friction)
            steering = run["hold_turnaround"](
                target, s.face_normals, spine_args, curvatures, *friction, hold
            )
            extended.append(
                run["trace_turnarounds"](
                    trace,
                    steering,
                    run["boundary_clearance"](boundaries[0]),
                    3.175,
                    (centroid, face, direction),
                    1000.0,
                    1,
                    legs,
                    (s.axis_point, s.axis_dir),
                    run["Extension"](-1, 20.0),
                )
            )
        ours, theirs = extended
        for a, b in zip(ours.rows, theirs.rows, strict=True):
            np.testing.assert_array_equal(a, b)
        for name in ("start_end_arcs", "shortfall", "unfinished", "held_arcs"):
            np.testing.assert_array_equal(getattr(ours, name), getattr(theirs, name))
        held = ours.held_arcs
        assert np.diff(held[0]) == pytest.approx(20.0) and np.isnan(held[1]).all()
        assert ours.start_end_arcs[0, 0] < held[0, 0] < ours.start_end_arcs[0, 1]
    # A leg that reverses on its own: where, and not before it has come a width.
    y = np.r_[0:20:0.5, 20:0:-0.5][:, None] * [0.0, 1.0, 0.0]
    for args in (
        (y, (np.zeros(3), np.eye(3)[1]), 1, 6.35),
        (y[:15], spine_args[:2], 1, 2),
    ):
        assert turnaround.reversal(*args) == nb["reversal"](*args)
    assert turnaround.reversal(y, (np.zeros(3), np.eye(3)[1]), 1, 6.35) == (40, 53)
    names = ("SEARCH_TOL", "PIECE", "DENSE", "BOUNDARY_STEP", "NO_ROOM")
    assert [getattr(turnaround, n) for n in names] == [nb[n] for n in names]


def test_ply_mode_matches_notebook():
    namespace = notebook_cell("# Spine", PLANNING)
    namespace.update(notebook_cell("# Windability", PLANNING))
    namespace = notebook_cell("# Concave regions", PLANNING, namespace)
    nb = notebook_cell("# Ply mode:", PLANNING, namespace)
    for args in ((6.35, 30.0), (6.35, 0.0), (5.0, 72.5)):
        assert plies.band_width(*args) == nb["band_width"](*args)
    for args in ((314.15, 6.35, 30.0), (100.0, 10.0, 0.0), (99.0, 3.0, 60.0)):
        assert plies.circuit_count(*args) == nb["circuit_count"](*args)
    assert plies.circuit_count(100.0, 10.0, 0.0) == 10  # whole: not 11
    vertices, faces = ref.load("torus").mesh()
    rng = np.random.default_rng(31)
    point, direction = np.array([1.0, -2.0, 3.0]), np.array([0.02, 1.0, -0.03])
    a, e1, e2 = axis_frame(direction)
    for station in (100.0, 200.0, 333.3):
        args = (vertices, faces, point, direction, station)
        assert plies.section_perimeter(*args) == nb["section_perimeter"](*args)
        # Points on the section (3D), its centroid as the centre.
        flat = analysis.section_points(vertices, faces, point, a, station)[0]
        on = point + station * a + flat[:, :1] * e1 + flat[:, 1:] * e2
        centre, origin = on.mean(axis=0), on[rng.integers(len(on))]
        points = on[rng.choice(len(on), 20)]
        ours = plies.section_positions(*args, centre, origin, points)
        theirs = nb["section_positions"](*args, centre, origin, points)
        np.testing.assert_array_equal(ours[0], theirs[0])
        assert ours[1] == theirs[1]
        assert ours[1] == pytest.approx(plies.section_perimeter(*args), rel=1e-9)
    # A circuit along y: out to 30, back to -20, out again past 0.
    y = np.r_[0:30:0.7, 30:-20:-0.7, -20:10:0.7]
    circuit = y[:, None] * [0.0, 1.0, 0.0] + [5.0, 0.0, 0.0]
    arc = np.append(0.0, np.cumsum(np.abs(np.diff(y))))
    axis = np.zeros(3), np.eye(3)[1]
    for args in ((0.0, 1, 6.35), (0.0, -1, 6.35), (5.0, 1, 2.0), (0.0, 1, 25.0)):
        ours = plies.circuit_end(circuit, arc, *axis, *args)
        assert ours == nb["circuit_end"](circuit, arc, *axis, *args)
    assert plies.circuit_end(circuit, arc, *axis, 0.0, 1, 6.35) == pytest.approx(
        30 + 50 + 20
    )
    assert plies.circuit_end(circuit, arc, *axis, 0.0, 1, 25.0) is None
    # The landing target: the next position ahead not wound (0.5 mm behind counts).
    wound = np.array([True, False, True, False, False])
    for free in (0.0, 9.0, 14.5, 25.0, 31.0, 35.9):
        args = (free, 7.33, wound, 36.0)
        assert plies.landing_target(*args) == nb["landing_target"](*args)
    assert plies.landing_target(9.0, 7.33, wound, 36.0) == 3
    assert plies.landing_target(14.5, 7.33, wound, 36.0) == 3  # 2 is wound
    assert plies.landing_target(29.5, 7.33, wound, 36.0) == 4  # 0.18 behind
    assert plies.landing_target(31.0, 7.33, wound, 36.0) == 1  # round the section
    assert plies.landing_target(5.0, 7.33, np.ones(5, dtype=bool), 36.0) == 0
    # The secant iteration on a landing that moves 0.9 mm per mm of extension
    # from 3 mm short (the target at 2 / 0.9 + 3 = 5.22 mm), on a kinked one and
    # on one that cannot reach its target (only at 0, 4 steps).
    for miss in (
        lambda e: 0.9 * e - 3 * 0.9 - 2.0,
        lambda e: np.where(e < 4, e - 6.0, 1.5 * e - 8.0),
        lambda e: e + 3.0,
    ):
        ours = plies.landing_secant(miss, 3.0, 0.5, 4)
        assert ours == nb["landing_secant"](miss, 3.0, 0.5, 4)
    assert plies.landing_secant(lambda e: 0.9 * e - 4.7, 3.0)[2:] == (2, True)
    assert plies.landing_secant(lambda e: e + 3.0, 3.0) == (0.0, 3.0, 2, False)
    names = ("LANDING_TOL", "LANDING_STEPS")
    assert [getattr(plies, n) for n in names] == [nb[n] for n in names]
    # Coverage shares: 0, 1 and 2+ tows by face area, outside the non-wind area.
    added = rng.integers(0, 4, 50)
    area, outside = rng.uniform(1.0, 3.0, 50), rng.random(50) > 0.2
    ours = plies.coverage_shares(added, area, outside)
    np.testing.assert_array_equal(ours, nb["coverage_shares"](added, area, outside))
    count = np.minimum(added, 2)
    expected = [area[outside & (count == k)].sum() for k in range(3)]
    np.testing.assert_allclose(ours, np.array(expected) / area[outside].sum())
    # The hoop angle (tan(alpha) = P / w), its revolutions and a connector's sweep.
    for args in ((2 * np.pi * 50, 6.35), (100.0, 10.0)):
        assert plies.hoop_angle(*args) == nb["hoop_angle"](*args)
    assert plies.hoop_angle(2 * np.pi * 50, 6.35) == pytest.approx(88.842, abs=1e-3)
    for args in ((20.0, 6.35), (63.5, 6.35), (41.3, 6.35)):
        assert plies.hoop_revolutions(*args) == nb["hoop_revolutions"](*args)
    assert plies.hoop_revolutions(20.0, 6.35) == 4
    assert plies.hoop_revolutions(63.5, 6.35) == 10  # whole: not 11
    # Spine stations and length on a bent spine (a parabola in the e1 direction of a
    # tilted axis): a point on the plane perpendicular to the spine at x has the
    # station x; the length is that of the curve.
    a, e1, e2 = axis_frame(direction)
    stations = np.arange(0.0, 401.0, 10.0)
    centroids = (
        point + stations[:, None] * a + (0.002 * (stations - 200) ** 2)[:, None] * e1
    )
    curve = spine.spine_curve(stations, centroids, point, a)
    x = np.array([30.0, 120.0, 200.0, 333.3, 390.0])
    c, t = curve(x)
    side = np.cross(t, e2)  # perpendicular to the spine
    points = c + 40.0 * side + rng.uniform(-30, 30, (len(x), 1)) * e2
    ours = plies.spine_station(points, curve, point, a)
    np.testing.assert_array_equal(ours, nb["spine_station"](points, curve, point, a))
    np.testing.assert_allclose(ours, x, atol=1e-6)
    assert np.abs((points - point) @ a - x).max() > 10  # not the axial coordinate
    args = (curve, a, 50.0, 350.0)
    assert plies.spine_length(*args) == nb["spine_length"](*args)
    fine = curve(np.linspace(50.0, 350.0, 30001))[0]
    chords = np.linalg.norm(np.diff(fine, axis=0), axis=1).sum()
    assert plies.spine_length(*args) == pytest.approx(chords, rel=1e-5)
    assert plies.spine_length(curve, a, 350.0, 50.0) == plies.spine_length(*args)
    t = np.radians(np.linspace(0.0, -400.0, 300))  # 400 deg about a tilted axis
    helix = np.stack([50 * np.cos(t), np.linspace(0.0, 30.0, 300), 50 * np.sin(t)], 1)
    for axis_point, axis_dir in ((np.zeros(3), np.eye(3)[1]), (point, direction)):
        ours = plies.swept_angle(helix + axis_point, axis_point, axis_dir)
        assert ours == nb["swept_angle"](helix + axis_point, axis_point, axis_dir)
    assert plies.swept_angle(helix, np.zeros(3), np.eye(3)[1]) == pytest.approx(400.0)
    assert plies.CONNECTOR_SWEEP == nb["CONNECTOR_SWEEP"] == 180.0


def test_cell_frame_matches_notebook():
    nb = notebook_cell("# Cell frame", PLANNING)
    # A tilted axis, an axis along X (the other zero direction) and every flag.
    axes = [
        (np.array([1.0, -2.0, 3.0]), np.array([0.02, 1.0, -0.03])),
        (np.array([0.0, 5.0, 0.0]), np.array([-2.0, 0.1, 0.0])),
    ]
    for point, direction in axes:
        for flip in (False, True):
            for sign, eye in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                args = (point, direction, 120.0, flip, 37.0, sign, eye, -1234.5)
                ours = cell_transform(*args)
                np.testing.assert_array_equal(ours, nb["cell_transform"](*args))
                rotation = ours[:3, :3]
                np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
                assert np.linalg.det(rotation) == pytest.approx(1.0)


def test_machine_path_matches_notebook():
    nb = notebook_cell("# Machine path:", PLANNING)
    rng = np.random.default_rng(23)
    vertices, faces = ref.load("torus").mesh()
    # Samples on the torus with random tangents and normals.
    k = 60
    points = vertices[rng.choice(len(vertices), k)]
    normals = rng.normal(size=(k, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    tangents = np.cross(normals, rng.normal(size=(k, 3))) + 0.1 * normals
    axis = np.array([1.0, -2.0, 3.0]), np.array([0.02, 1.0, -0.03])
    arc = np.cumsum(rng.uniform(1.5, 2.5, k)) - 2.0
    scene = mesh_scene(vertices, faces)
    directions, noise = rng.normal(size=(k, 3)), rng.normal(0, 1, (k, 3))
    results = []
    for get in (cell_module.__dict__, nb):
        fibre, sides, base = get["roller_pose"](points, tangents, normals, 25.0, 1)
        over = get["roller_pose"](points, tangents, normals, 25.0, -1)
        length, solved = get["free_fibre_length"](scene, base, fibre, 50.0)
        caps = [get["cap_free_fibre"](length, solved, c) for c in (None, 80.0)]
        tcp = base + length[:, None] * fibre
        facing = get["facing_direction"](vertices, faces, scene, tcp)
        rho = get["axis_distance"](tcp, axis[0], axis[1] / np.linalg.norm(axis[1]))
        e1, start = get["mandrel_angle"](tcp, *axis, -1, -1, False, 0.0)
        raised = get["mandrel_angle"](tcp, *axis, 1, 1, True, 15.0)
        heads = [get["head_angles"](directions, facing, eye, 20.0) for eye in (-1, 1)]
        rollers = [get["roller_axis"](*h[1::-1], eye) for h, eye in zip(heads, (-1, 1))]
        tcp_cell = tcp + noise
        lines = get["join_lines"](tcp_cell, e1, arc, rho, 3.0)
        deviation = get["move_deviation"](
            lambda e, start=start: cell_transform(*axis, 0, False, start, -1, -1, e),
            tcp_cell,
            e1,
            lines,
            tcp,
            sides,
            4,
        )
        speed = [
            get["mandrel_speed"](tcp_cell, e1, 0.01, 50.0, m) for m in (None, 60.0)
        ]
        near = get["roller_distance"](scene, tcp, sides, 40.0)
        hits = get["free_fibre_hits"](scene, points, fibre, normals, length)
        results.append(
            (fibre, sides, base, *over, length, solved, facing, rho, e1, start)
            + (*raised, *heads[0], *heads[1], *rollers, lines, *deviation, *speed)
            + (near, hits, *caps[0], *caps[1])
        )
    assert results[0][7].any() and len(results[0][-11]) > 2  # solved, joined
    assert results[0][-1].any() and not results[0][-1].all()  # some capped
    for a, b in zip(*results, strict=True):
        np.testing.assert_array_equal(a, b)
    names = (
        "S_MAX",
        "S_STEP",
        "ROLLER_POINTS",
        "FIBRE_START",
        "FIBRE_LIFT",
        "PICK_TOL",
    )
    assert [getattr(cell_module, n) for n in names] == [nb[n] for n in names]


def test_waypoint_mode_matches_notebook():
    # The cell uses _arc of the cell # Turnarounds, which runs after the path engine.
    namespace = notebook_cell("# Curvature", PLANNING)
    namespace.update(notebook_cell("# Windability", PLANNING))
    namespace = notebook_cell("# Path engine:", PLANNING, namespace)
    namespace = notebook_cell("# Turnarounds:", PLANNING, namespace)
    nb = notebook_cell("# Waypoint mode:", PLANNING, namespace)

    def project(points):
        """Closest points and normals of the cylinder r 50 about +Y."""
        radial = points * [1.0, 0.0, 1.0]
        normals = radial / np.linalg.norm(radial, axis=1, keepdims=True)
        return normals * 50.0 + points * [0.0, 1.0, 0.0], normals

    # A curve on the cylinder: a helix with a bump, its ends and middle fixed.
    rng = np.random.default_rng(41)
    s = np.linspace(0.0, 120.0, 61)
    phi = s * np.sin(np.radians(40.0)) / 50.0 + 0.05 * np.sin(s / 15.0)
    y = s * np.cos(np.radians(40.0)) + rng.normal(0.0, 0.05, len(s))
    points = np.stack([50 * np.cos(phi), y, -50 * np.sin(phi)], axis=1)
    points, normals = project(points)
    fixed = np.zeros(len(s), dtype=bool)
    fixed[[0, 30, -1]] = True
    for name in ("turning_angles", "sideways"):
        ours = getattr(waypoints, name)(points, normals)
        np.testing.assert_array_equal(ours, nb[name](points, normals))
    args = (points, normals)
    assert waypoints.curve_energy(*args) == nb["curve_energy"](*args)
    step = waypoints.curve_step(*args, fixed)
    np.testing.assert_array_equal(step, nb["curve_step"](*args, fixed))
    assert (step[fixed] == 0).all() and (step[~fixed] != 0).any()
    ours = waypoints.smoothest_curve(points, fixed, project)
    theirs = nb["smoothest_curve"](points, fixed, project)
    for a, b in zip(ours, theirs, strict=True):
        np.testing.assert_array_equal(a, b)
    energies, converged = ours[2], ours[3]
    assert converged and energies[-1] < 0.01 * energies[0]
    np.testing.assert_array_equal(ours[0][fixed], points[fixed])
    for energies in ([1.0] * 10, [1.0] * 11, [1.0, *[0.5] * 10], [0.0] * 11):
        assert waypoints.settled(energies) == nb["settled"](energies)
    assert waypoints.settled([1.0] * 11) and not waypoints.settled([1.0] * 10)
    # The G1 condition: the ghost node behind the first, against the direction.
    direction = np.array([0.0, 1.0, 0.0])
    ours = waypoints.with_start_direction(points, fixed, direction)
    theirs = nb["with_start_direction"](points, fixed, direction)
    for a, b in zip(ours, theirs, strict=True):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(ours[0][0], points[0] - [0.0, 2.0, 0.0])
    assert ours[1][0] and (ours[1][1:] == fixed).all()
    names = (
        "NODE_SPACING",
        "STOP_TOL",
        "STOP_WINDOW",
        "ENERGY_FLOOR",
        "MAX_ITERATIONS",
        "DAMPING",
        "AUXILIARY_MOVES",
        "SLIP_WEIGHT",
        "SLIP_TARGET",
        "SLIP_RAISE",
        "STALL_TOL",
        "MAX_ROUNDS",
        "MAX_GROWTH",
    )
    assert [getattr(waypoints, n) for n in names] == [nb[n] for n in names]
    # The slip penalty: P3's window average as a matrix, lambda, the penalised
    # energy and step, the rounds (kappa_n of a helix at 40 deg, mu 0.05).
    arc = np.concatenate([[0.0], np.cumsum(rng.uniform(1.0, 3.0, 60))])
    amounts = rng.normal(size=61)
    for width in (6.35, 1.0, 500.0):
        window = waypoints.window_matrix(arc, width)
        np.testing.assert_array_equal(
            window.toarray(), nb["window_matrix"](arc, width).toarray()
        )
        np.testing.assert_allclose(
            window @ amounts, engine.window_average(amounts, arc, width), atol=1e-12
        )

    def frame(at, _):
        return np.full(len(at), -(np.sin(np.radians(40.0)) ** 2) / 50), np.full(
            len(at), 0.05
        )

    slip = (1e-4, frame, 6.35)
    ours = waypoints.slip_terms(points, normals, frame, 6.35)
    theirs = nb["slip_terms"](points, normals, frame, 6.35)
    for i in (0, 1, 3):
        np.testing.assert_array_equal(ours[i], theirs[i])
    np.testing.assert_array_equal(ours[2].toarray(), theirs[2].toarray())
    assert waypoints.curve_energy(*args, slip) == nb["curve_energy"](*args, slip)
    assert waypoints.curve_energy(*args, slip) > waypoints.curve_energy(*args)
    np.testing.assert_array_equal(
        waypoints.curve_step(*args, fixed, slip),
        nb["curve_step"](*args, fixed, slip),
    )
    ours = waypoints.least_slip(points, fixed, project, frame, 6.35, lambda c: True)
    theirs = nb["least_slip"](points, fixed, project, frame, 6.35, lambda c: True)
    for a, b in zip(ours, theirs, strict=True):
        np.testing.assert_array_equal(a, b)
    assert ours.after < ours.before and ours.rounds >= 1
    np.testing.assert_array_equal(ours[0][fixed], points[fixed])
    # The non-wind area: runs too close, the auxiliary waypoint, the pushed curve.
    depth = np.array([9.0, 2.0, -1.0, 5.0, 3.0, 1.0])
    ours, theirs = waypoints.intrusions(depth, 3.0), nb["intrusions"](depth, 3.0)
    for a, b in zip(ours, theirs, strict=True):
        np.testing.assert_array_equal(a, b)
    assert [list(r) for r in ours] == [[1, 2], [5]]
    # A boundary line along the cylinder at body angle 0 (z = 0, x = 50).
    line = np.column_stack(
        [np.full(201, 50.0), np.linspace(0, 200, 201), np.zeros(201)]
    )

    def nearest(at):
        at = np.asarray(at).reshape(-1, 3)
        i = np.linalg.norm(at[:, None] - line[None], axis=2).argmin(axis=1)
        return np.linalg.norm(at - line[i], axis=1), line[i]

    deepest = project(np.array([[50.0, 100.0, 1.0]]))[0][0]
    args = (deepest, True, nearest, 8.0, project)
    ours = waypoints.auxiliary_waypoint(*args)
    np.testing.assert_array_equal(ours, nb["auxiliary_waypoint"](*args))
    assert nearest(ours)[0][0] == pytest.approx(8.0, abs=1e-6)
    assert ours[2] < 0  # across the boundary from the deepest node
    ours = waypoints.pushed_curve(points, fixed, 20, points[20] + [0, 0, 1.0])
    theirs = nb["pushed_curve"](points, fixed, 20, points[20] + [0, 0, 1.0])
    for a, b in zip(ours, theirs, strict=True):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(ours[0][[0, 30]], points[[0, 30]])
    assert ours[1][20] and ours[1].sum() == fixed.sum() + 1
