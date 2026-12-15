"""P8a viewer (notebook 02), off screen: the P1 surface layers, the P2 analysis,
P3 paths, P8a programs and tows in the cell frame, and P7 machine paths."""

from itertools import pairwise

import numpy as np
import pytest
import pyvista as pv
from krl_helper import ply, program
from planning_reference import DATA, surface
from test_notebook_reference import PLANNING, notebook_cell

from digital_thread import dataset
from digital_thread.planning import Surface, analyse, march
from digital_thread.planning import viewer as viewer_module
from digital_thread.planning.cell import Machine, machine_path
from digital_thread.planning.kuka import parse_krl
from digital_thread.planning.viewer import Viewer
from digital_thread.planning.viewer_layers import (
    SLIP_COLOUR,
    add_machine_path,
    add_path,
)

P1_LAYERS = {
    "winding surface",
    "spine",
    "non-wind faces",
    "surface edges",
    "k1",
    "k2",
}
# The cylinder has surface edges and no non-wind area, the vessel the opposite.
SURFACES = {"cylinder": ("cylinder", None, 5.0), "vessel": ("vessel", 20.0, 5.0)}


@pytest.fixture(params=SURFACES)
def view(request):
    s = surface(*SURFACES[request.param])
    v = Viewer(s, off_screen=True)
    yield s, v
    v.plotter.close()


def _shown(layer):
    return [bool(a.GetVisibility()) for a in layer.actors]


def _data(actor):
    """The dataset an actor draws (after its mapper's pipeline ran)."""
    actor.mapper.Update()
    return actor.mapper.dataset


def test_every_p1_layer_exists_and_switches_off(view):
    _, v = view
    assert set(v.layers) == P1_LAYERS
    for layer in v.layers.values():
        layer.visible = True
        assert all(_shown(layer)) and layer.checkbox.GetRepresentation().GetState()
        layer.visible = False
        assert not any(_shown(layer))
        assert not layer.checkbox.GetRepresentation().GetState()


def test_layers_show_the_surface_data(view):
    s, v = view
    assert v.mesh.n_cells == len(s.faces)
    assert _data(v.layers["surface edges"].actors[0]).n_lines == len(s.surface_edges)
    assert _data(v.layers["spine"].actors[1]).n_points == len(s.spine_stations)
    nonwind = v.layers["non-wind faces"].actors
    assert sum(_data(a).n_cells for a in nonwind) == s.nonwind.sum()
    k1 = _data(v.layers["k1"].actors[0]).cell_data["k1"]
    np.testing.assert_array_equal(k1, s.k1)


def test_one_colour_layer_at_a_time(view):
    _, v = view
    v.layers["k1"].visible = True
    v.layers["k2"].visible = True
    assert not any(_shown(v.layers["k1"])) and all(_shown(v.layers["k2"]))


def test_screenshot_renders_and_step_without_path_is_a_no_op(view):
    _, v = view
    v.step(3)
    image = v.screenshot()
    assert image.ndim == 3 and image.std() > 0


def test_command_line_opens_the_cylinder_offscreen(tmp_path):
    png = tmp_path / "view.png"
    args = [str(DATA / "cylinder" / "mesh.stl"), "--axis", "0", "0", "0", "0", "1"]
    args += ["0", "--cache", str(tmp_path), "--screenshot", str(png)]
    assert viewer_module.main(args) == 0
    assert png.is_file() and (tmp_path / "surface.npz").is_file()


def test_command_line_takes_the_non_wind_radius_and_axial_range(tmp_path):
    args = [str(DATA / "cylinder" / "mesh.stl"), "--axis", "0", "0", "0", "0", "1"]
    args += ["0", "--r-nonwind", "60", "--nonwind-range", "300", "100"]
    args += ["--mesh-size", "20", "--cache", str(tmp_path)]
    args += ["--screenshot", str(tmp_path / "view.png")]
    assert viewer_module.main(args) == 0
    settings = Surface.load(tmp_path / "surface.npz").settings
    assert settings["r_nonwind"] == 60.0
    assert settings["nonwind_range"] == [100.0, 300.0]


# Tow ribbons --------------------------------------------------------------------

R_CYLINDER = 50.0  # mm


def _helix_file(folder, n=200, offset=0.3):
    """A tow file: helix on the P0 cylinder (r 50 about the Y axis, y 0..400),
    `offset` mm off the surface so the snapping has something to do."""
    t = np.linspace(0, 2 * np.pi, n)
    r = R_CYLINDER + offset
    points = np.column_stack([r * np.cos(t), np.linspace(50, 350, n), r * np.sin(t)])
    path = folder / "helix.csv"
    dataset.write_path(path, points)
    return path


@pytest.fixture
def tow_view(tmp_path):
    s = surface("cylinder", None, 5.0)
    v = Viewer(s, tows=[_helix_file(tmp_path)], tow_width=6.35, off_screen=True)
    yield v
    v.plotter.close()


def _ribbon(v):
    """Edge-centre-edge vertex triples (n, 3, 3) of the first tow's ribbon."""
    return v.tows[0].mesh.points.reshape(-1, 3, 3)


def test_tow_ribbon_has_tow_width(tow_view):
    rows = _ribbon(tow_view)
    width = np.linalg.norm(rows[:, 2] - rows[:, 0], axis=1)
    np.testing.assert_allclose(width, 6.35, atol=1e-9)
    # across the path: perpendicular to the path tangent
    tangent = np.gradient(rows[:, 1], axis=0)
    cos = np.einsum("ij,ij->i", rows[:, 2] - rows[:, 0], tangent)
    assert np.all(np.abs(cos) / width / np.linalg.norm(tangent, axis=1) < 1e-6)


def test_tow_ribbon_centre_lies_on_the_surface(tow_view):
    centre = _ribbon(tow_view)[:, 1]  # the file is 0.3 mm off the surface
    _, closest = tow_view.mesh.find_closest_cell(centre, return_closest_point=True)
    assert np.linalg.norm(centre - closest, axis=1).max() < 1e-4  # on the mesh
    r = np.linalg.norm(centre[:, [0, 2]], axis=1)
    assert np.abs(r - R_CYLINDER).max() < 0.01  # and on the cylinder (measured 0.002)


def test_stepping_reveals_the_ribbon_up_to_the_point(tow_view):
    v = tow_view
    assert v.n_steps == 200 and v.layers["tow helix"].visible
    assert v.slider.GetRepresentation().GetMaximumValue() == 199
    assert v.tows[0].mesh.n_cells == 2 * 199  # opens with all tows laid
    for i in (0, 1, 50, 199):
        v.step(i)
        assert v.tows[0].mesh.n_cells == 2 * i
        assert v.slider.GetRepresentation().GetValue() == i
    v.step(500)  # clipped to the last point
    assert v.tows[0].mesh.n_cells == 2 * 199


def test_several_tow_files_step_in_turn(tmp_path):
    a = _helix_file(tmp_path, n=10)
    b = tmp_path / "second.csv"
    b.write_text(a.read_text())
    v = Viewer(surface("cylinder", None, 5.0), tows=[a, b], off_screen=True)
    assert v.n_steps == 20 and {"tow helix", "tow second"} <= set(v.layers)
    v.step(12)
    assert [t.mesh.n_cells for t in v.tows] == [2 * 9, 2 * 2]
    v.step(3)
    assert [t.mesh.n_cells for t in v.tows] == [2 * 3, 0]
    v.plotter.close()


def test_command_line_takes_tow_files(tmp_path):
    png = tmp_path / "view.png"
    args = [str(DATA / "cylinder" / "mesh.stl"), "--axis", "0", "0", "0", "0", "1"]
    args += ["0", "--cache", str(tmp_path), "--screenshot", str(png)]
    args += ["--tow", str(_helix_file(tmp_path))]
    assert viewer_module.main(args) == 0
    assert png.is_file()


# KUKA program in the cell frame -------------------------------------------------

# Rows (X, Y, Z, A, B, C, E1, E2) of a short hoop on the cylinder, like the example:
# the TCP 30 mm off the surface at -X, E1 decreasing by 100 deg per move.
HOOP = [
    [-80, 100, 0, 0, 0, 0, 0, 0],
    [-80, 112, 0, 0, 0, 0, -100, 0],
    [-80, 124, 3, 0, 0, 0, -200, 0],
]


@pytest.fixture
def program_view():
    text = program(ply("Layer_1", HOOP, cycles=2))
    v = Viewer(surface("cylinder", None, 5.0), program=parse_krl(text), off_screen=True)
    yield v
    v.plotter.close()


def _mandrel_point(v, point):
    """Where the winding surface layer draws the STEP point `point` (BASE 1)."""
    m = np.asarray(v.layers["winding surface"].actors[0].user_matrix)
    return m[:3, :3] @ point + m[:3, 3]


def test_stepping_moves_the_tcp_to_the_parsed_position(program_view):
    v = program_view
    expected = parse_krl(program(ply("Layer_1", HOOP, cycles=2))).positions
    assert v.n_steps == len(v.playback.positions) > len(expected)  # sub-stepped
    assert v.slider.GetRepresentation().GetMaximumValue() == v.n_steps - 1
    for k in range(len(expected)):
        i = np.flatnonzero(v.playback.program_step == k)[-1]
        v.step(i)
        np.testing.assert_allclose(v.playback.tcp.points[0], expected[k, :3], atol=1e-9)
        assert v.e1 == expected[k, 6]
        assert v.playback.trail.n_cells == 1 and v.playback.trail.lines[0] == max(
            i + 1, 2
        )
    assert "Layer_1" in v.step_text.GetText(2)


def test_example_like_program_faces_the_mandrel_to_its_tcp_on_minus_x(program_view):
    v = program_view
    v.step(0)  # E1 = 0: body angle 0 (the E1 offset) faces the roller, at -X
    assert v.playback.tcp.points[0, 0] < 0
    point = np.array([50.0, 100.0, 0.0])  # body angle 0 on the cylinder
    np.testing.assert_allclose(_mandrel_point(v, point), [-50, 100, 0], atol=1e-9)


def _cell_angle(point):
    """Angle (deg) of a BASE 1 point counter-clockwise about +Y from -X."""
    return np.degrees(np.arctan2(point[2], -point[0]))


def test_mandrel_turns_with_e1_and_the_e1_offset(program_view):
    v = program_view
    point = np.array([50.0, 100.0, 0.0])  # body angle 0 on the cylinder
    v.step(0)  # E1 = 0
    v.set_machine(Machine(e1_offset=30.0))
    turned = _mandrel_point(v, point)
    assert _cell_angle(turned) == pytest.approx(-30.0)
    assert turned[1] == pytest.approx(100.0)
    i = np.flatnonzero(v.playback.program_step == 1)[-1]  # E1 = -100: CCW by 100 deg
    v.step(i)
    assert _cell_angle(_mandrel_point(v, point)) == pytest.approx(70.0)
    tcp = np.asarray(v.layers["TCP"].actors[1].user_matrix)
    np.testing.assert_array_equal(tcp, np.eye(4))  # the TCP stays in BASE 1


def test_tows_turn_with_the_mandrel_and_the_slider_follows_the_program(tmp_path):
    text = program(ply("Layer_1", HOOP))
    machine = tmp_path / "machine.json"
    Machine(e1_offset=10.0).save(machine)
    v = Viewer(
        surface("cylinder", None, 5.0),
        tows=[_helix_file(tmp_path)],
        program=text_file(tmp_path, text),
        machine=machine,
        off_screen=True,
    )
    assert v.machine == Machine(e1_offset=10.0)
    assert v.n_steps == len(v.playback.positions)
    for i in (0, v.n_steps // 2):
        v.step(i)
        assert v.tows[0].mesh.n_cells == 2 * 199  # in full
        tow = np.asarray(v.layers["tow helix"].actors[0].user_matrix)
        np.testing.assert_array_equal(tow, v.matrix)
    v.plotter.close()


def text_file(folder, text):
    path = folder / "program.src"
    path.write_text(text)
    return path


def test_command_line_takes_a_program_and_a_machine(tmp_path):
    png = tmp_path / "view.png"
    machine = tmp_path / "machine.json"
    Machine(y_offset=-50.0).save(machine)
    args = [str(DATA / "cylinder" / "mesh.stl"), "--axis", "0", "0", "0", "0", "1"]
    args += ["0", "--cache", str(tmp_path), "--screenshot", str(png)]
    args += ["--program", str(text_file(tmp_path, program(ply("L", HOOP))))]
    args += ["--machine", str(machine)]
    assert viewer_module.main(args) == 0
    assert png.is_file()


# P3 paths ----------------------------------------------------------------------


def test_path_layer_steps_along_the_path_and_turns_with_the_mandrel():
    s = surface("cylinder", None, 5.0)
    path = march(s, [50.0, 100.0, 0.0], 45, 1, 200.0)
    v = Viewer(s, off_screen=True)
    add_path(v, path)
    add_path(v, march(s, [50.0, 300.0, 0.0], 45, -1, 100.0))  # a second one
    assert {"path", "path'"} <= set(v.layers)
    actor = v.layers["path"].actors[0]
    for i in (1, 20, len(path.points) - 1):
        v.step(i)
        assert _data(actor).n_cells == 2 * i  # laid up to point i
        x, y, z = path.points[i]
        assert f"({x:.1f}, {y:.1f}, {z:.1f}) mm" in v.step_text.GetText(2)
    ribbon = _data(actor).points.reshape(-1, 3, 3)
    np.testing.assert_allclose(ribbon[:, 1], path.points, atol=1e-4)
    v.set_machine(Machine(e1_offset=30.0))
    np.testing.assert_array_equal(np.asarray(actor.user_matrix), v.matrix)
    assert v.screenshot().std() > 0
    v.plotter.close()


def test_path_is_coloured_by_its_slippage_and_its_summary_shown():
    s = surface("cylinder", None, 5.0)
    path = march(s, [50.0, 100.0, 0.0], 45, 1, 100.0, slip=0.1, mu=(0.2, 0.2))
    path.lam[:5], path.bridges[:5] = np.nan, True  # as if it bridged at its start
    v = Viewer(s, off_screen=True)
    add_path(v, path)
    v.step(20)
    ribbon = _data(v.layers["path"].actors[0])
    ratio = ribbon.active_scalars.reshape(-1, 3)
    np.testing.assert_allclose(ratio, np.repeat(path.ratio[:, None], 3, 1))
    table = v.layers["path"].actors[0].mapper.lookup_table
    assert table.scalar_range == (0.0, 1.02)  # red above: where it slips (P4)
    assert table.above_range_color == "red" and table.nan_color == "magenta"
    markers = _data(v.layers["path"].actors[1])
    np.testing.assert_allclose(markers.points, path.points[:5], atol=1e-4)
    text = v.layers["path summary"].actors[0].GetText(3)
    assert "lambda" in text and "5 bridging points" in text and "complete" in text
    assert v.layers["path summary"].visible
    assert not v.layers["surface summary"].visible
    v.plotter.close()


def test_path_grows_with_the_slider():
    s = surface("cylinder", None, 5.0)
    path = march(s, [50.0, 380.0, 0.0], 45, 1, 100.0)  # fails at the open end
    path.lam[[3, 10]], path.bridges[[3, 10]] = np.nan, True
    v = Viewer(s, off_screen=True)
    add_path(v, march(s, [50.0, 100.0, 0.0], 45, 1, 50.0), name="first")
    add_path(v, path)
    first, n = v.tows[0], len(path.points)
    ribbon, dots, cross = (_data(a) for a in v.layers["path"].actors)
    for i, shown, dot, lines in ((0, 0, 0, 0), (5, 5, 1, 0), (n - 2, n - 2, 2, 0)):
        v.step(v.tows[1].offset + i)
        assert ribbon.n_cells == 2 * shown and first.mesh.n_cells == 2 * (
            len(first.points) - 1
        )
        assert dots.n_verts == dot and cross.n_lines == lines
    v.step(v.n_steps - 1)
    assert ribbon.n_cells == 2 * (n - 1) and dots.n_verts == 2 and cross.n_lines == 2
    v.step(2)  # in the first path: the second one not yet laid
    assert ribbon.n_cells == 0 and dots.n_verts == 0 and cross.n_lines == 0
    v.plotter.close()


def test_failed_path_shows_a_cross_at_its_end_and_the_reason():
    s = surface("cylinder", None, 5.0)
    failed = march(s, [50.0, 380.0, 0.0], 45, 1, 100.0)
    v = Viewer(s, off_screen=True)
    add_path(v, march(s, [50.0, 100.0, 0.0], 45, 1, 50.0), name="good")
    add_path(v, failed, name="bad")
    assert len(v.layers["good"].actors) == 1
    _, cross = v.layers["bad"].actors
    np.testing.assert_allclose(_data(cross).center, failed.points[-1], atol=1e-3)
    assert _data(cross).n_lines == 2
    text = v.layers["path summary"].actors[0].GetText(3)
    assert "good: Path" in text and "bad: Path" in text
    assert "surface edge" in text
    v.layers["bad"].visible = False
    assert not any(_shown(v.layers["bad"]))
    v.set_machine(Machine(e1_offset=30.0))
    np.testing.assert_array_equal(np.asarray(cross.user_matrix), v.matrix)
    assert v.screenshot().std() > 0
    v.plotter.close()


def test_turnarounds_are_outlined_with_the_non_wind_boundary():
    s = surface("vessel", 20.0, 5.0)
    path = march(s, [50.0, 250.0, 0.0], 25, 1, 400.0, turnarounds=True)
    v = Viewer(s, off_screen=True)
    add_path(v, path)
    assert {"path turnarounds", "non-wind boundary"} <= set(v.layers)
    # The boundary: the non-wind circle (20 mm round the axis) on both domes.
    boundary = _data(v.layers["non-wind boundary"].actors[0])
    rho = np.hypot(boundary.points[:, 0], boundary.points[:, 2])
    np.testing.assert_allclose(rho, 20.0, atol=0.2)
    y = boundary.points[:, 1]
    assert boundary.n_lines > 20 and (y < 0).any() and (y > 300).any()
    # The outline: both edges of the ribbon over the turnaround, half a tow width
    # from the path, growing with the slider.
    outline = _data(v.layers["path turnarounds"].actors[0])
    (a, b), n = path.turnarounds[0], len(path.points)
    assert outline.n_lines == 2 * (b - a)
    lines = outline.lines.reshape(-1, 3)[:, 1:]
    centre = path.points[lines // 3]
    side = np.linalg.norm(outline.points[lines] - centre, axis=2)
    np.testing.assert_allclose(side, 6.35 / 2, rtol=1e-6)
    for i, shown in ((a, 0), (a + 3, 6), (n - 1, 2 * (b - a))):
        v.step(v.tows[0].offset + i)
        assert outline.n_lines == shown
    assert "1 turnarounds" in v.layers["path summary"].actors[0].GetText(3)
    assert v.screenshot().std() > 0
    v.plotter.close()


def test_turnaround_short_of_the_distance_is_marked():
    # A turnaround without room for half a tow width before the open end (y = 400;
    # test_planning_turnaround): marked where it comes closest, flagged in the
    # summary.
    s = surface("cylinder", None, 5.0)
    path = march(s, [50.0, 273.0, 0.0], 30, 1, 470.0, mu=(0.4, 0.4), turnarounds=True)
    assert len(path.turnarounds) == 1 and path.shortfall[0] > 0
    v = Viewer(s, off_screen=True)
    add_path(v, path)
    _, marker = v.layers["path turnarounds"].actors
    outermost = np.argmax(path.points[:, 1])
    np.testing.assert_allclose(_data(marker).points, path.points[[outermost]])
    assert "1 SHORT" in v.layers["path summary"].actors[0].GetText(3)
    for i, shown in ((outermost - 1, 0), (outermost, 1)):
        v.step(v.tows[0].offset + i)
        assert _data(marker).n_verts == shown
    v.plotter.close()


# P2 mandrel analysis ------------------------------------------------------------

# The dimpled cylinder at the 1 mm planning mesh of the P2 tests (shared with them):
# one listed region, the dimple facing +Z.


@pytest.fixture(scope="module")
def dimple():
    s = surface("dimple")
    return s, analyse(s)


@pytest.fixture
def analysis_view(dimple):
    s, analysis = dimple
    # The eye on +X: at E1 = 0 the STEP frame is BASE 1.
    v = Viewer(s, analysis=analysis, machine=Machine(eye_side=1), off_screen=True)
    yield v
    v.plotter.close()


def test_dimple_windability_layer_exists_and_region_1_is_labelled(analysis_view):
    v = analysis_view
    s, analysis = v.surface, v.analysis.result
    classes = _data(v.layers["windability"].actors[0]).cell_data["windability"]
    np.testing.assert_array_equal(classes, analysis.face_class)
    width = _data(v.layers["admissible alpha width"].actors[0]).cell_data["alpha width"]
    np.testing.assert_array_equal(width, 2 * analysis.alpha_half)
    assert list(v.analysis.labels.point_data["label"]) == ["1"]
    assert all(_shown(v.layers["region numbers"]))
    # on the dimple: a face of region 1, at E1 = 0 the label is at its STEP point
    centroids = s.vertices[s.faces[analysis.regions[0].faces]].mean(axis=1)
    distance = np.linalg.norm(centroids - v.analysis.labels.points[0], axis=1)
    assert distance.min() < 1e-9
    assert "Mandrel analysis" in v.analysis.info.GetText(3)
    assert v.layers["analysis summary"].visible
    v.layers["surface summary"].visible = True
    assert not v.layers["analysis summary"].visible
    assert v.screenshot().std() > 0


def test_analysis_colour_layers_share_the_colour_slot(analysis_view):
    v = analysis_view
    colour = {name for name, layer in v.layers.items() if layer.group == "colour"}
    assert colour == {"k1", "k2", "windability", "admissible alpha width"}
    v.layers["admissible alpha width"].visible = True
    assert not any(_shown(v.layers["windability"]))


def test_analysis_layers_turn_with_the_mandrel(analysis_view):
    v = analysis_view
    label = v.analysis.labels.points[0].copy()
    v.set_machine(Machine(e1_offset=30.0, eye_side=1))
    for name in ("windability", "admissible alpha width"):
        matrix = np.asarray(v.layers[name].actors[0].user_matrix)
        np.testing.assert_array_equal(matrix, v.matrix)
    m = np.asarray(v.matrix)
    np.testing.assert_allclose(
        v.analysis.labels.points[0], m[:3, :3] @ label + m[:3, 3]
    )
    assert np.linalg.norm(v.analysis.labels.points[0] - label) > 1.0


def test_command_line_adds_the_analysis(tmp_path):
    png = tmp_path / "view.png"
    args = [str(DATA / "cylinder" / "mesh.stl"), "--axis", "0", "0", "0", "0", "1"]
    args += ["0", "--cache", str(tmp_path), "--screenshot", str(png), "--analyse"]
    assert viewer_module.main(args) == 0
    assert png.is_file()


def test_p2_usage_cell_runs_on_the_dimple_off_screen(tmp_path, monkeypatch, capsys):
    # The notebook's P2 usage cell with only the dimpled cylinder present (banana
    # and showcase missing), the window off screen. Its plan folder holds the
    # tests' shared dimple surface (same inputs), so nothing is remeshed.
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    cache = tmp_path / "dimple" / "surface.npz"
    cache.parent.mkdir()
    surface("dimple").save(cache)
    mtime = cache.stat().st_mtime_ns
    missing = tmp_path / "missing.step"
    nb = notebook_cell(
        "# Mandrel analysis (usage)",
        PLANNING,
        {
            "repo": DATA.parents[2],
            "mandrel_file": missing,
            "showcase_file": missing,
            "save_location": tmp_path,
        },
    )
    out = capsys.readouterr().out
    assert cache.stat().st_mtime_ns == mtime  # loaded from the plan folder
    assert out.count("Mandrel analysis of") == 1
    assert out.count("missing.step not found: analysis skipped") == 2
    assert len(nb["analysis"].regions) == 1 and not nb["analysis"].regions[0].bend


# P7 machine path ------------------------------------------------------------------


def test_spine_colour_differs_from_the_slip_colour(view):
    _, v = view
    slip = np.array(pv.Color(SLIP_COLOUR).float_rgb)
    for actor in v.layers["spine"].actors:
        assert np.linalg.norm(np.array(actor.prop.color.float_rgb) - slip) > 0.5


def test_machine_path_plays_with_the_roller_the_free_fibre_and_the_growing_path():
    s = surface("cylinder", None, 5.0)
    path = march(s, [50.0, 100.0, 0.0], 70, 1, 250.0)
    mp = machine_path(path, s)
    v = Viewer(s, off_screen=True)
    add_machine_path(v, mp)
    assert {"machine path", "roller", "machine flags", "TCP"} <= set(v.layers)
    assert v.machine.e1_offset == mp.start_body_angle
    ribbon, fibre = (_data(a) for a in v.layers["machine path"].actors)
    roller = _data(v.layers["roller"].actors[0])
    seen = []
    for i in (0, v.n_steps // 2, v.n_steps - 1):
        v.step(i)
        k = v.playback.program_step[i]
        seen.append((ribbon.n_cells, fibre.points.copy(), roller.points.copy()))
        np.testing.assert_allclose(roller.points.mean(axis=0), v.playback.tcp.points[0])
        length = np.linalg.norm(np.diff(roller.points, axis=0))
        assert length == pytest.approx(Machine().roller_length)
        if i == v.n_steps - 1:
            assert k == len(mp.lines) - 1
            np.testing.assert_allclose(fibre.points[0], path.points[-1], atol=1e-9)
            leave = np.linalg.norm(np.diff(fibre.points, axis=0))
            assert leave == pytest.approx(mp.free_fibre_length[-1])
            axis = np.diff(roller.points, axis=0)[0] / length
            wanted = mp.roller_axes(mp.yaw, mp.e2)[-1]
            np.testing.assert_allclose(axis, wanted, atol=1e-12)
    assert seen[0][0] == 0 < seen[1][0] < seen[2][0] == 2 * (len(path.points) - 1)
    for a, b in pairwise(seen):
        assert not np.allclose(a[1], b[1]) and not np.allclose(a[2], b[2])
    text = v.layers["path summary"].actors[0].GetText(3)
    assert "machine path: Machine path" in text and "free fibre" in text
    v.plotter.close()


def test_machine_path_flags_show_on_the_part():
    s = surface("cylinder", None, 5.0)
    # 26 mm of contact offset leave the hoop's free fibre shorter than the roller.
    mp = machine_path(
        march(s, [50.0, 100.0, 0.0], 90, 1, 200.0), s, Machine(contact_offset=26)
    )
    v = Viewer(s, off_screen=True)
    add_machine_path(v, mp)
    markers = [_data(a) for a in v.layers["machine flags"].actors]
    assert len(markers) == 1  # collision; the speed is not checked
    np.testing.assert_allclose(markers[0].points, mp.path.points[mp.lines], atol=1e-4)
    v.plotter.close()


def test_capped_free_fibre_shows_on_the_part():
    s = surface("cylinder", None, 5.0)
    # At 17 deg the free fibre would be 226 mm: capped at 200 mm on every line.
    mp = machine_path(march(s, [50.0, 10.0, 0.0], 17, 1, 200.0), s)
    assert mp.capped.all() and not mp.collision.any() and not mp.yaw_limit.any()
    v = Viewer(s, off_screen=True)
    add_machine_path(v, mp)
    markers = [_data(a) for a in v.layers["machine flags"].actors]
    assert len(markers) == 1
    np.testing.assert_allclose(markers[0].points, mp.path.points[mp.lines], atol=1e-4)
    v.plotter.close()


def test_machine_path_outlines_its_turnarounds_as_it_lays_them():
    # A path with turnarounds (P4) played as a program: its turnarounds outlined
    # (as for add_path) up to the touch-down point, with the non-wind boundary.
    s = surface("vessel", 20.0, 5.0)
    path = march(s, [50.0, 250.0, 0.0], 25, 1, 400.0, turnarounds=True)
    mp = machine_path(path, s)
    v = Viewer(s, off_screen=True)
    add_machine_path(v, mp)
    assert {"machine path turnarounds", "non-wind boundary"} <= set(v.layers)
    outline = _data(v.layers["machine path turnarounds"].actors[0])
    ribbon = _data(v.layers["machine path"].actors[0])
    (a, b), seen = path.turnarounds[0], []
    for i in range(v.n_steps):
        v.step(i)
        laid = ribbon.n_cells // 2  # path segments laid
        seen.append(outline.n_lines)
        assert outline.n_lines == 2 * int(np.clip(laid - a, 0, b - a))
    assert seen[0] == 0 and seen[-1] == 2 * (b - a)
    assert len(set(seen)) > 3  # it grows
    v.plotter.close()
