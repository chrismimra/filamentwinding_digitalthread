"""P8a viewer (notebook 02): the P1 surface layers, offscreen."""

import numpy as np
import pytest
from planning_reference import DATA, surface

from digital_thread import dataset
from digital_thread.planning import viewer as viewer_module
from digital_thread.planning.viewer import Viewer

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
    return v.tows[0]["mesh"].points.reshape(-1, 3, 3)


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
    assert v.tows[0]["mesh"].n_cells == 2 * 199  # opens with all tows laid
    for i in (0, 1, 50, 199):
        v.step(i)
        assert v.tows[0]["mesh"].n_cells == 2 * i
        assert v.slider.GetRepresentation().GetValue() == i
    v.step(500)  # clipped to the last point
    assert v.tows[0]["mesh"].n_cells == 2 * 199


def test_several_tow_files_step_in_turn(tmp_path):
    a = _helix_file(tmp_path, n=10)
    b = tmp_path / "second.csv"
    b.write_text(a.read_text())
    v = Viewer(surface("cylinder", None, 5.0), tows=[a, b], off_screen=True)
    assert v.n_steps == 20 and {"tow helix", "tow second"} <= set(v.layers)
    v.step(12)
    assert [t["mesh"].n_cells for t in v.tows] == [2 * 9, 2 * 2]
    v.step(3)
    assert [t["mesh"].n_cells for t in v.tows] == [2 * 3, 0]
    v.plotter.close()


def test_command_line_takes_tow_files(tmp_path):
    png = tmp_path / "view.png"
    args = [str(DATA / "cylinder" / "mesh.stl"), "--axis", "0", "0", "0", "0", "1"]
    args += ["0", "--cache", str(tmp_path), "--screenshot", str(png)]
    args += ["--tow", str(_helix_file(tmp_path))]
    assert viewer_module.main(args) == 0
    assert png.is_file()
