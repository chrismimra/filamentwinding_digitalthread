"""P8a viewer (notebook 02): the P1 surface layers, offscreen."""

import numpy as np
import pytest
from planning_reference import DATA, surface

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
