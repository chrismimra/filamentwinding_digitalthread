"""Viewer (notebook 02, P8a): a pyvista 3D view of the planning results.

`Viewer(surface)` shows the P1 surface layers; every later slice adds its results
as further layers with `add_layer`. Each layer is switchable (`viewer.layers[name]
.visible`, and a checkbox in the window). Layers of one `group` are exclusive:
switching one on switches the others off (the colour layers share one colour bar
slot this way).

Window from the command line:
    python -m digital_thread.planning.viewer <mandrel> --axis X Y Z DX DY DZ
        [--r-nonwind R] [--mesh-size H] [--cache FOLDER]

Frame and units: the STEP frame of the mandrel, mm. The cell frame (BASE 1) comes
with the KUKA program (P8a ticket 4).
"""

import argparse
import sys
import textwrap
from pathlib import Path

import numpy as np
import pyvista as pv

from digital_thread.planning.surface import Surface, build_surface, summary

CHECKBOX_SIZE = 20  # px
CHECKBOX_GAP = 6  # px between rows
INFO_WIDTH = 80  # characters per line of the text panel
CURVATURE_CMAP = "coolwarm"  # concave positive: red concave, blue convex


class Layer:
    """One switchable layer: its actors (meshes, colour bars, labels) shown together."""

    def __init__(self, viewer, name, actors, group=None):
        self._viewer = viewer
        self.name = name
        self.actors = list(actors)
        self.group = group
        self.checkbox = None
        self._visible = True

    @property
    def visible(self):
        return self._visible

    @visible.setter
    def visible(self, on):
        self._viewer._set_visible(self, bool(on))
        self._viewer.plotter.render()


class Viewer:
    """3D view of a P1 Surface with switchable layers.

    `layers` maps name -> Layer. `step(i)` moves through the steps of the path data
    (tows, KUKA program; later tickets); without path data it does nothing.
    `off_screen=True` renders without a window (tests, screenshots).
    """

    def __init__(self, surface: Surface, off_screen=False):
        self.surface = surface
        self.plotter = pv.Plotter(off_screen=off_screen, notebook=False)
        self.plotter.enable_depth_peeling()
        self.layers: dict[str, Layer] = {}
        self.n_steps = 0  # path data (later tickets) sets the number of steps
        self._steppers = []  # callables step(i) of the layers that move
        self.mesh = _surface_mesh(surface)
        self._add_surface_layers()
        self.info = self.plotter.add_text(
            "", position="upper_right", font_size=8, color="black"
        )
        self.set_info(summary(surface))
        self.plotter.add_axes(viewport=(0.85, 0.0, 1.0, 0.15))
        self.plotter.camera_position = "iso"

    # Layer registry ---------------------------------------------------------

    def add_layer(self, name, actors, visible=True, group=None):
        """Register `actors` (one or a list) as the switchable layer `name`, with a
        checkbox and label in the window. Returns the Layer."""
        if name in self.layers:
            raise ValueError(f"layer {name!r} exists")
        if not isinstance(actors, (list, tuple)):
            actors = [actors]
        layer = Layer(self, name, actors, group)
        self.layers[name] = layer
        y = 10 + (len(self.layers) - 1) * (CHECKBOX_SIZE + CHECKBOX_GAP)  # px
        layer.checkbox = self.plotter.add_checkbox_button_widget(
            lambda on, layer=layer: self._set_visible(layer, on),
            value=visible,
            position=(10, y),
            size=CHECKBOX_SIZE,
            border_size=2,
        )
        self.plotter.add_text(
            name, position=(15 + CHECKBOX_SIZE, y + 2), font_size=10, color="black"
        )
        self._set_visible(layer, visible)
        return layer

    def _set_visible(self, layer, on):
        if on and layer.group is not None:
            for other in self.layers.values():
                if other is not layer and other.group == layer.group:
                    self._set_visible(other, False)
        layer._visible = on
        for actor in layer.actors:
            actor.SetVisibility(on)
        if layer.checkbox is not None:
            layer.checkbox.GetRepresentation().SetState(int(on))

    def set_info(self, text):
        """The text panel (upper right), e.g. a slice's summary; long lines are
        wrapped and cut so the panel keeps a readable font size."""
        lines = [
            wrapped
            for line in text.splitlines()
            for wrapped in textwrap.wrap(
                line,
                INFO_WIDTH,
                subsequent_indent="    ",
                max_lines=3,
                placeholder=" ...",
                drop_whitespace=False,
            )
            or [""]
        ]
        self.info.SetText(3, "\n".join(lines))  # 3: upper right corner

    # Steps ------------------------------------------------------------------

    def step(self, i):
        """Show step i of the path data; a no-op while there is none."""
        if self.n_steps == 0:
            return
        i = int(np.clip(i, 0, self.n_steps - 1))
        for stepper in self._steppers:
            stepper(i)

    def show(self, **kwargs):
        """Open the VTK window (also from the notebook; no browser embedding)."""
        return self.plotter.show(**kwargs)

    def screenshot(self, path=None):
        """Render and return the image (and write it to `path` if given)."""
        self.plotter.render()
        return self.plotter.screenshot(path)

    # P1 surface layers ------------------------------------------------------

    def _add_surface_layers(self):
        s, p = self.surface, self.plotter
        self.add_layer(
            "winding surface",
            p.add_mesh(self.mesh, color="lightgrey", opacity=0.6, smooth_shading=False),
        )
        nonwind = self.mesh.extract_cells(np.flatnonzero(s.nonwind))
        if nonwind.n_cells:
            actor = p.add_mesh(nonwind, color="dimgrey")
            _in_front(actor, 2)  # also in front of the colour layers
            self.add_layer("non-wind faces", actor)
        else:
            self.add_layer("non-wind faces", [])
        self.add_layer(
            "surface edges",
            p.add_mesh(
                _lines(s.vertices, s.surface_edges),
                color="orange",
                line_width=4,
                render_lines_as_tubes=True,
            ),
        )
        spine = pv.lines_from_points(s.spine_centroids)
        stations = pv.PolyData(s.spine_centroids)
        self.add_layer(
            "spine",
            [
                p.add_mesh(
                    spine, color="black", line_width=4, render_lines_as_tubes=True
                ),
                p.add_mesh(
                    stations,
                    color="crimson",
                    point_size=6,
                    render_points_as_spheres=True,
                ),
            ],
        )
        for field in ("k1", "k2"):
            self.add_layer(
                field,
                self._colour_layer(field, f"{field} (1/mm, concave +)"),
                visible=False,
                group="colour",
            )

    def _colour_layer(self, field, title):
        """Surface coloured per face by `field`, symmetric limits about 0."""
        values = self.mesh.cell_data[field]
        lim = float(np.percentile(np.abs(values), 98)) or 1e-6
        actor = self.plotter.add_mesh(
            self.mesh.copy(),  # own active scalars per layer
            scalars=field,
            preference="cell",
            cmap=CURVATURE_CMAP,
            clim=(-lim, lim),
            scalar_bar_args={
                "title": title,
                "position_x": 0.3,
                "position_y": 0.02,
                "width": 0.4,
            },
        )
        _in_front(actor)
        return [actor, self.plotter.scalar_bars[title]]


def _surface_mesh(surface):
    """The planning mesh as PolyData, with k1 and k2 as cell data."""
    faces = np.column_stack([np.full(len(surface.faces), 3), surface.faces])
    mesh = pv.PolyData(surface.vertices, faces.ravel())
    mesh.cell_data["k1"] = surface.k1
    mesh.cell_data["k2"] = surface.k2
    return mesh


def _lines(vertices, edges):
    """Edges (k, 2) as line segments."""
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    lines = np.column_stack([np.full(len(edges), 2), edges])
    return pv.PolyData(vertices, lines=lines.ravel())


def _in_front(actor, level=1):
    """Draw an overlay of the surface's own faces in front of it (no z-fighting);
    a higher level is drawn in front of a lower one."""
    actor.mapper.SetResolveCoincidentTopologyToPolygonOffset()
    actor.mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(
        -2 * level, -2 * level
    )


def open_mandrel(
    mandrel_file, axis, r_nonwind, mesh_size=5, cache=None, off_screen=False
):
    """Viewer of a mandrel file (STEP or STL) and its axis: the surface from
    `build_surface` (loaded from `cache` while its inputs do not change)."""
    surface = build_surface(
        mandrel_file, axis, r_nonwind, mesh_size=mesh_size, cache=cache
    )
    return Viewer(surface, off_screen=off_screen)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m digital_thread.planning.viewer",
        description="3D viewer of a mandrel's winding surface (notebook 02, P8a).",
    )
    parser.add_argument("mandrel", type=Path, help="mandrel file (STEP or STL)")
    parser.add_argument(
        "--axis",
        nargs="+",
        required=True,
        metavar="A",
        help="winding axis: X Y Z DX DY DZ (point, direction) or a calibration bundle",
    )
    parser.add_argument("--r-nonwind", type=float, default=None, help="mm")
    parser.add_argument("--mesh-size", type=float, default=5.0, help="mm")
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path("plan"),
        help="plan folder for surface.npz (default ./plan)",
    )
    parser.add_argument(
        "--screenshot", type=Path, help="render off screen to this PNG, no window"
    )
    args = parser.parse_args(argv)
    if len(args.axis) == 1:
        axis = args.axis[0]
    elif len(args.axis) == 6:
        values = [float(a) for a in args.axis]
        axis = (values[:3], values[3:])
    else:
        parser.error("--axis takes 6 numbers or one calibration bundle path")
    viewer = open_mandrel(
        args.mandrel,
        axis,
        args.r_nonwind,
        mesh_size=args.mesh_size,
        cache=args.cache,
        off_screen=args.screenshot is not None,
    )
    if args.screenshot is not None:
        viewer.screenshot(args.screenshot)
    else:
        viewer.show(title=f"Viewer: {args.mandrel.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
