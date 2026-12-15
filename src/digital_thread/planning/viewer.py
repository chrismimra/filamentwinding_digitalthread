"""Viewer (notebook 02, P8a): a pyvista 3D view of the planning results.

`Viewer(surface)` is the core: the P1 surface layers, the layer registry, the
stepping (slider, Left/Right keys), the mandrel's placement in the cell frame and
the text panels. Each layer is switchable (`viewer.layers[name].visible`, and a
checkbox in the window). Layers of one `group` are exclusive: switching one on
switches the others off (the colour layers share one colour bar slot this way).

Every slice adds its results through the public API (`add_layer`, `extend_layer`,
`add_stepper`, `set_steps`, `turn`, `labels`, `scalar_layer`, `add_panel`,
`in_front`); the layers of the slices so far are in `viewer_layers`: tow files
(`add_tows`), a KUKA program (`add_program`) and the P2 mandrel analysis
(`add_analysis`), which `Viewer(surface, tows=..., program=..., analysis=...)` calls,
and P3 paths (`add_path`) and P7 machine paths (`add_machine_path`), called on
the viewer.

Window from the command line:
    python -m digital_thread.planning.viewer <mandrel> --axis X Y Z DX DY DZ
        [--r-nonwind R] [--nonwind-range Y0 Y1] [--mesh-size H] [--cache FOLDER] [--tow FILE ...]
        [--program FILE] [--machine FILE] [--analyse]

Frame and units: the cell frame BASE 1, mm and deg. `machine` (a Machine, a
`machine.json` path or None for the defaults) places the mandrel: every layer of
the mandrel (surface layers, tows, later slices' layers) is drawn through the
STEP -> BASE 1 transform at the current E1 (E1 = 0 without a program); layers
added with `frame="cell"` (the TCP) are in BASE 1 itself.
"""

import argparse
import sys
import textwrap
from pathlib import Path

import numpy as np
import pyvista as pv

from digital_thread.planning import analysis as analysis_module
from digital_thread.planning import cell, viewer_layers
from digital_thread.planning.surface import TOW_WIDTH, Surface, build_surface

CHECKBOX_SIZE = 20  # px
CHECKBOX_GAP = 6  # px between rows
INFO_WIDTH = 80  # characters per line of the text panel
SPINE_COLOUR = "deepskyblue"  # stations; distinct from the path's slip red
CURVATURE_CMAP = "coolwarm"  # concave positive: red concave, blue convex
# The one colour bar slot of the colour layers (one shown at a time).
SCALAR_BAR = {"position_x": 0.3, "position_y": 0.02, "width": 0.4}
SPELLED = str.maketrans(
    {"α": "alpha", "λ": "lambda", "μ": "mu", "∪": "U"}
)  # not in the VTK font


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
        self._viewer.set_visible(self, bool(on))
        self._viewer.plotter.render()


class Viewer:
    """3D view of a P1 Surface with switchable layers.

    `layers` maps name -> Layer. `step(i)` moves through the steps of the path data
    (the program's sub-steps if a program is given, else the tow points); without
    path data it does nothing. `tows` are tow files (see `viewer_layers.add_tows`),
    `tow_width` in mm. `program` is a kuka.Program or a KRL file, `machine` a
    cell.Machine, a `machine.json` path or None (defaults). `analysis` is a P2
    MandrelAnalysis of the surface (see `viewer_layers.add_analysis`).
    `off_screen=True` renders without a window (tests, screenshots); None follows
    pyvista's `OFF_SCREEN`. `plotter` draws into a given plotter (e.g. a pyvistaqt
    QtInteractor embedded in the app) instead of a new one.
    """

    def __init__(
        self,
        surface: Surface,
        tows=(),
        tow_width=TOW_WIDTH,
        program=None,
        machine=None,
        analysis=None,
        off_screen=None,
        plotter=None,
    ):
        self.surface = surface
        self.machine = cell.as_machine(machine)
        self.e1 = 0.0  # deg, the mandrel's current E1
        self.matrix = self.machine.transform(surface.axis_point, surface.axis_dir)
        self._mandrel_actors = []  # drawn through self.matrix
        self._mandrel_points = []  # (PolyData, STEP points): labels moved by hand
        self.plotter = plotter or pv.Plotter(off_screen=off_screen, notebook=False)
        self.plotter.enable_depth_peeling()
        self.layers: dict[str, Layer] = {}
        self.n_steps = 0  # path data sets the number of steps
        self.current = 0
        self._steppers = []  # callables step(i) of the layers that move
        self.slider = None
        self.step_label = None  # callable i -> text of the step panel
        # What the slice layers added (viewer_layers): Tow per tow file or path, the
        # Playback of a KUKA program, the AnalysisView of the P2 analysis.
        self.tows = []
        self.playback = None
        self.analysis = None
        self.mesh = _surface_mesh(surface)
        self._add_surface_layers()
        self.info = self.add_panel()
        self.set_info(surface.summary())
        self.plotter.add_axes(viewport=(0.85, 0.0, 1.0, 0.15))  # BASE 1
        self.step_text = self.plotter.add_text(
            "", position="upper_left", font_size=9, color="black"
        )
        self.add_stepper(self._step_text)
        self.plotter.add_key_event("Right", lambda: self.step(self.current + 1))
        self.plotter.add_key_event("Left", lambda: self.step(self.current - 1))
        if program is not None:
            viewer_layers.add_program(self, program)
        if len(tows):
            viewer_layers.add_tows(self, tows, tow_width)
        if analysis is not None:
            viewer_layers.add_analysis(self, analysis)
        self.step(self.n_steps - 1)
        self.plotter.camera_position = "iso"

    # Layer registry ---------------------------------------------------------

    def add_layer(self, name, actors, visible=True, group=None, frame="mandrel"):
        """Register `actors` (one or a list) as the switchable layer `name`, with a
        checkbox and label in the window. Their data is in the STEP frame and
        turns with the mandrel (`frame="mandrel"`) or in BASE 1 (`"cell"`).
        Returns the Layer."""
        if name in self.layers:
            raise ValueError(f"layer {name!r} exists")
        if frame not in ("mandrel", "cell"):
            raise ValueError(f"frame must be 'mandrel' or 'cell', not {frame!r}")
        if not isinstance(actors, (list, tuple)):
            actors = [actors]
        if frame == "mandrel":
            self._turn_with_mandrel(actors)
        layer = Layer(self, name, actors, group)
        self.layers[name] = layer
        y = 10 + (len(self.layers) - 1) * (CHECKBOX_SIZE + CHECKBOX_GAP)  # px
        layer.checkbox = self.plotter.add_checkbox_button_widget(
            lambda on, layer=layer: self.set_visible(layer, on),
            value=visible,
            position=(10, y),
            size=CHECKBOX_SIZE,
            border_size=2,
        )
        self.plotter.add_text(
            name, position=(15 + CHECKBOX_SIZE, y + 2), font_size=10, color="black"
        )
        self.set_visible(layer, visible)
        return layer

    def _turn_with_mandrel(self, actors):
        for actor in actors:
            if isinstance(actor, pv.Actor):  # not colour bars or labels
                actor.user_matrix = self.matrix
                self._mandrel_actors.append(actor)

    def extend_layer(self, name, actors):
        """Add `actors` (STEP frame, turning with the mandrel) to a layer."""
        self._turn_with_mandrel(actors)
        self.layers[name].actors += actors

    def set_visible(self, layer, on):
        """Show or hide `layer` (and its checkbox state), without rendering; a
        layer shown hides the others of its group."""
        if on and layer.group is not None:
            for other in self.layers.values():
                if other is not layer and other.group == layer.group:
                    self.set_visible(other, False)
        layer._visible = on
        for actor in layer.actors:
            actor.SetVisibility(on)
        if layer.checkbox is not None:
            layer.checkbox.GetRepresentation().SetState(int(on))

    @staticmethod
    def in_front(actor, level=1):
        """Draw an overlay of the surface's own faces in front of it (no
        z-fighting); a higher level is drawn in front of a lower one."""
        actor.mapper.SetResolveCoincidentTopologyToPolygonOffset()
        actor.mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(
            -2 * level, -2 * level
        )

    def scalar_layer(self, mesh, scalars, title, **kwargs):
        """The surface `mesh` coloured per face by its cell array `scalars`, in
        front of the winding surface, with a colour bar titled `title` in the one
        colour bar slot; `kwargs` go to `add_mesh` (cmap, clim, ...). Returns the
        actors [mesh, colour bar] for `add_layer`."""
        actor = self.plotter.add_mesh(
            mesh,
            scalars=scalars,
            preference="cell",
            scalar_bar_args={**SCALAR_BAR, "title": title},
            **kwargs,
        )
        self.in_front(actor)
        return [actor, self.plotter.scalar_bars[title]]

    def labels(self, points, labels):
        """Labels at STEP points (k, 3) that turn with the mandrel: the PolyData
        of the label points (BASE 1, "label" array), moved with the mandrel
        placement, and the actors for `add_layer` (none without points)."""
        step_points = np.asarray(points, dtype=float).reshape(-1, 3)
        points = pv.PolyData(_apply(self.matrix, step_points))
        actors = []
        if len(step_points):
            points.point_data["label"] = np.asarray(labels, dtype=str)
            actor = self.plotter.add_point_labels(
                points,
                "label",
                font_size=16,
                bold=True,
                text_color="black",
                shape_color="white",
                shape_opacity=0.8,
                show_points=False,
                always_visible=True,
            )
            actors.append(actor)
            self._mandrel_points.append((points, step_points))
        return points, actors

    # Text panels ------------------------------------------------------------

    def add_panel(self):
        """A text panel in the upper right corner (for `set_info`); panels there
        overlap, so make them one layer group."""
        return self.plotter.add_text(
            "", position="upper_right", font_size=8, color="black"
        )

    def set_info(self, text, panel=None):
        """The text of a panel (default `self.info`, the surface summary), e.g. a
        slice's summary; long lines are wrapped and cut so the panel keeps a
        readable font size. Characters the VTK font lacks are spelled out
        (SPELLED)."""
        text = text.translate(SPELLED)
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
        (panel or self.info).SetText(3, "\n".join(lines))  # 3: upper right corner

    # Steps ------------------------------------------------------------------

    def step(self, i):
        """Show step i of the path data; a no-op while there is none."""
        if self.n_steps == 0:
            return
        i = int(np.clip(round(i), 0, self.n_steps - 1))
        self.current = i
        for stepper in self._steppers:
            stepper(i)
        if self.slider is not None:
            self.slider.GetRepresentation().SetValue(i)
        self.plotter.render()

    def add_stepper(self, stepper, first=False):
        """Call `stepper(i)` on every step; `first`: before the others (e.g. one
        that turns the mandrel, before the step text reads E1)."""
        if first:
            self._steppers.insert(0, stepper)
        else:
            self._steppers.append(stepper)

    def set_steps(self, n):
        """Set the number of steps and the slider's range to it."""
        self.n_steps = n
        if self.slider is None:
            self.slider = self.plotter.add_slider_widget(
                self.step,
                rng=[0, n - 1],
                value=n - 1,
                title="step (Left/Right keys)",
                fmt="%.0f",
                pointa=(0.04, 0.86),
                pointb=(0.44, 0.86),
                style="modern",
                interaction_event="always",
            )
        else:
            self.slider.GetRepresentation().SetMaximumValue(n - 1)

    def take_steps(self):
        """Detach the current steps and return them (steppers, count, label), so
        that further path data adds its own steps; `use_steps` switches back."""
        saved = self._steppers, self.n_steps, self.step_label
        self._steppers, self.n_steps, self.step_label = [self._step_text], 0, None
        return saved

    def use_steps(self, saved):
        """Let the slider step through steps returned by `take_steps`; shows
        their last step."""
        self._steppers, n, self.step_label = saved
        self.set_steps(n)
        self.step(n - 1)

    def _step_text(self, i):
        if self.step_label is not None:
            self.step_text.SetText(2, self.step_label(i))  # 2: upper left

    # Cell frame -------------------------------------------------------------

    def set_machine(self, machine):
        """Place the mandrel by another Machine (or `machine.json` path)."""
        self.machine = cell.as_machine(machine)
        self.turn(self.e1)
        self.plotter.render()

    def turn(self, e1):
        """Turn the mandrel layers to E1 = e1 (deg), without rendering."""
        self.e1 = float(e1)
        s = self.surface
        self.matrix = self.machine.transform(s.axis_point, s.axis_dir, self.e1)
        for actor in self._mandrel_actors:
            actor.user_matrix = self.matrix
        for points, step_points in self._mandrel_points:
            points.points = _apply(self.matrix, step_points)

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
            p.add_mesh(self.mesh, color="lightgrey", opacity=0.6, smooth_shading=True),
        )
        nonwind = self.mesh.extract_cells(np.flatnonzero(s.nonwind))
        if nonwind.n_cells:
            actor = p.add_mesh(nonwind, color="dimgrey")
            self.in_front(actor, 2)  # also in front of the colour layers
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
                    color=SPINE_COLOUR,
                    point_size=6,
                    render_points_as_spheres=True,
                ),
            ],
        )
        for field in ("k1", "k2"):
            values = self.mesh.cell_data[field]
            lim = float(np.percentile(np.abs(values), 98)) or 1e-6
            actors = self.scalar_layer(
                self.mesh.copy(),  # own active scalars per layer
                field,
                f"{field} (1/mm, concave +)",
                cmap=CURVATURE_CMAP,
                clim=(-lim, lim),  # symmetric about 0
            )
            self.add_layer(field, actors, visible=False, group="colour")


def _apply(matrix, points):
    """The points (k, 3) through the 4x4 transform `matrix`."""
    m = np.asarray(matrix, dtype=float)
    return points @ m[:3, :3].T + m[:3, 3]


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


def open_mandrel(
    mandrel_file,
    axis,
    r_nonwind,
    nonwind_range=None,
    mesh_size=5,
    cache=None,
    tows=(),
    tow_width=TOW_WIDTH,
    program=None,
    machine=None,
    analyse=False,
    off_screen=None,
):
    """Viewer of a mandrel file (STEP or STL) and its axis: the surface from
    `build_surface` (loaded from `cache` while its inputs do not change), with
    the tow files `tows`, the KUKA `program` and the `machine` placement; with
    `analyse` also the P2 mandrel analysis (default settings)."""
    surface = build_surface(
        mandrel_file,
        axis,
        r_nonwind,
        nonwind_range=nonwind_range,
        mesh_size=mesh_size,
        cache=cache,
    )
    return Viewer(
        surface,
        tows=tows,
        tow_width=tow_width,
        program=program,
        machine=machine,
        analysis=analysis_module.analyse(surface) if analyse else None,
        off_screen=off_screen,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m digital_thread.planning.viewer",
        description="3D viewer of a mandrel's winding surface, tows and KUKA "
        "program in the cell frame (notebook 02, P8a).",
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
    parser.add_argument(
        "--nonwind-range",
        type=float,
        nargs=2,
        default=None,
        metavar=("Y0", "Y1"),
        help="mm along the axis: the non-wind radius applies only outside it",
    )
    parser.add_argument("--mesh-size", type=float, default=5.0, help="mm")
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path("plan"),
        help="plan folder for surface.npz (default ./plan)",
    )
    parser.add_argument(
        "--tow",
        type=Path,
        action="append",
        default=[],
        metavar="FILE",
        help="tow file (X,Y,Z or Point number,X,Y,Z), repeatable",
    )
    parser.add_argument("--tow-width", type=float, default=TOW_WIDTH, help="mm")
    parser.add_argument("--program", type=Path, help="KUKA program (KRL text)")
    parser.add_argument(
        "--machine", type=Path, help="machine.json (default: the default values)"
    )
    parser.add_argument(
        "--analyse",
        action="store_true",
        help="add the P2 mandrel analysis (windability, admissible alpha, regions)",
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
        nonwind_range=args.nonwind_range,
        mesh_size=args.mesh_size,
        cache=args.cache,
        tows=args.tow,
        tow_width=args.tow_width,
        program=args.program,
        machine=args.machine,
        analyse=args.analyse,
        off_screen=True if args.screenshot is not None else None,
    )
    if args.screenshot is not None:
        viewer.screenshot(args.screenshot)
    else:
        viewer.show(title=f"Viewer: {args.mandrel.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
