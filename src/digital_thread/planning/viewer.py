"""Viewer (notebook 02, P8a): a pyvista 3D view of the planning results.

`Viewer(surface)` shows the P1 surface layers; every later slice adds its results
as further layers with `add_layer`. Each layer is switchable (`viewer.layers[name]
.visible`, and a checkbox in the window). Layers of one `group` are exclusive:
switching one on switches the others off (the colour layers share one colour bar
slot this way).

Window from the command line:
    python -m digital_thread.planning.viewer <mandrel> --axis X Y Z DX DY DZ
        [--r-nonwind R] [--mesh-size H] [--cache FOLDER] [--tow FILE ...]
        [--program FILE] [--machine FILE] [--analyse]

The P2 mandrel analysis (`analysis=`, `add_analysis`) adds the colour layers
"windability" (class per face) and "admissible alpha width" (width of the admissible
winding angle range per face), the "region numbers" at the listed concave regions
and its summary in the text panel (switchable with the surface summary).

Tow files (`tows=`, `add_tows`) are snapped to the surface and shown as ribbons of
tow width; the slider (and the Left/Right keys) steps through their points, each
file in turn in file order, the ribbons laid so far shown.

A KUKA program (`program=`, a Program or a KRL file) is split into sub-steps (at
most 5 deg of E1 and 5 mm of TCP travel); the slider then steps through these, the
mandrel turned to E1 and the TCP shown as a point with its trail. With a program
the tows are shown in full and turn with the mandrel.

Frame and units: the cell frame BASE 1, mm and deg. `machine` (a Machine, a
`machine.json` path or None for the defaults) places the mandrel: every layer of
the mandrel (surface layers, tows, later slices' layers) is drawn through the
STEP -> BASE 1 transform at the current E1 (E1 = 0 without a program); the TCP
layer is in BASE 1 itself.
"""

import argparse
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyvista as pv

from digital_thread import dataset, geometry
from digital_thread.planning import analysis as analysis_module
from digital_thread.planning import cell, kuka
from digital_thread.planning.surface import TOW_WIDTH, Surface, build_surface, summary

CHECKBOX_SIZE = 20  # px
CHECKBOX_GAP = 6  # px between rows
INFO_WIDTH = 80  # characters per line of the text panel
CURVATURE_CMAP = "coolwarm"  # concave positive: red concave, blue convex
TOW_COLOURS = ("royalblue", "seagreen", "darkorange", "purple", "firebrick", "teal")
# Windability classes, by class code (analysis.CLASSES).
CLASS_COLOURS = ("mediumseagreen", "gold", "firebrick", "dimgrey")
ALPHA_CMAP = "viridis"  # admissible alpha width, 0 to 180 deg
NONE_COLOUR = "magenta"  # faces that admit no alpha (unwindable, non-wind area)
SPELLED = str.maketrans({"α": "alpha", "∪": "U"})  # not in the VTK font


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
    (the program's sub-steps if a program is given, else the tow points); without
    path data it does nothing. `tows` are tow files (see `add_tows`), `tow_width`
    in mm. `program` is a kuka.Program or a KRL file, `machine` a cell.Machine, a
    `machine.json` path or None (defaults). `analysis` is a P2 MandrelAnalysis of
    the surface (see `add_analysis`). `off_screen=True` renders without a window
    (tests, screenshots).
    """

    def __init__(
        self,
        surface: Surface,
        tows=(),
        tow_width=TOW_WIDTH,
        program=None,
        machine=None,
        analysis=None,
        off_screen=False,
    ):
        self.surface = surface
        self.analysis = None
        self.machine = cell.machine(machine)
        self.e1 = 0.0  # deg, the mandrel's current E1
        self.matrix = self.machine.transform(surface.axis_point, surface.axis_dir)
        self._mandrel_actors = []  # drawn through self.matrix
        self._mandrel_points = []  # (PolyData, STEP points): labels moved by hand
        self.plotter = pv.Plotter(off_screen=off_screen, notebook=False)
        self.plotter.enable_depth_peeling()
        self.layers: dict[str, Layer] = {}
        self.n_steps = 0  # path data sets the number of steps
        self._steppers = []  # callables step(i) of the layers that move
        self.slider = None
        self.tows = []  # per tow file: name, file, points, normals, offset, mesh
        self.program = None  # kuka.Program; the slider follows its sub-steps
        self.positions = np.zeros((0, len(kuka.AXES)))  # sub-steps (m, 8)
        self.program_step = np.zeros(0, dtype=int)  # program step per sub-step
        self.mesh = _surface_mesh(surface)
        self._add_surface_layers()
        self.info = self.plotter.add_text(
            "", position="upper_right", font_size=8, color="black"
        )
        self.set_info(summary(surface))
        self.plotter.add_axes(viewport=(0.85, 0.0, 1.0, 0.15))  # BASE 1
        self.step_text = self.plotter.add_text(
            "", position="upper_left", font_size=9, color="black"
        )
        self._steppers.append(self._step_text)
        self.plotter.add_key_event("Right", lambda: self.step(self.current + 1))
        self.plotter.add_key_event("Left", lambda: self.step(self.current - 1))
        self.current = 0
        if program is not None:
            self._add_program(kuka.read_program(program))
        if len(tows):
            self.add_tows(tows, tow_width)
        if analysis is not None:
            self.add_analysis(analysis)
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
            for actor in actors:
                if isinstance(actor, pv.Actor):  # not colour bars or labels
                    actor.user_matrix = self.matrix
                    self._mandrel_actors.append(actor)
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

    def set_info(self, text, panel=None):
        """The text panel (upper right; `panel`: another corner text actor, e.g.
        `self.analysis_info`), e.g. a slice's summary; long lines are wrapped and
        cut so the panel keeps a readable font size. Characters the VTK font
        lacks are spelled out (alpha, U)."""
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

    def set_machine(self, machine):
        """Place the mandrel by another Machine (or `machine.json` path)."""
        self.machine = cell.machine(machine)
        self._turn(self.e1)
        self.plotter.render()

    def _turn(self, e1):
        """Turn the mandrel layers to E1 = e1 (deg)."""
        self.e1 = float(e1)
        s = self.surface
        self.matrix = self.machine.transform(s.axis_point, s.axis_dir, self.e1)
        for actor in self._mandrel_actors:
            actor.user_matrix = self.matrix
        for points, step_points in self._mandrel_points:
            points.points = _apply(self.matrix, step_points)

    def _set_steps(self, n):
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

    # Tows -------------------------------------------------------------------

    def add_tows(self, files, width=TOW_WIDTH):
        """Tow files (plain X, Y, Z or Point number, X, Y, Z; STEP frame, mm) as
        ribbons of `width` (mm), one layer per file. The points are snapped to the
        surface; the ribbon crosses each point in the tangent plane, perpendicular
        to the path tangent. The steps run through the points of all files, each
        in file order; step i shows the ribbons up to point i. Ends at the last
        step (all tows shown). With a program the slider stays the program's and
        the ribbons are shown in full."""
        cal = SimpleNamespace(
            mesh_vertices=self.surface.vertices,
            mesh_faces=self.surface.faces,
            mesh_normals=self.surface.vertex_normals,
        )
        scene = geometry._scene(cal)
        for file in files:
            file = Path(file)
            points, normals = geometry.closest_on_mesh(
                cal, dataset.read_path(file), scene
            )
            mesh = tow_ribbon(points, normals, width)
            faces = mesh.faces.copy()  # all quads, revealed by step
            colour = TOW_COLOURS[len(self.tows) % len(TOW_COLOURS)]
            actor = self.plotter.add_mesh(mesh, color=colour, smooth_shading=False)
            _in_front(actor, 3)
            name = f"tow {file.stem}"
            while name in self.layers:
                name += "'"
            tow = {
                "name": name,
                "file": file,
                "points": points,
                "normals": normals,
                "offset": self.n_steps,  # global step of its first point
                "mesh": mesh,
                "faces": faces,
            }
            self.tows.append(tow)
            self.add_layer(name, actor)
            if self.program is None:
                self._steppers.append(lambda i, tow=tow: self._step_tow(tow, i))
                self._set_steps(self.n_steps + len(points))
        self.step(self.n_steps - 1)

    def _step_tow(self, tow, i):
        """Show the ribbon of `tow` up to global step i (2 quads per segment)."""
        last = int(np.clip(i - tow["offset"], 0, len(tow["points"]) - 1))
        mesh = tow["mesh"]
        n_cells = 2 * last
        if mesh.n_cells != n_cells:
            mesh.faces = tow["faces"][: 5 * n_cells]

    def _step_text(self, i):
        if self.program is not None:
            k = self.program_step[i]
            x, y, z = self.positions[i, :3]
            text = (
                f"step {i} / {self.n_steps - 1}  (program step {k}, line "
                f"{self.program.lines[k]})\nfold {self.program.folds[k]}\n"
                f"E1 {self.e1:.1f} deg  TCP ({x:.1f}, {y:.1f}, {z:.1f}) mm"
            )
        else:
            tow = next(t for t in reversed(self.tows) if t["offset"] <= i)
            k = i - tow["offset"]
            x, y, z = tow["points"][k]
            text = (
                f"step {i} / {self.n_steps - 1}\n{tow['name']} point {k}"
                f"  ({x:.1f}, {y:.1f}, {z:.1f}) mm"
            )
        self.step_text.SetText(2, text)  # 2: upper left

    # KUKA program -----------------------------------------------------------

    def _add_program(self, program):
        """The program's sub-steps as the steps: the mandrel turned to E1, the TCP
        (BASE 1) as a point with its trail up to the step."""
        if not len(program):
            return
        self.program = program
        self.positions, self.program_step = kuka.substeps(program.positions)
        xyz = self.positions[:, :3]
        self.tcp = pv.PolyData(xyz[:1].copy())
        self.trail = pv.PolyData(xyz.copy(), lines=_polyline(len(xyz)))
        self.add_layer(
            "TCP",
            [
                self.plotter.add_mesh(
                    self.trail, color="black", line_width=2, render_lines_as_tubes=True
                ),
                self.plotter.add_mesh(
                    self.tcp, color="red", point_size=12, render_points_as_spheres=True
                ),
            ],
            frame="cell",
        )
        self._steppers.insert(0, self._step_program)  # E1 before the step text
        self._set_steps(len(self.positions))

    def _step_program(self, i):
        self.tcp.points = self.positions[i : i + 1, :3].copy()
        self.trail.lines = _polyline(i + 1)
        self._turn(self.positions[i, kuka.AXES.index("E1")])

    def show(self, **kwargs):
        """Open the VTK window (also from the notebook; no browser embedding)."""
        return self.plotter.show(**kwargs)

    def screenshot(self, path=None):
        """Render and return the image (and write it to `path` if given)."""
        self.plotter.render()
        return self.plotter.screenshot(path)

    # P2 mandrel analysis ----------------------------------------------------

    def add_analysis(self, analysis):
        """The P2 mandrel analysis of the surface as layers: "windability" (class
        per face, with a legend) and "admissible alpha width" (2 x the half-width
        of the admissible alpha range per face, 0 to 180 deg; faces without an
        admissible alpha in NONE_COLOUR), both colour layers; "region numbers" (the number of each
        listed concave region at its face nearest to the region's area-weighted
        centroid); its summary in the text panel, switchable with the surface
        summary ("analysis summary" and "surface summary" layers)."""
        if self.analysis is not None:
            raise ValueError("the viewer has an analysis")
        if len(analysis.face_class) != len(self.surface.faces):
            raise ValueError("the analysis is not of this surface")
        self.analysis = analysis
        p, n = self.plotter, len(analysis_module.CLASSES)
        mesh = self.mesh.copy()
        mesh.cell_data["windability"] = analysis.face_class.astype(float)
        mesh.cell_data["alpha width"] = 2.0 * analysis.alpha_half
        bar = {"position_x": 0.3, "position_y": 0.02, "width": 0.4}
        actor = p.add_mesh(
            mesh,
            scalars="windability",
            preference="cell",
            cmap=list(CLASS_COLOURS),
            clim=(-0.5, n - 0.5),
            n_colors=n,
            show_scalar_bar=False,
        )
        _in_front(actor)
        legend = p.add_legend(
            [list(c) for c in zip(analysis_module.CLASSES, CLASS_COLOURS, strict=True)],
            bcolor="white",
            face="rectangle",
            size=(0.18, 0.14),
            loc="lower center",
        )
        self.add_layer("windability", [actor, legend], group="colour")
        title = f"admissible alpha width (deg; {NONE_COLOUR}: none)"
        actor = p.add_mesh(
            mesh.copy(),  # own active scalars per layer
            scalars="alpha width",
            preference="cell",
            cmap=ALPHA_CMAP,
            clim=(0.0, 180.0),
            nan_color=NONE_COLOUR,
            scalar_bar_args={**bar, "title": title},
        )
        _in_front(actor)
        self.add_layer(
            "admissible alpha width",
            [actor, p.scalar_bars[title]],
            group="colour",
            visible=False,
        )
        # region_labels: the label points (BASE 1) with their "label" array
        self.region_labels, labels = self._labels(
            [_label_point(self.surface, analysis, r.faces) for r in analysis.regions],
            [str(r.number) for r in analysis.regions],
        )
        self.add_layer("region numbers", labels)
        self.analysis_info = p.add_text(
            "", position="upper_right", font_size=8, color="black"
        )
        self.set_info(analysis_module.summary(analysis), self.analysis_info)
        self.add_layer("analysis summary", self.analysis_info, group="summary")
        self.add_layer("surface summary", self.info, group="summary", visible=False)
        p.render()

    def _labels(self, points, labels):
        """Labels at STEP points (k, 3) that turn with the mandrel: the PolyData
        of the label points, moved with the mandrel placement, and the actors
        (none without points)."""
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


def _apply(matrix, points):
    """The points (k, 3) through the 4x4 transform `matrix`."""
    m = np.asarray(matrix, dtype=float)
    return points @ m[:3, :3].T + m[:3, 3]


def _label_point(surface, analysis, faces):
    """Where a region's number goes: the centroid of its face nearest to the
    area-weighted centroid of its faces (on the region, also for a curved one)."""
    centroids = surface.vertices[surface.faces[faces]].mean(axis=1)
    mean = np.average(centroids, axis=0, weights=analysis.face_area[faces])
    return centroids[np.argmin(np.linalg.norm(centroids - mean, axis=1))]


def _surface_mesh(surface):
    """The planning mesh as PolyData, with k1 and k2 as cell data."""
    faces = np.column_stack([np.full(len(surface.faces), 3), surface.faces])
    mesh = pv.PolyData(surface.vertices, faces.ravel())
    mesh.cell_data["k1"] = surface.k1
    mesh.cell_data["k2"] = surface.k2
    return mesh


def tow_ribbon(points, normals, width):
    """Ribbon (PolyData of quads) along `points` (n, 3) with unit surface
    `normals`: three vertices per point (left edge, centre, right edge) across the
    path in the tangent plane, `width` (mm) apart edge to edge; two quads per
    segment, in path order (segment j -> cells 2j, 2j + 1)."""
    points = np.asarray(points, dtype=float)
    normals = np.asarray(normals, dtype=float)
    n = len(points)
    if n < 2:
        tangent = np.zeros_like(points)
    else:
        tangent = np.gradient(points, axis=0)
    tangent -= np.einsum("ij,ij->i", tangent, normals)[:, None] * normals
    side = np.cross(normals, tangent)
    length = np.linalg.norm(side, axis=1, keepdims=True)
    side = np.divide(side, length, out=np.zeros_like(side), where=length > 0)
    half = 0.5 * width * side
    vertices = np.stack([points - half, points, points + half], axis=1).reshape(-1, 3)
    j = 3 * np.arange(max(n - 1, 0))[:, None]
    quads = np.concatenate(
        [
            np.column_stack([np.full(len(j), 4), j, j + 3, j + 4, j + 1]),
            np.column_stack([np.full(len(j), 4), j + 1, j + 4, j + 5, j + 2]),
        ],
        axis=1,
    ).reshape(-1, 5)
    return pv.PolyData(vertices, quads.ravel())


def _polyline(n):
    """Lines of one polyline through the first n points (a point for n = 1)."""
    ids = np.arange(n) if n > 1 else np.zeros(2, dtype=int)
    return np.concatenate([[len(ids)], ids])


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
    mandrel_file,
    axis,
    r_nonwind,
    mesh_size=5,
    cache=None,
    tows=(),
    tow_width=TOW_WIDTH,
    program=None,
    machine=None,
    analyse=False,
    off_screen=False,
):
    """Viewer of a mandrel file (STEP or STL) and its axis: the surface from
    `build_surface` (loaded from `cache` while its inputs do not change), with
    the tow files `tows`, the KUKA `program` and the `machine` placement; with
    `analyse` also the P2 mandrel analysis (default settings)."""
    surface = build_surface(
        mandrel_file, axis, r_nonwind, mesh_size=mesh_size, cache=cache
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
        mesh_size=args.mesh_size,
        cache=args.cache,
        tows=args.tow,
        tow_width=args.tow_width,
        program=args.program,
        machine=args.machine,
        analyse=args.analyse,
        off_screen=args.screenshot is not None,
    )
    if args.screenshot is not None:
        viewer.screenshot(args.screenshot)
    else:
        viewer.show(title=f"Viewer: {args.mandrel.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
