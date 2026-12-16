"""The slices' layers of the viewer (notebook 02, P8a and later slices).

Each slice adds its results to a `viewer.Viewer` through the viewer's public API
(`add_layer`, `extend_layer`, `add_stepper`, `set_steps`, `turn`, `labels`,
`scalar_layer`, `add_panel`, `in_front`), one function per slice:

- `add_tows` (P8a): tow files snapped to the surface and shown as ribbons of tow
  width; the slider (and the Left/Right keys) steps through their points, each
  file in turn in file order, the ribbons laid so far shown. With a program the
  tows are shown in full and turn with the mandrel.
- `add_program` (P8a): a KUKA program (a Program or a KRL file) split into
  sub-steps (at most 5 deg of E1 and 5 mm of TCP travel); the slider then steps
  through these, the mandrel turned to E1 and the TCP (BASE 1) shown as a point
  with its trail.
- `add_analysis` (P2): the colour layers "windability" (class per face) and
  "admissible alpha width" (width of the admissible winding angle range per
  face), the "region numbers" at the listed concave regions and the analysis
  summary in the text panel (switchable with the surface summary).
- `add_path` (P3, P4): a path of the path engine as a ribbon of tow width coloured
  by |lambda|/mu, with its bridging points, the end of a failed path and its
  summary; the slider steps along its points like those of a tow file. Its
  turnarounds are outlined, with the non-wind boundary as a line.
- `add_machine_path` (P7): a machine path played like a program, with the roller,
  the free fibre to the touch-down point, the path laid up to it with its
  turnarounds (P4) and the flags.
- `add_plan` (P5): a plan of plies as one ribbon, laid circuit by circuit with the
  slider, with its turnarounds, the coverage map per ply and the build-up
  thickness.
- `add_waypoints` (P6): a waypoint path as `add_path` shows a path, with its
  waypoints as spheres (turnaround waypoints in their own colour) and its
  auxiliary waypoints as hollow spheres.
- `add_revolutions` (P9): the planned path of a plan run coloured by revolution,
  on a plain plotter (the Results tab of the app).
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyvista as pv

from digital_thread import dataset, geometry
from digital_thread.planning import kuka
from digital_thread.planning.analysis import CLASSES, MandrelAnalysis
from digital_thread.planning.curvature import face_frames
from digital_thread.planning.engine import SLIP_MARGIN
from digital_thread.planning.plies import CONNECTOR, EXTENSION
from digital_thread.planning.surface import TOW_WIDTH
from digital_thread.planning.turnaround import boundary_clearance, turnaround_boundary

TOW_COLOURS = ("royalblue", "seagreen", "darkorange", "purple", "firebrick", "teal")
# Windability classes, by class code (analysis.CLASSES).
CLASS_COLOURS = ("mediumseagreen", "gold", "firebrick", "dimgrey")
ALPHA_CMAP = "viridis"  # admissible alpha width, 0 to 180 deg
NONE_COLOUR = "magenta"  # faces that admit no alpha (unwindable, non-wind area)
# The path: |lambda|/mu from 0 to 1, where it slips, where it bridges.
RATIO_CMAP, SLIP_COLOUR, BRIDGE_COLOUR = "viridis", "red", "magenta"
RATIO_BAR = "|lambda| / mu"
CROSS = 10.0  # mm, half the length of the cross at the end of a failed path
# Turnarounds (P4): the ribbon's edges outlined; the non-wind boundary as a line;
# a turnaround short of the distance marked where it comes closest.
TURNAROUND_COLOUR, BOUNDARY_COLOUR, SHORTFALL_COLOUR = "cyan", "black", "orangered"
# The plan (P5): faces with 0, 1 and 2+ tows of a ply; the build-up thickness.
COVERAGE_COLOURS, BUILDUP_CMAP = ("white", "mediumseagreen", "darkorange"), "plasma"
EXTENSION_COLOUR = "magenta"  # the landing extensions (P5), outlined as turnarounds
CONNECTOR_COLOUR = "gold"  # the connectors between plies (P5), likewise
# The waypoints (P6): spheres; turnaround waypoints as the turnarounds' outline;
# auxiliary waypoints hollow (wireframe).
WAYPOINT_COLOUR, AUXILIARY_COLOUR = "black", "orangered"
WAYPOINT_RADIUS = 4.0  # mm


# Tows -----------------------------------------------------------------------


@dataclass
class Tow:
    """One tow in the viewer, from a tow file or a path: its points on the surface
    (STEP frame) and its ribbon, revealed point by point."""

    name: str  # layer name
    points: np.ndarray  # (n, 3) mm, on the planning mesh
    normals: np.ndarray  # (n, 3) unit surface normals
    offset: int  # global step of its first point
    mesh: pv.PolyData  # the ribbon as drawn (quads up to the current step)
    faces: np.ndarray  # all quads of the ribbon (VTK face array)

    def show_up_to(self, i):
        """Show the ribbon up to global step i (2 quads per segment)."""
        last = int(np.clip(i - self.offset, 0, len(self.points) - 1))
        n_cells = 2 * last
        if self.mesh.n_cells != n_cells:
            self.mesh.faces = self.faces[: 5 * n_cells]


def add_tows(viewer, files, width=TOW_WIDTH):
    """Tow files (plain X, Y, Z or Point number, X, Y, Z; STEP frame, mm) as
    ribbons of `width` (mm), one layer per file, appended to `viewer.tows`. The
    points are snapped to the surface; the ribbon crosses each point in the
    tangent plane, perpendicular to the path tangent. Without a program the steps
    run through the points of all files, each in file order; step i shows the
    ribbons up to point i; ends at the last step (all tows shown). With a program
    the slider stays the program's and the ribbons are shown in full."""
    s = viewer.surface
    scene = geometry.mesh_scene(s.vertices, s.faces)
    for file in files:
        file = Path(file)
        points, normals = geometry.closest_points(
            s.vertices, s.faces, s.vertex_normals, dataset.read_path(file), scene
        )
        _add_tow(viewer, f"tow {file.stem}", points, normals, width)
    viewer.step(viewer.n_steps - 1)
    return viewer.tows


def _add_tow(
    viewer, name, points, normals, width, scalars=None, tangents=None, **style
):
    """One tow as a ribbon layer, its points appended to the viewer's steps; `style`
    for `add_mesh`, with `scalars` per point of the tow."""
    mesh = tow_ribbon(points, normals, width, tangents)
    if scalars is None:
        style.setdefault("color", TOW_COLOURS[len(viewer.tows) % len(TOW_COLOURS)])
    else:
        mesh.point_data["scalars"] = np.repeat(scalars, 3)  # across the ribbon
        style["scalars"] = "scalars"
    # Smooth shading from the ribbon's own normals: smooth_shading=True would draw a
    # copy of the mesh, which the stepper's faces would not reach.
    actor = viewer.plotter.add_mesh(mesh, interpolation="gouraud", **style)
    viewer.in_front(actor, 3)
    while name in viewer.layers:
        name += "'"
    tow = Tow(name, points, normals, viewer.n_steps, mesh, mesh.faces.copy())
    viewer.tows.append(tow)
    viewer.add_layer(name, actor)
    if viewer.playback is None:
        viewer.add_stepper(tow.show_up_to)
        viewer.set_steps(viewer.n_steps + len(points))
        viewer.step_label = lambda i: _tow_label(viewer, i)
    return tow


def _tow_label(viewer, i):
    tow = next(t for t in reversed(viewer.tows) if t.offset <= i)
    k = i - tow.offset
    x, y, z = tow.points[k]
    return (
        f"step {i} / {viewer.n_steps - 1}\n{tow.name} point {k}"
        f"  ({x:.1f}, {y:.1f}, {z:.1f}) mm"
    )


def tow_ribbon(points, normals, width, tangents=None):
    """Ribbon (PolyData of quads) along `points` (n, 3) with unit surface
    `normals`: three vertices per point (left edge, centre, right edge) across the
    path in the tangent plane, `width` (mm) apart edge to edge; two quads per
    segment, in path order (segment j -> cells 2j, 2j + 1); the surface normals as
    its point normals, for smooth shading. The path's `tangents` (n, 3), or else the
    differences of the points."""
    points = np.asarray(points, dtype=float)
    normals = np.asarray(normals, dtype=float)
    n = len(points)
    if tangents is not None:
        tangent = np.array(tangents, dtype=float)
    elif n < 2:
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
    ribbon = pv.PolyData(vertices, quads.ravel())
    ribbon.point_data.active_normals = np.repeat(normals, 3, axis=0)
    return ribbon


# P3 path ------------------------------------------------------------------------


def add_path(viewer, path, name="path", width=TOW_WIDTH):
    """A path of the path engine (engine.TowPath) as the layer `name`, appended to
    `viewer.tows`: a ribbon of `width` (mm) coloured by |lambda|/mu from 0 to
    SLIP_MARGIN (SLIP_COLOUR above, where it slips; BRIDGE_COLOUR where it
    bridges), its bridging points as markers and a cross at the end of a failed
    path; the steps run along its points, each showing the path up to its point
    (without a program). Its turnarounds (P4) are outlined in TURNAROUND_COLOUR
    (layer "<name> turnarounds", growing with the path; one short of the distance
    marked in SHORTFALL_COLOUR where it comes closest to the boundary), with the
    non-wind boundary of the surface as a line ("non-wind boundary", once per
    viewer). Its summary
    joins the "path summary" panel, switchable with the surface summary."""
    p = viewer.plotter
    tow = _add_tow(
        viewer,
        name,
        path.points,
        path.normals,
        width,
        path.ratio,
        path.tangents,
        **_ratio_style(p),
    )
    bridging = np.flatnonzero(path.bridges)
    dots = pv.PolyData(path.points[bridging])
    cross = _cross(path.points[-1], path.normals[-1])
    markers = []
    if len(bridging):
        markers.append(
            p.add_mesh(
                dots, color=BRIDGE_COLOUR, point_size=9, render_points_as_spheres=True
            )
        )
    if path.failure is not None:
        markers.append(
            p.add_mesh(
                cross, color=SLIP_COLOUR, line_width=5, render_lines_as_tubes=True
            )
        )
    viewer.extend_layer(tow.name, markers)
    if viewer.playback is None:
        all_dots, all_lines = dots.verts.copy(), cross.lines.copy()

        def show_up_to(i):
            """The markers of the path up to global step i."""
            last = i - tow.offset
            dots.verts = all_dots[: 2 * np.searchsorted(bridging, last, side="right")]
            cross.lines = all_lines if last >= len(path.points) - 1 else all_lines[:0]

        viewer.add_stepper(show_up_to)
    if len(path.turnarounds):
        laid = None
        if viewer.playback is None:

            def laid(i):
                return i - tow.offset

        _add_turnarounds(viewer, tow.name, path, width, laid)
    _path_summary(viewer, f"{tow.name}: {path.summary()}")
    viewer.step(viewer.n_steps - 1)
    return tow


def _ratio_style(plotter):
    """`add_mesh` style of a ribbon coloured by |lambda|/mu (`add_path`): 0 to
    SLIP_MARGIN, SLIP_COLOUR above, BRIDGE_COLOUR where it bridges; one colour
    bar for all."""
    return {
        "clim": (0.0, SLIP_MARGIN),
        "cmap": RATIO_CMAP,
        "above_color": SLIP_COLOUR,
        "nan_color": BRIDGE_COLOUR,
        "show_scalar_bar": RATIO_BAR not in plotter.scalar_bars,
        "scalar_bar_args": {
            "title": RATIO_BAR,
            "vertical": True,
            "position_x": 0.86,
            "title_font_size": 14,
            "position_y": 0.3,
            "above_label": "slips",
            "nan_annotation": True,
        },
    }


def _add_outline(viewer, name, path, width, mask, laid, colour=EXTENSION_COLOUR):
    """The edges of a path's ribbon over the samples with `mask` (k,) as lines in
    the colour (layer `name`), growing with the slider: laid(i) is the path
    segments laid at global step i, as the ribbon's."""
    edges = tow_ribbon(path.points, path.normals, width, path.tangents).points
    segment = np.flatnonzero(mask[:-1] & mask[1:])
    ends = np.stack([3 * segment, 3 * segment + 3], axis=1)  # left edge
    ends = np.stack([ends, ends + 2], axis=1).reshape(-1, 2)  # and the right one
    all_lines = np.column_stack([np.full(len(ends), 2), ends]).ravel()
    outline = pv.PolyData(edges, lines=all_lines)
    actor = viewer.plotter.add_mesh(
        outline, color=colour, line_width=4, render_lines_as_tubes=True
    )
    viewer.add_layer(name, actor)

    def show_up_to(i):
        outline.lines = all_lines[: 3 * 2 * np.searchsorted(segment, laid(i))]

    viewer.add_stepper(show_up_to)


def _add_turnarounds(viewer, name, path, width, laid=None):
    """The turnarounds of a path: the edges of its ribbon over them as lines (layer
    "<name> turnarounds"), a marker on each one short of the distance at its sample
    closest to the boundary (non-wind boundary and surface edges; in the same
    layer), and the non-wind boundary of the surface (layer "non-wind boundary",
    once). With laid(i) (the path segments laid at global step i, as the ribbon's)
    they grow with the slider; without, they are shown in full."""
    p = viewer.plotter
    edges = tow_ribbon(path.points, path.normals, width, path.tangents).points
    edges = edges.reshape(-1, 3, 3)
    segment = np.flatnonzero(path.in_turnaround[:-1] & path.in_turnaround[1:])
    ends = np.stack([3 * segment, 3 * segment + 3], axis=1)  # left edge
    ends = np.stack([ends, ends + 2], axis=1).reshape(-1, 2)  # and the right one
    all_lines = np.column_stack([np.full(len(ends), 2), ends]).ravel()
    outline = pv.PolyData(edges.reshape(-1, 3), lines=all_lines)
    actor = p.add_mesh(
        outline, color=TURNAROUND_COLOUR, line_width=4, render_lines_as_tubes=True
    )
    viewer.add_layer(f"{name} turnarounds", actor)
    boundary = turnaround_boundary(viewer.surface)
    closest = boundary_clearance(boundary.segments)
    flagged = np.array(
        [a + np.argmin(closest(path.points[a : b + 1])) for a, b in path.turnarounds],
        dtype=np.int64,
    )[path.shortfall > 0]
    marks = pv.PolyData(path.points[flagged])
    if len(flagged):
        viewer.extend_layer(
            f"{name} turnarounds",
            [
                p.add_mesh(
                    marks,
                    color=SHORTFALL_COLOUR,
                    point_size=14,
                    render_points_as_spheres=True,
                )
            ],
        )
    if laid is not None:
        all_marks = marks.verts.copy()

        def show_up_to(i):
            """The outline of the turnarounds laid at global step i."""
            shown = np.searchsorted(segment, laid(i))  # segments before it
            outline.lines = all_lines[: 3 * 2 * shown]
            k = np.searchsorted(flagged, laid(i), side="right")
            marks.verts = all_marks[: 2 * k]

        viewer.add_stepper(show_up_to)
    if "non-wind boundary" not in viewer.layers:
        segments = boundary.nonwind
        ids = np.arange(2 * len(segments)).reshape(-1, 2)
        lines = np.column_stack([np.full(len(segments), 2), ids]).ravel()
        line = pv.PolyData(segments.reshape(-1, 3), lines=lines)
        viewer.add_layer(
            "non-wind boundary",
            p.add_mesh(
                line,
                color=BOUNDARY_COLOUR,
                line_width=3,
                render_lines_as_tubes=True,
            )
            if len(segments)
            else [],
        )


def _cross(point, normal):
    """A cross (PolyData of two lines) in the tangent plane at a point."""
    a, b = (t[0] * CROSS for t in face_frames(normal[None]))
    ends = point + np.stack([a, -a, b, -b])
    return pv.PolyData(ends, lines=[2, 0, 1, 2, 2, 3])


def _path_summary(viewer, text):
    """Add a path's summary to the "path summary" panel."""
    if "path summary" in viewer.layers:
        panel = viewer.layers["path summary"].actors[0]
        viewer.set_info(f"{panel.GetText(3)}\n{text}", panel)
        return
    panel = viewer.add_panel()
    viewer.set_info(text, panel)
    _add_summary(viewer, "path summary", panel)


def _add_summary(viewer, name, panel):
    """A slice's text panel as the layer `name`, switchable with the surface summary."""
    if "surface summary" not in viewer.layers:
        viewer.add_layer("surface summary", viewer.info, group="summary")
    viewer.add_layer(name, panel, group="summary")


# KUKA program -----------------------------------------------------------------


@dataclass
class Playback:
    """A KUKA program played by the viewer's slider."""

    program: kuka.Program
    positions: np.ndarray  # (m, 8) sub-steps, axes in kuka.AXES order
    program_step: np.ndarray  # (m,) program step of each sub-step
    tcp: pv.PolyData  # the TCP at the current sub-step (BASE 1)
    trail: pv.PolyData  # the TCP path up to it

    def show(self, viewer, i):
        """Sub-step i: the TCP and its trail, the mandrel turned to its E1."""
        self.tcp.points = self.positions[i : i + 1, :3].copy()
        self.trail.lines = _polyline(i + 1)
        viewer.turn(self.positions[i, kuka.AXES.index("E1")])

    def label(self, viewer, i):
        k = self.program_step[i]
        x, y, z = self.positions[i, :3]
        return (
            f"step {i} / {viewer.n_steps - 1}  (program step {k}, line "
            f"{self.program.lines[k]})\nfold {self.program.folds[k]}\n"
            f"E1 {viewer.e1:.1f} deg  TCP ({x:.1f}, {y:.1f}, {z:.1f}) mm"
        )


def add_program(viewer, program):
    """A KUKA program (a kuka.Program or a KRL file) as the viewer's steps: its
    sub-steps, the mandrel turned to E1, the TCP (BASE 1) as a point with its
    trail up to the step ("TCP" layer). Sets `viewer.playback`; an empty program
    adds nothing. Add it before tow files, so that the slider is the program's."""
    if viewer.playback is not None:
        raise ValueError("the viewer has a program")
    program = kuka.read_program(program)
    if not len(program):
        return None
    positions, program_step = kuka.substeps(program.positions)
    xyz = positions[:, :3]
    tcp = pv.PolyData(xyz[:1].copy())
    trail = pv.PolyData(xyz.copy(), lines=_polyline(len(xyz)))
    p = viewer.plotter
    viewer.add_layer(
        "TCP",
        [
            p.add_mesh(trail, color="black", line_width=2, render_lines_as_tubes=True),
            p.add_mesh(tcp, color="red", point_size=12, render_points_as_spheres=True),
        ],
        frame="cell",
    )
    playback = Playback(program, positions, program_step, tcp, trail)
    viewer.playback = playback
    viewer.add_stepper(lambda i: playback.show(viewer, i), first=True)
    viewer.step_label = lambda i: playback.label(viewer, i)
    viewer.set_steps(len(positions))
    return playback


def _polyline(n):
    """Lines of one polyline through the first n points (a point for n = 1)."""
    ids = np.arange(n) if n > 1 else np.zeros(2, dtype=int)
    return np.concatenate([[len(ids)], ids])


# P2 mandrel analysis --------------------------------------------------------------


@dataclass
class AnalysisView:
    """The P2 mandrel analysis in the viewer."""

    result: MandrelAnalysis
    labels: pv.PolyData  # region label points (BASE 1) with their "label" array
    info: object  # the text panel of the analysis summary


def add_analysis(viewer, analysis):
    """The P2 mandrel analysis of the viewer's surface as layers: "windability"
    (class per face, with a legend) and "admissible alpha width" (2 x the
    half-width of the admissible alpha range per face, 0 to 180 deg; faces without
    an admissible alpha in NONE_COLOUR), both colour layers; "region numbers" (the
    number of each listed concave region at its label point); its summary in a
    text panel, switchable with the surface summary ("analysis summary" and
    "surface summary" layers). Sets `viewer.analysis` to an AnalysisView."""
    if viewer.analysis is not None:
        raise ValueError("the viewer has an analysis")
    if len(analysis.face_class) != len(viewer.surface.faces):
        raise ValueError("the analysis is not of this surface")
    p, n = viewer.plotter, len(CLASSES)
    mesh = viewer.mesh.copy()
    mesh.cell_data["windability"] = analysis.face_class.astype(float)
    mesh.cell_data["alpha width"] = 2.0 * analysis.alpha_half
    actor = p.add_mesh(
        mesh,
        scalars="windability",
        preference="cell",
        cmap=list(CLASS_COLOURS),
        clim=(-0.5, n - 0.5),
        n_colors=n,
        show_scalar_bar=False,
    )
    viewer.in_front(actor)
    legend = p.add_legend(
        [list(c) for c in zip(CLASSES, CLASS_COLOURS, strict=True)],
        bcolor="white",
        face="rectangle",
        size=(0.18, 0.14),
        loc="lower center",
    )
    viewer.add_layer("windability", [actor, legend], group="colour")
    actors = viewer.scalar_layer(
        mesh.copy(),  # own active scalars per layer
        "alpha width",
        f"admissible alpha width (deg; {NONE_COLOUR}: none)",
        cmap=ALPHA_CMAP,
        clim=(0.0, 180.0),
        nan_color=NONE_COLOUR,
    )
    viewer.add_layer("admissible alpha width", actors, group="colour", visible=False)
    labels, actors = viewer.labels(
        [r.label_point for r in analysis.regions],
        [str(r.number) for r in analysis.regions],
    )
    viewer.add_layer("region numbers", actors)
    info = viewer.add_panel()
    viewer.set_info(analysis.summary(), info)
    _add_summary(viewer, "analysis summary", info)
    viewer.analysis = AnalysisView(analysis, labels, info)
    p.render()
    return viewer.analysis


# P7 machine path ------------------------------------------------------------------

# Flags of the machine path, at the touch-down points of the flagged lines.
FLAG_COLOURS = {
    "collision": "red",
    "speed limit": "darkorange",
    "yaw limit": "purple",
    "free fibre capped": "gold",
}
ROLLER_COLOUR, FIBRE_COLOUR = "dimgrey", "black"


def add_machine_path(viewer, machine_path):
    """A P7 MachinePath played by the viewer's slider: the mandrel placed by its
    machine (turned to E1 from the start body angle), the TCP with its trail
    (`add_program`), the "roller" as a bar of the roller length along its axis
    (BASE 1), the free fibre from the touch-down point to where it leaves the roller
    and the path as a tow-wide ribbon up to the touch-down point (layer "machine
    path", turning with the mandrel), the flagged lines' touch-down points ("machine
    flags", coloured by FLAG_COLOURS) and the summary in the "path summary" panel.
    Its turnarounds (P4) are outlined as by `add_path` (layer "machine path
    turnarounds", growing with the laid path), with the non-wind boundary. The
    touch-down point of a sub-step is the path sample at its fraction of the move.
    Returns the Playback."""
    mp, p, name = machine_path, viewer.plotter, "machine path"
    path, n = mp.path, len(mp.lines)
    viewer.set_machine(mp.machine)
    program = kuka.Program(mp.positions(), [name] * n, np.arange(1, n + 1), [])
    playback = add_program(viewer, program)
    # Path sample (fractional) of each sub-step.
    k = playback.program_step
    counts = np.bincount(k, minlength=n)
    rank = np.arange(len(k)) - (np.cumsum(counts) - counts)[k] + 1
    before = mp.lines[np.maximum(k - 1, 0)]
    sample = np.where(k == 0, 0.0, before + rank / counts[k] * (mp.lines[k] - before))
    index = np.arange(len(path.points))

    def at(values):
        return np.column_stack([np.interp(sample, index, v) for v in values.T])

    touch = at(path.points)
    direction = at(mp.fibre)
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    leave = touch + at(mp.free_fibre_length[:, None]) * direction
    a, e2 = (playback.positions[:, kuka.AXES.index(x)] for x in ["A", "E2"])
    half = mp.machine.roller_length / 2 * mp.roller_axes(a, e2)
    tcp = playback.positions[:, :3]

    ribbon = tow_ribbon(path.points, path.normals, TOW_WIDTH, path.tangents)
    all_faces = ribbon.faces.copy()
    fibre = pv.PolyData(np.stack([touch[-1], leave[-1]]), lines=[2, 0, 1])
    roller = pv.PolyData(
        np.stack([tcp[-1] - half[-1], tcp[-1] + half[-1]]), lines=[2, 0, 1]
    )
    viewer.add_layer(
        name,
        [
            p.add_mesh(ribbon, color=TOW_COLOURS[len(viewer.tows) % len(TOW_COLOURS)]),
            p.add_mesh(fibre, color=FIBRE_COLOUR, line_width=3),
        ],
    )
    viewer.add_layer(
        "roller",
        p.add_mesh(
            roller, color=ROLLER_COLOUR, line_width=12, render_lines_as_tubes=True
        ),
        frame="cell",
    )
    flags = {
        "collision": mp.collision,
        "speed limit": mp.speed_limit,
        "yaw limit": mp.yaw_limit,
        "free fibre capped": mp.capped,
    }
    markers = [
        p.add_mesh(
            pv.PolyData(path.points[mp.lines[mask]]),
            color=FLAG_COLOURS[kind],
            point_size=10,
            render_points_as_spheres=True,
        )
        for kind, mask in flags.items()
        if mask.any()
    ]
    viewer.add_layer("machine flags", markers)

    def show(i):
        """Sub-step i: the path up to its touch-down point, the fibre, the roller."""
        laid = int(np.floor(sample[i]))  # path segments laid
        ribbon.faces = all_faces[: 2 * 5 * laid]  # two quads (4, a, b, c, d) each
        fibre.points = np.stack([touch[i], leave[i]])
        roller.points = np.stack([tcp[i] - half[i], tcp[i] + half[i]])

    viewer.add_stepper(show)
    if len(path.turnarounds):

        def laid(i):
            return int(np.floor(sample[i]))

        _add_turnarounds(viewer, name, path, TOW_WIDTH, laid)
    _path_summary(viewer, f"{name}: {mp.summary()}")
    viewer.step(viewer.n_steps - 1)
    return playback


# P5 plan ------------------------------------------------------------------------


def add_plan(viewer, plan):
    """A P5 plan (plies.Plan) as the layer "plan": its path as one ribbon of the tow
    width, coloured by |lambda|/mu as by `add_path`; the slider steps circuit by
    circuit (step i: the circuits up to i laid; the title names the ply
    (`Plan.ply_name`) and "circuit j of n", n the ply's planned circuits). Its
    turnarounds are outlined as by `add_path` ("plan turnarounds", growing with the circuits),
    with the non-wind boundary, its landing extensions (role EXTENSION) in
    EXTENSION_COLOUR ("plan extensions", likewise) and its connectors between
    plies (role CONNECTOR, shown with the next ply's first circuit) in
    CONNECTOR_COLOUR ("plan connectors"). Colour layers, off at first: "ply k
    coverage" per ply (the tow count per face the ply added: 0, 1, 2+, in
    COVERAGE_COLOURS) and "build-up thickness" (mm per face after the last tow).
    The summary joins the "path summary" panel. ValueError for a viewer that has
    other steps already (program, tows, paths)."""
    if viewer.n_steps:
        raise ValueError("the viewer has steps already: add the plan to its own viewer")
    plotter, path = viewer.plotter, plan.path
    width = plan.winding["tow_width"]
    ribbon = tow_ribbon(path.points, path.normals, width, path.tangents)
    ribbon.point_data["scalars"] = np.repeat(path.ratio, 3)  # across the ribbon
    actor = plotter.add_mesh(
        ribbon, scalars="scalars", interpolation="gouraud", **_ratio_style(plotter)
    )
    viewer.in_front(actor, 3)
    viewer.add_layer("plan", actor)
    all_faces = ribbon.faces.copy()
    n = len(plan.circuit_ply)
    # Each circuit's last sample: before the ply or the circuit changes.
    changes = (np.diff(plan.ply) != 0) | (np.diff(plan.circuit) != 0)
    last = np.append(np.flatnonzero(changes), len(plan.circuit) - 1)
    first = np.searchsorted(plan.circuit_ply, plan.circuit_ply, side="left")

    def show(i):
        """The circuits up to i laid."""
        ribbon.faces = all_faces[: 2 * 5 * last[i]]  # two quads (4, a, b, c, d) each

    def label(i):
        k = int(plan.circuit_ply[i])
        return (
            f"step {i} / {n - 1}\n{plan.ply_name(k)}: circuit {i - first[i] + 1} "
            f"of {plan.circuits[k]}"
        )

    viewer.add_stepper(show)
    viewer.step_label = label
    viewer.set_steps(n)
    if len(path.turnarounds):
        _add_turnarounds(viewer, "plan", path, width, lambda i: last[i])
    extended = plan.role == EXTENSION
    if extended.any():
        _add_outline(
            viewer, "plan extensions", path, width, extended, lambda i: last[i]
        )
    connector = plan.role == CONNECTOR
    if connector.any():
        _add_outline(
            viewer,
            "plan connectors",
            path,
            width,
            connector,
            lambda i: last[i],
            CONNECTOR_COLOUR,
        )
    for k, added in enumerate(plan.coverage):
        name = f"ply {k + 1} coverage"
        mesh = viewer.mesh.copy()  # own active scalars per layer
        mesh.cell_data[name] = np.minimum(added, 2)
        actors = viewer.scalar_layer(
            mesh,
            name,
            f"{name} (tows: 0 / 1 / 2+)",
            cmap=list(COVERAGE_COLOURS),
            clim=(-0.5, 2.5),
            n_colors=3,
        )
        viewer.add_layer(name, actors, visible=False, group="colour")
    mesh = viewer.mesh.copy()
    mesh.cell_data["build-up thickness"] = plan.thickness
    actors = viewer.scalar_layer(
        mesh,
        "build-up thickness",
        "build-up thickness (mm)",
        cmap=BUILDUP_CMAP,
        clim=(0.0, max(float(plan.thickness.max()), 1e-6)),
    )
    viewer.add_layer("build-up thickness", actors, visible=False, group="colour")
    _path_summary(viewer, plan.summary())
    viewer.step(n - 1)


# P6 waypoint path ------------------------------------------------------------------


def add_waypoints(viewer, path, name="path", width=TOW_WIDTH):
    """A P6 waypoint path (engine.TowPath with `waypoints`) as by `add_path` (layer
    `name`: the ribbon coloured by |lambda|/mu on P4's scale, growing with the
    slider, its turnarounds outlined) with its waypoints as spheres of
    WAYPOINT_RADIUS (layer "<name> waypoints": WAYPOINT_COLOUR, turnaround
    waypoints in TURNAROUND_COLOUR, one actor each where there are any) and its
    auxiliary waypoints as hollow (wireframe) spheres in AUXILIARY_COLOUR (layer
    "<name> auxiliary waypoints", only if there are any). The spheres are shown in
    full. Returns the Tow of `add_path`."""
    tow = add_path(viewer, path, name, width)
    w, p = path.waypoints, viewer.plotter
    actors = [
        p.add_mesh(_spheres(w.points[mask]), color=colour, smooth_shading=True)
        for mask, colour in (
            (~w.turnaround, WAYPOINT_COLOUR),
            (w.turnaround, TURNAROUND_COLOUR),
        )
        if mask.any()
    ]
    viewer.add_layer(f"{tow.name} waypoints", actors)
    if len(w.auxiliary):
        viewer.add_layer(
            f"{tow.name} auxiliary waypoints",
            p.add_mesh(
                _spheres(w.auxiliary),
                color=AUXILIARY_COLOUR,
                style="wireframe",
                line_width=2,
            ),
        )
    viewer.step(viewer.n_steps - 1)
    return tow


def _spheres(points):
    """Spheres of WAYPOINT_RADIUS at the points (j, 3), as one PolyData."""
    sphere = pv.Sphere(radius=WAYPOINT_RADIUS, theta_resolution=16, phi_resolution=12)
    return pv.PolyData(np.asarray(points, dtype=float)).glyph(
        geom=sphere, scale=False, orient=False
    )


# Revolutions (P9) -------------------------------------------------------------

REVOLUTION_COLOURS = ("royalblue", "darkorange", "seagreen", "firebrick", "purple")
REVOLUTION_BAR = "revolution"


def add_revolutions(plotter, planned, name="revolutions"):
    """The planned path of a plan run (a geometry.PlannedPath) as a line coloured
    by revolution, one colour per revolution cycling through REVOLUTION_COLOURS,
    with a scalar bar. A plain plotter (the Results tab has no planning surface);
    returns the mesh, whose point scalars "revolution" are the revolutions."""
    points = np.asarray(planned.point, dtype=float)
    mesh = pv.PolyData(points, lines=_polyline(len(points)))
    revolution = np.asarray(planned.revolution, dtype=int)
    mesh.point_data[REVOLUTION_BAR] = revolution
    high = max(int(revolution.max()), 0) + 1 if len(revolution) else 1
    plotter.add_mesh(
        mesh,
        scalars=REVOLUTION_BAR,
        cmap=[REVOLUTION_COLOURS[k % len(REVOLUTION_COLOURS)] for k in range(high)],
        clim=(-0.5, high - 0.5),
        n_colors=high,
        line_width=4,
        name=name,
        scalar_bar_args={
            "title": REVOLUTION_BAR,
            "n_labels": min(high, 10),
            "fmt": "%.0f",
        },
    )
    return mesh
