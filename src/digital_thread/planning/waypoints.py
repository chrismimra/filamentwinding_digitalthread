"""Waypoint mode (notebook 02, P6): the smoothest curve through waypoints as one path.

Copy of the notebook cell `# Waypoint mode` (kept identical by the reference test): the
turning angles and the energy of a curve on the surface, the sideways directions of its
nodes, the Gauss-Newton step, the stop rule, the solve, the G1 condition after a turn
and the auxiliary waypoints of the non-wind area. Package only: the waypoints CSV
(`read_waypoints`) and the winding settings (`waypoint_settings`), the snapping, the
start curve of P3 geodesics aimed from waypoint to waypoint, the projection onto the
winding surface, the P4 turn of a turnaround waypoint, the non-wind area
(`nonwind_area`), `Waypoints` with its summary and `plan_waypoints`.
"""

import csv
import json
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.sparse import csr_matrix, diags, identity, vstack
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from digital_thread.geometry import closest_points, mesh_scene
from digital_thread.planning.analysis import FLATNESS_TOL
from digital_thread.planning.engine import (
    CREASE,
    MAX_SNAP,
    SPACING,
    TowPath,
    _resample,
    _snap,
    checkpoint,
    friction_window,
    march,
    neighbour_faces,
    normal_curvature,
    path_curvatures,
    path_flags,
    sample_frames,
    smooth_path,
    spine_tangent,
    stability_curvature,
    surface_spine,
    trace_path,
    window_average,
)
from digital_thread.planning.surface import TOW_WIDTH, Surface, _in_nonwind
from digital_thread.planning.turnaround import (
    BOUNDARY_STEP,
    DENSE,
    Rows,
    _arc,
    _pieces,
    densify,
    hold_turnaround,
    mirrored_course,
    turnaround_boundary,
)
from digital_thread.touch_down import body_angle

# --- Copy of the notebook cell `# Waypoint mode` -------------------------------------

NODE_SPACING = 2.0  # mm between the nodes of the curve
STOP_TOL = 1e-6  # relative change of the energy over STOP_WINDOW iterations
STOP_WINDOW = 10  # iterations
ENERGY_FLOOR = 1e-9  # rad^2/mm: changes below STOP_TOL of this are none
MAX_ITERATIONS = 200
DAMPING = 1e-12  # of the mean diagonal: keeps the step's system regular
AUXILIARY_MOVES = 5  # moves of an auxiliary waypoint to the buffer's distance
SLIP_WEIGHT = 1e-6  # rad^2/mm^2: weight of the slip penalty in the first round
SLIP_TARGET = 0.98  # |lambda|/mu above it is penalised (so that rounds end at 1)
SLIP_RAISE = 4.0  # the weight's factor per round
STALL_TOL = 1e-3  # a round lowering max |lambda|/mu by less (relative) ends them
MAX_ROUNDS = 40  # of the slip optimisation: only a backstop, flagged when hit
MAX_GROWTH = 0.10  # share a segment may grow in the slip optimisation


def turning_angles(points, normals):
    """The turning angle theta (k - 2,) (rad, counter-clockwise about the normal) at
    each inner node of a polyline (k, 3) on the surface with unit normals (k, 3):
    the angle between the edges before and after the node, both projected onto the
    node's tangent plane; and h (k - 2,), the mean length (mm) of the two edges.
    theta / h is the discrete geodesic curvature."""
    edges = np.diff(points, axis=0)
    n = normals[1:-1]
    before = edges[:-1] - np.sum(edges[:-1] * n, axis=1)[:, None] * n
    after = edges[1:] - np.sum(edges[1:] * n, axis=1)[:, None] * n
    across = np.sum(n * np.cross(before, after), axis=1)
    theta = np.arctan2(across, np.sum(before * after, axis=1))
    lengths = np.linalg.norm(edges, axis=1)
    return theta, (lengths[:-1] + lengths[1:]) / 2


def curve_energy(points, normals, slip=None):
    """E = sum theta^2 / h (rad^2/mm), the discrete integral of kappa_g^2 ds; with
    `slip` = (w, frame, width) plus the slip penalty
    w sum max(0, |lambda|/mu - SLIP_TARGET)^2 step (`slip_terms`); its hinge a
    little below 1, as a penalty only nears its limit from above."""
    theta, h = turning_angles(points, normals)
    energy = float(np.sum(theta**2 / h))
    if slip is not None:
        w, frame, width = slip
        ratio, _, _, step = slip_terms(points, normals, frame, width)
        excess = np.nan_to_num(np.maximum(ratio - SLIP_TARGET, 0.0))
        energy += float(w * np.sum(excess**2 * step))
    return energy


def sideways(points, normals):
    """Unit direction b = n x t (k, 3) of each node in its tangent plane, across the
    curve to its left: t the chord through the neighbours (at the ends the edge)."""
    b = np.cross(normals, np.gradient(points, axis=0))
    return b / np.linalg.norm(b, axis=1, keepdims=True)


def window_matrix(arc_length, width):
    """The window average of P3 (`window_average`) as a sparse matrix W (k, k): the
    amounts (k,), each spread evenly over the segment before its point, averaged
    over the width (mm) around each point within the path, are W @ amounts."""
    arc = np.asarray(arc_length, dtype=float)
    k = len(arc)
    lo = np.maximum(arc - width / 2, 0.0)
    hi = np.minimum(arc + width / 2, arc[-1])
    first = np.clip(np.searchsorted(arc, lo, side="right"), 1, k - 1)
    last = np.clip(np.searchsorted(arc, hi, side="left"), 1, k - 1)
    count = np.maximum(last - first + 1, 0)
    rows = np.repeat(np.arange(k), count)
    cols = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
    cols = cols + np.repeat(first, count)
    start, length = arc[cols - 1], np.maximum(arc[cols] - arc[cols - 1], 1e-12)
    share = np.clip((hi[rows] - start) / length, 0, 1) - np.clip(
        (lo[rows] - start) / length, 0, 1
    )
    span = np.maximum(hi - lo, 1e-12)
    return csr_matrix((share / span[rows], (rows, cols)), shape=(k, k))


def slip_terms(points, normals, frame, width):
    """The slippage of a polyline (k, 3) on the surface with unit normals (k, 3), as
    in P3: lambda = kappa_g / kappa_n, kappa_g the turning angles (`turning_angles`,
    each over the edge before its node) averaged over the width (mm) around each
    node (`window_matrix`), kappa_n and mu as frame(points, normals) gives them per
    node, both averaged over the same window (kappa_n < 0, NaN where the path
    bridges: lambda undefined). Returns |lambda| / mu (k,) (NaN where bridging),
    its derivative by kappa_g (k,) (0 where bridging), W (k, k) and the length
    (mm) each node stands for (k,)."""
    theta, _ = turning_angles(points, normals)
    arc = _arc(points)
    window = window_matrix(arc, width)
    kappa_n, mu = frame(points, normals)
    kappa_g = window @ np.concatenate([[0.0], theta, [0.0]])
    slope = np.nan_to_num(np.sign(kappa_g) / (mu * np.abs(kappa_n)))
    lam = kappa_g / kappa_n
    return np.abs(lam) / mu, slope, window, np.gradient(arc)


def curve_step(points, normals, fixed, slip=None):
    """The move (k, 3) of the nodes that lowers the energy: each free node moves by
    u_j along its sideways direction b_j, the fixed ones (mask (k,)) stay. The
    residuals r_i = theta_i / sqrt(h_i) are linearised in u, the edges' lengths
    held: d theta_i = b_i . (d x_{i+1} - d x_i) / l_i+ - b_i . (d x_i - d x_{i-1}) / l_i-;
    u is the damped Gauss-Newton step (J^T J + d I) u = -J^T r. With `slip` =
    (w, frame, width) the slip penalty adds the residuals sqrt(w step_i)
    max(0, |lambda_i|/mu_i - SLIP_TARGET) (`slip_terms`), linearised through d kappa_g =
    W d theta with kappa_n and mu held; bridging nodes have none. No step is
    longer than half a node spacing."""
    k = len(points)
    free = np.flatnonzero(~fixed)
    move = np.zeros_like(points)
    if k < 3 or not len(free):
        return move
    theta, h = turning_angles(points, normals)
    b = sideways(points, normals)
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    inner = np.arange(1, k - 1)
    near = np.stack([inner - 1, inner, inner + 1], axis=1)
    coefficients = np.stack(
        [1 / lengths[:-1], -1 / lengths[:-1] - 1 / lengths[1:], 1 / lengths[1:]], axis=1
    )
    dots = np.sum(b[inner][:, None] * b[near], axis=2)
    rows = np.repeat(np.arange(k - 2), 3)
    turning = csr_matrix(
        ((coefficients * dots).ravel(), (rows, near.ravel())), shape=(k - 2, k)
    )
    weight = 1 / np.sqrt(h)
    jacobian = diags(weight) @ turning
    residuals = theta * weight
    if slip is not None:
        w, frame, width = slip
        ratio, slope, window, step = slip_terms(points, normals, frame, width)
        excess = np.nan_to_num(np.maximum(ratio - SLIP_TARGET, 0.0))
        scale = np.sqrt(w * step)
        penalty = diags(scale * slope * (excess > 0)) @ window[:, 1:-1] @ turning
        jacobian = vstack([jacobian, penalty])
        residuals = np.concatenate([residuals, scale * excess])
    jacobian = jacobian.tocsc()[:, free]
    normal = (jacobian.T @ jacobian).tocsc()
    normal = normal + DAMPING * normal.diagonal().mean() * identity(len(free))
    u = np.atleast_1d(spsolve(normal.tocsc(), -(jacobian.T @ residuals)))
    u *= min(1.0, NODE_SPACING / 2 / max(np.abs(u).max(), 1e-12))
    move[free] = u[:, None] * b[free]
    return move


def settled(energies):
    """The stop rule: the energy changed by less than STOP_TOL (relative, at least of
    ENERGY_FLOOR) over the last STOP_WINDOW iterations."""
    if len(energies) <= STOP_WINDOW:
        return False
    before, now = energies[-1 - STOP_WINDOW], energies[-1]
    return abs(now - before) <= STOP_TOL * max(before, ENERGY_FLOOR)


def smoothest_curve(points, fixed, project, max_iterations=MAX_ITERATIONS, slip=None):
    """The polyline (k, 3) of least energy through the fixed nodes (mask (k,)), from
    the start polyline `points`: each iteration moves the free nodes by `curve_step`
    and projects them back onto the surface; project(points) gives the closest
    surface points and their unit normals. Returns the nodes, their normals, the
    energy per iteration (the start's first) and whether the stop rule was met
    within max_iterations. `slip`: the slip penalty (`curve_energy`), else none."""
    fixed = np.asarray(fixed, dtype=bool)
    projected, normals = project(points)
    points = np.where(fixed[:, None], points, projected)
    energies = [curve_energy(points, normals, slip)]
    for _ in range(max_iterations):
        step = curve_step(points, normals, fixed, slip)
        projected, normals = project(points + step)
        points = np.where(fixed[:, None], points, projected)
        energies.append(curve_energy(points, normals, slip))
        if settled(energies):
            return points, normals, energies, True
    return points, normals, energies, False


class SlipRounds(NamedTuple):
    """The result of the slip optimisation (`least_slip`)."""

    points: np.ndarray  # (k, 3) the curve of least largest |lambda|/mu taken
    normals: np.ndarray  # (k, 3) its unit normals
    before: float  # largest |lambda|/mu of the start curve
    after: float  # and of the curve returned
    rounds: int  # rounds run
    iterations: int  # of all rounds
    converged: bool  # whether the rounds taken met the stop rule
    stop: str  # why the rounds ended: "mu", "limit", "stall" or "cap"


def least_slip(points, fixed, project, frame, width, admissible):
    """The slip optimisation (P6 Specs) of a solved polyline (k, 3) through its fixed
    nodes (mask (k,); they never move): rounds of `smoothest_curve` with the slip
    penalty (`curve_energy`), its weight SLIP_WEIGHT raised by SLIP_RAISE per
    round, each from the last curve taken, until the largest |lambda|/mu
    (`slip_terms`; frame and width as there) is at most 1. A round whose curve is
    not admissible(points) (the growth limit, the non-wind area) is not taken and
    ends the rounds; so does a round taken that lowers the largest |lambda|/mu by
    less than STALL_TOL (relative); MAX_ROUNDS is only a backstop. Returns
    `SlipRounds`: the curve of least largest |lambda|/mu taken (the start if
    none) and why the rounds ended: "mu" (at most 1), "limit" (not admissible),
    "stall" (STALL_TOL) or "cap" (MAX_ROUNDS)."""
    fixed = np.asarray(fixed, dtype=bool)
    normals = project(points)[1]

    def largest(nodes, at):
        return float(np.nan_to_num(slip_terms(nodes, at, frame, width)[0]).max())

    best = (points, normals, largest(points, normals))
    start, ratio, w = best[2], best[2], SLIP_WEIGHT
    rounds, iterations, converged, stop = 0, 0, True, "mu"
    while ratio > 1.0:
        if rounds == MAX_ROUNDS:
            stop = "cap"
            break
        nodes, at, energies, done = smoothest_curve(
            points, fixed, project, slip=(w, frame, width)
        )
        rounds += 1
        iterations += len(energies) - 1
        if not admissible(nodes):
            stop = "limit"
            break
        previous = ratio
        points, normals, ratio = nodes, at, largest(nodes, at)
        converged &= done
        if ratio < best[2]:
            best = (points, normals, ratio)
        if ratio > 1.0 and previous - ratio < STALL_TOL * previous:
            stop = "stall"
            break
        w *= SLIP_RAISE
    return SlipRounds(
        best[0], best[1], start, best[2], rounds, iterations, converged, stop
    )


def with_start_direction(points, fixed, direction):
    """The G1 boundary condition at the start of a curve (after a turnaround
    waypoint's turn): the polyline (k, 3) and its fixed mask (k,) with a fixed ghost
    node one NODE_SPACING behind the first (fixed) node, against the unit direction
    (3,) in which the curve must leave it. The turning angle at the first node then
    measures the kink against that direction and the energy takes it away. The
    ghost is the first node; drop it after the solve."""
    ghost = points[0] - NODE_SPACING * np.asarray(direction)
    return np.vstack([ghost, points]), np.concatenate([[True], fixed])


def intrusions(depth, half_width):
    """The stretches of a curve too close to the non-wind area: the runs (index
    arrays) of consecutive nodes whose depth (k,) (mm: the distance of the centre
    line from the non-wind boundary, negative inside the area) is below half_width
    (mm)."""
    near = np.concatenate([[False], depth < half_width, [False]])
    change = np.flatnonzero(np.diff(near.astype(np.int8)))
    return [np.arange(a, b) for a, b in zip(change[::2], change[1::2])]


def auxiliary_waypoint(deepest, inside, nearest, buffer, project):
    """The auxiliary waypoint (3,) of a stretch too close to the non-wind area: the
    boundary point nearest the stretch's deepest node `deepest` (3,; `inside`:
    whether it is in the area), moved away from the area along the surface until
    it is `buffer` (mm) from the boundary. nearest(points) gives the distances (j,)
    to the boundary and the nearest boundary points (j, 3); project as in
    `smoothest_curve`. Away is from the deepest node across the boundary if the
    node is inside, towards the node if it is outside, in the tangent plane; each
    of AUXILIARY_MOVES moves goes the missing distance and projects back onto the
    surface."""
    point = nearest(deepest[None])[1][0]
    away = point - deepest if inside else deepest - point
    for _ in range(AUXILIARY_MOVES):
        normal = project(point[None])[1][0]
        step = away - (away @ normal) * normal
        missing = buffer - nearest(point[None])[0][0]
        point = project((point + missing * step / np.linalg.norm(step))[None])[0][0]
    return point


def pushed_curve(points, fixed, index, target):
    """The start of the second solve: the polyline (k, 3) with its node `index`
    moved to the auxiliary waypoint `target` (3,) and fixed, the free nodes between
    the fixed nodes around it moved along, by a share falling linearly to zero at
    those fixed nodes (the first and the last node are fixed). Returns the nodes
    and the fixed mask (k,)."""
    before = np.flatnonzero(fixed[:index])[-1]
    after = index + 1 + np.flatnonzero(fixed[index + 1 :])[0]
    share = np.interp(np.arange(len(points)), [before, index, after], [0.0, 1.0, 0.0])
    fixed = fixed.copy()
    fixed[index] = True
    return points + share[:, None] * (target - points[index]), fixed


# --- Package only ---------------------------------------------------------------------

COLUMNS = ("X", "Y", "Z", "turnaround")  # required; "wraps" optional
SHOT_TOL = 1e-3  # mm: an aimed geodesic this close to the next waypoint hits it
MAX_SHOTS = 20
# mm: rms distance of the samples from the solved nodes, which are smooth already
CURVE_SMOOTHING = 0.001
TURN_LENGTH = 2000.0  # mm: a turnaround waypoint's turn takes its course within it


@dataclass
class Waypoints:
    """The waypoints of a waypoint path (P6), in path order."""

    points: np.ndarray  # (n, 3) mm, snapped to the winding surface
    rows: np.ndarray  # (n,) their rows in the CSV (the header is row 1)
    snap_distance: np.ndarray  # (n,) mm from the given points
    turnaround: np.ndarray  # (n,) bool: a turnaround waypoint
    wraps: np.ndarray  # (n - 1,) extra revolutions of each segment
    samples: np.ndarray  # (n,) the path's sample at each waypoint
    auxiliary: np.ndarray  # (a, 3) mm: auxiliary waypoints (non-wind area)
    growth: np.ndarray  # (n - 1,) share each segment grew in the slip optimisation
    iterations: int  # of the solve
    converged: bool  # whether the solve met the stop rule
    clearance: float  # mm: least centre-line distance from the non-wind boundary
    failed: bool  # closer than half a tow width to the non-wind area (kept)
    slip_start: float  # largest |lambda|/mu of the curve before the slip optimisation
    slip_end: float  # and after it
    rounds: int  # of the slip optimisation
    limited: bool  # its rounds ended at the growth or the non-wind limit
    stalled: bool  # its rounds ended as |lambda|/mu stopped improving (STALL_TOL)
    capped: bool  # its rounds ended at MAX_ROUNDS (a backstop)

    def summary(self) -> str:
        """On-screen text: the waypoints, the solve and the growth."""
        solve = f"solved in {self.iterations} iterations"
        if not self.converged:
            solve += ", NOT CONVERGED"
        text = (
            f"  {len(self.points)} waypoints ({self.turnaround.sum()} turnaround), "
            f"{len(self.auxiliary)} auxiliary; {solve}; segments grew by up to "
            f"{100 * self.growth.max(initial=0.0):.1f} %; waypoints up to "
            f"{self.snap_distance.max():.2f} mm from the given points"
        )
        if np.isfinite(self.clearance):
            text += f"; {self.clearance:.2f} mm from the non-wind area"
        text += (
            f"; largest |λ|/μ {self.slip_start:.2f} before the slip optimisation, "
            f"{self.slip_end:.2f} after {self.rounds} rounds"
        )
        if self.limited:
            text += " (stopped at the growth or non-wind limit)"
        if self.stalled:
            text += " (stopped as |λ|/μ no longer improved)"
        if self.capped:
            text += f"; ROUNDS CAPPED at {MAX_ROUNDS}"
        if self.failed:
            text += "; FAILED: closer than half a tow width to the non-wind area"
        return text


def read_waypoints(file):
    """The waypoints CSV (P6 Specs): header X, Y, Z, turnaround (0 or 1) and the
    optional wraps (integer >= 0, empty 0) of the segment from the row's waypoint
    to the next (ignored on the last row); mm, STEP frame. Returns the points
    (n, 3), the turnaround marks (n,), the wraps (n - 1,) and the rows (n,), the
    header being row 1. ValueError naming a missing column, a row with a wrong
    value or fewer than two waypoints."""
    with Path(file).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        header = [c.strip() for c in reader.fieldnames or []]
        for column in COLUMNS:
            if column not in header:
                raise ValueError(f"waypoints CSV: missing column {column!r}")
        reader.fieldnames = header
        points, turnaround, wraps, rows = [], [], [], []
        for row in reader:
            at = reader.line_num
            if not any((v or "").strip() for v in row.values()):
                continue  # an empty line
            points.append([_number(row, c, at) for c in "XYZ"])
            mark = _number(row, "turnaround", at)
            if mark not in (0, 1):
                raise ValueError(f"waypoints CSV row {at}: turnaround must be 0 or 1")
            turnaround.append(bool(mark))
            n = _number(row, "wraps", at) if (row.get("wraps") or "").strip() else 0
            if n != int(n) or n < 0:
                raise ValueError(
                    f"waypoints CSV row {at}: wraps must be an integer >= 0, not {n:g}"
                )
            wraps.append(int(n))
            rows.append(at)
    if len(points) < 2:
        raise ValueError("waypoints CSV: at least two waypoints are needed")
    return (
        np.array(points),
        np.array(turnaround),
        np.array(wraps[:-1], dtype=np.int64),
        np.array(rows),
    )


def _number(row, column, at):
    try:
        return float(row[column])
    except (TypeError, ValueError):
        raise ValueError(
            f"waypoints CSV row {at}: {column!r} must be a number, not {row[column]!r}"
        ) from None


def waypoint_settings(winding=None) -> dict:
    """The settings of a waypoint path from the winding (a path to `winding.json` or
    to its folder, or the same dict; other keys ignored): tow_width (mm, default
    6.35), mu (mandrel-tow, tow-tow; 0.2, 0.15) and push_away_buffer (mm, default
    half a tow width + 5)."""
    if winding is None:
        winding = {}
    elif not isinstance(winding, dict):
        file = Path(winding)
        if file.is_dir():
            file = file / "winding.json"
        winding = json.loads(file.read_text(encoding="utf-8"))
    width = float(winding.get("tow_width", TOW_WIDTH))
    return {
        "tow_width": width,
        "mu": [float(m) for m in winding.get("mu", (0.2, 0.15))],
        "push_away_buffer": float(winding.get("push_away_buffer", width / 2 + 5.0)),
    }


def plan_waypoints(
    surface: Surface, csv, winding=None, progress=None, cancel=None
) -> TowPath:
    """The waypoint path (P6) on the winding surface (bare; not changed): the
    smoothest curve (least sum of turning^2 / step, `smoothest_curve`) through the
    waypoints of the CSV (`read_waypoints`), snapped to the surface, the body
    angle decreasing (less than one revolution plus the wraps between two
    waypoints), sampled every SPACING as a P3 path, with its `Waypoints`. At a
    turnaround waypoint the P4 turn (`turnaround.hold_turnaround` to the mirrored
    course) starts and is kept; the curve from its end to the next waypoint leaves
    it in the turn's end direction (`with_start_direction`): the curve is solved
    stretch by stretch, split at the turnaround waypoints. Each stretch's
    first solve may cross the non-wind area (`nonwind_area`); every run of nodes
    closer than half a tow width to it (`intrusions`) gets one auxiliary waypoint
    (`auxiliary_waypoint`, at the push-away buffer) and the stretch is solved again
    with them fixed (`pushed_curve`); still too close, the path is kept and flagged
    failed.
    `winding`: see `waypoint_settings`. ValueError naming the CSV row of a waypoint
    more than MAX_SNAP off the surface or in the non-wind area, of a turnaround
    waypoint first or last, or whose turn does not take its course (and see
    `read_waypoints`).
    `progress(done, total, text)` is called after each stretch's solve and after
    its slip optimisation (total: twice the stretches) and `cancel()` checked there:
    when true, `engine.Cancelled` is raised and no path is returned."""
    s = surface
    settings = waypoint_settings(winding)
    given, turnaround, wraps, rows = read_waypoints(csv)
    for k in np.flatnonzero(turnaround[[0, -1]]):
        raise ValueError(
            f"waypoints CSV row {rows[[0, -1]][k]}: the first and the last waypoint "
            "cannot be turnaround waypoints"
        )
    scene = mesh_scene(s.vertices, s.faces)
    points, faces, distances = [], [], []
    for point, row in zip(given, rows):
        starts, distance = _snap(s, scene, point)
        if not distance <= MAX_SNAP:
            raise ValueError(
                f"waypoints CSV row {row}: the waypoint is {distance:.2f} mm from the "
                f"winding surface (at most {MAX_SNAP:g} mm)"
            )
        if s.nonwind[starts[0][1]]:
            raise ValueError(
                f"waypoints CSV row {row}: the waypoint is in the non-wind area"
            )
        points.append(starts[0][0])
        faces.append(starts[0][1])
        distances.append(distance)
    points = np.array(points)

    def project(at):
        return closest_points(s.vertices, s.faces, s.vertex_normals, at, scene)

    segments, inside = nonwind_area(s)
    nearest = _nearest(segments)
    half = settings["tow_width"] / 2
    width = settings["tow_width"]

    def depth(at):
        distance = nearest(at)[0]
        return np.where(inside(at), -distance, distance)

    def solve(nodes, fixed, direction):
        if direction is not None:
            nodes, fixed = with_start_direction(nodes, fixed, direction)
        nodes, normals, energies, done = smoothest_curve(nodes, fixed, project)
        if direction is not None:  # the ghost node
            nodes, normals = nodes[1:], normals[1:]
        return nodes, normals, len(energies) - 1, done

    def frame(nodes, normals):
        """kappa_n and mu (mandrel-tow, bare surface) per node, averaged over the
        window as in P3 (`slip_terms`); kappa_n NaN where the curve bridges."""
        rows = _curve_rows(scene, nodes, normals)
        arc = _arc(nodes)
        kappa_n = normal_curvature(
            rows.directions, *(c[rows.faces] for c in curvatures)
        )
        steps = np.diff(arc, prepend=0.0)
        over = np.nan_to_num(stability_curvature(kappa_n, FLATNESS_TOL))
        mean = window_average(np.append(0.0, over[:-1]) * steps, arc, width)
        mean = np.where((kappa_n > FLATNESS_TOL) | (mean >= 0), np.nan, mean)
        mu = np.full(len(nodes), settings["mu"][0])
        return mean, friction_window(mu, kappa_n, arc, width, FLATNESS_TOL)

    def unslip(nodes, fixed, direction, admissible):
        check = admissible
        if direction is not None:
            nodes, fixed = with_start_direction(nodes, fixed, direction)
            check = lambda c: admissible(c[1:])
        result = least_slip(nodes, fixed, project, frame, width, check)
        if direction is not None:  # the ghost node
            result = result._replace(
                points=result.points[1:], normals=result.normals[1:]
            )
        return result

    # The start curve may cross the non-wind area: it is pushed out afterwards.
    open_surface = replace(s, nonwind=np.zeros_like(s.nonwind))
    curvatures = path_curvatures(s)
    trace = partial(
        trace_path,
        s.vertices,
        s.faces,
        s.face_normals,
        neighbour_faces(s.faces),
        s.nonwind,
    )
    parts, marks, turns = [], [], []  # rows; waypoints' and turns' row indices
    extras, auxiliary, clearance = [], [], np.inf  # auxiliary waypoints' rows
    start, direction, iterations, converged = points[0], None, 0, True
    first, count = 0, 0
    growth = np.zeros(len(points) - 1)
    slip_start, slip_end, rounds, stops = 0.0, 0.0, 0, set()
    lasts = [*np.flatnonzero(turnaround), len(points) - 1]
    for stretch_index, last in enumerate(lasts):
        stage = partial(checkpoint, progress, cancel, total=2 * len(lasts))
        named = f"stretch {stretch_index + 1} of {len(lasts)}"
        pieces = [
            _aimed_geodesic(
                open_surface,
                start if k == first else points[k],
                points[k + 1],
                wraps[k],
                settings,
                rows[k : k + 2],
            )
            for k in range(first, last)
        ]
        nodes, fixed = _nodes(pieces)
        nodes, normals, n, done = solve(nodes, fixed, direction)
        iterations += n
        converged &= done
        pushed = np.zeros(len(nodes), dtype=bool)
        for stretch in intrusions(depth(nodes), half):
            stretch = stretch[~fixed[stretch]]
            if not len(stretch):
                continue  # only waypoints too close: failed
            index = stretch[np.argmin(depth(nodes[stretch]))]
            target = auxiliary_waypoint(
                nodes[index],
                inside(nodes[index][None])[0],
                nearest,
                settings["push_away_buffer"],
                project,
            )
            nodes, both = pushed_curve(nodes, fixed | pushed, index, target)
            pushed = both & ~fixed
            auxiliary.append(target)
        if pushed.any():
            nodes, normals, n, done = solve(nodes, fixed | pushed, direction)
            iterations += n
            converged &= done
        stage(2 * stretch_index + 1, text=f"{named}: curve solved")
        # The slip optimisation: the waypoints and auxiliary waypoints fixed, each
        # segment at most MAX_GROWTH longer, no closer to the non-wind area.
        lengths = _segment_lengths(nodes, fixed)
        near = min(half, depth(densify(nodes, DENSE)[0]).min())

        def admissible(candidate, fixed=fixed, lengths=lengths, near=near):
            grown = _segment_lengths(candidate, fixed) / lengths - 1
            return grown.max() <= MAX_GROWTH and (
                depth(densify(candidate, DENSE)[0]).min() >= near
            )

        slip = unslip(nodes, fixed | pushed, direction, admissible)
        nodes, normals = slip.points, slip.normals
        stops.add(slip.stop)
        growth[first:last] = _segment_lengths(nodes, fixed) / lengths - 1
        slip_start = max(slip_start, slip.before)
        slip_end = max(slip_end, slip.after)
        rounds += slip.rounds
        iterations += slip.iterations
        converged &= slip.converged
        stage(2 * stretch_index + 2, text=f"{named}: slip optimised")
        clearance = min(clearance, depth(densify(nodes, DENSE)[0]).min())
        curve = _curve_rows(scene, nodes, normals)
        skip = 1 if parts else 0  # the first node ends the turn before
        at = count - skip + np.flatnonzero(fixed)
        marks += list(at if direction is None else at[1:])
        extras += list(count - skip + np.flatnonzero(pushed))
        parts.append(Rows(*(r[skip:] for r in curve)))
        count += len(nodes) - skip
        if last == len(points) - 1:
            break
        turn = _turn(s, trace, curvatures, nodes, faces[last], settings, rows[last])
        parts.append(Rows(*(r[1:] for r in turn)))
        turns.append((count - 1, count - 2 + len(turn.points)))
        count += len(turn.points) - 1
        start, direction, first = turn.points[-1], turn.directions[-1], last
    joined = Rows(*map(np.concatenate, zip(*parts)))
    path, at = _tow_path(s, scene, joined, marks, extras, turns, settings, distances[0])
    path.waypoints = Waypoints(
        points=points,
        rows=rows,
        snap_distance=np.array(distances),
        turnaround=turnaround,
        wraps=wraps,
        samples=np.abs(path.arc_length[None] - at[:, None]).argmin(axis=1),
        auxiliary=np.array(auxiliary).reshape(-1, 3),
        growth=growth,
        iterations=iterations,
        converged=converged,
        clearance=float(clearance),
        failed=bool(clearance < half),
        slip_start=slip_start,
        slip_end=slip_end,
        rounds=rounds,
        limited="limit" in stops,
        stalled="stall" in stops,
        capped="cap" in stops,
    )
    if path.waypoints.failed:
        path.failure = "closer than half a tow width to the non-wind area"
    return path


def _segment_lengths(nodes, fixed):
    """The lengths (mm) of a polyline (k, 3) between its fixed nodes (mask (k,))."""
    return np.diff(_arc(nodes)[np.flatnonzero(fixed)])


def nonwind_area(surface):
    """The non-wind area of a surface (P1): its boundary as segments (k, 2, 3) (P4's,
    `turnaround.turnaround_boundary`, without the surface edges) and its inside
    test, inside(points (j, 3)) -> (j,) bool. The seam of the non-wind area."""
    s = surface

    def inside(points):
        return _in_nonwind(np.asarray(points), s.axis_point, s.axis_dir, s.settings)

    return turnaround_boundary(s).nonwind, inside


def _nearest(segments, step=BOUNDARY_STEP):
    """nearest(points (j, 3)): the distances (j,) (mm) to the segments (k, 2, 3) and
    the nearest points (j, 3) on them, from points along them at most `step` apart
    (as `turnaround.boundary_clearance`); infinite without segments."""
    if not len(segments):
        return lambda p: (np.full(len(p), np.inf), np.full((len(p), 3), np.nan))
    a, b = segments[:, 0], segments[:, 1]
    n = np.ceil(np.linalg.norm(b - a, axis=1) / step).astype(int) + 1
    owner = np.repeat(np.arange(len(segments)), n)
    t = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)) / (n[owner] - 1)
    samples = a[owner] + t[:, None] * (b - a)[owner]
    tree = cKDTree(samples)

    def nearest(points):
        distance, index = tree.query(np.asarray(points).reshape(-1, 3))
        return distance, samples[index]

    return nearest


def _aimed_geodesic(surface, start, end, wraps, settings, rows):
    """The P3 geodesic from the waypoint `start` aimed at `end` (points (3,)): its
    winding angle found by the secant method so that it crosses the axial station
    of `end` where the body angle has decreased by the angle from start to end (mod
    360) plus `wraps` revolutions; its points up to that crossing, `end` last."""
    s = surface
    axis = s.axis_point, s.axis_dir

    def axial(p):
        return (np.asarray(p) - s.axis_point) @ s.axis_dir

    phi = body_angle(np.array([start, end]), *axis)
    drop = np.mod(phi[0] - phi[1], 360.0) + 360.0 * wraps  # deg, decreasing
    gap = axial(end) - axial(start)
    heading = 1 if gap >= 0 else -1
    radius = np.mean(
        [np.linalg.norm(p - s.axis_point - axial(p) * s.axis_dir) for p in (start, end)]
    )

    def shoot(alpha):
        """The miss (mm along the body angle; positive: too far round) and the
        points of the geodesic at alpha up to the station of `end`."""
        length = abs(gap) / np.cos(np.radians(alpha)) + 4 * SPACING
        path = march(
            s,
            start,
            alpha,
            heading,
            length,
            mu=settings["mu"],
            width=settings["tow_width"],
        )
        beyond = heading * (axial(path.points) - axial(end))
        crossed = np.flatnonzero(beyond >= 0)
        if not len(crossed):
            raise ValueError(
                f"waypoints CSV rows {rows[0]} to {rows[1]}: the geodesic aimed from "
                f"one to the next ends at the {path.failure or 'end of its length'}"
            )
        i = max(int(crossed[0]), 1)
        t = -beyond[i - 1] / (beyond[i] - beyond[i - 1])
        angle = body_angle(path.points, *axis)
        at = angle[i - 1] + t * (angle[i] - angle[i - 1])
        miss = radius * np.radians(angle[0] - at - drop)
        return miss, np.vstack([path.points[:i], end])

    a0 = float(
        np.clip(np.degrees(np.arctan2(np.radians(drop) * radius, abs(gap))), 0, 89.5)
    )
    m0, best = shoot(a0)
    a1 = a0 - 0.1 if a0 > 45 else a0 + 0.1
    for _ in range(MAX_SHOTS):
        if abs(m0) < SHOT_TOL:
            break
        m1, points = shoot(a1)
        if abs(m1) < abs(m0):
            best = points
        if m1 == m0:
            break
        a0, a1, m0 = a1, float(np.clip(a1 - m1 * (a1 - a0) / (m1 - m0), 0, 89.5)), m1
    return best


def _nodes(pieces):
    """The start curve: the pieces (from waypoint to waypoint) resampled at about
    NODE_SPACING along their length, joined; and the mask of the waypoints' nodes."""
    nodes, fixed = [pieces[0][:1]], [True]
    for piece in pieces:
        arc = _arc(piece)
        n = max(2, int(np.ceil(arc[-1] / NODE_SPACING)))
        at = np.linspace(0.0, arc[-1], n + 1)[1:]
        nodes.append(
            np.stack([np.interp(at, arc, piece[:, j]) for j in range(3)], axis=1)
        )
        nodes[-1][-1] = piece[-1]
        fixed += [False] * (n - 1) + [True]
    return np.concatenate(nodes), np.array(fixed)


def _turn(surface, trace, curvatures, nodes, face, settings, row):
    """The P4 turn (`turnaround.hold_turnaround`, |lambda| = mu to alpha = 90 deg,
    then to the mirrored course) from the last node (a turnaround waypoint, on
    `face`) of the curve `nodes` (k, 3), in the direction of its last edge, up to
    where it takes its course: its marched rows (`turnaround.Rows`)."""
    s = surface
    spine = surface_spine(s)
    point, normal = nodes[-1], s.face_normals[face]
    direction = nodes[-1] - nodes[-2]
    direction -= (direction @ normal) * normal
    direction /= np.linalg.norm(direction)
    tangent = spine_tangent(point[None], *spine)[0]
    heading = 1 if direction @ tangent >= 0 else -1
    steering = hold_turnaround(
        mirrored_course(s.face_normals, spine),
        s.face_normals,
        spine,
        curvatures,
        FLATNESS_TOL,
        settings["mu"],
        s.tow_count,
        settings["tow_width"],
    )
    turn, state = steering(point, face, direction, {}, 0.0, -heading)
    rows, ended = _pieces(
        trace,
        (point, face, direction),
        TURN_LENGTH,
        turn,
        lambda p: np.full(len(p), np.inf),
        lambda d: state.end is not None,
    )
    if state.end is None:
        raise ValueError(
            f"waypoints CSV row {row}: the turn of the turnaround waypoint does not "
            f"take its course (it ends at the {ended or f'{TURN_LENGTH:g} mm'})"
        )
    last = int(np.argmin(np.abs(_arc(rows.points) - state.end)))
    return Rows(*(r[: last + 1] for r in rows))


def _curve_rows(scene, nodes, normals):
    """The solved nodes (k, 3) with their unit normals as marched rows
    (`turnaround.Rows`): their faces, their directions (along the next edge, in the
    tangent plane) and their turning angles (the turns from the geodesic)."""
    theta, _ = turning_angles(nodes, normals)
    edges = np.diff(nodes, axis=0)
    directions = np.vstack([edges, edges[-1:]])
    directions -= np.sum(directions * normals, axis=1)[:, None] * normals
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    nearest = scene.compute_closest_points(nodes.astype(np.float32))
    faces = nearest["primitive_ids"].numpy().astype(np.int64)
    return Rows(nodes, faces, directions, np.concatenate([[0.0], theta, [0.0]]))


def _tow_path(surface, scene, rows, marks, extras, turns, settings, snap_distance):
    """The joined rows (`turnaround.Rows`: the solved curve and the turns) as a
    TowPath: smooth samples every SPACING (split at the waypoints, rows `marks`,
    at the auxiliary waypoints, rows `extras`, and at the turns' ends) with lambda, mu and the flags of the rows; the turns
    (row indices (start, end)) as its turnarounds. Returns it and the arc lengths
    (mm) of the waypoints along the rows."""
    s = surface
    marched = path_flags(
        s, path_curvatures(s), *rows, settings["mu"], settings["tow_width"]
    )
    arc = marched[0]
    turns = np.array(turns, dtype=np.int64).reshape(-1, 2)
    points, tangents, arc_length = smooth_path(
        rows.points,
        arc,
        SPACING,
        CURVE_SMOOTHING,
        CREASE,
        arc[[*marks, *extras, *turns[:, 1]]],
    )
    lam, friction, window, slips, bridges = _resample(arc_length, *marched)
    faces, normals, alpha = sample_frames(s, scene, points, tangents)
    k = len(points)
    ends = np.abs(arc_length[None] - arc[turns].reshape(-1, 1)).argmin(axis=1)
    ends = ends.reshape(-1, 2)
    index = np.arange(k)[:, None]
    inside = ((index >= ends[:, 0]) & (index <= ends[:, 1])).any(axis=1)
    path = TowPath(
        points=points,
        tangents=tangents,
        normals=normals,
        faces=faces,
        arc_length=arc_length,
        alpha=alpha,
        lam=lam,
        mu=friction,
        mu_window=window,
        slips=slips,
        bridges=bridges,
        snap_distance=float(snap_distance),
        failure=None,
        in_turnaround=inside,
        turnarounds=ends,
        shortfall=np.zeros(len(ends)),
        unfinished=np.zeros(len(ends), dtype=bool),
        in_extension=np.zeros(k, dtype=bool),
    )
    return path, arc[marks]
