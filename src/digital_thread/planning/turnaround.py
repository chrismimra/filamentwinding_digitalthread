"""Turnarounds (notebook 02, P4): a path that turns around before the non-wind area
or a surface edge.

Copy of the notebook cell `# Turnarounds` (kept identical by the reference test):
the non-wind boundary and a path's clearance from it, the semi-geodesic turn at the
friction limit (Koussios 2004; Fu et al. 2017, eq. 7) and the search for the latest
turnaround start. Package only: the boundary of a surface (`turnaround_boundary`),
the turnarounds put together for `engine.march` (`trace_with_turnarounds`) and the
connector between plies (P5: `trace_connector` towards its `ConnectorTarget`, as
`Connector`; CONNECTOR_UNTAKEN).
"""

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
from scipy.spatial import cKDTree

from digital_thread.planning.analysis import FLATNESS_TOL
from digital_thread.planning.engine import (
    hold_angle,
    normal_curvature,
    spine_tangent,
    stability_curvature,
)
from digital_thread.planning.surface import TOW_WIDTH

SEARCH_TOL = 0.5  # mm of arc length: the start search's bisection
PIECE = 25.0  # mm: a turnaround is traced in pieces of this length until it ends
DENSE = 0.5  # mm: the clearance is taken along the path at this spacing (at most)
BOUNDARY_STEP = 0.25  # mm: the boundary is sampled at this spacing for the clearance
NO_ROOM = "no room to turn around"  # why a path ends where no turnaround is workable


class Rows(NamedTuple):
    """The marched rows of a path (as `trace_path`): points (k, 3), faces (k,),
    directions (k, 3) and turns (k,)."""

    points: np.ndarray
    faces: np.ndarray
    directions: np.ndarray
    turns: np.ndarray


class Attempt(NamedTuple):
    """A turnaround traced from a start (`trace_turnaround`): its rows, why it ended
    early ("surface edge", "non-wind area" or None), the smallest clearance (mm) of
    it and its check, whether it took its return course and the arc lengths (mm)
    where its hold at alpha = 90 deg began and ended (P5 landing extension; None
    without one)."""

    rows: Rows
    ended: str | None
    closest: float
    finished: bool
    held: tuple | None = None


class Turnarounds(NamedTuple):
    """A path with turnarounds (`trace_turnarounds`): its rows, why it ended early
    (as `trace_path`, or NO_ROOM), per turnaround its start and end arc lengths
    (j, 2), its shortfall (j,) (mm below half_width, 0 if kept), whether the
    path's length ran out in it (j,) and the arc lengths where it held alpha = 90
    deg (j, 2) (the landing extension, P5; NaN without one)."""

    rows: Rows
    ended: str | None
    start_end_arcs: np.ndarray
    shortfall: np.ndarray
    unfinished: np.ndarray
    held_arcs: np.ndarray


class Extension(NamedTuple):
    """A landing extension (P5): the first turnaround that returns with the heading
    (+1 or -1) holds alpha = 90 deg for the length (mm)."""

    heading: int
    length: float


def contour_segments(vertices, faces, values, mask):
    """The zero line of `values` (n,) given per vertex, linear on each face, on the
    faces with `mask` (m,): per face that it crosses, the segment between the two
    points of its edges where the value changes sign, by linear interpolation along
    the edge (marching triangles). Returns (k, 2, 3)."""
    f = faces[mask]
    v = values[f]
    negative = v < 0
    crossed = negative.any(axis=1) & ~negative.all(axis=1)
    f, v, negative = f[crossed], v[crossed], negative[crossed]
    on, ends = [], []
    for i in range(3):
        j = (i + 1) % 3
        changes = negative[:, i] != negative[:, j]
        t = np.where(changes, v[:, i] / np.where(changes, v[:, i] - v[:, j], 1.0), 0)
        a, b = vertices[f[:, i]], vertices[f[:, j]]
        on.append(changes)
        ends.append(a + t[:, None] * (b - a))
    on, ends = np.stack(on, axis=1), np.stack(ends, axis=1)
    first_two = np.argsort(~on, axis=1, kind="stable")[:, :2]  # two edges change
    return np.take_along_axis(ends, first_two[:, :, None], axis=1)


def nonwind_boundary(vertices, faces, axis_point, axis_dir, r_nonwind, nonwind_range):
    """The boundary line of the non-wind area (P1: within r_nonwind of the axis and
    outside the axial range, if any) on the facets, as segments (k, 2, 3): the zero
    line (`contour_segments`) of rho - r_nonwind (rho the distance from the axis) on
    the faces outside the range, and of the axial distance into the range on the
    faces within the radius (by their centroids). Unlike the non-wind faces (P1, by
    their centroids) it follows the circle, not the facets. None: no segments."""
    if r_nonwind is None:
        return np.zeros((0, 2, 3))
    d = vertices - axis_point
    axial = d @ axis_dir
    rho = np.linalg.norm(d - np.outer(axial, axis_dir), axis=1)
    if nonwind_range is None:
        everywhere = np.ones(len(faces), dtype=bool)
        return contour_segments(vertices, faces, rho - r_nonwind, everywhere)
    y0, y1 = nonwind_range
    centroid = vertices[faces].mean(axis=1) - axis_point
    c_axial = centroid @ axis_dir
    c_rho = np.linalg.norm(centroid - np.outer(c_axial, axis_dir), axis=1)
    outside = (c_axial < y0) | (c_axial > y1)
    into = np.minimum(axial - y0, y1 - axial)
    return np.concatenate(
        [
            contour_segments(vertices, faces, rho - r_nonwind, outside),
            contour_segments(vertices, faces, into, c_rho < r_nonwind),
        ]
    )


def boundary_clearance(segments, step=BOUNDARY_STEP):
    """The clearance: a function giving the distance (j,) (mm) from points (j, 3) to
    the nearest of the segments (k, 2, 3), from points along the segments at most
    `step` apart (k-d tree; too large by at most step^2 / (8 d) at a distance d);
    infinite without segments."""
    if not len(segments):
        return lambda points: np.full(len(points), np.inf)
    a, b = segments[:, 0], segments[:, 1]
    n = np.ceil(np.linalg.norm(b - a, axis=1) / step).astype(int) + 1
    owner = np.repeat(np.arange(len(segments)), n)
    t = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)) / (n[owner] - 1)
    tree = cKDTree(a[owner] + t[:, None] * (b - a)[owner])
    return lambda points: tree.query(np.asarray(points).reshape(-1, 3))[0]


def densify(points, step=DENSE):
    """Points (j, 3) along the polyline `points` (k, 3) at most `step` (mm) apart,
    its own points included, and their arc lengths (j,)."""
    steps = np.diff(points, axis=0)
    lengths = np.linalg.norm(steps, axis=1)
    n = np.maximum(np.ceil(lengths / step).astype(int), 1)
    owner = np.repeat(np.arange(len(steps)), n)
    t = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)) / n[owner]
    arc = np.concatenate([[0.0], np.cumsum(lengths)])
    dense = np.concatenate([points[owner] + t[:, None] * steps[owner], points[-1:]])
    return dense, np.append(arc[owner] + t * lengths[owner], arc[-1])


def course(direction, tangent, normal):
    """Course (rad, in (-pi, pi]) of a direction in a facet with unit normal: its
    angle from the spine tangent (projected onto the facet), counter-clockwise about
    the normal. pi/2 runs round the mandrel with the body angle decreasing; |alpha|
    is the course or pi minus it (heading +1 or -1, `path_direction`)."""
    t = tangent - (tangent @ normal) * normal
    return np.arctan2(normal @ np.cross(t, direction), t @ direction)


@dataclass
class Turning:
    """The state of a turnaround's steering (`hold_turnaround`): the arc length
    reached, per face the arc length where the path last left it (continued), the
    heading of the return leg, the arc length where it took its course (None until
    then), its turning direction (sign), its face and whether it entered that face
    again (more than a tow width after leaving it); with a landing extension, the
    arc lengths where its hold at alpha = 90 deg begins and ends (None until
    then)."""

    arc: float
    left: dict
    heading: int
    end: float | None = None
    sign: float | None = None
    face: int | None = None
    again: bool = False
    hold_from: float | None = None
    hold_to: float | None = None


def hold_turnaround(
    target, normals, spine, curvatures, tol, mu, tow_count, width, hold=None
):
    """Factory of the steering of `trace_path` in a turnaround (semi-geodesic,
    Koussios 2004): from the start (point, face, direction, `left`, `arc`, heading
    of the return leg) the path turns by kappa_g = mu |kappa_n| (|lambda| = mu, Fu
    et al. 2017, eq. 7, with kappa_n of the step as in `hold_slippage`), towards
    the course target(point, face, direction, heading) (rad, `course`), which it
    takes exactly (or which the geodesic passes by itself); from there it runs as
    the geodesic. It keeps the turning direction of its start, and does not turn
    where it bridges. mu is (mandrel-tow, tow-tow) as in `hold_angle`: tow-tow on a
    face with tows or entered again more than `width` (mm) after leaving it; `left`
    maps the faces of the path before to the arc length where it last left them
    and `arc` is the arc length at the start (both continued). The factory returns
    the steering and its state (`Turning`).
    With an `extension` (mm, the landing extension of P5) at the start, the path
    turns exactly to alpha = 90 deg, holds it for that length with the steering
    hold(point, face, direction, left, arc, heading) (`angle_legs` at 90 deg:
    friction-limited, as in P3) and then turns on to its course; the step where
    the hold ends turns by its part after the hold (so that the path changes
    continuously with the extension)."""

    def start(point, face, direction, left, arc, heading, extension=0.0):
        aim = target(point, face, direction, heading)
        state = Turning(arc, left, heading)
        held = None

        def turn(point, face, direction, step, previous):
            nonlocal held
            state.arc += step
            if face != state.face:
                left[state.face] = state.arc
                state.face = face
                state.again = state.arc - left.get(face, np.inf) > width
            if state.end is not None:
                return 0.0
            if held is not None:  # holding alpha = 90 deg
                over = state.arc - state.hold_to
                if over < 0:
                    return held(point, face, direction, step, previous)
                held, step = None, over
            t = spine_tangent(point[None], *spine)[0]
            now = course(direction, t, normals[face])
            rest = (aim - now + np.pi) % (2 * np.pi) - np.pi
            if state.sign is None:
                # The sign that raises alpha: the body angle only decreases, so the
                # course lies in (0, pi), and the return course (heading reversed)
                # on the other side of pi/2; the shorter way to it passes pi/2.
                state.sign = np.sign(rest)
            kappa_n = normal_curvature(
                previous[1], *(c[previous[0]] for c in curvatures)
            )
            friction = mu[1] if tow_count[face] > 0 or state.again else mu[0]
            limit = -friction * np.nan_to_num(stability_curvature(kappa_n, tol)) * step
            if state.sign * rest <= limit:  # taken (or passed by the geodesic)
                state.end = state.arc
                return float(rest) if state.sign * rest > 0 else 0.0
            up = (np.pi / 2 - now + np.pi) % (2 * np.pi) - np.pi  # to 90 deg
            if extension > 0 and state.hold_from is None and state.sign * up <= limit:
                state.hold_from, state.hold_to = state.arc, state.arc + extension
                held = hold(point, face, direction, left, state.arc, heading)
                return float(up)
            return float(state.sign * limit)

        return turn, state

    return start


def mirrored_course(normals, spine):
    """The return course of a geodesic path: the course at the turnaround start,
    mirrored (pi minus it: the same alpha, heading reversed; P4 Specs)."""

    def target(point, face, direction, heading):
        tangent = spine_tangent(point[None], *spine)[0]
        return np.pi - course(direction, tangent, normals[face])

    return target


def set_course(alpha):
    """The return course of an angle-priority path: the set alpha (deg) at the
    heading of the return leg (P4 Specs), the course of `path_direction`: alpha
    for heading +1, pi minus alpha for -1."""
    a = np.radians(alpha)

    def target(point, face, direction, heading):
        return np.arctan2(np.sin(a), heading * np.cos(a))

    return target


def angle_legs(alpha, mesh, spine, curvatures, tol, mu, tow_count, width):
    """Factory of the steering of the legs of an angle-priority path (P4): from a
    leg's start (point, face, direction, `left`, `arc` as in `hold_turnaround`,
    the leg's heading) `hold_angle` at the set alpha (deg) and that heading, the
    path's history continued."""

    def start(point, face, direction, left, arc, heading):
        args = (alpha, heading, mesh, spine, curvatures, tol, mu, tow_count, width)
        return hold_angle(*args, dict(left), arc)

    return start


def _rows(parts):
    """The marched rows (`Rows`) of consecutive parts, each part's first row (its
    start, the previous part's last) left out."""
    return Rows(*(np.concatenate([c[0], *(r[1:] for r in c[1:])]) for c in zip(*parts)))


def _arc(points):
    return np.concatenate(
        [[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    )


def _up_to(rows, s):
    """The rows up to arc length s (mm) along them, ending at the point there."""
    arc = _arc(rows.points)
    i = min(int(np.searchsorted(arc, s, side="right")) - 1, len(arc) - 2)
    cut = [r[: i + 1] for r in rows]
    if s - arc[i] > 1e-9:  # the point lies after point i
        point = rows.points[i] + (s - arc[i]) * rows.directions[i]
        extra = point[None], rows.faces[i : i + 1], rows.directions[i : i + 1], [0.0]
        cut = [np.concatenate([c, e]) for c, e in zip(cut, extra)]
    return Rows(*cut)


def _end(rows):
    """The last point, face and direction of the rows: where the next part starts."""
    return rows.points[-1], rows.faces[-1], rows.directions[-1]


def _pieces(trace, start, length, turn, clearance, stop):
    """A path traced (as `trace_path`) from start (point, face, direction) with the
    steering turn, in pieces of PIECE (mm) until stop(clearance along the piece)
    holds, it ends early or it runs `length` (mm). Returns its rows and why it ended
    early."""
    parts, done = [], 0.0
    while True:
        *rows, ended = trace(*start, min(PIECE, length - done), turn)
        parts.append(Rows(*rows))
        done += _arc(rows[0])[-1]
        if ended or stop(clearance(densify(rows[0])[0])) or done >= length - 1e-9:
            return _rows(parts), ended
        start = _end(parts[-1])


def trace_turnaround(
    trace, turn, state, clearance, start, length, legs=None, axis=None
):
    """A turnaround traced (trace(point, face, direction, length, turn), as
    `trace_path`) from start (point, face, direction) with the steering (turn,
    state) of `hold_turnaround`, until it takes its course, ends early, runs
    `length` (mm) or comes closer than DENSE (mm) to the boundary (then it is not
    workable, `latest_start`). As a check, the leg after it (the geodesic, or the
    steering legs(point, face, direction, left, arc, heading), `angle_legs`) is
    traced on until it is as far from the boundary as the turnaround's start or,
    with the `axis` (point, unit direction), back at the start's cross-section
    (the plane perpendicular to the axis through it, in the return heading) (or
    the length ends, or it comes that close): a turnaround that takes its course
    but leaves the path running on into the area does not keep the distance. The
    cross-section limits the check to the near end: from a start nearer the other
    end, the check leg would run on until it is that far from the other end.
    Returns the `Attempt`: the turnaround's rows up to where it took its course,
    why it ended early, the smallest clearance (mm, along the points at most DENSE
    apart) of it and the check, and whether it took its course."""
    arc0, away = state.arc, clearance(start[0][None])[0]

    def turning_stops(d):
        return d.min() < DENSE or state.end is not None

    rows, ended = _pieces(trace, start, length, turn, clearance, turning_stops)
    if state.end is not None:
        last = int(np.argmin(np.abs(_arc(rows.points) - (state.end - arc0))))
        if last < len(rows.points) - 1:
            rows, ended = Rows(*(r[: last + 1] for r in rows)), None
    closest = clearance(densify(rows.points)[0]).min()
    rest = length - _arc(rows.points)[-1]
    if ended is None and closest >= DENSE and rest > 1e-9:

        def check_stops(d):
            return d.min() < DENSE or d.max() >= away

        steer = None
        if legs is not None:
            arc = arc0 + _arc(rows.points)[-1]
            steer = legs(*_end(rows), state.left, arc, state.heading)
        near = clearance
        if axis is not None:  # beyond the start's cross-section: as far as it

            def near(points):
                behind = state.heading * ((points - start[0]) @ axis[1]) < 0
                return np.where(behind, clearance(points), np.inf)

        check = _pieces(trace, _end(rows), rest, steer, near, check_stops)[0]
        d = near(densify(check.points)[0])
        back = np.flatnonzero(d >= away)
        closest = min(closest, d[: back[0] + 1].min() if back.size else d.min())
    held = None if state.hold_from is None else (state.hold_from, state.hold_to)
    return Attempt(rows, ended, closest, state.end is not None, held)


def latest_start(attempt, hit, half_width, tol=SEARCH_TOL):
    """The latest start s (mm of arc length) in [0, hit) whose turnaround keeps the
    centre line half_width from the boundary (attempt(s) -> `Attempt`, as
    `trace_turnaround`): searched backwards from the hit in steps doubling from tol
    (where a step would pass the leg's start, at 0, halfway between the last start
    tried and 0 instead, and so on; 0 once that is below tol), then refined by
    bisection to tol. If none does, the latest workable start,
    searched alike: its turnaround takes its course without ending early, and its
    centre line stays at least DENSE off the boundary (closer, it may cross it
    between the points where the clearance is taken). Returns s and its attempt,
    or None if no start is workable."""
    tried = {}

    def run(s):
        if s not in tried:
            tried[s] = attempt(s)
        return tried[s]

    def keeps(s):
        a = run(s)
        return a.ended is None and a.finished and a.closest >= half_width

    def workable(s):
        a = run(s)
        return a.ended is None and a.finished and a.closest >= DENSE

    for ok in (keeps, workable):
        step, hi, lo = tol, hit, None
        while lo is None:
            s = hit - step
            if s <= 0.0:  # never past the leg's start, which may not be workable
                s = hi / 2 if hi / 2 >= tol else 0.0
            if ok(s):
                lo = s
            elif s == 0.0:
                break
            else:
                hi, step = s, 2 * step
        if lo is None:
            continue
        while hi - lo > tol:
            mid = (lo + hi) / 2
            if ok(mid):
                lo = mid
            else:
                hi = mid
        return lo, tried[lo]
    return None


def reversal(points, axis, heading, width):
    """Where a leg (points (k, 3)) reverses on its own: the index of its furthest
    point along the axis (point, unit direction) in its heading, if its axial
    progress falls back from there by more than `width` (mm) and that point lies
    more than `width` along the leg (else None); and the index where it has
    fallen back that far."""
    progress = heading * ((points - axis[0]) @ axis[1])
    back = np.flatnonzero(np.maximum.accumulate(progress) - progress > width)
    if not back.size:
        return None
    furthest = int(np.argmax(progress[: back[0]]))
    if _arc(points[: furthest + 1])[-1] <= width:
        return None
    return furthest, int(back[0])


def last_left(faces, arc_length, left=None):
    """Per face of a marched path (faces (k,), arc lengths (k,)), the arc length
    where the path last left it, added to `left` (a dict, copied)."""
    left = dict(left or {})
    for i in np.flatnonzero(faces[1:] != faces[:-1]) + 1:
        left[faces[i - 1]] = arc_length[i]
    return left


@dataclass
class Progress:
    """A path with turnarounds as far as it is traced (`trace_turnarounds`): the
    next leg's start (point, face, direction) and heading, the arc length done (mm),
    per face the arc length where the path last left it, the rows of its parts, per
    turnaround its start and end arc lengths, shortfall and whether it is
    unfinished, why the path ended early and whether it is over; the landing
    extension still to be made (return heading, mm; None) and per turnaround the
    arc lengths of its hold at 90 deg (NaN without one)."""

    start: tuple
    heading: int
    extension: Extension | None = None
    done: float = 0.0
    left: dict = field(default_factory=dict)
    parts: list = field(default_factory=list)
    start_end_arcs: list = field(default_factory=list)
    shortfall: list = field(default_factory=list)
    unfinished: list = field(default_factory=list)
    held: list = field(default_factory=list)
    ended: str | None = None
    over: bool = False


def trace_leg(path, trace, turnaround, clearance, half_width, length, legs, axis):
    """The next leg of a path with turnarounds (`Progress`, continued; the other
    arguments as `trace_turnarounds`), traced to the end of the length: kept up to
    its furthest point if it reverses on its own before it comes too close to the
    boundary, or as it is if it stays clear; else kept up to the start of its
    turnaround (`latest_start`; each attempt traced as if the path went on, up to
    `length` in all) and the turnaround added, cut where the path's length ends
    (then unfinished); or, without a workable start, kept up to its last point
    that keeps the distance, where the path ends (NO_ROOM). A turnaround that
    returns with the heading of the path's landing extension, the first, holds
    90 deg for its length (`hold_turnaround`): its start is searched without the
    extension, and the turnaround from there is extended if that is workable (else
    it is laid without), so that the start does not move with the extension's
    length and the landing changes smoothly with it."""
    done, left, heading = path.done, path.left, path.heading
    extension = 0.0
    if path.extension is not None and path.extension.heading == -heading:
        extension = path.extension.length
    steer = None if legs is None else legs(*path.start, left, done, heading)
    *rows, ended = trace(*path.start, length - done, steer)
    leg = Rows(*rows)
    arc = _arc(leg.points)
    dense, at = densify(leg.points)
    near = clearance(dense) < half_width
    away = np.argmax(~near) if not near.all() else len(near)
    hits = np.flatnonzero(near[away:])
    hit = at[away + hits[0]] if hits.size else np.inf
    kept = np.flatnonzero(~near[: away + hits[0] if hits.size else len(near)])
    clear = at[kept[-1]] if kept.size else 0.0  # the last point that keeps it
    back = None if axis is None else reversal(leg.points, axis, heading, 2 * half_width)
    if back is not None and arc[back[1]] < hit:
        i = back[0]  # reverses on its own before it comes too close
        path.parts.append(Rows(*(r[: i + 1] for r in leg)))
        path.left = last_left(leg.faces[: i + 1], done + arc[: i + 1], left)
        path.done, path.heading = done + arc[i], -heading
        path.start = leg.points[i], leg.faces[i], leg.directions[i]
        return
    if not hits.size and ended is None:
        path.parts.append(leg)
        path.over = True
        return

    def attempt(s, extension=0.0):
        before = _up_to(leg, s)
        history = last_left(before.faces, done + _arc(before.points), left)
        turn, state = turnaround(*_end(before), history, done + s, -heading, extension)
        start = _end(before)
        return trace_turnaround(
            trace, turn, state, clearance, start, length, legs, axis
        )

    found = latest_start(attempt, min(hit, arc[-1]), half_width)
    if found is None:  # no room to turn around: the path ends before it
        path.parts.append(_up_to(leg, clear))
        path.ended, path.over = NO_ROOM, True
        return
    s, turned = found
    if extension > 0:  # from the start found without it, if workable with it
        path.extension = None
        extended = attempt(s, extension)
        if extended.ended is None and extended.finished and extended.closest >= DENSE:
            turned = extended
    rows, rest = turned.rows, length - done - s
    unfinished = _arc(rows.points)[-1] > rest + 1e-9
    if unfinished:  # the path's length ends in it
        rows = _up_to(rows, rest)
    size = _arc(rows.points)[-1]
    before = _up_to(leg, s)
    path.parts += [before, rows]
    path.start_end_arcs.append((done + s, done + s + size))
    path.shortfall.append(max(half_width - turned.closest, 0.0))
    path.unfinished.append(unfinished)
    held = (np.nan, np.nan)
    if turned.held is not None:
        held = tuple(min(a, done + s + size) for a in turned.held)
    path.held.append(held)
    faces = np.concatenate([before.faces, rows.faces])
    arcs = done + np.concatenate([_arc(before.points), s + _arc(rows.points)])
    path.left = last_left(faces, arcs, left)
    path.done, path.heading = done + s + size, -heading
    path.start = _end(rows)


def trace_turnarounds(
    trace,
    turnaround,
    clearance,
    half_width,
    start,
    length,
    heading=1,
    legs=None,
    axis=None,
    extension=None,
):
    """A path of `length` (mm) from start (point, face, direction) that turns
    around before the non-wind area and the surface edges (P4 Specs), leg by leg
    (`trace_leg`). Each leg is traced (trace(point, face, direction, length, turn),
    as `trace_path`) as the geodesic, or with the steering legs(point, face,
    direction, left, arc, heading) (`angle_legs`; `left` and `arc` as in
    `hold_turnaround`; the heading of the first leg is `heading`, reversed by each
    turnaround and, with the `axis` (point, unit direction), where a leg reverses
    on its own (`reversal`, by more than half_width twice): that leg ends at its
    furthest point and the next one starts there; the axis also limits the
    turnarounds' checks, `trace_turnaround`);
    where its centre line comes closer than half_width (mm) to the boundary
    (clearance(points) -> mm, `boundary_clearance`; not on the stretch from its
    start that is already that close) or it ends early, a turnaround (the factory
    `hold_turnaround`) starts at the latest point before that keeps the distance,
    or else at the latest workable one (`latest_start`), and the next leg starts
    where it took its return course; one that the length ends in is unfinished.
    A leg that stays clear (also one that reverses on its own) is kept as it is.
    Without a workable start the path ends at the leg's last point that keeps the
    distance, as NO_ROOM. With an `Extension` (return heading, mm), the first
    turnaround that returns with that heading holds alpha = 90 deg for that
    length (the landing extension of P5, `hold_turnaround`). Returns the
    `Turnarounds`."""
    path = Progress(start, heading, extension)
    while length - path.done > 1e-6 and not path.over:
        trace_leg(path, trace, turnaround, clearance, half_width, length, legs, axis)
    return Turnarounds(
        _rows(path.parts),
        path.ended,
        np.array(path.start_end_arcs).reshape(-1, 2),
        np.array(path.shortfall),
        np.array(path.unfinished, dtype=bool),
        np.array(path.held, dtype=float).reshape(-1, 2),
    )


# Package only ---------------------------------------------------------------------


class Boundary(NamedTuple):
    """The boundary that a path with turnarounds keeps its distance from (P4), as
    segments (k, 2, 3): the non-wind boundary (`nonwind_boundary`) and the surface
    edges."""

    nonwind: np.ndarray
    edges: np.ndarray

    @property
    def segments(self):
        """All of it, as segments (k, 2, 3)."""
        return np.concatenate([self.nonwind, self.edges])


def turnaround_boundary(surface):
    """The `Boundary` of a surface: its non-wind boundary (by its non-wind radius
    and axial range) and its surface edges."""
    s = surface
    nonwind = nonwind_boundary(
        s.vertices,
        s.faces,
        s.axis_point,
        s.axis_dir,
        s.settings["r_nonwind"],
        s.settings["nonwind_range"],
    )
    return Boundary(nonwind, s.vertices[s.surface_edges].reshape(-1, 2, 3))


def trace_with_turnarounds(
    surface,
    trace,
    spine,
    curvatures,
    mu,
    start,
    length,
    heading,
    alpha,
    width=TOW_WIDTH,
    extension=None,
):
    """The marched path with turnarounds (`trace_turnarounds`) for `engine.march`:
    the surface's `Boundary` as the boundary, half the tow width `width` (mm) as the
    distance (and `width` for the friction, `hold_turnaround`);
    geodesic legs and the mirrored course as the return course, or, with angle
    priority at alpha (deg; None: geodesic), legs at alpha and the set alpha with
    the heading reversed as the return course (`heading` that of the first leg).
    `extension` (`Extension`): the landing extension of P5, held at 90 deg
    with angle priority (`angle_legs`)."""
    s = surface
    friction = FLATNESS_TOL, mu, s.tow_count, width
    mesh = s.vertices, s.faces, s.vertex_normals, s.face_normals
    target, legs = mirrored_course(s.face_normals, spine), None
    if alpha is not None:
        target = set_course(alpha)
        legs = angle_legs(alpha, mesh, spine, curvatures, *friction)
    hold = angle_legs(90.0, mesh, spine, curvatures, *friction)
    steering = hold_turnaround(
        target, s.face_normals, spine, curvatures, *friction, hold
    )
    clearance = boundary_clearance(turnaround_boundary(s).segments)
    axis = s.axis_point, s.axis_dir
    return trace_turnarounds(
        trace,
        steering,
        clearance,
        width / 2,
        start,
        length,
        heading,
        legs,
        axis,
        extension,
    )


CONNECTOR_UNTAKEN = "the connector does not take its course"


class ConnectorTarget(NamedTuple):
    """Where a connector between plies goes (P5): a lead-in of `lead` (mm) on its
    course, then the turn to the course of alpha (deg) and heading (+1 or -1)."""

    alpha: float
    heading: int
    lead: float = 0.0


class Connector(NamedTuple):
    """A connector between plies (`trace_connector`): its rows, why it ended early
    (as `trace_path`, or CONNECTOR_UNTAKEN) and the arc length (mm) where its turn
    starts (after its lead-in)."""

    rows: Rows
    ended: str | None
    turn_from: float


def trace_connector(
    surface,
    trace,
    spine,
    curvatures,
    mu,
    start,
    length,
    heading,
    alpha,
    target,
    width=TOW_WIDTH,
):
    """The marched connector between two plies (P5 Specs, Connector) for
    `engine.march`: from start (point, face, direction) the target's lead-in
    (`ConnectorTarget`) on the course it starts with (the geodesic, or with angle
    priority at alpha (deg; None: geodesic) held at alpha and `heading`,
    `angle_legs`), then the P4 turn at |lambda| = mu (`hold_turnaround`, with
    `width` for the friction) to the target's course (`set_course`), where it
    ends; traced (as
    `trace_path`) in pieces of PIECE up to `length` (mm) in all. Returns the
    `Connector`."""
    s = surface
    friction = FLATNESS_TOL, mu, s.tow_count, width
    mesh = s.vertices, s.faces, s.vertex_normals, s.face_normals
    parts, left, done, lead = [], {}, 0.0, target.lead
    if lead > 0:
        steer = None
        if alpha is not None:
            legs = angle_legs(alpha, mesh, spine, curvatures, *friction)
            steer = legs(*start, {}, 0.0, heading)
        *rows, ended = trace(*start, min(lead, length), steer)
        parts.append(Rows(*rows))
        done = _arc(parts[0].points)[-1]
        if ended is not None or done >= length - 1e-9:
            return Connector(parts[0], ended or CONNECTOR_UNTAKEN, done)
        left = last_left(parts[0].faces, _arc(parts[0].points))
        start = _end(parts[0])
    steering = hold_turnaround(
        set_course(target.alpha), s.face_normals, spine, curvatures, *friction
    )
    turn, state = steering(*start, left, done, target.heading)
    rows, ended = _pieces(
        trace,
        start,
        length - done,
        turn,
        lambda points: np.zeros(len(points)),
        lambda _: state.end is not None,
    )
    if state.end is not None:
        last = int(np.argmin(np.abs(_arc(rows.points) - (state.end - done))))
        rows, ended = Rows(*(r[: last + 1] for r in rows)), None
    elif ended is None:
        ended = CONNECTOR_UNTAKEN
    return Connector(_rows([*parts, rows]), ended, done)
