"""Path engine (notebook 02, P3): a path marched across the winding surface.

Copy of the notebook cell `# Path engine` (kept identical by the reference test): the
march across the facets along the straightest geodesic (Polthier & Schmies 1998) or
steered away from it to hold a winding angle or a slippage tendency, the winding angle
and the slippage tendency (Fu et al. 2017). Package only: `march` with its input checks
and the snapping of the start point, the friction, the slip flag, the turnarounds
(module `turnaround`) put together with the march, `TowPath` with its summary, its
first samples (`TowPath.first`, `TowPath.up_to`) and paths joined into one
(`TowPath.join`, P5), and the helpers the turnarounds and the waypoint mode share:
`surface_spine`, `path_curvatures`, `path_flags` and `sample_frames`; the progress
and cancel check of the planners (`checkpoint`, `Cancelled`, P8b).
"""

from dataclasses import dataclass, fields
from functools import partial
from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np
from scipy.interpolate import splev, splprep

from digital_thread.geometry import closest_points, mesh_scene
from digital_thread.planning.analysis import (
    EDGE_MARGIN,
    FLATNESS_TOL,
    nearest_interior,
    wrap,
)
from digital_thread.planning.curvature import mesh_edges
from digital_thread.planning.surface import TOW_WIDTH, Surface

if TYPE_CHECKING:
    from digital_thread.planning.waypoints import Waypoints

VERTEX_TOL = 1e-6  # mm: a path this close to a vertex runs through it
SLIP_MARGIN = 1.02  # slip: |lambda| > SLIP_MARGIN mu_window (P3 Specs, Flags)
SPACING = 2.0  # mm between the samples of the smooth path
SMOOTHING = 0.015  # mm: rms distance of the smooth path from the marched one
CREASE = 30.0  # degrees: a sharper turn of the marched path is an edge of the CAD
MAX_SNAP = 5.0  # mm: a start point further off the winding surface is refused


def neighbour_faces(faces):
    """The face (m, 3) across each edge of each face, -1 at an open edge; edge i of a
    face runs from corner i to corner i + 1."""
    _, edge, counts = mesh_edges(faces)
    corner = np.argsort(edge, axis=None, kind="stable")  # the corners, edge by edge
    first = (np.cumsum(counts) - counts)[counts == 2]
    a, b = corner[first], corner[first + 1]
    across = np.full(faces.size, -1)
    across[a], across[b] = b // 3, a // 3
    return across.reshape(-1, 3)


def spine_tangent(points, axis_point, axis_dir, stations, tangents):
    """Unit spine tangent (k, 3) at each point: the tangents of the spine stations
    interpolated at the point's axial coordinate (the end stations' beyond them)."""
    axial = (points - axis_point) @ axis_dir
    t = np.stack([np.interp(axial, stations, tangents[:, k]) for k in range(3)], axis=1)
    return t / np.linalg.norm(t, axis=1, keepdims=True)


def path_direction(tangent, normal, alpha, heading):
    """Unit direction in the tangent plane with unit normal n at the winding angle
    |alpha| (deg) to the spine tangent, heading +1 towards +axis, -1 towards -axis:
    d = heading cos(alpha) t + sin(alpha) n x t, with t the spine tangent projected
    onto the plane (Man et al. 2025, Fig. 8). n x t points to decreasing body angle,
    the mandrel's only direction of rotation. None where the plane is perpendicular
    to the spine, which has no winding angle."""
    t = tangent - (tangent @ normal) * normal
    size = np.linalg.norm(t)
    if size < 1e-9:
        return None
    a = np.radians(alpha)
    return (heading * np.cos(a) * t + np.sin(a) * np.cross(normal, t)) / size


def interpolated_normal(vertices, faces, vertex_normals, points, face_ids):
    """Unit surface normal (k, 3) at points (k, 3) on the faces `face_ids` (k,): the
    vertex normals (Fu et al. 2017, eq. 14) interpolated barycentrically, the
    smooth mandrel's normal rather than the facet's."""
    v0, v1, v2 = (vertices[faces[face_ids, i]] for i in range(3))
    e1, e2, w = v1 - v0, v2 - v0, points - v0
    d11, d12, d22 = (np.sum(a * b, axis=1) for a, b in ((e1, e1), (e1, e2), (e2, e2)))
    w1, w2 = np.sum(w * e1, axis=1), np.sum(w * e2, axis=1)
    det = d11 * d22 - d12 * d12
    b1, b2 = (d22 * w1 - d12 * w2) / det, (d11 * w2 - d12 * w1) / det
    n = vertex_normals[faces[face_ids]]  # (k, 3 corners, 3)
    n = (1 - b1 - b2)[:, None] * n[:, 0] + b1[:, None] * n[:, 1] + b2[:, None] * n[:, 2]
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def aimed_direction(point, face, mesh, spine, alpha, heading):
    """Unit direction in the facet `face` at `point` that holds the winding angle:
    `path_direction` in the tangent plane of the normal interpolated at the point
    (`interpolated_normal`), projected onto the facet along that normal, so that its
    winding angle about the interpolated normal stays alpha. `mesh` is (vertices,
    faces, vertex normals, face normals), `spine` as in `spine_tangent`. None where
    there is no winding angle."""
    vertices, faces, vertex_normals, face_normals = mesh
    normal = interpolated_normal(vertices, faces, vertex_normals, point[None], [face])
    tangent = spine_tangent(point[None], *spine)[0]
    d = path_direction(tangent, normal[0], alpha, heading)
    if d is None:
        return None
    facet = face_normals[face]
    d = d - (d @ facet) / (normal[0] @ facet) * normal[0]
    return d / np.linalg.norm(d)


def winding_angle(directions, tangents, normals):
    """Winding angle alpha (k,) in (-90, 90] (deg) of path directions in facets with
    outward normals n: from the spine tangent t projected onto the facet,
    counter-clockwise about n; tan(alpha) = n . (t x d) / (t . d) (the angle of Man
    et al. 2025, Fig. 8, signed as in P2)."""
    across = np.sum(normals * np.cross(tangents, directions), axis=1)
    return wrap(np.degrees(np.arctan2(across, np.sum(tangents * directions, axis=1))))


def normal_curvature(directions, k1, k2, d1):
    """Normal curvature (1/mm, concave positive) of unit directions by Euler's formula
    k_n = k1 cos^2 theta + k2 sin^2 theta, theta from the first principal direction."""
    cos2 = np.sum(directions * d1, axis=-1) ** 2
    return k1 * cos2 + k2 * (1 - cos2)


def stability_curvature(kappa_n, tol):
    """The normal curvature that the slippage tendency refers to: kappa_n, but -tol
    where the surface is almost flat (-tol < kappa_n <= tol; this notebook's rule, P3
    Specs), NaN where the path bridges (kappa_n > tol; Fu et al. 2017, eq. 9)."""
    return np.where(kappa_n > tol, np.nan, np.minimum(kappa_n, -tol))


def window_average(amounts, arc_length, width):
    """Per path length, the average (k,) over the width (mm) around each point, within
    the path, of a quantity accumulated along the path: amounts (k,), each spread
    evenly over the segment before its point."""
    total = np.cumsum(amounts)
    lo = np.maximum(arc_length - width / 2, 0.0)
    hi = np.minimum(arc_length + width / 2, arc_length[-1])
    gained = np.interp(hi, arc_length, total) - np.interp(lo, arc_length, total)
    return gained / np.maximum(hi - lo, 1e-12)


def slippage_tendency(turns, kappa_n, arc_length, width, tol):
    """lambda = kappa_g / kappa_n (Fu et al. 2017, eq. 7) per point (k,), both averaged
    over the width (mm) around the point. kappa_g is the angle turned from the
    parallel-transported tangent per path length (do Carmo 1976, Sec. 4-4), here from
    the straightest geodesic on the unfolded facets (Polthier & Schmies 1998): the
    turns (rad), each over the segment before its point. kappa_n (k,) is that of each
    point's direction, which holds over the segment after it; as
    `stability_curvature`, with 0 over bridging segments. NaN where the path bridges.
    With turns of at most mu |kappa_n| per segment, |lambda| <= mu."""
    steps = np.diff(arc_length, prepend=0.0)
    over = np.nan_to_num(stability_curvature(kappa_n, tol))  # per segment after
    kappa_g = window_average(turns, arc_length, width)
    kappa_n_mean = window_average(np.append(0.0, over[:-1]) * steps, arc_length, width)
    with np.errstate(invalid="ignore", divide="ignore"):
        lam = kappa_g / np.where(kappa_n_mean < 0, kappa_n_mean, np.nan)
    return np.where(kappa_n > tol, np.nan, lam) + 0.0  # no -0


def friction_window(mu, kappa_n, arc_length, width, tol):
    """mu (k,) of the marched points averaged over the width (mm) around each point,
    within the path, as lambda is (`slippage_tendency`): each point's mu (that of
    the face the path continues on, with which the steering turns there) over the
    segment before it, where its turn is counted, weighted by kappa_n (k,) of the
    point before (as `stability_curvature`; 0 over bridging segments). So a path
    that turns by mu |kappa_n| over each segment has |lambda| equal to it. The slip
    flag compares lambda with it (P3 Specs). The plain average where the window
    only bridges; mu itself on a path of no length."""
    mu = np.asarray(mu, dtype=float)
    if arc_length[-1] <= 0:
        return mu
    steps = np.diff(arc_length, prepend=0.0)
    over = np.append(0.0, np.nan_to_num(stability_curvature(kappa_n, tol))[:-1])
    weight = window_average(over * steps, arc_length, width)
    weighted = window_average(mu * over * steps, arc_length, width)
    plain = window_average(mu * steps, arc_length, width)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(weight < 0, weighted / weight, plain)


def smooth_path(points, arc_length, spacing, tolerance, crease, splits=()):
    """The path as a smooth curve: parametric smoothing splines (Dierckx 1993, Curve
    and Surface Fitting with Splines; scipy's splprep) through the points (k, 3) over
    their arc length (points within 0.05 mm of the last one kept are left out), at an
    rms distance of about `tolerance` (mm), through the first and the last point. A
    turn of more than `crease` (degrees) between two steps is a crease of the surface
    (an edge of the CAD), which is kept: a spline runs up to it and a new one starts.
    So does a jump of the path's curvature at the arc lengths `splits` (mm; the
    start and end of a turnaround, P4), which a spline across it would smear.
    Returns the samples (j, 3) every `spacing` (mm) of arc length, at each crease,
    split and at the end, their unit tangents (j, 3) and arc lengths (j,). It leaves
    the facets, by about the tolerance."""
    keep = np.append(True, np.diff(arc_length) > 0.05)
    keep[-1] = True
    u = arc_length[keep]
    if len(u) > 2 and u[-1] - u[-2] <= 0.05:  # the end replaces the point before it
        keep[np.flatnonzero(keep)[-2]] = False
        u = arc_length[keep]
    points = points[keep]
    steps = np.diff(points, axis=0)
    steps /= np.linalg.norm(steps, axis=1, keepdims=True)
    cosines = np.einsum("ij,ij->i", steps[1:], steps[:-1])
    ends = np.flatnonzero(cosines < np.cos(np.radians(crease))) + 1
    split = np.abs(u[:, None] - np.asarray(splits, dtype=float)[None]).argmin(axis=0)
    split = split[(split > 0) & (split < len(u) - 1)]
    ends = [0, *np.unique(np.append(ends, split)), len(u) - 1]
    samples, tangents, at = [points[:1]], [steps[:1]], [u[:1]]
    for a, b in pairwise(ends):
        weights = np.ones(b + 1 - a)
        weights[[0, -1]] = 1e3
        tck, _ = splprep(
            points[a : b + 1].T,
            u=u[a : b + 1],
            w=weights,
            k=min(3, b - a),
            s=(b + 1 - a) * tolerance**2,
        )
        piece = np.append(np.arange(u[a], u[b] - spacing / 2, spacing)[1:], u[b])
        samples.append(np.array(splev(piece, tck)).T)
        tangents.append(np.array(splev(piece, tck, der=1)).T)
        at.append(piece)
        if a == 0:
            tangents[0] = np.array(splev(u[:1], tck, der=1)).T
    tangents = np.concatenate(tangents)
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
    return np.concatenate(samples), tangents, np.concatenate(at)


def hold_slippage(slip, k1, k2, d1, tol):
    """Steering of `trace_path` at a set slippage tendency: the path turns by
    kappa_g = lambda kappa_n (Fu et al. 2017, eq. 7) over each step, with kappa_n of
    the step; not where it bridges."""

    def turn(point, face, direction, step, previous):
        face, direction = previous  # kappa_n over the step
        kappa_n = normal_curvature(direction, k1[face], k2[face], d1[face])
        return float(np.nan_to_num(slip * stability_curvature(kappa_n, tol) * step))

    return turn


def hold_angle(
    alpha, heading, mesh, spine, curvatures, tol, mu, tow_count, width, left=None, arc=0
):
    """Steering of `trace_path` towards the winding angle, as far as friction allows:
    the geodesic direction is turned towards the aimed one (`aimed_direction`, with
    its `mesh` and `spine`) by at most mu |kappa_n| per path length, with kappa_n of
    the step before, so that |lambda| <= mu (Fu et al. 2017, eq. 7). Where the
    geodesic direction is flat or concave (kappa_n >= -tol), nothing presses the tow
    onto the surface: the path runs on as the geodesic. mu is (mandrel-tow, tow-tow):
    tow-tow on a face with tows (`tow_count`) or entered again more than `width` (mm)
    of path after leaving it (this notebook's P3 rules); `left` maps the faces of
    the path before (a leg after a turnaround, P4) to the arc length where it last
    left them and `arc` is the arc length at the start (both continued).
    The aimed direction, projected onto each facet in turn, still steps from facet to
    facet; the path aims at its trend instead: the aimed directions of the last `width` of path, as angles
    in the frame transported along the path, fitted by a straight line over the arc
    length and taken at the point (no lag where the aim turns steadily)."""
    k1, k2, d1 = curvatures
    current, arc, again = None, float(arc), False
    left = {} if left is None else left
    heading_angle, aims = 0.0, []  # the path's and the aims' angles, transported

    def turn(point, face, direction, step, previous):
        nonlocal current, arc, again, heading_angle
        arc += step
        if face != current:
            left[current] = arc
            current = face
            again = arc - left.get(face, np.inf) > width
        aimed = aimed_direction(point, face, mesh, spine, alpha, heading)
        if aimed is None:
            return 0.0
        normal = mesh[3][face]
        off = np.arctan2(normal @ np.cross(direction, aimed), direction @ aimed)
        aims.append((arc, heading_angle + off))
        while arc - aims[0][0] > width:
            aims.pop(0)
        s, a = np.array(aims).T
        trend = np.polyval(np.polyfit(s, a, 1), arc) if np.ptp(s) > 0 else a[-1]
        kappa_n = normal_curvature(direction, k1[face], k2[face], d1[face])
        if kappa_n >= -tol:
            return 0.0
        friction = mu[1] if tow_count[face] > 0 or again else mu[0]
        before = normal_curvature(previous[1], *(c[previous[0]] for c in curvatures))
        limit = friction * max(-before, 0.0) * step * (1 - 1e-9)  # rounding
        bend = float(np.clip(trend - heading_angle, -limit, limit))
        heading_angle += bend
        return bend

    return turn


def vertex_fan(vertices, faces, normals, across, face, vertex):
    """The facets around a vertex, counter-clockwise from `face`: the face, its first
    side from the vertex, normal x side and the angle at the vertex. None if the
    vertex is on an open edge."""
    fan, g = [], face
    while True:
        j = list(faces[g]).index(vertex)
        a, b = vertices[faces[g][[(j + 1) % 3, (j + 2) % 3]]] - vertices[vertex]
        a = a / np.linalg.norm(a)
        m = np.cross(normals[g], a)
        fan.append((g, a, m, np.arctan2(b @ m, b @ a)))
        g = across[g, (j + 2) % 3]
        if g < 0:
            return None
        if g == face:
            return fan


def through_vertex(fan, direction, turn):
    """Face and direction with which a path that reaches the vertex of the fan in
    its first face goes on. The straightest geodesic leaves half of the total angle
    of the facets around the vertex on either side (Polthier & Schmies 1998); the
    path turns from it by `turn` (rad)."""
    total = sum(part[3] for part in fan)
    _, a, m, _ = fan[0]
    rest = (np.arctan2(-direction @ m, -direction @ a) + total / 2 + turn) % total
    for g, a, m, angle in fan:
        if rest <= angle:
            break
        rest -= angle
    x = min(rest, angle)
    return g, np.cos(x) * a + np.sin(x) * m


def trace_path(
    vertices, faces, normals, across, nonwind, point, face, direction, length, turn=None
):
    """March a path of the given length (mm) from a point inside a face in a unit
    direction in that face: straight to the face's next edge, where the direction is
    rotated about the edge into the next face (its components along and perpendicular
    to the edge are kept): the straightest geodesic (Polthier & Schmies 1998). The
    steering turn(point, face, direction, step, previous) (`hold_slippage`,
    `hold_angle`) then turns it there by an angle (rad, counter-clockwise about the
    normal), counted over the step (mm) since the last point, made in the face and
    direction `previous`; where that turns it back over the edge it
    crossed, the path goes on in the face it came from.

    Returns per point (the start, every crossing, the end) the point (k, 3), the face
    (k,) the path continues on, the direction (k, 3) there and the angle (k,) turned
    from the geodesic (rad), and why the path ended before its length: "surface edge"
    (an open edge), "non-wind area" or None.
    """

    def turned(p, g, d, step):
        """Direction d in face g at p after the steering, and the angle turned."""
        previous = path[-1][1:3]  # the face and direction of the step
        bend = turn(p, g, d, step, previous) if turn is not None else 0.0
        return np.cos(bend) * d + np.sin(bend) * np.cross(normals[g], d), bend

    p, f, d = point, face, direction
    path = [(p, f, d, 0.0)]
    entered = ()  # the edges of f that p lies on
    s, ended = 0.0, None
    while True:
        corners = vertices[faces[f]]
        edges = np.roll(corners, -1, axis=0) - corners
        outward = np.cross(edges, normals[f])
        speed, gap = outward @ d, np.sum((corners - p) * outward, axis=1)
        t = [
            max(gap[k] / speed[k], 0.0) if speed[k] > 0 and k not in entered else np.inf
            for k in range(3)
        ]
        k = int(np.argmin(t))
        if s + t[k] >= length:
            p = p + (length - s) * d
            path.append((p, f, *turned(p, f, d, length - s)))
            break
        side = np.linalg.norm(edges[k])
        u = edges[k] / side
        x = np.clip((p + t[k] * d - corners[k]) @ u, 0.0, side)  # along the edge
        q = corners[k] + x * u
        step = np.linalg.norm(q - p)
        s += step
        near = k if x < VERTEX_TOL else (k + 1) % 3 if side - x < VERTEX_TOL else None
        if near is not None and (step > VERTEX_TOL or len(path) > 1):
            vertex = faces[f][near]
            p = vertices[vertex]
            fan = vertex_fan(vertices, faces, normals, across, f, vertex)
            g = -1
            if fan is not None:
                g, new = through_vertex(fan, d, 0.0)
                if not nonwind[g]:
                    bend = turned(p, g, new, step)[1]
                    g, new = through_vertex(fan, d, bend)
                j = list(faces[g]).index(vertex)
                entered = (j, (j + 2) % 3)
        else:
            p, g = q, across[f, k]
            if g >= 0 and not nonwind[g]:
                out = outward[k] / side
                inward = np.cross(normals[g], -u)  # u is reversed in the next face
                new = (d @ u) * u + (d @ out) * inward
                new, bend = turned(p, g, new / np.linalg.norm(new), step)
                entered = (list(faces[g]).index(faces[f][(k + 1) % 3]),)
                back = new @ inward
                if back < 0:  # turned back into the face it came from
                    g, entered = f, (k,)
                    new = (new @ u) * u + back * out
        if g < 0 or nonwind[g]:
            ended = "surface edge" if g < 0 else "non-wind area"
            path.append((p, f, d, 0.0))
            break
        f, d = g, new / np.linalg.norm(new)
        path.append((p, f, d, bend))
    points, path_faces, directions, turns = zip(*path)
    return (
        np.array(points),
        np.array(path_faces),
        np.array(directions),
        np.array(turns),
        ended,
    )


TURNAROUND_FIELDS = ("turnarounds", "shortfall", "unfinished")  # per turnaround


class Cancelled(Exception):
    """A plan stopped by its `cancel()` predicate (P8b): nothing of it is kept."""


def checkpoint(progress, cancel, done, total, text):
    """Report `progress(done, total, text)` and raise Cancelled when `cancel()` is
    true (either may be None): called by the planners between circuits or
    stretches."""
    if progress is not None:
        progress(done, total, text)
    if cancel is not None and cancel():
        raise Cancelled(f"cancelled at {text}")


@dataclass
class TowPath:
    """A path on the winding surface, smooth, sampled every SPACING from the start to
    the end (where it failed, if it did). lambda, mu and the flags are those of the
    path as marched across the facets: a sample flags if the marched path does
    within half a spacing of it."""

    points: np.ndarray  # (k, 3) mm, every SPACING, off the facets by < 0.1 mm
    tangents: np.ndarray  # (k, 3) unit
    normals: np.ndarray  # (k, 3) unit, interpolated from the vertex normals
    faces: np.ndarray  # (k,) the nearest face
    arc_length: np.ndarray  # (k,) mm from the start
    alpha: np.ndarray  # (k,) winding angle, deg in (-90, 90] (P2's convention)
    lam: np.ndarray  # (k,) slippage tendency lambda, NaN where the path bridges
    mu: np.ndarray  # (k,) friction coefficient of what lies under the path
    # (k,) mu averaged over the tow width around the sample, as lambda is (P3 Specs)
    mu_window: np.ndarray
    slips: np.ndarray  # (k,) bool: |lambda| > SLIP_MARGIN mu_window
    bridges: np.ndarray  # (k,) bool: concave along the path
    snap_distance: float  # mm from the given start point to the winding surface
    failure: str | None  # why the path ended, at points[-1]; None if complete
    # Turnarounds (P4): per sample whether it lies in one; per turnaround its start
    # and end sample, its shortfall (mm the centre line comes closer than half a
    # tow width to the non-wind area or a surface edge; 0 if it keeps the distance)
    # and whether the path's length ran out in it.
    in_turnaround: np.ndarray  # (k,) bool
    turnarounds: np.ndarray  # (j, 2) sample indices
    shortfall: np.ndarray  # (j,) mm
    unfinished: np.ndarray  # (j,) bool
    # (k,) bool: in a turnaround's hold at alpha = 90 deg (P5 landing extension)
    in_extension: np.ndarray
    # The waypoints of a waypoint path (P6, `waypoints.Waypoints`), else None; a
    # part of the path (`first`, `up_to`, `join`) has none.
    waypoints: "Waypoints | None" = None

    @property
    def ratio(self):
        """|lambda| / mu (k,), NaN where the path bridges; mu averaged over the
        same window as lambda (`mu_window`)."""
        return np.abs(self.lam) / self.mu_window

    def first(self, i) -> "TowPath":
        """The path's first i samples, complete, with the turnarounds that start
        among them (one cut short is marked unfinished)."""
        keep = self.turnarounds[:, 0] < i
        unfinished = self.unfinished[keep] | (self.turnarounds[keep, 1] > i - 1)
        values = {
            f.name: getattr(self, f.name)[:i]
            for f in fields(self)
            if isinstance(getattr(self, f.name), np.ndarray)
        }
        values.update(
            turnarounds=np.minimum(self.turnarounds[keep], i - 1),
            shortfall=self.shortfall[keep],
            unfinished=unfinished,
        )
        return TowPath(**values, snap_distance=self.snap_distance, failure=None)

    def up_to(self, end) -> "TowPath":
        """The path up to the arc length `end` (mm), complete: its samples before it
        and one at it, interpolated between the samples around it (linear; unit
        vectors normalised; faces and flags of the nearer sample), with the
        turnarounds that start among them (one cut short is marked unfinished)."""
        arc = self.arc_length
        i = int(np.searchsorted(arc, end, side="left"))  # arc[i - 1] < end <= arc[i]
        t = (end - arc[i - 1]) / (arc[i] - arc[i - 1])
        head = self.first(i)
        if t <= 1e-9:
            return head
        values = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if not isinstance(value, np.ndarray) or f.name in TURNAROUND_FIELDS:
                continue
            if value.dtype.kind == "f":
                at = value[i - 1] + t * (value[i] - value[i - 1])
            else:
                at = value[i - 1] if t < 0.5 else value[i]
            if f.name in ("tangents", "normals"):
                at = at / np.linalg.norm(at)
            values[f.name] = np.concatenate([getattr(head, f.name), [at]])
        turns = {name: getattr(head, name) for name in TURNAROUND_FIELDS}
        return TowPath(
            **values, **turns, snap_distance=self.snap_distance, failure=None
        )

    @staticmethod
    def parts(paths) -> list:
        """The consecutive paths as `join` joins them: a path whose last sample is
        where the next one starts (within 1e-6 mm) without that sample."""
        return [
            q.first(len(q.points) - 1)
            if k + 1 < len(paths)
            and np.linalg.norm(paths[k + 1].points[0] - q.points[-1]) < 1e-6
            else q
            for k, q in enumerate(paths)
        ]

    @staticmethod
    def join(paths) -> "TowPath":
        """One path of consecutive paths, each starting near where the one before
        ended (`parts`: a sample where the next path starts left out): the samples
        in order, the arc length running on (across the gap between them too), the
        turnarounds renumbered; the first path's snapping distance and the last
        one's failure."""
        failure = paths[-1].failure
        paths = TowPath.parts(paths)
        values = {
            f.name: np.concatenate([getattr(q, f.name) for q in paths])
            for f in fields(TowPath)
            if isinstance(getattr(paths[0], f.name), np.ndarray)
            and f.name not in ("arc_length", "turnarounds")
        }
        arcs, turns, offset, at = [], [], 0, 0.0
        for k, q in enumerate(paths):
            if k:
                at += float(np.linalg.norm(q.points[0] - paths[k - 1].points[-1]))
            arcs.append(at + q.arc_length - q.arc_length[0])
            at = arcs[-1][-1]
            turns.append(q.turnarounds + offset)
            offset += len(q.points)
        values.update(
            arc_length=np.concatenate(arcs),
            turnarounds=np.concatenate(turns).reshape(-1, 2).astype(np.int64),
        )
        return TowPath(**values, snap_distance=paths[0].snap_distance, failure=failure)

    def summary(self) -> str:
        """On-screen text: the length, how the path ended, its turnarounds, those
        short of the distance and an unfinished one (P4), its slippage and bridging, the snapping
        distance; a waypoint path's waypoints (P6)."""
        end = "complete"
        if self.failure is not None:
            x, y, z = self.points[-1]
            end = f"FAILED: {self.failure} at ({x:.1f}, {y:.1f}, {z:.1f}) mm"
        largest = np.max(self.ratio, initial=0.0, where=~self.bridges)
        turns = (
            f", {len(self.turnarounds)} turnarounds" if len(self.turnarounds) else ""
        )
        short = self.shortfall > 0
        if short.any():
            turns += (
                f", {short.sum()} SHORT of half a tow width by up to "
                f"{self.shortfall.max():.2f} mm"
            )
        if self.unfinished.any():
            turns += ", the last UNFINISHED"
        text = (
            f"Path: {self.arc_length[-1]:.1f} mm, {len(self.points)} points, {end}"
            f"{turns}\n"
            f"  largest |λ|/μ {largest:.2f}; {self.slips.sum()} slipping, "
            f"{self.bridges.sum()} bridging points\n"
            f"  start {self.snap_distance:.2f} mm from the given point"
        )
        if self.waypoints is not None:
            text += "\n" + self.waypoints.summary()
        return text


def march(
    surface: Surface,
    start,
    alpha,
    heading,
    length,
    priority="geodesic",
    slip=None,
    mu=(0.2, 0.15),
    turnarounds=False,
    width=TOW_WIDTH,
    extension=None,
    connector=None,
) -> TowPath:
    """A path on the winding surface (bare or built up; not changed).

    It starts at the point of the surface nearest to `start` (STEP frame, mm), at the
    winding angle |alpha| in [0, 90] (deg) towards +axis (`heading` +1) or -axis (-1),
    the body angle decreasing, and runs `length` (mm); where it reaches an open edge
    or the non-wind area it ends early, as failed. ValueError for a start point more
    than MAX_SNAP off the surface or in the non-wind area.
    `priority`: "geodesic" (the straightest geodesic) or "angle" (alpha is held to the
    spine as far as friction allows, see `hold_angle`); `slip` sets the slippage
    tendency lambda instead. `mu`: the friction coefficients mandrel-tow and tow-tow.
    `turnarounds`: where the path's centre line would come closer than half a tow
    width to the non-wind area or a surface edge it turns around instead of ending
    (P4, `turnaround.trace_turnarounds`; not with a set slip), and it ends only at
    its length (or, failed, before the area where no turnaround is workable). A
    turnaround that cannot keep the distance is flagged with its shortfall. It
    returns at the mirrored alpha of the turnaround start (geodesic priority) or at
    the set alpha (angle priority), with the heading reversed; with angle priority
    a path that reverses on its own reverses its heading too.
    `width`: the tow width (mm) of the turnarounds' distance (half of it), of the
    windows of lambda and mu and of the path entering a face again (tow-tow).
    `extension` (`turnaround.Extension`: heading, mm; with turnarounds): the first
    turnaround that returns with this heading holds alpha = 90 deg for that length
    once it reaches it
    (the landing extension of P5, `turnaround.hold_turnaround`), marked per sample
    (`TowPath.in_extension`).
    `connector` (`turnaround.ConnectorTarget`: alpha, heading, lead): a connector
    between plies (P5, `turnaround.trace_connector`; not with turnarounds or a set
    slip): the path runs `lead` (mm) on its course (with its priority), then turns
    at |lambda| = mu to the course of that alpha (deg) and heading and ends there;
    `length` bounds it (failed if it runs out first).
    """
    if not 0 <= alpha <= 90:
        raise ValueError(f"alpha must be within 0 to 90 deg, not {alpha:g}")
    if heading not in (1, -1):
        raise ValueError(f"heading must be +1 or -1, not {heading}")
    if not length > 0:
        raise ValueError(f"the length must be positive, not {length:g} mm")
    if priority not in ("geodesic", "angle"):
        raise ValueError(f"priority must be 'geodesic' or 'angle', not {priority!r}")
    if slip is not None and priority == "angle":
        raise ValueError("a set slip excludes angle priority")
    if turnarounds and slip is not None:
        raise ValueError("turnarounds exclude a set slip")
    if connector is not None and (turnarounds or slip is not None):
        raise ValueError("a connector excludes turnarounds and a set slip")
    s = surface
    scene = mesh_scene(s.vertices, s.faces)
    starts, snap_distance = _snap(s, scene, start)
    if not snap_distance <= MAX_SNAP:
        raise ValueError(
            f"the start point is {snap_distance:.2f} mm from the winding surface "
            f"(at most {MAX_SNAP:g} mm)"
        )
    if s.nonwind[starts[0][1]]:
        raise ValueError("the start point is in the non-wind area")
    spine = surface_spine(s)

    mesh = s.vertices, s.faces, s.vertex_normals, s.face_normals

    def aim(point, face):
        return aimed_direction(point, face, mesh, spine, alpha, heading)

    # At a vertex or on an edge, the first face there that the path runs into.
    inward = (x for x in starts if _runs_into(s, *x, aim(*x)))
    point, face = next(inward, starts[0])
    direction = aim(point, face)
    if direction is None:
        raise ValueError("the surface is perpendicular to the spine at the start point")
    curvatures = path_curvatures(s)
    turn = None
    if slip is not None:
        turn = hold_slippage(slip, *curvatures, FLATNESS_TOL)
    elif priority == "angle":
        turn = hold_angle(
            alpha,
            heading,
            mesh,
            spine,
            curvatures,
            FLATNESS_TOL,
            mu,
            s.tow_count,
            width,
        )
    trace = partial(
        trace_path,
        s.vertices,
        s.faces,
        s.face_normals,
        neighbour_faces(s.faces),
        s.nonwind,
    )
    start_end_arcs, shortfall = np.zeros((0, 2)), np.zeros(0)
    unfinished, held = np.zeros(0, dtype=bool), np.zeros((0, 2))
    splits = np.zeros(0)
    if connector is not None:
        traced = turnaround.trace_connector(
            s,
            trace,
            spine,
            curvatures,
            mu,
            (point, face, direction),
            length,
            heading,
            alpha if priority == "angle" else None,
            turnaround.ConnectorTarget(*connector),
            width,
        )
        (points, faces, directions, turns), failure = traced.rows, traced.ended
        splits = np.array([traced.turn_from])
    elif turnarounds:
        traced = turnaround.trace_with_turnarounds(
            s,
            trace,
            spine,
            curvatures,
            mu,
            (point, face, direction),
            length,
            heading,
            alpha if priority == "angle" else None,
            width,
            extension,
        )
        (points, faces, directions, turns), failure = traced.rows, traced.ended
        start_end_arcs, shortfall = traced.start_end_arcs, traced.shortfall
        unfinished, held = traced.unfinished, traced.held_arcs
        splits = start_end_arcs.ravel()
    else:
        points, faces, directions, turns, failure = trace(
            point, face, direction, length, turn
        )
    marched = path_flags(s, curvatures, points, faces, directions, turns, mu, width)
    arc_length = marched[0]
    if arc_length[-1] > 0.1:
        points, tangents, arc_length = smooth_path(
            points, arc_length, SPACING, SMOOTHING, CREASE, splits
        )
    else:  # too short to smooth
        tangents = directions
    lam, friction, window, slips, bridges = _resample(arc_length, *marched)
    faces, normals, alpha = sample_frames(s, scene, points, tangents)
    # The samples nearest to the turnarounds' starts and ends (the splines split
    # there, so they lie on them) and those between.
    ends = np.abs(arc_length[None] - start_end_arcs.reshape(-1, 1)).argmin(axis=1)
    ends = ends.reshape(-1, 2)
    index = np.arange(len(arc_length))[:, None]
    inside = ((index >= ends[:, 0]) & (index <= ends[:, 1])).any(axis=1)
    held = held[~np.isnan(held[:, 0])]
    at = arc_length[:, None]
    extended = ((at >= held[:, 0]) & (at <= held[:, 1])).any(axis=1)
    return TowPath(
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
        snap_distance=snap_distance,
        failure=failure,
        in_turnaround=inside,
        turnarounds=ends,
        shortfall=shortfall,
        unfinished=unfinished,
        in_extension=extended,
    )


def surface_spine(surface):
    """The spine of a surface as `spine_tangent` and the steering take it: the axis
    point and direction, the spine stations and their tangents."""
    s = surface
    return s.axis_point, s.axis_dir, s.spine_stations, s.spine_tangents


def path_curvatures(surface):
    """The principal curvatures k1, k2 and direction d1 per face that a path uses: as
    in P2, next to a surface edge those of the nearest interior face."""
    s = surface
    source = nearest_interior(s.vertices, s.faces, s.surface_edges, EDGE_MARGIN)
    return s.k1[source], s.k2[source], s.d1[source]


def path_flags(surface, curvatures, points, faces, directions, turns, mu, width):
    """Arc length, lambda, mu, mu over the window, slip and bridging flags (k,) of a
    path given per point (the start, every crossing, the end) as `trace_path` gives
    it: the point, the face it continues on, the direction there and the angle (rad)
    turned from the geodesic over the segment before it."""
    s = surface
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    arc_length = np.concatenate([[0.0], np.cumsum(steps)])
    kappa_n = normal_curvature(directions, *(c[faces] for c in curvatures))
    lam = slippage_tendency(turns, kappa_n, arc_length, width, FLATNESS_TOL)
    tow_tow = (s.tow_count[faces] > 0) | _entered_again(faces, arc_length, width)
    friction = np.where(tow_tow, mu[1], mu[0])
    window = friction_window(friction, kappa_n, arc_length, width, FLATNESS_TOL)
    slips = np.abs(lam) > SLIP_MARGIN * window
    return arc_length, lam, friction, window, slips, np.isnan(lam)


def sample_frames(surface, scene, points, tangents):
    """The nearest face (k,), the unit normal (k, 3) interpolated from the vertex
    normals and the winding angle alpha (k,) of samples of a smooth path with unit
    tangents (k, 3)."""
    s = surface
    spine = surface_spine(s)
    nearest = scene.compute_closest_points(points.astype(np.float32))
    faces = nearest["primitive_ids"].numpy().astype(np.int64)
    _, normals = closest_points(s.vertices, s.faces, s.vertex_normals, points, scene)
    along = tangents - np.sum(tangents * normals, axis=1)[:, None] * normals
    along /= np.linalg.norm(along, axis=1, keepdims=True)
    alpha = winding_angle(along, spine_tangent(points, *spine), normals)
    return faces, normals, alpha


def _resample(samples, arc_length, lam, mu, mu_window, slips, bridges):
    """lambda, mu, mu averaged over the window and the flags of the marched path
    (at arc_length) at the samples (arc lengths): lambda and the window's mu
    interpolated, mu of the nearest marched point, a flag if the marched path has
    it within half a spacing of the sample (or at the nearest point); lambda NaN
    where the sample bridges."""
    edges = (samples[1:] + samples[:-1]) / 2
    lo = np.searchsorted(arc_length, np.append(-np.inf, edges), side="left")
    hi = np.searchsorted(arc_length, np.append(edges, np.inf), side="right")
    nearest = np.abs(arc_length[None] - samples[:, None]).argmin(axis=1)
    within = [
        np.r_[a:b] if b > a else np.array([i]) for a, b, i in zip(lo, hi, nearest)
    ]
    slips = np.array([slips[w].any() for w in within])
    bridges = np.array([bridges[w].any() for w in within])
    ok = ~np.isnan(lam)
    lam = np.interp(samples, arc_length[ok], lam[ok]) if ok.any() else samples * np.nan
    window = np.interp(samples, arc_length, mu_window)
    return np.where(bridges, np.nan, lam), mu[nearest], window, slips, bridges


def _entered_again(faces, arc_length, width):
    """Mask (k,) of the points on a face that the path enters again more than a tow
    width (mm) after leaving it (not where it merely grazes an edge of the face)."""
    again = np.zeros(len(faces), dtype=bool)
    left = {}  # face -> arc length where the path last left it
    for i in range(1, len(faces)):
        if faces[i] == faces[i - 1]:
            again[i] = again[i - 1]
            continue
        left[faces[i - 1]] = arc_length[i]
        again[i] = arc_length[i] - left.get(faces[i], np.inf) > width
    return again


def _snap(surface, scene, start):
    """The point of the winding surface nearest to `start` and its distance: the
    (point, face) of each face it lies on, the nearest face first (several at a
    vertex or on an edge, without those in the non-wind area). Each point is kept
    just inside its face (by 1e-7 of its size), so that the path starts in it."""
    start = np.asarray(start, dtype=float).reshape(3)
    nearest = scene.compute_closest_points(start[None].astype(np.float32))
    face = int(nearest["primitive_ids"].numpy()[0])
    u, v = nearest["primitive_uvs"].numpy()[0].astype(float)
    weights = np.clip([1 - u - v, u, v], 0.0, None) + 1e-7
    weights /= weights.sum()
    used = weights > 1e-6  # the corners the point lies between
    weight = dict(zip(surface.faces[face][used], weights[used]))
    faces = [face]
    if not used.all():
        on = np.isin(surface.faces, list(weight)).sum(axis=1) == len(weight)
        faces += [g for g in np.flatnonzero(on & ~surface.nonwind) if g != face]
    starts = []
    for g in faces:
        w = np.array([weight.get(vertex, 1e-7) for vertex in surface.faces[g]])
        starts.append((w / w.sum() @ surface.vertices[surface.faces[g]], g))
    return starts, float(np.linalg.norm(starts[0][0] - start))


def _runs_into(surface, point, face, direction):
    """Whether a path from the point in this direction (or None) stays in the face
    for more than 0.001 mm."""
    if direction is None:
        return False
    corners = surface.vertices[surface.faces[face]]
    edges = np.roll(corners, -1, axis=0) - corners
    outward = np.cross(edges, surface.face_normals[face])
    gap = np.sum((corners - point) * outward, axis=1)
    return bool((gap > 1e-3 * (outward @ direction)).all())


# The turnarounds (P4) build on this module: imported once it is complete.
from digital_thread.planning import turnaround
