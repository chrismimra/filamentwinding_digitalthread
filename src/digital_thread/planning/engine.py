"""Path engine (notebook 02, P3): a path marched across the winding surface.

Copy of the notebook cell `# Path engine` (kept identical by the reference test): the
march across the facets along the straightest geodesic (Polthier & Schmies 1998) or
steered away from it to hold a winding angle or a slippage tendency, the winding angle
and the slippage tendency (Fu et al. 2017). Package only: `march` with its input checks
and the snapping of the start point, the friction, `TowPath` with its summary.
"""

from dataclasses import dataclass

import numpy as np

from digital_thread.geometry import closest_points, mesh_scene
from digital_thread.planning.analysis import (
    EDGE_MARGIN,
    FLATNESS_TOL,
    nearest_interior,
    wrap,
)
from digital_thread.planning.curvature import mesh_edges
from digital_thread.planning.surface import TOW_WIDTH, Surface

VERTEX_TOL = 1e-6  # mm: a path this close to a vertex runs through it
TURNS_BACK = "the path turns back"  # why a path that cannot hold its angle ends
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
    """Unit direction in the facet with outward normal n at the winding angle |alpha|
    (deg) to the spine tangent, heading +1 towards +axis, -1 towards -axis:
    d = heading cos(alpha) t + sin(alpha) n x t, with t the spine tangent projected
    onto the facet (Man et al. 2025, Fig. 8). n x t points to decreasing body angle,
    the mandrel's only direction of rotation. None on a facet perpendicular to the
    spine, which has no winding angle."""
    t = tangent - (tangent @ normal) * normal
    size = np.linalg.norm(t)
    if size < 1e-9:
        return None
    a = np.radians(alpha)
    return (heading * np.cos(a) * t + np.sin(a) * np.cross(normal, t)) / size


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


def geodesic_curvature(turns, arc_length, width):
    """Geodesic curvature (k,) of a path (1/mm, positive towards n x tangent): the
    angle turned from the parallel-transported tangent per path length (do Carmo
    1976, Sec. 4-4), here from the straightest geodesic on the unfolded facets
    (Polthier & Schmies 1998). Each turn (rad) is counted over the segment before its
    point and averaged over the width (mm) around each point, within the path."""
    total = np.cumsum(turns)
    lo = np.maximum(arc_length - width / 2, 0.0)
    hi = np.minimum(arc_length + width / 2, arc_length[-1])
    turned = np.interp(hi, arc_length, total) - np.interp(lo, arc_length, total)
    return turned / np.maximum(hi - lo, 1e-12)


def slippage_tendency(kappa_g, kappa_n, tol):
    """lambda = kappa_g / kappa_n (Fu et al. 2017, eq. 7), NaN where the path bridges."""
    return kappa_g / stability_curvature(kappa_n, tol) + 0.0  # no -0


def hold_slippage(slip, k1, k2, d1, tol):
    """Steering of `trace_path` at a set slippage tendency: turn(face, direction,
    step), the angle (rad) the path turns by over a step (mm) in a face,
    kappa_g = lambda kappa_n (Fu et al. 2017, eq. 7); none where it bridges."""

    def turn(face, direction, step):
        kappa_n = normal_curvature(direction, k1[face], k2[face], d1[face])
        return float(np.nan_to_num(slip * stability_curvature(kappa_n, tol) * step))

    return turn


def hold_angle(alpha, heading, normals, *spine):
    """Steering of `trace_path` at a constant winding angle: aim(point, face), the
    path's direction there (`path_direction`; `spine` as in `spine_tangent`)."""

    def aim(point, face):
        tangent = spine_tangent(point[None], *spine)[0]
        return path_direction(tangent, normals[face], alpha, heading)

    return aim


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


def through_vertex(fan, direction, turn, aim):
    """Face, direction and turn (rad) with which a path that reaches the vertex of the
    fan in its first face goes on. The straightest geodesic leaves half of the total
    angle of the facets around the vertex on either side (Polthier & Schmies 1998);
    the path turns from it by `turn`. With aim(face), it goes in the face whose aimed
    direction lies in the face, or else along the edge nearest to one; without any
    aimed direction it turns by pi."""
    total = sum(part[3] for part in fan)
    _, a, m, _ = fan[0]
    straight = np.arctan2(-direction @ m, -direction @ a) + total / 2
    if aim is not None:
        start, options = 0.0, []
        for g, a, m, angle in fan:
            w = aim(g)
            if w is not None:
                psi = np.arctan2(w @ m, w @ a)
                x = min(max(psi, 0.0), angle)
                miss = abs(psi - x)
                bend = (start + x - straight + total / 2) % total - total / 2
                options.append((miss if miss > 1e-9 else 0.0, abs(bend), bend, g, x))
            start += angle
        if not options:
            return fan[0][0], -direction, np.pi
        *_, bend, g, x = min(options)
        _, a, m, _ = next(part for part in fan if part[0] == g)
        return g, np.cos(x) * a + np.sin(x) * m, bend
    rest = (straight + turn) % total
    for g, a, m, angle in fan:
        if rest <= angle:
            break
        rest -= angle
    x = min(rest, angle)
    return g, np.cos(x) * a + np.sin(x) * m, turn


def trace_path(
    vertices,
    faces,
    normals,
    across,
    nonwind,
    point,
    face,
    direction,
    length,
    turn=None,
    aim=None,
):
    """March a path of the given length (mm) from a point inside a face in a unit
    direction in that face: straight to the face's next edge, where the direction is
    rotated about the edge into the next face (its components along and perpendicular
    to the edge are kept): the straightest geodesic (Polthier & Schmies 1998). One
    steering, turn(face, direction, step) (rad, counter-clockwise about the normal) or
    aim(point, face) (the direction), then turns it from there. Where an aimed
    direction points back over the edge just crossed, the path runs along the edge;
    where it turns the path by more than 90 deg, or there is none, the path ends.

    Returns per point (the start, every crossing, the end) the point (k, 3), the face
    (k,) the path continues on, the direction (k, 3) there and the angle (k,) turned
    from the geodesic (rad), and why the path ended before its length: "surface edge"
    (an open edge), "non-wind area", TURNS_BACK or None.
    """
    if turn is not None and aim is not None:
        raise ValueError("give turn or aim, not both")

    def steered(p, g, d, bend):
        """Direction d in face g at p after the steering, and the angle turned (pi
        where there is no aimed direction)."""
        if aim is not None:
            w = aim(p, g)
            bend = (
                np.pi if w is None else np.arctan2(normals[g] @ np.cross(d, w), d @ w)
            )
        return np.cos(bend) * d + np.sin(bend) * np.cross(normals[g], d), bend

    def turns_back(bend):
        return aim is not None and abs(bend) > np.pi / 2

    def last(p, f, d, bend):
        """The path's last point, steered unless that turns it back."""
        new, bend = steered(p, f, d, bend)
        return (p, f, d, 0.0) if turns_back(bend) else (p, f, new, bend)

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
        bend = turn(f, d, min(t[k], length - s)) if turn is not None else 0.0
        veer = bend  # kept for a path that ends at this crossing
        if s + t[k] >= length:
            p = p + (length - s) * d
            path.append(last(p, f, d, bend))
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
                at = None if aim is None else lambda face, p=p: aim(p, face)
                g, new, bend = through_vertex(fan, d, bend, at)
                j = list(faces[g]).index(vertex)
                entered = (j, (j + 2) % 3)
        else:
            p, g = q, across[f, k]
            if g >= 0 and not nonwind[g]:
                out = outward[k] / side
                inward = np.cross(normals[g], -u)  # u is reversed in the next face
                new = (d @ u) * u + (d @ out) * inward
                new, bend = steered(p, g, new / np.linalg.norm(new), bend)
                entered = (list(faces[g]).index(faces[f][(k + 1) % 3]),)
                back = new @ inward
                if back < 0 and aim is not None:  # along the edge
                    along = np.copysign(1.0, new @ u) * u
                    bend += np.arctan2(normals[g] @ np.cross(new, along), new @ along)
                    new = along
                elif back < 0:  # turned back into the face it came from
                    g, entered = f, (k,)
                    new = (new @ u) * u + back * out
        if g < 0:
            ended = "surface edge"
        elif nonwind[g]:
            ended = "non-wind area"
        elif turns_back(bend):
            ended = TURNS_BACK
        if ended is not None:
            path.append(last(p, f, d, veer))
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


@dataclass
class TowPath:
    """A path on the winding surface: the start, every edge crossing and the end
    (where it failed, if it did)."""

    points: np.ndarray  # (k, 3) mm
    normals: np.ndarray  # (k, 3) unit, interpolated from the vertex normals
    faces: np.ndarray  # (k,) the face the path continues on
    arc_length: np.ndarray  # (k,) mm from the start
    alpha: np.ndarray  # (k,) winding angle, deg in (-90, 90] (P2's convention)
    lam: np.ndarray  # (k,) slippage tendency lambda, NaN where the path bridges
    mu: np.ndarray  # (k,) friction coefficient of what lies under the path
    slips: np.ndarray  # (k,) bool: |lambda| > mu
    bridges: np.ndarray  # (k,) bool: concave along the path
    snap_distance: float  # mm from the given start point to the winding surface
    failure: str | None  # why the path ended, at points[-1]; None if complete

    @property
    def ratio(self):
        """|lambda| / mu (k,), NaN where the path bridges."""
        return np.abs(self.lam) / self.mu

    def summary(self) -> str:
        """On-screen text: the length, how the path ended, its slippage and
        bridging, the snapping distance."""
        end = "complete"
        if self.failure is not None:
            x, y, z = self.points[-1]
            end = f"FAILED: {self.failure} at ({x:.1f}, {y:.1f}, {z:.1f}) mm"
        largest = np.max(self.ratio, initial=0.0, where=~self.bridges)
        return (
            f"Path: {self.arc_length[-1]:.1f} mm, {len(self.points)} points, {end}\n"
            f"  largest |λ|/μ {largest:.2f}; {self.slips.sum()} slipping, "
            f"{self.bridges.sum()} bridging points\n"
            f"  start {self.snap_distance:.2f} mm from the given point"
        )


def march(
    surface: Surface,
    start,
    alpha,
    heading,
    length,
    priority="geodesic",
    slip=None,
    mu=(0.2, 0.15),
) -> TowPath:
    """A path on the winding surface (bare or built up; not changed).

    It starts at the point of the surface nearest to `start` (STEP frame, mm), at the
    winding angle |alpha| in [0, 90] (deg) towards +axis (`heading` +1) or -axis (-1),
    the body angle decreasing, and runs `length` (mm); where it reaches an open edge
    or the non-wind area, or turns back at angle priority, it ends early, as failed. ValueError for a start point more
    than MAX_SNAP off the surface or in the non-wind area.
    `priority`: "geodesic" (the straightest geodesic) or "angle" (alpha is held to the
    spine); `slip` sets the slippage tendency lambda instead. `mu`: the friction
    coefficients mandrel-tow and tow-tow.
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
    spine = s.axis_point, s.axis_dir, s.spine_stations, s.spine_tangents
    start_aim = hold_angle(alpha, heading, s.face_normals, *spine)
    # At a vertex or on an edge, the first face there that the path runs into.
    inward = (x for x in starts if _runs_into(s, *x, start_aim(*x)))
    point, face = next(inward, starts[0])
    direction = start_aim(point, face)
    if direction is None:
        raise ValueError("the surface is perpendicular to the spine at the start point")
    # As in P2: next to a surface edge the curvature of the nearest interior face.
    source = nearest_interior(s.vertices, s.faces, s.surface_edges, EDGE_MARGIN)
    curvatures = s.k1[source], s.k2[source], s.d1[source]
    turn = aim = None
    if slip is not None:
        turn = hold_slippage(slip, *curvatures, FLATNESS_TOL)
    elif priority == "angle":
        aim = start_aim
    points, faces, directions, turns, failure = trace_path(
        s.vertices,
        s.faces,
        s.face_normals,
        neighbour_faces(s.faces),
        s.nonwind,
        point,
        face,
        direction,
        length,
        turn,
        aim,
    )
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    _, normals = closest_points(s.vertices, s.faces, s.vertex_normals, points, scene)
    tangents = spine_tangent(points, *spine)
    arc_length = np.concatenate([[0.0], np.cumsum(steps)])
    kappa_n = normal_curvature(directions, *(c[faces] for c in curvatures))
    kappa_g = geodesic_curvature(turns, arc_length, TOW_WIDTH)
    lam = slippage_tendency(kappa_g, kappa_n, FLATNESS_TOL)
    tow_tow = (s.tow_count[faces] > 0) | _entered_again(faces, arc_length)
    friction = np.where(tow_tow, mu[1], mu[0])
    return TowPath(
        points=points,
        normals=normals,
        faces=faces,
        arc_length=arc_length,
        alpha=winding_angle(directions, tangents, s.face_normals[faces]),
        lam=lam,
        mu=friction,
        slips=np.abs(lam) > friction,
        bridges=np.isnan(lam),
        snap_distance=snap_distance,
        failure=failure,
    )


def _entered_again(faces, arc_length):
    """Mask (k,) of the points on a face that the path enters again more than a tow
    width after leaving it (not where it merely grazes an edge of the face)."""
    again = np.zeros(len(faces), dtype=bool)
    left = {}  # face -> arc length where the path last left it
    for i in range(1, len(faces)):
        if faces[i] == faces[i - 1]:
            again[i] = again[i - 1]
            continue
        left[faces[i - 1]] = arc_length[i]
        again[i] = arc_length[i] - left.get(faces[i], np.inf) > TOW_WIDTH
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
