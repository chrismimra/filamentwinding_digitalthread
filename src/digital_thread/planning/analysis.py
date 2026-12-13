"""Mandrel analysis (notebook 02, P2): where the planning mesh can be wound.

Copies of the notebook cells `# Windability` and `# Concave regions` (kept identical
by the reference test): the windability class and admissible winding angles per face
from the principal curvatures with the flatness tolerance, faces near surface edges
from the nearest interior face, non-wind faces from the P1 mask; per spine section
the admissible angles and the minimum non-bridging winding angle; per concave region
the depth below the convex hull of the cross-section, the blocked angles and the
design options. Package only: grouping the concave faces into numbered regions with
their location and label point, `MandrelAnalysis` with its summary, `analyse`.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, cKDTree

from digital_thread.mapping import axis_frame
from digital_thread.planning.curvature import face_areas, mesh_edges
from digital_thread.planning.spine import PLANE_TOL

WINDABLE, RESTRICTED, UNWINDABLE, NONWIND = 0, 1, 2, 3
CLASSES = ("windable", "restricted", "unwindable", "non-wind area")  # by class code

FLATNESS_TOL = 0.0005  # 1/mm: curvatures up to it count as flat
EDGE_MARGIN = 2.0  # mm: faces this close to a surface edge take interior curvature


def curvature_class(k1, k2, tol):
    """Class code (m,) of each face from its principal curvatures k1 >= k2 (1/mm,
    concave positive) and the flatness tolerance tol (1/mm)."""
    classes = np.full(len(k1), RESTRICTED, dtype=np.int8)
    classes[k1 <= tol] = WINDABLE
    classes[k2 > tol] = UNWINDABLE
    return classes


def near_edges(vertices, faces, edges, margin):
    """Mask (m,): the faces whose centroid lies within margin (mm) of a surface edge
    (k, 2), by the Euclidean distance to the edge segments."""
    inside = np.zeros(len(faces), dtype=bool)
    if len(edges) == 0:
        return inside
    a, b = vertices[edges[:, 0]], vertices[edges[:, 1]]
    centroids = vertices[faces].mean(axis=1)
    # Candidates: centroids within half an edge plus the margin of its midpoint.
    reach = np.linalg.norm(b - a, axis=1) / 2 + margin
    near = cKDTree(centroids).query_ball_point((a + b) / 2, reach)
    face = np.concatenate([np.asarray(n, dtype=np.int64) for n in near])
    seg = np.repeat(np.arange(len(a)), [len(n) for n in near])
    ab = b[seg] - a[seg]
    t = np.sum((centroids[face] - a[seg]) * ab, axis=1)
    t = np.clip(t / np.maximum(np.sum(ab * ab, axis=1), 1e-300), 0.0, 1.0)
    d = np.linalg.norm(centroids[face] - a[seg] - t[:, None] * ab, axis=1)
    inside[face[d <= margin]] = True
    return inside


def nearest_interior(vertices, faces, edges, margin):
    """Index (m,) of the face each face takes its curvature from: itself, or for a
    face within margin of a surface edge the nearest interior face (by centroid)."""
    source = np.arange(len(faces))
    near = near_edges(vertices, faces, edges, margin)
    if near.any() and not near.all():
        centroids = vertices[faces].mean(axis=1)
        nearest = cKDTree(centroids[~near]).query(centroids[near])[1]
        source[near] = source[~near][nearest]
    return source


def wrap(alpha):
    """Angle (deg) into (-90, 90]: a direction and its reverse are one tow direction."""
    return alpha - 180.0 * np.ceil((alpha - 90.0) / 180.0)


def admissible_alpha(k1, k2, d1, normals, tangents, tol):
    """Admissible winding angles of each face as centre c (m,) and half-width h (m,)
    in degrees: alpha is admitted where |wrap(alpha - c)| <= h. Windable faces
    h = 90 (every alpha), unwindable faces h = NaN (none).

    Euler's formula k_n = k1 cos^2 theta + k2 sin^2 theta, theta from d1; a direction
    bridges where k_n > tol (the bridging condition of Fu et al. 2017, eq. 9-10, with
    the outward normal), so the saddle's non-bridging directions are
    tan^2 theta >= (k1 - tol) / (tol - k2) (tan^2 theta >= k1 / -k2 for tol = 0),
    an interval of half-width 90 - theta0 around the second principal direction.
    alpha is the angle from the spine tangent projected onto the face to the tow
    direction, counter-clockwise about the outward normal."""
    t = tangents - np.sum(tangents * normals, axis=1)[:, None] * normals
    phi = np.degrees(  # alpha of d1
        np.arctan2(np.sum(np.cross(t, d1) * normals, axis=1), np.sum(t * d1, axis=1))
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        theta0 = np.degrees(np.arctan(np.sqrt((k1 - tol) / (tol - k2))))
    half = 90.0 - theta0
    half[k1 <= tol] = 90.0
    half[k2 > tol] = np.nan
    return wrap(phi + 90.0), half


def windability(
    vertices, faces, k1, k2, d1, normals, tangents, nonwind, edges, tol, margin
):
    """Class code (m,) and admissible alpha (centre, half-width, deg) of each face:
    from its curvature, faces within margin of a surface edge from the nearest
    interior face, non-wind faces NONWIND with no admissible alpha."""
    source = nearest_interior(vertices, faces, edges, margin)
    classes = curvature_class(k1, k2, tol)[source]
    centre, half = admissible_alpha(k1, k2, d1, normals, tangents, tol)
    centre, half = centre[source], half[source]
    classes[nonwind] = NONWIND
    half[nonwind] = np.nan
    return classes, centre, half


def intersection(centre, half):
    """Intervals (k, 2) of alpha in [-90, 90] (deg) admitted by every face (centre,
    half-width), sorted; [[-90, 90]] for no face, empty if a face admits none. An
    interval ending at 90 and one starting at -90 are one interval across +-90.
    The complement of the union of the blocked open arcs (half-width 90 - h around
    c + 90); isolated admitted directions are dropped."""
    if np.isnan(half).any():
        return np.empty((0, 2))
    blocked = 90.0 - half[half < 90.0]
    start = -wrap(-(centre[half < 90.0] - 90.0 - blocked))  # in [-90, 90)
    end = start + 2 * blocked
    over = end > 90.0  # crosses +-90: split
    start = np.concatenate([start, np.full(over.sum(), -90.0)])
    end = np.concatenate([np.minimum(end, 90.0), end[over] - 180.0])
    order = np.argsort(start)
    lo = np.concatenate([[-90.0], np.maximum.accumulate(end[order])])
    hi = np.concatenate([start[order], [90.0]])
    gap = hi > lo
    return np.stack([lo[gap], hi[gap]], axis=1)


def section_alpha(classes, centre, half, face_section, n_sections):
    """Per spine section the admissible alpha intervals (k, 2) of its windable and
    restricted faces (intersection; empty for a section whose other faces are all
    unwindable; None for a section entirely in the non-wind area or without faces)
    and the minimum non-bridging winding angle (s,): the smallest |alpha| of that set
    (Man et al. 2025), NaN for an empty set or None."""
    open_faces = (classes == WINDABLE) | (classes == RESTRICTED)
    wound = classes != NONWIND
    intervals, minimum = [], np.full(n_sections, np.nan)
    for i in range(n_sections):
        here = face_section == i
        if not (wound & here).any():
            intervals.append(None)
            continue
        mask = open_faces & here
        sets = intersection(centre[mask], half[mask])
        if not mask.any():  # only unwindable faces: no alpha admitted
            sets = np.empty((0, 2))
        intervals.append(sets)
        if len(sets):
            inside = (sets[:, 0] <= 0) & (sets[:, 1] >= 0)
            minimum[i] = 0.0 if inside.any() else np.abs(sets).min()
    return intervals, minimum


def section_points(vertices, faces, axis_point, axis_dir, station):
    """The points (k, 2) in the axis frame (e1, e2) where the plane perpendicular to
    the winding axis at the axial coordinate `station` cuts the edges of the faces,
    two per crossed face, and the index (k,) into `faces` of the face of each point.
    Vertices on the plane (within PLANE_TOL) count as above it, as in the spine."""
    a, e1, e2 = axis_frame(axis_dir)
    h = (vertices - axis_point) @ a - station
    above = h >= -PLANE_TOL
    side = above[faces]
    face = np.flatnonzero(side.any(axis=1) & ~side.all(axis=1))
    # The lone corner on its side of the plane; the plane cuts its two edges.
    side, f = side[face], faces[face]
    lone = np.argmax(side != (side.sum(axis=1, keepdims=True) >= 2), axis=1)
    k = np.arange(len(f))
    i0 = f[k, lone]
    points = []
    for i in (f[k, (lone + 1) % 3], f[k, (lone + 2) % 3]):
        t = h[i0] / (h[i0] - h[i])
        p = vertices[i0] + t[:, None] * (vertices[i] - vertices[i0]) - axis_point
        points.append(np.stack([p @ e1, p @ e2], axis=1))
    return np.concatenate(points), np.concatenate([face, face])


def region_depth(vertices, faces, region, n_regions, axis_point, axis_dir, planes):
    """Depth (n_regions,) in mm of each concave region: the largest distance of a
    region point below the convex hull of the mandrel cross-section through it, in
    the plane perpendicular to the winding axis. `region` (m,) is the region index of
    each face (-1: none); the region points are where the section planes at the axial
    coordinates `planes` cut the region's faces. NaN for a region no plane cuts.

    A point inside a convex polygon lies at the smallest distance to its edge lines
    below the boundary; scipy's ConvexHull gives the edge lines as n . x + b = 0 with
    unit n pointing out, so the depth of x is min(-(n . x + b))."""
    a = axis_frame(axis_dir)[0]
    axial = (vertices - axis_point) @ a
    lo, hi = axial[faces].min(axis=1), axial[faces].max(axis=1)
    depth = np.full(n_regions, np.nan)
    for s in planes:
        cut = np.flatnonzero((lo < s - PLANE_TOL) & (hi >= s - PLANE_TOL))
        label = region[cut]
        if (label < 0).all():
            continue
        points, face = section_points(vertices, faces[cut], axis_point, a, s)
        label = label[face]
        hull = ConvexHull(points)
        mine = label >= 0
        below = -(points[mine] @ hull.equations[:, :2].T + hull.equations[:, 2])
        here = np.full(n_regions, np.nan)
        np.fmax.at(here, label[mine], np.maximum(below.min(axis=1), 0.0))
        depth = np.fmax(depth, here)
    return depth


def blocked_alpha(centre, half):
    """Blocked winding angles of a region as intervals (k, 2) in [-90, 90] (deg): the
    complement of the intersection of the admissible sets of its faces."""
    sets = intersection(centre, half)
    bounds = np.concatenate([[-90.0], sets.ravel(), [90.0]]).reshape(-1, 2)
    return bounds[bounds[:, 1] > bounds[:, 0]]


def recommendation(centre, half, depth, min_depth):
    """The design options of a concave region (P2 Specs, Recommendation rules), from
    the admissible sets (centre, half-width) of its faces and its depth (mm):
    "wind" (only with alpha in the common admissible set), "fill" (to the convex
    hull) and "non-wind" (declare a non-wind area), in the order recommended.
    A bend region (shallower than min_depth, or not measured) is never filled; a
    region with an unwindable face (half NaN) has no common admissible set."""
    common = len(intersection(centre, half)) > 0
    if not depth >= min_depth:  # bend region
        return ("wind", "non-wind") if common else ("non-wind",)
    return ("wind", "fill") if common else ("fill", "non-wind")


@dataclass
class ConcaveRegion:
    """A listed concave region: connected restricted and unwindable faces."""

    number: int  # from 1, by spine station of its first face, then angle
    faces: np.ndarray  # (k,) face indices, sorted
    stations: tuple  # (first, last) spine station of its sections, mm
    angles: tuple  # (start, end) body angle about the axis, deg, end > start
    area: float  # mm^2
    depth: float  # mm below the convex hull of the cross-section; NaN: no
    # section plane cuts it (e.g. a face perpendicular to the axis)
    blocked: np.ndarray  # (k, 2) blocked alpha intervals in [-90, 90], deg
    admissible: np.ndarray  # (k, 2) alpha admitted by every face, deg
    options: tuple  # recommended options: "wind", "fill", "non-wind"
    bend: bool  # shallower than the minimum depth: never filled
    text: str  # the recommendation
    # (3,) STEP point for its number (viewer): the centroid of its face nearest to
    # the area-weighted centroid of its faces, so on the region also when curved
    label_point: np.ndarray


@dataclass
class MandrelAnalysis:
    """The mandrel analysis of a winding surface. Arrays per face (m,) or per spine
    section (s - 1,); section i lies between spine stations i and i + 1."""

    face_class: np.ndarray  # (m,) int8 class code, index into CLASSES
    face_area: np.ndarray  # (m,) mm^2
    # Admissible winding angles per face: alpha (deg, from the projected spine
    # tangent) is admitted where |wrap(alpha - alpha_centre)| <= alpha_half; 90 for
    # every alpha (windable), NaN for none (unwindable, non-wind area).
    alpha_centre: np.ndarray  # (m,) deg
    alpha_half: np.ndarray  # (m,) deg
    spine_stations: np.ndarray  # (s,) axial coordinate, mm
    # Per section: admissible alpha intervals (k, 2) in [-90, 90] deg of its windable
    # and restricted faces, empty if its other faces are all unwindable, None if it
    # lies entirely in the non-wind area; minimum non-bridging alpha, NaN for an
    # empty set or None.
    section_alpha: list
    section_min: np.ndarray  # (s - 1,) deg
    # Concave regions of at least MIN_REGION_AREA, numbered from 1.
    regions: list
    # mandrel_file, mesh_size, fit_radius of the surface; flatness_tol, edge_margin,
    # min_depth
    settings: dict

    def admits(self, alpha):
        """Mask (m,): the faces that admit the winding angle alpha (deg)."""
        return np.abs(wrap(alpha - self.alpha_centre)) <= self.alpha_half

    def face_intervals(self, face):
        """The admissible alpha of one face as intervals [(lo, hi), ...] in [-90, 90]."""
        sets = intersection(self.alpha_centre[[face]], self.alpha_half[[face]])
        return [(float(lo), float(hi)) for lo, hi in sets]

    def summary(self) -> str:
        """On-screen text: faces and area per class, the spine-section table
        (station range, admissible alpha, minimum non-bridging alpha; neighbouring
        sections with the same row joined, sections entirely in the non-wind area
        left out), the sections without an admissible alpha, the concave regions,
        the feature size not resolved."""
        settings = self.settings
        total = self.face_area.sum()
        mesh = f"planning mesh {settings['mesh_size']:g} mm"
        lines = [f"Mandrel analysis of {settings['mandrel_file']} ({mesh})"]
        for code, name in enumerate(CLASSES):
            mask = self.face_class == code
            area = self.face_area[mask].sum()
            lines.append(
                f"  {name}: {mask.sum()} faces, {area:.0f} mm² "
                f"({100 * area / total:.1f} %)"
            )
        rows = []  # [first station, last station, text, empty]; None: a gap
        stations = self.spine_stations
        for i, (sets, minimum) in enumerate(
            zip(self.section_alpha, self.section_min, strict=True)
        ):
            if sets is None:  # entirely non-wind: left out
                rows.append(None)
                continue
            text = _alpha_text(sets, minimum)
            if rows and rows[-1] is not None and rows[-1][2] == text:
                rows[-1][1] = stations[i + 1]
            else:
                rows.append([stations[i], stations[i + 1], text, len(sets) == 0])
        rows = [row for row in rows if row is not None]
        lines.append("  spine sections (admissible α from the spine tangent, deg):")
        lines += [f"    {lo:.1f} to {hi:.1f} mm: {text}" for lo, hi, text, _ in rows]
        empty = [f"{lo:.1f} to {hi:.1f} mm" for lo, hi, _, e in rows if e]
        lines.append(
            f"  sections without an admissible α: {'; '.join(empty) or 'none'}"
        )
        lines.append(
            f"  concave regions (from {MIN_REGION_AREA:g} mm², bend regions "
            f"shallower than {settings['min_depth']:g} mm): "
            f"{len(self.regions) or 'none'}"
        )
        for r in self.regions:
            kind = "bend region, " if r.bend else ""
            start, end = r.angles
            depth = "not measured" if np.isnan(r.depth) else f"{r.depth:.2f} mm"
            lines.append(
                f"    {r.number}: {kind}stations {r.stations[0]:.1f} to "
                f"{r.stations[1]:.1f} mm, angle {start:.0f}° to "
                f"{(end + 180) % 360 - 180:.0f}° ({end - start:.0f}° wide), area "
                f"{r.area:.0f} mm², depth {depth}, blocked α "
                f"{_interval_text(r.blocked, False)}: {r.text}"
            )
        lines.append(
            f"  features smaller than {settings['fit_radius']:.1f} mm (the fit "
            "radius) are not resolved"
        )
        lines.append(
            f"  flatness tolerance {settings['flatness_tol']:g} /mm, "
            f"edge margin {settings['edge_margin']:g} mm"
        )
        return "\n".join(lines)


MIN_REGION_AREA = 40.0  # mm^2: smaller concave regions are not listed


def _components(faces, mask):
    """Label (m,) of the edge-connected component of each face in mask, -1 outside;
    labels 0, 1, ... in order of their lowest face index."""
    _, corner_edge, _ = mesh_edges(faces)
    face = np.repeat(np.arange(len(faces)), 3)
    edge = corner_edge.ravel()
    keep = mask[face]
    face, edge = face[keep], edge[keep]
    order = np.argsort(edge, kind="stable")
    face, edge = face[order], edge[order]
    same = edge[1:] == edge[:-1]  # consecutive faces on one edge are linked
    graph = coo_matrix(
        (np.ones(same.sum()), (face[:-1][same], face[1:][same])),
        shape=(len(faces), len(faces)),
    )
    _, label = connected_components(graph, directed=False)
    roots, first = np.unique(label[mask], return_index=True)
    rank = np.empty(len(roots), dtype=np.int64)
    rank[np.argsort(first)] = np.arange(len(roots))
    out = np.full(len(faces), -1, dtype=np.int64)
    out[mask] = rank[np.searchsorted(roots, label[mask])]
    return out


def _angle_range(angles):
    """(start, end) in deg of the shortest arc that holds all angles: the circle
    minus its largest gap; start in [-180, 180), end > start."""
    a = np.sort(np.mod(angles + 180.0, 360.0) - 180.0)
    gaps = np.diff(np.concatenate([a, [a[0] + 360.0]]))
    i = int(np.argmax(gaps))
    start = a[(i + 1) % len(a)]
    return float(start), float(start + 360.0 - gaps[i])


def _interval_text(sets, inward):
    """Intervals as text in whole degrees, rounded inwards (admitted angles) or
    outwards (blocked angles), so that every shown angle has that property."""
    if len(sets) == 0:
        return "none"
    parts = []
    for lo, hi in sets:
        a, b = (np.ceil(lo), np.floor(hi)) if inward else (np.floor(lo), np.ceil(hi))
        parts.append(f"[{a:.0f}, {b:.0f}]" if a <= b else f"[{lo:.1f}, {hi:.1f}]")
    return " ∪ ".join(parts)


def _alpha_text(sets, minimum):
    """Row text of a section: its admissible alpha (rounded inwards to whole
    degrees, so a shown angle is admitted) and the minimum non-bridging alpha."""
    if len(sets) == 0:
        return "α none, minimum non-bridging α none"
    if len(sets) == 1 and sets[0, 0] == -90.0 and sets[0, 1] == 90.0:
        return "all α, minimum non-bridging α 0°"
    alpha = _interval_text(sets, True)
    return f"α {alpha}, minimum non-bridging α {np.ceil(minimum):.0f}°"


def _label_point(centroids, area):
    """The centroid (3,) of the face nearest to the area-weighted centroid of the
    faces (centroids (k, 3), areas (k,))."""
    mean = np.average(centroids, axis=0, weights=area)
    return centroids[np.argmin(np.linalg.norm(centroids - mean, axis=1))]


def _recommendation_text(options, admissible, depth, area):
    text = {
        "wind": f"wind only with α in {_interval_text(admissible, True)}",
        "fill": f"fill to the convex hull (depth {depth:.2f} mm, area {area:.0f} mm²)",
        "non-wind": "declare a non-wind area",
    }
    return " or ".join(text[o] for o in options)


def concave_regions(surface, face_class, centre, half, face_area, min_depth):
    """The listed concave regions of the surface (P2 Specs, Concave regions)."""
    concave = (face_class == RESTRICTED) | (face_class == UNWINDABLE)
    label = _components(surface.faces, concave)
    n = label.max() + 1
    area = np.bincount(label[concave], face_area[concave], minlength=n)
    listed = area >= MIN_REGION_AREA
    a, e1, e2 = axis_frame(surface.axis_dir)
    centroids = surface.vertices[surface.faces].mean(axis=1)
    rel = centroids - surface.axis_point
    body = np.degrees(np.arctan2(rel @ e2, rel @ e1))
    stations = np.asarray(surface.spine_stations, float)
    by_label = np.argsort(label, kind="stable")
    bounds = np.searchsorted(label[by_label], np.arange(n + 1))
    groups = np.split(by_label, bounds)[1:-1]
    keys = []
    for i in np.flatnonzero(listed):
        start = _angle_range(body[groups[i]])[0]
        keys.append((surface.face_section[groups[i]].min(), start, groups[i][0], i))
    order = [k[-1] for k in sorted(keys)]
    # Depth of the listed regions, at section planes every half planning mesh size
    # over the spine (where the cross-section is closed) that cut a listed region.
    region = np.full(len(label), -1)
    for number, i in enumerate(order):
        region[groups[i]] = number
    axial = (surface.vertices - surface.axis_point) @ a
    spacing = surface.settings["mesh_size"] / 2
    planes = np.arange(stations[0], stations[-1] + spacing / 2, spacing)
    tri = axial[surface.faces[region >= 0]]
    lo, hi = tri.min(axis=1), tri.max(axis=1)
    planes = planes[[((lo < s) & (hi >= s)).any() for s in planes]]
    depth = region_depth(
        surface.vertices,
        surface.faces,
        region,
        len(order),
        surface.axis_point,
        surface.axis_dir,
        planes,
    )
    regions = []
    for number, i in enumerate(order):
        f = groups[i]
        sections = surface.face_section[f]
        options = recommendation(centre[f], half[f], depth[number], min_depth)
        admissible = intersection(centre[f], half[f])
        regions.append(
            ConcaveRegion(
                number=number + 1,
                faces=f,
                stations=(
                    float(stations[sections.min()]),
                    float(stations[sections.max() + 1]),
                ),
                angles=_angle_range(body[f]),
                area=float(area[i]),
                depth=float(depth[number]),
                blocked=blocked_alpha(centre[f], half[f]),
                admissible=admissible,
                options=options,
                bend="fill" not in options,
                text=_recommendation_text(options, admissible, depth[number], area[i]),
                label_point=_label_point(centroids[f], face_area[f]),
            )
        )
    return regions


def analyse(
    surface, flatness_tol=FLATNESS_TOL, edge_margin=EDGE_MARGIN, min_depth=0.5
) -> MandrelAnalysis:
    """Analyse the P1 surface as it is given (no remeshing): the windability class
    and admissible winding angles of every face, per spine section the admissible
    angles and the minimum non-bridging winding angle, and the concave regions with
    their design recommendations. `flatness_tol` (1/mm): curvatures up to it count
    as flat; `edge_margin` (mm): faces this close to a surface edge take the class
    and angles of the nearest interior face; `min_depth` (mm): shallower concave
    regions are bend regions, never recommended for a fill."""
    face_class, centre, half = windability(
        surface.vertices,
        surface.faces,
        surface.k1,
        surface.k2,
        surface.d1,
        surface.face_normals,
        surface.face_tangents,
        surface.nonwind,
        surface.surface_edges,
        flatness_tol,
        edge_margin,
    )
    stations = np.asarray(surface.spine_stations, float)
    sections, minimum = section_alpha(
        face_class, centre, half, surface.face_section, len(stations) - 1
    )
    area = face_areas(surface.vertices, surface.faces)
    settings = {
        key: surface.settings[key]
        for key in ("mandrel_file", "mesh_size", "fit_radius")
    }
    settings.update(
        flatness_tol=float(flatness_tol),
        edge_margin=float(edge_margin),
        min_depth=float(min_depth),
    )
    return MandrelAnalysis(
        face_class=face_class,
        face_area=area,
        alpha_centre=centre,
        alpha_half=half,
        spine_stations=stations,
        section_alpha=sections,
        section_min=minimum,
        regions=concave_regions(surface, face_class, centre, half, area, min_depth),
        settings=settings,
    )
