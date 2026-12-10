"""Mandrel analysis (notebook 02, P2): where the planning mesh can be wound.

Copy of the notebook cell `# Windability` (kept identical by the reference test):
the windability class and admissible winding angles per face from the principal
curvatures with the flatness tolerance, faces near surface edges from the nearest
interior face, non-wind faces from the P1 mask; per spine section the admissible
angles and the minimum non-bridging winding angle. Package only: `MandrelAnalysis`,
`analyse` and the summary.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from digital_thread.planning.curvature import face_areas

WINDABLE, RESTRICTED, UNWINDABLE, NONWIND = 0, 1, 2, 3
CLASSES = ("windable", "restricted", "unwindable", "non-wind area")  # by class code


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
    bridges where k_n > tol, so the saddle's non-bridging directions are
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
    restricted faces (intersection; None for a section without such faces) and the
    minimum non-bridging winding angle (s,): the smallest |alpha| of that set (Man et
    al. 2025), NaN for an empty set or no faces."""
    open_faces = (classes == WINDABLE) | (classes == RESTRICTED)
    intervals, minimum = [], np.full(n_sections, np.nan)
    for i in range(n_sections):
        mask = open_faces & (face_section == i)
        if not mask.any():
            intervals.append(None)
            continue
        sets = intersection(centre[mask], half[mask])
        intervals.append(sets)
        if len(sets):
            inside = (sets[:, 0] <= 0) & (sets[:, 1] >= 0)
            minimum[i] = 0.0 if inside.any() else np.abs(sets).min()
    return intervals, minimum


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
    # and restricted faces, None if it has none; minimum non-bridging alpha, NaN for
    # an empty set or no such faces.
    section_alpha: list
    section_min: np.ndarray  # (s - 1,) deg
    # mandrel_file, mesh_size, fit_radius of the surface; flatness_tol, edge_margin
    settings: dict

    def admits(self, alpha):
        """Mask (m,): the faces that admit the winding angle alpha (deg)."""
        return np.abs(wrap(alpha - self.alpha_centre)) <= self.alpha_half

    def face_intervals(self, face):
        """The admissible alpha of one face as intervals [(lo, hi), ...] in [-90, 90]."""
        sets = intersection(self.alpha_centre[[face]], self.alpha_half[[face]])
        return [(float(lo), float(hi)) for lo, hi in sets]


def analyse(surface, flatness_tol=0.0005, edge_margin=2.0) -> MandrelAnalysis:
    """Analyse the P1 surface as it is given (no remeshing): the windability class
    and admissible winding angles of every face, and per spine section the
    admissible angles and the minimum non-bridging winding angle. `flatness_tol`
    (1/mm): curvatures up to it count as flat; `edge_margin` (mm): faces this close
    to a surface edge take the class and angles of the nearest interior face."""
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
    settings = {
        key: surface.settings[key]
        for key in ("mandrel_file", "mesh_size", "fit_radius")
    }
    settings.update(flatness_tol=float(flatness_tol), edge_margin=float(edge_margin))
    return MandrelAnalysis(
        face_class=face_class,
        face_area=face_areas(surface.vertices, surface.faces),
        alpha_centre=centre,
        alpha_half=half,
        spine_stations=stations,
        section_alpha=sections,
        section_min=minimum,
        settings=settings,
    )


def _alpha_text(sets, minimum):
    """Row text of a section: its admissible alpha (rounded inwards to whole
    degrees, so a shown angle is admitted) and the minimum non-bridging alpha."""
    if sets is None:
        return "no windable or restricted face"
    if len(sets) == 0:
        return "α none, minimum non-bridging α none"
    if len(sets) == 1 and sets[0, 0] == -90.0 and sets[0, 1] == 90.0:
        return "all α, minimum non-bridging α 0°"
    parts = []
    for lo, hi in sets:
        lo_in, hi_in = np.ceil(lo), np.floor(hi)
        parts.append(
            f"[{lo_in:.0f}, {hi_in:.0f}]" if lo_in <= hi_in else f"[{lo:.1f}, {hi:.1f}]"
        )
    return f"α {' ∪ '.join(parts)}, minimum non-bridging α {np.ceil(minimum):.0f}°"


def summary(analysis: MandrelAnalysis) -> str:
    """On-screen text: faces and area per class, the spine-section table (station
    range, admissible alpha, minimum non-bridging alpha; neighbouring sections with
    the same row joined), the sections without an admissible alpha, the feature size
    not resolved."""
    settings = analysis.settings
    total = analysis.face_area.sum()
    mesh = f"planning mesh {settings['mesh_size']:g} mm"
    lines = [f"Mandrel analysis of {settings['mandrel_file']} ({mesh})"]
    for code, name in enumerate(CLASSES):
        mask = analysis.face_class == code
        area = analysis.face_area[mask].sum()
        lines.append(
            f"  {name}: {mask.sum()} faces, {area:.0f} mm² ({100 * area / total:.1f} %)"
        )
    rows = []  # [first station, last station, text, empty]
    stations = analysis.spine_stations
    for i, (sets, minimum) in enumerate(
        zip(analysis.section_alpha, analysis.section_min, strict=True)
    ):
        text = _alpha_text(sets, minimum)
        if rows and rows[-1][2] == text:
            rows[-1][1] = stations[i + 1]
        else:
            empty = sets is not None and len(sets) == 0
            rows.append([stations[i], stations[i + 1], text, empty])
    lines.append("  spine sections (admissible α from the spine tangent, deg):")
    lines += [f"    {lo:.1f} to {hi:.1f} mm: {text}" for lo, hi, text, _ in rows]
    empty = [f"{lo:.1f} to {hi:.1f} mm" for lo, hi, _, e in rows if e]
    lines.append(f"  sections without an admissible α: {'; '.join(empty) or 'none'}")
    lines.append(
        f"  features smaller than {settings['fit_radius']:.1f} mm (the fit radius) "
        "are not resolved"
    )
    lines.append(
        f"  flatness tolerance {settings['flatness_tol']:g} /mm, "
        f"edge margin {settings['edge_margin']:g} mm"
    )
    return "\n".join(lines)
