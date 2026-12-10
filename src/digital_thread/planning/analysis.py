"""Mandrel analysis (notebook 02, P2): where the planning mesh can be wound.

Copy of the notebook cell `# Windability` (kept identical by the reference test):
the windability class per face from the principal curvatures with the flatness
tolerance, faces near surface edges from the nearest interior face, non-wind faces
from the P1 mask. Package only: `MandrelAnalysis`, `analyse` and the summary.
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


def windability(vertices, faces, k1, k2, nonwind, edges, tol, margin):
    """Class code (m,) of each face: the curvature class, faces within margin of a
    surface edge from the nearest interior face (by centroid), non-wind faces
    NONWIND."""
    classes = curvature_class(k1, k2, tol)
    near = near_edges(vertices, faces, edges, margin)
    if near.any() and not near.all():
        centroids = vertices[faces].mean(axis=1)
        nearest = cKDTree(centroids[~near]).query(centroids[near])[1]
        classes[near] = classes[~near][nearest]
    classes[nonwind] = NONWIND
    return classes


@dataclass
class MandrelAnalysis:
    """The mandrel analysis of a winding surface. Arrays per face (m,)."""

    face_class: np.ndarray  # (m,) int8 class code, index into CLASSES
    face_area: np.ndarray  # (m,) mm^2
    # mandrel_file, mesh_size, fit_radius of the surface; flatness_tol, edge_margin
    settings: dict


def analyse(surface, flatness_tol=0.0005, edge_margin=2.0) -> MandrelAnalysis:
    """Analyse the P1 surface as it is given (no remeshing): the windability class
    of every face. `flatness_tol` (1/mm): curvatures up to it count as flat;
    `edge_margin` (mm): faces this close to a surface edge take the class of the
    nearest interior face."""
    face_class = windability(
        surface.vertices,
        surface.faces,
        surface.k1,
        surface.k2,
        surface.nonwind,
        surface.surface_edges,
        flatness_tol,
        edge_margin,
    )
    settings = {
        key: surface.settings[key]
        for key in ("mandrel_file", "mesh_size", "fit_radius")
    }
    settings.update(flatness_tol=float(flatness_tol), edge_margin=float(edge_margin))
    return MandrelAnalysis(
        face_class=face_class,
        face_area=face_areas(surface.vertices, surface.faces),
        settings=settings,
    )


def summary(analysis: MandrelAnalysis) -> str:
    """On-screen text: faces and area per class, the feature size not resolved."""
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
    lines.append(
        f"  features smaller than {settings['fit_radius']:.1f} mm (the fit radius) "
        "are not resolved"
    )
    lines.append(
        f"  flatness tolerance {settings['flatness_tol']:g} /mm, "
        f"edge margin {settings['edge_margin']:g} mm"
    )
    return "\n".join(lines)
