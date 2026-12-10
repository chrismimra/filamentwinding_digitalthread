"""Build-up record of the winding surface (notebook 02, P1).

Copy of the notebook cell `# Build-up` (kept identical by the reference test):
per face the accumulated thickness and tow count; a tow adds its thickness to the
faces whose centroid lies within half the tow width of its path (centroid in
band). The surface for the next tow is the bare planning mesh offset along the
vertex normals by the accumulated thickness, smoothed over about one tow width;
normals are recomputed and the principal curvatures updated analytically
(k' = k / (1 - k t), concave positive), not refitted.
"""

import numpy as np
from scipy.spatial import cKDTree

from digital_thread.planning.curvature import (
    batches,
    face_areas,
    face_normals,
    neighbours,
    vertex_normals,
)


def band_faces(vertices, faces, polyline, width):
    """Mask (m,): the faces whose centroid lies within width / 2 of the polyline
    (p, 3), by the Euclidean distance to its segments: the centroid-in-band rule
    of the P1 Specs (Build-up record)."""
    polyline = np.asarray(polyline, dtype=float).reshape(-1, 3)
    a, b = (polyline[:-1], polyline[1:]) if len(polyline) > 1 else (polyline,) * 2
    centroids = vertices[faces].mean(axis=1)
    # Candidates: centroids within half a segment plus half the width of its midpoint.
    reach = np.linalg.norm(b - a, axis=1) / 2 + width / 2
    near = cKDTree(centroids).query_ball_point((a + b) / 2, reach)
    face = np.concatenate([np.asarray(n, dtype=np.int64) for n in near])
    seg = np.repeat(np.arange(len(a)), [len(n) for n in near])
    ab = b[seg] - a[seg]
    t = np.sum((centroids[face] - a[seg]) * ab, axis=1)
    t = np.clip(t / np.maximum(np.sum(ab * ab, axis=1), 1e-300), 0.0, 1.0)
    d = np.linalg.norm(centroids[face] - a[seg] - t[:, None] * ab, axis=1)
    inside = np.zeros(len(faces), dtype=bool)
    inside[face[d <= width / 2]] = True
    return inside


def add_tow(thickness, tow_count, vertices, faces, polyline, width, tow_thickness):
    """The build-up record (thickness (m,) mm, tow count (m,)) after one tow of the
    given width and thickness laid along the polyline: +tow_thickness and +1 tow on
    the faces in its band."""
    band = band_faces(vertices, faces, polyline, width)
    return thickness + tow_thickness * band, tow_count + band


def vertex_thickness(vertices, faces, thickness, width):
    """Face thickness interpolated to the vertices and smoothed over about one tow
    width: per vertex the area-weighted mean thickness of the faces whose centroid
    lies within width / 2 of it (a disc one tow wide); where no centroid is that
    close (a coarse mesh), of the faces around the vertex."""
    area = face_areas(vertices, faces)
    tree = cKDTree(vertices[faces].mean(axis=1))
    padded_area = np.append(area, 0.0)
    padded_volume = np.append(area * thickness, 0.0)

    def disc(v):
        index = neighbours(tree, vertices[v], width / 2)
        return np.stack(
            [padded_volume[index].sum(axis=1), padded_area[index].sum(axis=1)], axis=1
        )

    volume, total = batches(disc, len(vertices)).T
    corner = faces.ravel()
    around = np.bincount(corner, np.repeat(area * thickness, 3), len(vertices))
    around_area = np.bincount(corner, np.repeat(area, 3), len(vertices))
    empty = total == 0
    volume[empty], total[empty] = around[empty], around_area[empty]
    return volume / total


def offset_surface(vertices, faces, vertex_normal, k1, k2, d1, thickness, width):
    """The surface for the next tow: vertices (n, 3), vertex normals (n, 3), face
    normals (m, 3), k1, k2 (m,) and d1 (m, 3) of the bare surface offset by the
    accumulated thickness (m,) along its vertex normals, smoothed over `width`.

    Normals are recomputed on the offset mesh (vertex normals as Fu et al. 2017
    eq. 14). The principal curvatures of a parallel surface at distance t along
    the normal are k / (1 - k t) with the concave-positive sign, with the same
    principal directions (do Carmo 1976, Differential Geometry of Curves and
    Surfaces, Sec. 3-5, exercise on parallel surfaces; convex cylinder r 50 offset
    by 0.1: -1/50 -> -1/50.1); t is the face's smoothed thickness. The map keeps
    the order k1 >= k2 while k t < 1; where it does not, k1 and k2 swap and d1 turns
    to the second principal direction. d1 is projected onto the new face plane.
    """
    t_vertex = vertex_thickness(vertices, faces, thickness, width)
    moved = vertices + t_vertex[:, None] * vertex_normal
    t = t_vertex[faces].mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        k1, k2 = k1 / (1 - k1 * t), k2 / (1 - k2 * t)
    swap = k1 < k2
    d = np.where(swap[:, None], np.cross(face_normals(vertices, faces), d1), d1)
    k1, k2 = np.where(swap, k2, k1), np.where(swap, k1, k2)
    normal = face_normals(moved, faces)
    d = d - np.sum(d * normal, axis=1, keepdims=True) * normal
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-300)
    return moved, vertex_normals(moved, faces), normal, k1, k2, d
