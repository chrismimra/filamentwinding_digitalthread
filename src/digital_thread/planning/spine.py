"""Spine of the winding surface (notebook 02, P1).

Copy of the notebook cell `# Spine` (kept identical by the reference test):
spine stations at a fixed axial spacing, the area centroid of the closed outer
loop where the plane perpendicular to the winding axis cuts the surface, a
smoothing spline through the centroids (extended linearly beyond the end
stations), the spine tangent and the spine section per face.
"""

import numpy as np
from scipy.interpolate import make_smoothing_spline
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

PLANE_TOL = 1e-6  # mm: vertices this close to a section plane count as on it


def axis_frame(axis_dir):
    """Unit vectors e1, e2 normal to the winding axis; (e1, e2, axis) is right-handed."""
    a = np.asarray(axis_dir, dtype=float)
    a = a / np.linalg.norm(a)
    zero = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = zero - (zero @ a) * a
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(a, e1)


def section_centroid(vertices, faces, axis_point, axis_dir, station):
    """Area centroid (x, y) in the axis frame (e1, e2) of the closed outer loop where
    the plane perpendicular to the winding axis at the axial coordinate `station`
    cuts the mesh; None if the outer loop is open (it ends at a surface edge).

    Every face the plane crosses gives one segment, oriented counter-clockwise
    about the axis by its outward normal, so the shoelace sums need no ordering of
    the loop. Loops are connected segments; the outer loop is the longest. Inner
    loops (e.g. a shaft tube hidden inside the body) are ignored. Vertices on the
    plane (within PLANE_TOL, e.g. a flat end face of the mandrel) count as above
    it, so the cut is taken just below the station.
    """
    a = np.asarray(axis_dir, dtype=float)
    a = a / np.linalg.norm(a)
    e1, e2 = axis_frame(a)
    h = (vertices - axis_point) @ a - station
    above = h >= -PLANE_TOL
    side = above[faces]
    f = faces[side.any(axis=1) & ~side.all(axis=1)]
    if len(f) == 0:
        return None
    # The lone corner on its side of the plane; the plane cuts its two edges.
    side = above[f]
    lone = np.argmax(side != (side.sum(axis=1, keepdims=True) >= 2), axis=1)
    k = np.arange(len(f))
    i0, i1, i2 = f[k, lone], f[k, (lone + 1) % 3], f[k, (lone + 2) % 3]

    def crossing(i, j):
        t = h[i] / (h[i] - h[j])
        return vertices[i] + t[:, None] * (vertices[j] - vertices[i])

    p, q = crossing(i0, i1), crossing(i0, i2)
    n = np.cross(
        vertices[f[:, 1]] - vertices[f[:, 0]], vertices[f[:, 2]] - vertices[f[:, 0]]
    )
    flip = np.sum((q - p) * np.cross(a, n), axis=1) < 0
    p[flip], q[flip] = q[flip], p[flip].copy()

    # Loops: crossed edges are the nodes, each segment links its two edges.
    m = len(vertices)
    keys = np.concatenate(
        [
            np.minimum(i0, i1) * m + np.maximum(i0, i1),
            np.minimum(i0, i2) * m + np.maximum(i0, i2),
        ]
    )
    nodes, idx = np.unique(keys, return_inverse=True)
    a_node, b_node = idx[: len(f)], idx[len(f) :]
    graph = coo_matrix(
        (np.ones(len(f)), (a_node, b_node)), shape=(len(nodes), len(nodes))
    )
    _, label = connected_components(graph, directed=False)
    degree = np.bincount(idx, minlength=len(nodes))
    loop = label[a_node]
    length = np.bincount(loop, np.linalg.norm(q - p, axis=1))
    outer = np.argmax(length)
    if (degree[label == outer] != 2).any():
        return None

    # Shoelace area and area centroid of the outer loop in the plane (e1, e2).
    P = np.stack([(p - axis_point) @ e1, (p - axis_point) @ e2], axis=1)[loop == outer]
    Q = np.stack([(q - axis_point) @ e1, (q - axis_point) @ e2], axis=1)[loop == outer]
    cross = P[:, 0] * Q[:, 1] - Q[:, 0] * P[:, 1]
    area = cross.sum() / 2
    return np.sum((P + Q) * cross[:, None], axis=0) / (6 * area)


def spine_curve(stations, centroids, axis_point, axis_dir):
    """The spine as a function of the axial coordinate: a smoothing spline (GCV,
    scipy's make_smoothing_spline) through the station centroids, extended
    linearly beyond the first and last station. Returns curve(axial) -> (points
    (k, 3), unit tangents (k, 3)); the tangents point along the winding axis."""
    a = np.asarray(axis_dir, dtype=float)
    a = a / np.linalg.norm(a)
    e1, e2 = axis_frame(a)
    if len(stations) < 5:
        raise ValueError(f"the spine needs at least 5 stations, found {len(stations)}")
    rel = np.asarray(centroids) - axis_point
    offset = make_smoothing_spline(stations, np.stack([rel @ e1, rel @ e2], axis=1))
    slope = offset.derivative()
    first, last = stations[0], stations[-1]

    def curve(axial):
        x = np.atleast_1d(np.asarray(axial, dtype=float))
        inside = np.clip(x, first, last)
        d = slope(inside)
        o = offset(inside) + (x - inside)[:, None] * d
        points = axis_point + x[:, None] * a + o[:, :1] * e1 + o[:, 1:] * e2
        tangents = a + d[:, :1] * e1 + d[:, 1:] * e2
        return points, tangents / np.linalg.norm(tangents, axis=1, keepdims=True)

    return curve


def spine(vertices, faces, axis_point, axis_dir, station_spacing):
    """Spine of the winding surface: stations (s,) on the multiples of the spacing
    whose section has a closed outer loop, their area centroids (s, 3), the spine
    tangents there (s, 3), the spine tangent at each face centroid's axial
    coordinate (m, 3) and each face's spine section (m,): section i lies between
    stations i and i + 1; faces beyond the end stations join the end sections."""
    a = np.asarray(axis_dir, dtype=float)
    a = a / np.linalg.norm(a)
    e1, e2 = axis_frame(a)
    axial = (vertices - axis_point) @ a
    lo, hi = axial[faces].min(axis=1), axial[faces].max(axis=1)
    stations, local = [], []
    first = np.ceil(axial.min() / station_spacing)
    last = np.floor(axial.max() / station_spacing)
    for s in np.arange(first, last + 1) * station_spacing:
        # The faces the plane can cut (as in section_centroid).
        cut = faces[(lo < s - PLANE_TOL) & (hi >= s - PLANE_TOL)]
        c = section_centroid(vertices, cut, axis_point, a, s)
        if c is not None:
            stations.append(s)
            local.append(c)
    stations, local = np.array(stations), np.array(local).reshape(-1, 2)
    centroids = (
        axis_point + stations[:, None] * a + local[:, :1] * e1 + local[:, 1:] * e2
    )
    curve = spine_curve(stations, centroids, axis_point, a)
    face_axial = (vertices[faces].mean(axis=1) - axis_point) @ a
    section = np.searchsorted(stations, face_axial, side="right") - 1
    return (
        stations,
        centroids,
        curve(stations)[1],
        curve(face_axial)[1],
        np.clip(section, 0, len(stations) - 2),
    )
