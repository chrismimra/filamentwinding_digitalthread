"""Normals and curvature of the winding surface (notebook 02, P1).

Copy of the notebook cell `# Curvature` (kept identical by the reference test):
vertex normals as Fu et al. 2017 eq. 14, per face a quadric fitted to the vertices
within the fit radius of the face centroid in the face's local frame, giving the
principal curvatures k1 >= k2 and the first principal direction d1, and the
Gaussian curvature by Gauss-Bonnet (Fu et al. 2017 eq. 34) as a cross-check.
Sign as in P2: positive where concave with the outward normal.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.spatial import cKDTree

CHUNK = 2048  # faces per batch of the quadric fit (bounds the memory)


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-300)


def corner_angles(vertices, faces):
    """Interior angle (m, 3) of each face at each of its corners."""
    tri = vertices[faces]
    a = _unit(np.roll(tri, -1, axis=1) - tri)  # corner i -> i + 1
    b = _unit(np.roll(tri, 1, axis=1) - tri)  # corner i -> i - 1
    return np.arccos(np.clip(np.sum(a * b, axis=2), -1.0, 1.0))


def face_normals(vertices, faces):
    """Unit outward face normals (right-hand rule)."""
    tri = vertices[faces]
    return _unit(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))


def face_areas(vertices, faces):
    """Area (m,) of each face: half the norm of the cross product of two sides."""
    tri = vertices[faces]
    return (
        np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        / 2
    )


def mesh_edges(faces):
    """Unique edges (e, 2) as (lower, higher) vertex index, the edge of each face
    corner (m, 3) and the number of faces per edge (e,); edge i of a face runs
    from corner i to corner i + 1. An edge with one face is an open edge."""
    pairs = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    n = int(faces.max()) + 1
    keys, inverse, counts = np.unique(
        pairs[:, 0] * n + pairs[:, 1], return_inverse=True, return_counts=True
    )
    edges = np.stack([keys // n, keys % n], axis=1)
    return edges, inverse.reshape(-1, 3), counts


def vertex_normals(vertices, faces):
    """Fu et al. 2017 eq. 14: the vertex normal is the sum of the normals of the
    faces around the vertex weighted by their angles at the vertex, normalised
    (the normal of straightest geodesics, Polthier & Schmies 1998)."""
    weighted = (
        corner_angles(vertices, faces)[:, :, None]
        * face_normals(vertices, faces)[:, None]
    )
    n = np.stack(
        [
            np.bincount(faces.ravel(), weighted[..., k].ravel(), len(vertices))
            for k in range(3)
        ],
        axis=1,
    )
    return _unit(n)


def face_frames(normals):
    """Tangent unit vectors t1, t2 per face; (t1, t2, normal) is right-handed."""
    t1 = _unit(np.cross(normals, np.eye(3)[np.argmin(np.abs(normals), axis=1)]))
    return t1, np.cross(normals, t1)


def neighbours(tree, points, radius):
    """Indices (k, j) of the tree points within the radius of each point, padded
    with len(tree.data); j is the largest count."""
    j = int(tree.query_ball_point(points, radius, return_length=True).max())
    _, index = tree.query(points, k=max(j, 1), distance_upper_bound=radius)
    return index.reshape(len(points), -1)


def batches(function, n):
    """function(slice) over batches of CHUNK items, run in parallel threads (numpy
    releases the GIL), results concatenated."""
    with ThreadPoolExecutor() as pool:
        return np.concatenate(
            list(pool.map(function, [slice(s, s + CHUNK) for s in range(0, n, CHUNK)]))
        )


def principal_curvatures(vertices, faces, vertex_normal, fit_radius):
    """Per face: k1 >= k2 and the first principal direction d1 (unit, in the face
    plane) of the quadric z = a x^2 + b x y + c y^2 + d x + e y + f fitted by least
    squares to the vertices within the fit radius of the face centroid, in the
    face's frame (t1, t2, outward face normal). Vertices whose normal faces away
    from the face (another sheet of the surface) are left out.

    Shape operator of the quadric at the origin: W = I^-1 II with the first and
    second fundamental forms I = [[1 + d^2, d e], [d e, 1 + e^2]] and
    II = [[2a, b], [b, 2c]] / sqrt(1 + d^2 + e^2) of the graph z = h(x, y) (do Carmo
    1976, Differential Geometry of Curves and Surfaces, Sec. 3-3: the Weingarten
    equations give dN = -I^-1 II in local coordinates); its eigenvalues are the
    principal curvatures, positive where the surface bends towards the normal
    (concave).
    """
    n = face_normals(vertices, faces)
    t1, t2 = face_frames(n)
    frame = np.stack([t1, t2, n], axis=2)  # columns: local x, y, z axes
    centroids = vertices[faces].mean(axis=1)
    tree = cKDTree(vertices)
    padded = np.vstack([vertices, np.zeros((1, 3))])
    padded_normal = np.vstack([vertex_normal, np.zeros((1, 3))])

    def fit(f):
        """Shape operator W (k, 2, 2) of the faces f (a slice)."""
        index = neighbours(tree, centroids[f], fit_radius)
        # Local coordinates scaled by the fit radius (well conditioned).
        local = (padded[index] - centroids[f, None]) @ frame[f] / fit_radius
        x, y, z = local[..., 0], local[..., 1], local[..., 2]
        use = (index < len(vertices)) & (
            np.sum(padded_normal[index] * n[f, None], axis=2) > 0
        )
        A = np.stack([x * x, x * y, y * y, x, y, use], axis=2) * use[..., None]
        At = A.transpose(0, 2, 1)
        q = np.linalg.solve(At @ A + 1e-12 * np.eye(6), At @ z[..., None])[..., 0]
        a, b, c = q[:, 0] / fit_radius, q[:, 1] / fit_radius, q[:, 2] / fit_radius
        d, e = q[:, 3], q[:, 4]
        first = np.stack([1 + d * d, d * e, d * e, 1 + e * e], axis=1).reshape(-1, 2, 2)
        second = np.stack([2 * a, b, b, 2 * c], axis=1).reshape(-1, 2, 2)
        second /= np.sqrt(1 + d * d + e * e)[:, None, None]
        return np.linalg.solve(first, second)  # W = I^-1 II

    W = batches(fit, len(faces))
    mean = (W[:, 0, 0] + W[:, 1, 1]) / 2
    root = np.sqrt(np.maximum(mean**2 - np.linalg.det(W), 0.0))
    k1, k2 = mean + root, mean - root
    # Eigenvector of k1: the longer of the two rows of adj(W - k1 I); t1 at an umbilic.
    u = np.stack([W[:, 0, 1], k1 - W[:, 0, 0]], axis=1)
    v = np.stack([k1 - W[:, 1, 1], W[:, 1, 0]], axis=1)
    u = np.where(
        np.sum(v * v, 1, keepdims=True) > np.sum(u * u, 1, keepdims=True), v, u
    )
    u[np.linalg.norm(u, axis=1) < 1e-12] = [1.0, 0.0]
    d1 = _unit(u[:, :1] * t1 + u[:, 1:] * t2)
    return k1, k2, d1


def curvature(vertices, faces, fit_radius):
    """Vertex normals (n, 3), face normals (m, 3) and per face k1, k2 (m,) and the
    first principal direction d1 (m, 3) of the winding surface."""
    vertex_normal = vertex_normals(vertices, faces)
    k1, k2, d1 = principal_curvatures(vertices, faces, vertex_normal, fit_radius)
    return vertex_normal, face_normals(vertices, faces), k1, k2, d1


def gauss_bonnet(vertices, faces, radius):
    """Gaussian curvature per vertex by Gauss-Bonnet (Fu et al. 2017 eq. 34): the
    angle deficit 2 pi - sum of the corner angles over the vertex's area (a third of
    its faces' areas), summed over the interior vertices within the radius of the
    vertex (a geodesic disc's total curvature over its area), so that vertices
    added on flat facets, which carry no deficit, do not show as flat. NaN where the
    disc holds no interior vertex."""
    angle = np.bincount(
        faces.ravel(), corner_angles(vertices, faces).ravel(), len(vertices)
    )
    area = face_areas(vertices, faces)
    area = np.bincount(faces.ravel(), np.repeat(area / 3, 3), len(vertices))
    # Boundary vertices (on an edge with one face) have no deficit: left out.
    edges, _, count = mesh_edges(faces)
    interior = np.ones(len(vertices), dtype=bool)
    interior[edges[count == 1].ravel()] = False
    deficit = np.append(np.where(interior, 2 * np.pi - angle, 0.0), 0.0)
    area = np.append(np.where(interior, area, 0.0), 0.0)
    tree = cKDTree(vertices)

    def disc(v):
        index = neighbours(tree, vertices[v], radius)
        with np.errstate(invalid="ignore", divide="ignore"):
            return deficit[index].sum(axis=1) / area[index].sum(axis=1)

    return batches(disc, len(vertices))
