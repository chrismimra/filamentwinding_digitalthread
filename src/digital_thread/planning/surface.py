"""Winding surface (notebook 02, P1): mandrel file, winding axis, non-wind radius
-> the planning mesh with everything later slices rely on.

Package only (not in the notebook): remeshing, visibility, non-wind mask, surface
edges, file I/O and the summary. Spine, curvature and build-up are copies of notebook cells
and fill the optional fields of `Surface` (None until computed).

Frame and units as in notebook 01: the STEP frame of the mandrel, mm.
"""

import hashlib
import json
from dataclasses import dataclass, field, fields, replace
from math import dist
from pathlib import Path

import numpy as np

from digital_thread.planning import buildup
from digital_thread.planning.curvature import curvature
from digital_thread.planning.spine import spine

TOW_WIDTH = 6.35  # mm, material default; sets the default fit radius
STEP_SUFFIXES = {".step", ".stp"}
# Visibility test: a face is visible if most of these rays escape.
VISIBILITY_RAYS = 15  # fixed directions, odd so there is no tie
VISIBILITY_CONE = 30.0  # degrees, half-angle of the cone about the outward normal
VISIBILITY_OFFSET = 0.01  # mm, ray origins lie this far off the face


@dataclass
class Surface:
    """The winding surface. Arrays per vertex (n, ...) or per face (m, ...).

    Optional fields are None until the slice that computes them exists; `save`
    and `load` handle every field generically (arrays in the NPZ, the rest as
    JSON), so a new field needs only its declaration here.
    """

    vertices: np.ndarray  # (n, 3) mm, planning mesh
    faces: np.ndarray  # (m, 3) vertex indices, outward winding
    axis_point: np.ndarray  # (3,) winding axis
    axis_dir: np.ndarray  # (3,) unit; the mandrel turns counter-clockwise about it
    nonwind: np.ndarray  # (m,) bool: face centroid within r_nonwind of the axis
    surface_edges: np.ndarray  # (k, 2) vertex indices of open edges outside it
    settings: dict  # mandrel_file, r_nonwind, mesh_size, fit_radius, station_spacing
    input_hash: str  # of the mandrel file's bytes, the axis and the settings
    dropped: list = field(default_factory=list)  # dropped CAD surface tags (STEP)
    # Curvature (ticket 4)
    vertex_normals: np.ndarray | None = None  # (n, 3) Fu et al. 2017 eq. 14
    face_normals: np.ndarray | None = None  # (m, 3) unit, of the planar faces
    k1: np.ndarray | None = None  # (m,) 1/mm, concave positive, k1 >= k2
    k2: np.ndarray | None = None  # (m,)
    d1: np.ndarray | None = None  # (m, 3) first principal direction, in the face
    # Spine (ticket 3)
    spine_stations: np.ndarray | None = None  # (s,) axial coordinate
    spine_centroids: np.ndarray | None = None  # (s, 3)
    spine_tangents: np.ndarray | None = None  # (s, 3)
    face_tangents: np.ndarray | None = None  # (m, 3) spine tangent at the face
    face_section: np.ndarray | None = None  # (m,) spine section index
    # Build-up record (ticket 5)
    thickness: np.ndarray | None = None  # (m,) mm
    tow_count: np.ndarray | None = None  # (m,)

    def add_tow(self, polyline, width, thickness):
        """Record one tow of the given width and thickness (mm) laid along the
        polyline (p, 3): the faces whose centroid lies within width / 2 of it get
        +thickness and +1 tow. Returns the face mask of its band."""
        m = len(self.faces)
        before = np.zeros(m) if self.thickness is None else self.thickness
        count = np.zeros(m, np.int64) if self.tow_count is None else self.tow_count
        self.thickness, self.tow_count = buildup.add_tow(
            before, count, self.vertices, self.faces, polyline, width, thickness
        )
        return self.tow_count != count

    def offset_surface(self, width=TOW_WIDTH) -> "Surface":
        """A new Surface for the next tow: this (bare) surface offset along its
        vertex normals by the recorded thickness, smoothed over `width` (about one
        tow width); normals recomputed, curvatures updated analytically. Faces,
        spine, non-wind mask, surface edges and the record are unchanged. Call it
        on the bare surface, which keeps the record; the offset is not cumulative."""
        m = len(self.faces)
        thickness = np.zeros(m) if self.thickness is None else self.thickness
        vertices, vertex_normals, face_normals, k1, k2, d1 = buildup.offset_surface(
            self.vertices,
            self.faces,
            self.vertex_normals,
            self.k1,
            self.k2,
            self.d1,
            thickness,
            width,
        )
        return replace(
            self,
            vertices=vertices,
            vertex_normals=vertex_normals,
            face_normals=face_normals,
            k1=k1,
            k2=k2,
            d1=d1,
            thickness=thickness.copy(),
            tow_count=None if self.tow_count is None else self.tow_count.copy(),
        )

    def save(self, path):
        """Write the surface as one NPZ file (`surface.npz` in the plan folder)."""
        arrays, meta = {}, {}
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, np.ndarray):
                arrays[f.name] = value
            else:
                meta[f.name] = value
        np.savez_compressed(path, meta=np.array(json.dumps(meta)), **arrays)

    @classmethod
    def load(cls, path) -> "Surface":
        with np.load(path) as data:
            values = {k: data[k] for k in data.files if k != "meta"}
            values.update(json.loads(str(data["meta"])))
        return cls(**values)


def build_surface(
    mandrel_file, axis, r_nonwind, mesh_size=5, fit_radius=None, station_spacing=5
) -> Surface:
    """The winding surface of a mandrel (STEP or STL).

    Only the faces a tow can touch are kept (visibility test: most rays in a cone
    about the outward normal escape); on STEP whole CAD surfaces are kept or
    dropped, by area majority of their faces, and the dropped ones are listed.
    Normals, principal curvatures (quadric fit within the fit radius) and the
    spine are computed on the winding surface.
    `axis` is (point, direction) or the folder of a calibration bundle (its
    `calibration.json` gives `axis_point` and `axis_dir`). `r_nonwind` is the
    radius of the non-wind cylinder around the axis (None: no non-wind area).
    `fit_radius` defaults to max(tow width / 2, 2 * mesh size).
    """
    mandrel_file = Path(mandrel_file)
    point, direction = _axis(axis)
    if fit_radius is None:
        fit_radius = max(TOW_WIDTH / 2, 2 * mesh_size)
    settings = {
        "mandrel_file": mandrel_file.name,
        "r_nonwind": None if r_nonwind is None else float(r_nonwind),
        "mesh_size": float(mesh_size),
        "fit_radius": float(fit_radius),
        "station_spacing": float(station_spacing),
    }
    suffix = mandrel_file.suffix.lower()
    if suffix in STEP_SUFFIXES:
        vertices, faces, tags = _read_step(mandrel_file, mesh_size)
        scene = vertices, faces
    elif suffix == ".stl":
        scene = _read_stl(mandrel_file)
        vertices, faces = _split_long_edges(*scene, mesh_size)
        tags = None
    else:
        raise ValueError(f"mandrel must be STEP or STL, not {mandrel_file.name}")
    keep, dropped = _winding_faces(vertices, faces, tags, scene)
    vertices, faces = _compact(vertices, faces[keep])

    nonwind = _nonwind(vertices, faces, point, direction, r_nonwind)
    vertex_normals, face_normals, k1, k2, d1 = curvature(vertices, faces, fit_radius)
    stations, centroids, tangents, face_tangents, face_section = spine(
        vertices, faces, point, direction, station_spacing
    )
    return Surface(
        vertices=vertices,
        faces=faces,
        axis_point=point,
        axis_dir=direction,
        nonwind=nonwind,
        surface_edges=_surface_edges(vertices, faces, point, direction, r_nonwind),
        settings=settings,
        input_hash=_input_hash(mandrel_file, point, direction, settings),
        dropped=dropped,
        vertex_normals=vertex_normals,
        face_normals=face_normals,
        k1=k1,
        k2=k2,
        d1=d1,
        spine_stations=stations,
        spine_centroids=centroids,
        spine_tangents=tangents,
        face_tangents=face_tangents,
        face_section=face_section,
        thickness=np.zeros(len(faces)),
        tow_count=np.zeros(len(faces), dtype=np.int64),
    )


def _axis(axis):
    """(point, unit direction) from (point, direction) or a calibration bundle."""
    if axis is None:
        raise ValueError(
            "no winding axis: give (point, direction) or a calibration bundle"
        )
    if isinstance(axis, (str, Path)):
        bundle = Path(axis)
        file = bundle if bundle.suffix == ".json" else bundle / "calibration.json"
        if not file.is_file():
            raise FileNotFoundError(
                f"no calibration bundle (calibration.json) at {axis}"
            )
        meta = json.loads(file.read_text(encoding="utf-8"))
        point, direction = meta["axis_point"], meta["axis_dir"]
    else:
        point, direction = axis
    point = np.asarray(point, dtype=float).reshape(3)
    direction = np.asarray(direction, dtype=float).reshape(3)
    return point, direction / np.linalg.norm(direction)


def _read_stl(file):
    """Vertices and faces of an STL, duplicate vertices merged."""
    import open3d as o3d

    mesh = o3d.io.read_triangle_mesh(str(file))
    mesh.remove_duplicated_vertices()
    faces = np.asarray(mesh.triangles, dtype=np.int64)
    if len(faces) == 0:
        raise ValueError(f"no triangles in {file}")
    return np.asarray(mesh.vertices, dtype=float), faces


def _read_step(file, mesh_size):
    """Vertices, outward faces and CAD surface tag per face of a STEP mandrel,
    meshed at the mesh size; vertices shared by neighbouring CAD surfaces merged."""
    from digital_thread.step_import import step_to_mesh

    vertices, faces, normals, tags = step_to_mesh(
        file, mesh_size=mesh_size, min_size=mesh_size, surface_tags=True
    )
    # gmsh does not orient the triangles; the CAD normals are outward.
    flip = np.sum(_face_normals(vertices, faces) * normals[faces].sum(axis=1), 1) < 0
    faces[flip] = faces[flip][:, ::-1]
    vertices, inverse = np.unique(vertices, axis=0, return_inverse=True)
    return vertices, inverse.reshape(-1)[faces], tags


def _face_normals(vertices, faces):
    """Unnormalised face normals (twice the area), by the right-hand rule."""
    tri = vertices[faces]
    return np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])


def _cone_directions(n_rays, half_angle):
    """Fixed unit directions about +Z, spread evenly over the solid angle of the
    cone (Fibonacci spiral), as (x, y, z) in the frame (t1, t2, normal)."""
    i = np.arange(n_rays) + 0.5
    cos_t = 1 - (1 - np.cos(np.radians(half_angle))) * i / n_rays
    sin_t = np.sqrt(1 - cos_t**2)
    phi = i * np.pi * (3 - np.sqrt(5))  # golden angle
    return np.stack([sin_t * np.cos(phi), sin_t * np.sin(phi), cos_t], axis=1)


def _visible(vertices, faces, scene):
    """Per face: most rays of the visibility cone, cast from just off its
    centroid, escape the scene mesh (Open3D ray casting, float32)."""
    import open3d as o3d

    raycasting = o3d.t.geometry.RaycastingScene()
    raycasting.add_triangles(
        o3d.core.Tensor(scene[0].astype(np.float32)),
        o3d.core.Tensor(scene[1].astype(np.uint32)),
    )
    n = _face_normals(vertices, faces)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
    # Tangent frame: n x (the coordinate axis least aligned with n).
    t1 = np.cross(n, np.eye(3)[np.argmin(np.abs(n), axis=1)])
    t1 /= np.maximum(np.linalg.norm(t1, axis=1, keepdims=True), 1e-300)
    t2 = np.cross(n, t1)
    origins = vertices[faces].mean(axis=1) + VISIBILITY_OFFSET * n
    escaped = np.zeros(len(faces), dtype=np.int64)
    for x, y, z in _cone_directions(VISIBILITY_RAYS, VISIBILITY_CONE):
        rays = np.hstack([origins, x * t1 + y * t2 + z * n]).astype(np.float32)
        escaped += ~raycasting.test_occlusions(o3d.core.Tensor(rays)).numpy()
    return 2 * escaped > VISIBILITY_RAYS


def _winding_faces(vertices, faces, tags, scene):
    """Face mask of the winding surface and the dropped CAD surface tags.

    STL (`tags` None): the visible faces. STEP: the faces of every CAD surface
    whose visible faces hold most of its area.
    """
    visible = _visible(vertices, faces, scene)
    if tags is None:
        return visible, []
    area = np.linalg.norm(_face_normals(vertices, faces), axis=1)
    surfaces, index = np.unique(tags, return_inverse=True)
    kept = 2 * np.bincount(index, area * visible) > np.bincount(index, area)
    return kept[index], [int(t) for t in surfaces[~kept]]


def _compact(vertices, faces):
    """Drop the vertices no face uses and renumber the faces."""
    used, inverse = np.unique(faces, return_inverse=True)
    return vertices[used], inverse.reshape(-1, 3).astype(np.int64)


def _split_long_edges(vertices, faces, mesh_size):
    """Split edges longer than `mesh_size` until none is; vertices never move.

    Each pass divides every edge longer than the mesh size into equal parts no
    longer than it (the same points for both faces of an edge, so the mesh stays
    conforming) and re-triangulates each face by zipping its two longer sides
    together; the inner edges that are still too long are split in the next
    pass. New points lie on the input facets, so the facets stay the geometry.
    Zipping rather than bisecting keeps the long slivers of CAD exports from
    fanning out into many tiny faces.
    """
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=np.int64)
    while True:
        edges, inverse, _ = _edges(faces)
        length = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
        parts = np.ceil(length / mesh_size).astype(np.int64)
        if parts.max() <= 1:
            return vertices, faces
        # Inner points of edge e, from its lower to its higher vertex: first[e], ...
        inner = np.maximum(parts - 1, 0)
        first = len(vertices) + np.cumsum(inner) - inner
        split = inner > 0
        t = np.concatenate([np.arange(1, k) / k for k in parts[split]])
        e = np.repeat(np.flatnonzero(split), inner[split])
        a, b = vertices[edges[e, 0]], vertices[edges[e, 1]]
        vertices = np.vstack([vertices, a + t[:, None] * (b - a)])
        faces = _zip_faces(vertices, faces, inverse, inner, first, length)


def _zip_faces(vertices, faces, inverse, inner, first, length):
    hit = inner[inverse].any(axis=1)
    first, inner, length = first.tolist(), inner.tolist(), length.tolist()
    xyz = vertices.tolist()
    zipped = []

    def chain(f, i, j, e):
        """Points from corner i to corner j of face f along its edge e."""
        pts = list(range(first[e], first[e] + inner[e]))
        if f[i] > f[j]:  # edge points run from the lower vertex
            pts.reverse()
        return [f[i], *pts, f[j]]

    for f, corner_edges in zip(faces[hit].tolist(), inverse[hit].tolist()):
        # Base: the shortest edge (k -> k + 1); apex: the opposite corner.
        k = min(range(3), key=lambda i: length[corner_edges[i]])
        a, b, c = k, (k + 1) % 3, (k + 2) % 3
        left = chain(f, c, a, corner_edges[c])  # apex -> a
        right = chain(f, c, b, corner_edges[b])  # apex -> b
        base = chain(f, a, b, corner_edges[a])
        tri = [(left[0], left[1], right[1])]  # at the apex
        i = j = 1
        while i < len(left) - 1 or j < len(right) - 1:
            if j == len(right) - 1 or (
                i < len(left) - 1
                and dist(xyz[left[i + 1]], xyz[right[j]])
                <= dist(xyz[left[i]], xyz[right[j + 1]])
            ):
                tri.append((left[i], left[i + 1], right[j]))
                i += 1
            else:
                tri.append((left[i], right[j + 1], right[j]))
                j += 1
        if len(base) > 2:  # fan the last triangle's far corner over the base
            x = next(v for v in tri.pop() if v not in (base[0], base[-1]))
            tri += [(base[n], base[n + 1], x) for n in range(len(base) - 1)]
        zipped += tri
    return np.concatenate([faces[~hit], np.array(zipped, dtype=np.int64)])


def _edges(faces):
    """Unique edges (e, 2), the edge of each face corner (m, 3) and the face
    count per edge. Edge i of a face runs from corner i to corner i + 1."""
    pairs = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    n = int(faces.max()) + 1
    keys, inverse, counts = np.unique(
        pairs[:, 0] * n + pairs[:, 1], return_inverse=True, return_counts=True
    )
    edges = np.stack([keys // n, keys % n], axis=1)
    return edges, inverse.reshape(-1, 3), counts


def _distance_to_axis(points, point, direction):
    d = points - point
    return np.linalg.norm(d - np.outer(d @ direction, direction), axis=1)


def _nonwind(vertices, faces, point, direction, r_nonwind):
    """Face mask: centroid within r_nonwind of the winding axis."""
    if r_nonwind is None:
        return np.zeros(len(faces), dtype=bool)
    centroids = vertices[faces].mean(axis=1)
    return _distance_to_axis(centroids, point, direction) < r_nonwind


def _surface_edges(vertices, faces, point, direction, r_nonwind):
    """Open boundary edges (one face) whose midpoint is outside the non-wind area."""
    edges, _, counts = _edges(faces)
    edges = edges[counts == 1]
    if r_nonwind is not None:
        mid = vertices[edges].mean(axis=1)
        edges = edges[_distance_to_axis(mid, point, direction) >= r_nonwind]
    return edges


def _input_hash(mandrel_file, point, direction, settings):
    h = hashlib.sha256(Path(mandrel_file).read_bytes())
    inputs = {"axis": [point.tolist(), direction.tolist()], **settings}
    h.update(json.dumps(inputs, sort_keys=True).encode())
    return h.hexdigest()


def _loops(edges):
    """Number of connected loops formed by a set of edges."""
    if len(edges) == 0:
        return 0
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    nodes, idx = np.unique(edges, return_inverse=True)
    idx = idx.reshape(-1, 2)
    graph = coo_matrix(
        (np.ones(len(idx)), (idx[:, 0], idx[:, 1])), shape=(len(nodes), len(nodes))
    )
    return connected_components(graph, directed=False)[0]


def summary(surface: Surface) -> str:
    """On-screen text: faces, dropped CAD surfaces, surface edges, spine, non-wind."""
    s = surface
    settings = s.settings
    lines = [
        f"Surface of {settings['mandrel_file']} (planning mesh {settings['mesh_size']:g} mm)",
        f"  {len(s.faces)} faces, {len(s.vertices)} vertices",
        f"  dropped CAD surfaces: {len(s.dropped)}"
        + (f" ({', '.join(map(str, s.dropped))})" if s.dropped else ""),
    ]
    edges = f"  surface edges: {_loops(s.surface_edges)} loops"
    if len(s.surface_edges):
        axial = (s.vertices[s.surface_edges.ravel()] - s.axis_point) @ s.axis_dir
        edges += f" ({len(s.surface_edges)} edges, axial {axial.min():.1f} to {axial.max():.1f} mm)"
    lines.append(edges)
    if s.spine_stations is None:
        lines.append("  spine: not computed")
    else:
        lines.append(
            f"  spine: {len(s.spine_stations)} stations, axial "
            f"{s.spine_stations.min():.1f} to {s.spine_stations.max():.1f} mm"
        )
    r = settings["r_nonwind"]
    lines.append(
        f"  non-wind: {100 * s.nonwind.mean():.1f} % of faces"
        + ("" if r is None else f" (r = {r:g} mm)")
    )
    return "\n".join(lines)
