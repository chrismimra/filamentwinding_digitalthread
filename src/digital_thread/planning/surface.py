"""Winding surface (notebook 02, P1): mandrel file, winding axis, non-wind radius
and range -> the planning mesh with everything later slices rely on.

Package only (not in the notebook): remeshing, visibility, non-wind mask, surface
edges, file I/O and the summary. Spine, curvature and build-up are copies of
notebook cells.

Frame and units as in notebook 01: the STEP frame of the mandrel, mm.
"""

import hashlib
import json
from dataclasses import dataclass, fields, replace
from math import dist
from pathlib import Path

import numpy as np

from digital_thread.planning import buildup
from digital_thread.planning.curvature import (
    curvature,
    face_areas,
    face_frames,
    face_normals,
    mesh_edges,
)
from digital_thread.planning.spine import spine

TOW_WIDTH = 6.35  # mm, material default; sets the default fit radius
STEP_SUFFIXES = {".step", ".stp"}
# Visibility test: a face is visible if most of these rays escape, enclosed if none.
VISIBILITY_RAYS = 15  # fixed directions, odd so there is no tie
VISIBILITY_CONE = 30.0  # degrees, half-angle of the cone about the outward normal
VISIBILITY_OFFSET = 0.01  # mm, ray origins lie this far off the face


@dataclass
class Surface:
    """The winding surface. Arrays per vertex (n, ...) or per face (m, ...).

    `save` and `load` handle every field generically (arrays in the NPZ, the rest
    as JSON), so a new field needs only its declaration here.
    """

    vertices: np.ndarray  # (n, 3) mm, planning mesh
    faces: np.ndarray  # (m, 3) vertex indices, outward winding
    axis_point: np.ndarray  # (3,) winding axis
    axis_dir: np.ndarray  # (3,) unit; the mandrel turns counter-clockwise about it
    nonwind: np.ndarray  # (m,) bool: face centroid in the non-wind area
    surface_edges: np.ndarray  # (k, 2) vertex indices of open edges outside it
    # mandrel_file, r_nonwind, nonwind_range, mesh_size, fit_radius, station_spacing
    settings: dict
    input_hash: str  # of the mandrel file's bytes, the axis and the settings
    # Dropped by the visibility test, with face count and area (mm^2) of the mandrel
    # mesh: STEP one entry per CAD surface ("surface": gmsh tag) plus one entry
    # ("kind": "enclosed") for the fully enclosed faces of kept CAD surfaces, STL one
    # entry for all dropped faces; empty if nothing was dropped.
    dropped: list
    # Normals and curvature
    vertex_normals: np.ndarray  # (n, 3) Fu et al. 2017 eq. 14
    face_normals: np.ndarray  # (m, 3) unit, of the planar faces
    k1: np.ndarray  # (m,) 1/mm, concave positive, k1 >= k2
    k2: np.ndarray  # (m,)
    d1: np.ndarray  # (m, 3) first principal direction, in the face
    # Spine
    spine_stations: np.ndarray  # (s,) axial coordinate
    spine_centroids: np.ndarray  # (s, 3)
    spine_tangents: np.ndarray  # (s, 3)
    face_tangents: np.ndarray  # (m, 3) spine tangent at the face
    face_section: np.ndarray  # (m,) spine section index
    # Build-up record
    thickness: np.ndarray  # (m,) mm
    tow_count: np.ndarray  # (m,)

    def add_tow(self, polyline, width, thickness):
        """Record one tow of the given width and thickness (mm) laid along the
        polyline (p, 3): the faces whose centroid lies within width / 2 of it get
        +thickness and +1 tow. Returns the face mask of its band."""
        count = self.tow_count
        self.thickness, self.tow_count = buildup.add_tow(
            self.thickness, count, self.vertices, self.faces, polyline, width, thickness
        )
        return self.tow_count != count

    def offset_surface(self, width=TOW_WIDTH) -> "Surface":
        """A new Surface for the next tow: this (bare) surface offset along its
        vertex normals by the recorded thickness, smoothed over `width` (about one
        tow width); normals recomputed, curvatures updated analytically. Faces,
        spine, non-wind mask, surface edges and the record are unchanged. Call it
        on the bare surface, which keeps the record; the offset is not cumulative."""
        vertices, vertex_normals, face_normals, k1, k2, d1 = buildup.offset_surface(
            self.vertices,
            self.faces,
            self.vertex_normals,
            self.k1,
            self.k2,
            self.d1,
            self.thickness,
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
            thickness=self.thickness.copy(),
            tow_count=self.tow_count.copy(),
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

    def summary(self) -> str:
        """On-screen text: faces, dropped surfaces or faces, surface edges, spine,
        non-wind."""
        settings = self.settings
        lines = [
            f"Surface of {settings['mandrel_file']} (planning mesh {settings['mesh_size']:g} mm)",
            f"  {len(self.faces)} faces, {len(self.vertices)} vertices",
            _dropped_line(self),
        ]
        edges = self.surface_edges
        line = f"  surface edges: {_loops(edges)} loops"
        if len(edges):
            axial = (self.vertices[edges.ravel()] - self.axis_point) @ self.axis_dir
            line += f" ({len(edges)} edges, axial {axial.min():.1f} to {axial.max():.1f} mm)"
        lines.append(line)
        stations = self.spine_stations
        lines.append(
            f"  spine: {len(stations)} stations, axial "
            f"{stations.min():.1f} to {stations.max():.1f} mm"
        )
        r = settings["r_nonwind"]
        y = settings.get("nonwind_range")
        lines.append(
            f"  non-wind: {100 * self.nonwind.mean():.1f} % of faces"
            + ("" if r is None else f" (r = {r:g} mm")
            + (
                ""
                if r is None or y is None
                else f", outside axial {y[0]:g} to {y[1]:g} mm"
            )
            + ("" if r is None else ")")
        )
        return "\n".join(lines)


def build_surface(
    mandrel_file,
    axis,
    r_nonwind,
    nonwind_range=None,
    mesh_size=5,
    fit_radius=None,
    station_spacing=5,
    cache=None,
) -> Surface:
    """The winding surface of a mandrel (STEP or STL).

    Only the faces a tow can touch are kept (visibility test: most rays in a cone
    about the outward normal escape); on STEP whole CAD surfaces are kept or
    dropped, by area majority of their faces, and the dropped ones are listed;
    fully enclosed faces (no ray escapes) are dropped even within a kept surface.
    Normals, principal curvatures (quadric fit within the fit radius) and the
    spine are computed on the winding surface.
    `axis` is (point, direction) or the path of a calibration bundle (its
    `calibration.json` gives `axis_point` and `axis_dir`); there is no default.
    Non-wind area: a face whose centroid lies within `r_nonwind` of the axis (None:
    no non-wind area) and, with `nonwind_range` (y0, y1) (mm along the oriented
    axis from the axis point), outside y0 ... y1; without a range the radius applies
    along the whole axis. `fit_radius` defaults to max(tow width / 2, 2 * mesh size).
    `cache` (the plan folder, or an .npz path): the surface is loaded from its
    `surface.npz` when the stored input hash matches, else built and saved there.
    """
    mandrel_file = Path(mandrel_file)
    point, direction = _axis(axis)
    if fit_radius is None:
        fit_radius = max(TOW_WIDTH / 2, 2 * mesh_size)
    settings = {
        "mandrel_file": mandrel_file.name,
        "r_nonwind": None if r_nonwind is None else float(r_nonwind),
        "nonwind_range": _range(nonwind_range),
        "mesh_size": float(mesh_size),
        "fit_radius": float(fit_radius),
        "station_spacing": float(station_spacing),
    }
    input_hash = _input_hash(mandrel_file, point, direction, settings)
    if cache is not None:
        cache = Path(cache)
        if cache.suffix != ".npz":
            cache = cache / "surface.npz"
        if cache.is_file():
            cached = Surface.load(cache)
            if cached.input_hash == input_hash:
                return cached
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

    centroids = vertices[faces].mean(axis=1)
    nonwind = _in_nonwind(centroids, point, direction, settings)
    vertex_normals, face_normals, k1, k2, d1 = curvature(vertices, faces, fit_radius)
    stations, centroids, tangents, face_tangents, face_section = spine(
        vertices, faces, point, direction, station_spacing
    )
    surface = Surface(
        vertices=vertices,
        faces=faces,
        axis_point=point,
        axis_dir=direction,
        nonwind=nonwind,
        surface_edges=_surface_edges(vertices, faces, point, direction, settings),
        settings=settings,
        input_hash=input_hash,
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
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        surface.save(cache)
    return surface


def _axis(axis):
    """(point, unit direction) from (point, direction) or a calibration bundle path."""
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
    from digital_thread.step_import import step_to_tagged_mesh

    vertices, faces, normals, tags = step_to_tagged_mesh(
        file, mesh_size=mesh_size, min_size=mesh_size
    )
    # gmsh does not orient the triangles; the CAD normals are outward.
    flip = np.sum(face_normals(vertices, faces) * normals[faces].sum(axis=1), 1) < 0
    faces[flip] = faces[flip][:, ::-1]
    vertices, inverse = np.unique(vertices, axis=0, return_inverse=True)
    return vertices, inverse.reshape(-1)[faces], tags


def _cone_directions(n_rays, half_angle):
    """Fixed unit directions about +Z, spread evenly over the solid angle of the
    cone (Fibonacci spiral), as (x, y, z) in the frame (t1, t2, normal)."""
    i = np.arange(n_rays) + 0.5
    cos_t = 1 - (1 - np.cos(np.radians(half_angle))) * i / n_rays
    sin_t = np.sqrt(1 - cos_t**2)
    phi = i * np.pi * (3 - np.sqrt(5))  # golden angle
    return np.stack([sin_t * np.cos(phi), sin_t * np.sin(phi), cos_t], axis=1)


def _escaped(vertices, faces, scene):
    """Per face: how many rays of the visibility cone, cast from just off its
    centroid, escape the scene mesh (Open3D ray casting, float32)."""
    import open3d as o3d

    raycasting = o3d.t.geometry.RaycastingScene()
    raycasting.add_triangles(
        o3d.core.Tensor(scene[0].astype(np.float32)),
        o3d.core.Tensor(scene[1].astype(np.uint32)),
    )
    n = face_normals(vertices, faces)
    t1, t2 = face_frames(n)
    origins = vertices[faces].mean(axis=1) + VISIBILITY_OFFSET * n
    escaped = np.zeros(len(faces), dtype=np.int64)
    for x, y, z in _cone_directions(VISIBILITY_RAYS, VISIBILITY_CONE):
        rays = np.hstack([origins, x * t1 + y * t2 + z * n]).astype(np.float32)
        escaped += ~raycasting.test_occlusions(o3d.core.Tensor(rays)).numpy()
    return escaped


def _winding_faces(vertices, faces, tags, scene):
    """Face mask of the winding surface and what was dropped (see
    `Surface.dropped`).

    STL (`tags` None): the visible faces. STEP: the faces of every CAD surface
    whose visible faces hold most of its area, except the fully enclosed ones (no
    ray escapes, e.g. a shaft tube's length hidden inside the body).
    """
    escaped = _escaped(vertices, faces, scene)
    visible = 2 * escaped > VISIBILITY_RAYS
    area = face_areas(vertices, faces)
    if tags is None:
        if visible.all():
            return visible, []
        hidden = ~visible
        return visible, [
            {"faces": int(hidden.sum()), "area": float(area[hidden].sum())}
        ]
    surfaces, index = np.unique(tags, return_inverse=True)
    total = np.bincount(index, area)
    kept = 2 * np.bincount(index, area * visible) > total
    count = np.bincount(index)
    dropped = [
        {"surface": int(surfaces[i]), "faces": int(count[i]), "area": float(total[i])}
        for i in np.flatnonzero(~kept)
    ]
    keep = kept[index]
    enclosed = keep & (escaped == 0)
    if enclosed.any():
        dropped.append(
            {
                "kind": "enclosed",
                "faces": int(enclosed.sum()),
                "area": float(area[enclosed].sum()),
            }
        )
    return keep & ~enclosed, dropped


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
        edges, inverse, _ = mesh_edges(faces)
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
    """The faces after one splitting pass of `_split_long_edges`: faces with no
    split edge unchanged, each other face replaced by the strip of triangles that
    zips its two longer sides together from the apex (the corner opposite its
    shortest side) towards that side, which is fanned last. `inverse` gives the
    edge of each face corner, `inner` the number of new points on each edge,
    `first` the index of its first new point, `length` its length."""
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


def _distance_to_axis(points, point, direction):
    d = points - point
    return np.linalg.norm(d - np.outer(d @ direction, direction), axis=1)


def _range(nonwind_range):
    """Axial range (y0, y1) as a sorted list of floats, or None."""
    if nonwind_range is None:
        return None
    y0, y1 = sorted(float(y) for y in nonwind_range)
    return [y0, y1]


def _in_nonwind(points, point, direction, settings):
    """Mask of points in the non-wind area: within r_nonwind of the winding axis
    and outside the axial range nonwind_range (if any)."""
    r, axial_range = settings["r_nonwind"], settings["nonwind_range"]
    if r is None:
        return np.zeros(len(points), dtype=bool)
    inside = _distance_to_axis(points, point, direction) < r
    if axial_range is not None:
        axial = (points - point) @ direction
        inside &= (axial < axial_range[0]) | (axial > axial_range[1])
    return inside


def _surface_edges(vertices, faces, point, direction, settings):
    """Open boundary edges (one face) whose midpoint is outside the non-wind area."""
    edges, _, counts = mesh_edges(faces)
    edges = edges[counts == 1]
    mid = vertices[edges].mean(axis=1)
    return edges[~_in_nonwind(mid, point, direction, settings)]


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


def _dropped_line(surface: Surface) -> str:
    """Summary line of what the visibility test dropped."""
    whole = [d for d in surface.dropped if "surface" in d]
    enclosed = [d for d in surface.dropped if d.get("kind") == "enclosed"]
    faces = sum(d["faces"] for d in whole)
    area = sum(d["area"] for d in whole)
    size = f"{faces} faces, {area:.0f} mm²"
    if Path(surface.settings["mandrel_file"]).suffix.lower() not in STEP_SUFFIXES:
        faces = sum(d["faces"] for d in surface.dropped)
        area = sum(d["area"] for d in surface.dropped)
        return f"  dropped faces: {faces}" + (f" ({area:.0f} mm²)" if faces else "")
    tags = ", ".join(str(d["surface"]) for d in whole)
    line = f"  dropped CAD surfaces: {len(whole)}" + (
        f" ({tags}; {size})" if whole else ""
    )
    for d in enclosed:
        line += f"; enclosed faces: {d['faces']} ({d['area']:.0f} mm²)"
    return line
