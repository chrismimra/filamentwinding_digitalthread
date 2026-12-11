"""One-off data preparation: smooth the symmetry seam of the banana mandrel.

`Banana 1.STEP` is built from two mirrored halves that meet at the symmetry plane
y = 300 with a small concave crease (faces meet at ~1.4 deg instead of being
tangent-continuous). The physical mandrel is smooth there, so for planning this
tool writes a smoothed copy as a binary STL; the STEP file is not changed.

Method
------
1. Mesh the kept volumes (both Banana-parts and the on-axis tube sections, as in
   the synthetic-data generator); vertices lie on the CAD surface. The element
   size is `--mesh` mm within `FINE_MM` of the plane and grows linearly to
   `--far` mm over `RAMP_MM` (a uniform 1 mm mesh of the whole part takes > 30
   min in gmsh and is not needed away from the seam).
2. Cross-sections perpendicular to the axis (Y): the section centroid c(y) (x, z)
   is computed from ray-cast outlines near the band and fitted by a quadratic in
   y, a smooth centre line for the polar coordinates (rho, theta) about it.
3. Per angle theta, the one-sided slopes d rho / dy of the CAD surface at the
   seam, m_low and m_high, from ray casts over `FIT_MM` on each side (quadratic
   fit); the crease is the slope jump, a = (m_low - m_high) / 2.
4. Band vertices of the outer surface move radially by the correction
       delta(u) = a * (phi(|u|) - width / 2 * psi(|u|)),  u = y - plane,
       phi(u) = u (1 - u/w)^2,  psi(u) = (1 - u/w)^2 (1 + 2 u/w),  w = width.
   delta and delta' vanish at |u| = w (G1 to the untouched CAD outside the band)
   and delta' jumps by 2a at u = 0, which cancels the crease. Where each half is
   linear in y near the seam this is exactly the cubic Hermite blend between
   rho and slope at y = plane -+ w; otherwise it also keeps the CAD's own
   curvature in the band. Adding a correction to the exact CAD position of each
   vertex (instead of setting rho from ray-cast samples) adds no sampling noise.
   delta depends on |u| only, so the result is mirror symmetric where the CAD is.
5. Faces are oriented outward and written as binary STL.

Usage::

    uv run python tools/smooth_seam.py "demoData/Banana 1.STEP" \
        --out "demoData/Banana 1 smoothed.stl" [--plane 300] [--width 15] [--mesh 1] [--far 4]
"""

import argparse
import time
from pathlib import Path

import gmsh
import numpy as np
import open3d as o3d

AXIS = np.array([0.0, 1.0, 0.0])
FIT_MM = 8.0  # axial length of the one-sided slope fits at the seam
FIT_SAMPLES = 17  # ray-cast samples per side over FIT_MM
FIT_START_MM = 0.25  # first sample off the seam (the crease itself is not sampled)
N_THETA_SLOPE = 4096  # angles at which the slope jump is evaluated
SLOPE_SIGMA = 8  # Gaussian smoothing of the slope jump over angle (grid samples)
N_THETA = 720  # rays per section outline (centroid)
RAY_START = 1000.0  # mm from the centre line: rays start outside the body
ON_SURFACE_MM = 0.2  # a band vertex further from the outer surface is not moved
# (dy mm, dtheta rad) of the rays in one ray-cast bundle, ~0.003 mm apart
JITTER = ((0.003, 0.0), (-0.003, 0.0), (0.0, 3e-5), (0.0, -3e-5))
FINE_MM = 40.0  # |y - plane| meshed at the fine size (band + fit + margin)
RAMP_MM = 60.0  # axial length over which the size grows to the far size


def keep(name, bbox):
    """Both banana halves and the tube sections on the axis (as the generator)."""
    if "Banana-part" in name:
        return True
    centre = 0.5 * (np.asarray(bbox[:3]) + np.asarray(bbox[3:]))
    off_axis = np.linalg.norm(centre - (centre @ AXIS) * AXIS)
    return "Gal tube" in name and off_axis < 1.0


def mesh_step(step_file, plane, fine, far):
    """(vertices, faces, normals) of the outer surface of the kept volumes, graded
    from `fine` mm near the plane to `far` mm (as `step_import.step_to_mesh`, plus
    a size callback)."""
    gmsh.initialize(interruptible=False)
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        gmsh.model.occ.importShapes(str(step_file))
        gmsh.model.occ.synchronize()
        dropped = [
            (3, tag)
            for _, tag in gmsh.model.getEntities(3)
            if not keep(
                gmsh.model.getEntityName(3, tag), gmsh.model.getBoundingBox(3, tag)
            )
        ]
        gmsh.model.occ.remove(dropped, recursive=True)
        gmsh.model.occ.synchronize()
        volumes = gmsh.model.getEntities(3)
        gmsh.model.occ.fragment(volumes[:1], volumes[1:])
        gmsh.model.occ.synchronize()

        def size(dim, tag, x, y, z, lc):
            ramp = min(max((abs(y - plane) - FINE_MM) / RAMP_MM, 0.0), 1.0)
            return min(lc, fine + ramp * (far - fine))

        gmsh.model.mesh.setSizeCallback(size)
        gmsh.option.setNumber("Mesh.MeshSizeMax", far)
        gmsh.option.setNumber("Mesh.MeshSizeMin", fine)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 12)
        gmsh.model.mesh.generate(2)

        vertices, faces, normals = [], [], []
        offset = 0
        for _, surface in gmsh.model.getEntities(2):
            adjacent, _ = gmsh.model.getAdjacencies(2, surface)
            if len(adjacent) > 1:  # interior face between two volumes
                continue
            node_tags, coords, _ = gmsh.model.mesh.getNodes(2, surface, True)
            if len(node_tags) == 0:
                continue
            coords = coords.reshape(-1, 3)
            params = gmsh.model.getParametrization(2, surface, coords.ravel())
            n = np.asarray(gmsh.model.getNormal(surface, params)).reshape(-1, 3)
            probe = coords[0] + 0.01 * n[0]
            if len(adjacent) and gmsh.model.isInside(3, adjacent[0], probe.tolist()):
                n = -n
            lookup = np.full(int(node_tags.max()) + 1, -1, dtype=np.int64)
            lookup[node_tags] = np.arange(len(node_tags)) + offset
            types, _, elem_nodes = gmsh.model.mesh.getElements(2, surface)
            for elem_type, nodes in zip(types, elem_nodes, strict=True):
                if elem_type == 2:  # 3-node triangle
                    faces.append(lookup[nodes.reshape(-1, 3)])
            vertices.append(coords)
            normals.append(n)
            offset += len(node_tags)
    finally:
        gmsh.finalize()
    return np.vstack(vertices), np.vstack(faces), np.vstack(normals)


def outward_faces(vertices, faces, normals):
    """Faces wound so their geometric normal agrees with the CAD vertex normals."""
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    geometric = np.cross(b - a, c - a)
    flip = np.einsum("ij,ij->i", geometric, normals[faces].sum(axis=1)) < 0
    faces = faces.copy()
    faces[flip] = faces[flip][:, ::-1]
    return faces


def weld(vertices, faces, decimals=6):
    """Merge vertices at the same position (STEP vertices are duplicated per CAD
    surface); returns (vertices, faces)."""
    unique, inverse = np.unique(
        np.round(vertices, decimals), axis=0, return_inverse=True
    )
    return unique, inverse.reshape(-1)[faces]


class OuterRadius:
    """Radius of the outer surface along rays perpendicular to the axis."""

    def __init__(self, vertices, faces):
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(
            o3d.core.Tensor(vertices.astype(np.float32)),
            o3d.core.Tensor(faces.astype(np.uint32)),
        )

    def __call__(self, y, theta, centre):
        """rho at axial positions `y` and angles `theta` about `centre` (n, 2: x, z):
        the first hit of a ray cast inward from outside the body. A ray through a
        mesh vertex or edge can slip between the triangles (and hit the inner wall
        instead), so each is cast as a small jittered bundle and the outermost hit
        is kept."""
        y, theta = np.broadcast_arrays(y, theta)
        centre = np.broadcast_to(centre, y.shape + (2,))
        rho = np.full(y.shape, -np.inf)
        for dy, dtheta in JITTER:
            rho = np.maximum(rho, self._cast(y + dy, theta + dtheta, centre))
        return rho  # -inf if every ray missed

    def _cast(self, y, theta, centre):
        direction = np.stack([np.cos(theta), np.zeros_like(theta), np.sin(theta)], -1)
        origin = np.stack([centre[..., 0], y, centre[..., 1]], -1)
        origin = origin + RAY_START * direction
        rays = np.concatenate([origin, -direction], -1).reshape(-1, 6)
        hit = self.scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))
        return RAY_START - hit["t_hit"].numpy().astype(float).reshape(y.shape)


def centre_line(radius, vertices, plane, reach):
    """Quadratic fit c(y) (x, z) of the section centroids over plane -+ reach.

    Each section starts from the mean (x, z) of the mesh vertices within 1 mm
    (inside the body; the winding axis is not, the body bulges off it), then the
    centroid of the ray-cast outline about it, twice more about the result."""
    ys = np.linspace(plane - reach, plane + reach, 41)
    theta = np.linspace(0, 2 * np.pi, N_THETA, endpoint=False)
    centres = []
    for y in ys:
        c = vertices[np.abs(vertices[:, 1] - y) < 1.0][:, [0, 2]].mean(axis=0)
        for _ in range(3):  # recentre: the outline about the previous centroid
            rho = radius(np.full(N_THETA, y), theta, c)
            if not np.isfinite(rho).all():
                raise RuntimeError(f"section y = {y:.1f}: rays miss the body")
            px, pz = c[0] + rho * np.cos(theta), c[1] + rho * np.sin(theta)
            cross = px * np.roll(pz, -1) - np.roll(px, -1) * pz
            area = cross.sum() / 2
            c = np.array(
                [
                    ((px + np.roll(px, -1)) * cross).sum() / (6 * area),
                    ((pz + np.roll(pz, -1)) * cross).sum() / (6 * area),
                ]
            )
        centres.append(c)
    coeffs = np.polyfit(ys - plane, np.array(centres), 2)  # (3, 2)
    return lambda y: np.stack(
        [np.polyval(coeffs[:, k], np.asarray(y) - plane) for k in range(2)], -1
    )


def correction_shape(u, width):
    """phi(|u|) - width / 2 * psi(|u|) of the module docstring, 0 for |u| >= w."""
    x = np.clip(np.abs(u) / width, 0.0, 1.0)
    phi = width * x * (1 - x) ** 2
    psi = (1 - x) ** 2 * (1 + 2 * x)
    return phi - width / 2 * psi


def circular_smooth(values, sigma):
    """Gaussian smoothing of a periodic sequence (sigma in samples)."""
    half = 4 * sigma
    k = np.arange(-half, half + 1)
    kernel = np.exp(-0.5 * (k / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.concatenate([values[-half:], values, values[:half]])
    return np.convolve(padded, kernel, mode="valid")


def smooth_band(vertices, faces, plane, width):
    """Vertices with the outer surface in |y - plane| < width corrected to remove
    the crease. Returns (new vertices, moved mask, outer mask, symmetry checks);
    the outer mask marks the outer-surface vertices within `FINE_MM` of the plane
    (the hollow halves also have inner wall and bore surfaces, left unchanged)."""
    radius = OuterRadius(vertices, faces)
    centre = centre_line(radius, vertices, plane, FINE_MM)

    def polar(index):
        c = centre(vertices[index, 1])
        dx, dz = vertices[index, 0] - c[:, 0], vertices[index, 2] - c[:, 1]
        theta, rho = np.arctan2(dz, dx), np.hypot(dx, dz)
        outer = np.abs(rho - radius(vertices[index, 1], theta, c)) < ON_SURFACE_MM
        return c, theta, rho, outer

    near = np.flatnonzero(np.abs(vertices[:, 1] - plane) < FINE_MM)
    outer = np.zeros(len(vertices), bool)
    outer[near[polar(near)[3]]] = True

    # One-sided slopes of rho at the seam, per angle on a fine grid.
    grid = np.linspace(-np.pi, np.pi, N_THETA_SLOPE, endpoint=False)
    offsets = np.linspace(FIT_START_MM, FIT_MM, FIT_SAMPLES)
    slope = {}
    for sign in (-1, 1):
        ys = np.broadcast_to(plane + sign * offsets, (len(grid), len(offsets)))
        rhos = radius(ys, grid[:, None], centre(ys))
        slope[sign] = np.polyfit(sign * offsets, rhos.T, 2)[1]  # at y = plane
    m_low, m_high = slope[-1], slope[1]
    # Smoothed over angle (sigma ~1.5 mm of arc): the ray-cast slopes on the
    # faceted mesh carry noise that would show up as ripple in the band.
    a = circular_smooth((m_low - m_high) / 2, SLOPE_SIGMA)

    idx = np.flatnonzero((np.abs(vertices[:, 1] - plane) < width) & outer)
    c, theta, rho, _ = polar(idx)
    u = vertices[idx, 1] - plane
    new_rho = rho + np.interp(theta, grid, a, period=2 * np.pi) * correction_shape(
        u, width
    )
    moved = vertices.copy()
    moved[idx, 0] = c[:, 0] + new_rho * np.cos(theta)
    moved[idx, 2] = c[:, 1] + new_rho * np.sin(theta)
    mask = np.zeros(len(vertices), bool)
    mask[idx] = True
    symmetry = {
        "CAD slopes at the seam, |m_low + m_high| max": np.abs(m_low + m_high).max(),
        "slope jump 2a, median": np.median(np.abs(2 * a)),
        "slope jump 2a, max": np.abs(2 * a).max(),
    }
    return moved, mask, outer, symmetry


def dihedral_deg(vertices, faces):
    """(edge vertex pairs, dihedral angle in deg) of the interior edges."""
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    owner = np.tile(np.arange(len(faces)), 3)
    key = np.sort(edges, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    key, owner = key[order], owner[order]
    pair = np.flatnonzero((key[1:] == key[:-1]).all(axis=1))
    f0, f1 = owner[pair], owner[pair + 1]
    cos = np.clip(np.einsum("ij,ij->i", n[f0], n[f1]), -1, 1)
    return key[pair], np.degrees(np.arccos(cos))


def write_stl(path, vertices, faces):
    """Binary STL; the facet normal follows the (outward) winding."""
    tri = vertices[faces].astype(np.float32)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    record = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    data = np.zeros(len(faces), record)
    data["n"], data["v"] = n, tri
    with open(path, "wb") as f:
        f.write(b"Banana 1, symmetry seam smoothed (tools/smooth_seam.py)".ljust(80))
        f.write(np.uint32(len(faces)).tobytes())
        f.write(data.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plane", type=float, default=300.0, help="seam y (mm)")
    parser.add_argument("--width", type=float, default=15.0, help="half band (mm)")
    parser.add_argument("--mesh", type=float, default=1.0, help="size at seam (mm)")
    parser.add_argument("--far", type=float, default=4.0, help="size far off (mm)")
    args = parser.parse_args()
    start = time.perf_counter()

    vertices, faces, normals = mesh_step(args.step, args.plane, args.mesh, args.far)
    faces = outward_faces(vertices, faces, normals)
    vertices, faces = weld(vertices, faces)
    print(f"meshed: {len(vertices)} vertices, {len(faces)} faces")

    smoothed, moved, outer, symmetry = smooth_band(
        vertices, faces, args.plane, args.width
    )
    shift = np.linalg.norm(smoothed - vertices, axis=1)[moved]
    rms = np.sqrt((shift**2).mean())
    print(f"moved {moved.sum()} outer-surface vertices in the band")
    print(f"  displacement max {shift.max():.4f} mm, RMS {rms:.4f} mm")
    for name, value in symmetry.items():
        print(f"  symmetry: {name} {value:.4f}")

    # Dihedral angles across outer-surface edges (both ends on the outer surface).
    for label, v in (("before", vertices), ("after", smoothed)):
        edges, angle = dihedral_deg(v, faces)
        on_outer = outer[edges].all(axis=1)
        dy = np.abs(v[edges].mean(axis=1)[:, 1] - args.plane)
        for name, sel in (
            ("|y-plane| < 1", dy < 1),
            ("in band", dy < args.width),
            ("off band", (dy > args.width + 2) & (dy < FINE_MM)),
        ):
            a = angle[sel & on_outer]
            print(
                f"  dihedral {label:6s} {name:13s}: median {np.median(a):.3f}, "
                f"p95 {np.percentile(a, 95):.3f}, max {a.max():.3f} deg"
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_stl(args.out, smoothed, faces)
    size = args.out.stat().st_size / 1e6
    print(f"wrote {args.out} ({size:.1f} MB) in {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
