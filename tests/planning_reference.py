"""Exact reference geometry of the synthetic mandrels (notebook 02, P0).

Test-side only, not part of the package. Every known-answer test of the planner
(P1-P4) takes its expected values from here: the exact surface, outward normal,
principal curvatures and directions, Clairaut constants and the shape-specific
references. Everything is computed from `truth.json`, independently of the mesh.

Sign convention (notebook 02, P2): normal curvature is positive where the surface
is concave (it curves away from a tow towards the outside), so convex is negative.
Principal curvatures k1 >= k2 with directions d1, d2.
"""

import json
from pathlib import Path

import numpy as np

from digital_thread.planning import build_surface

DATA = Path(__file__).parents[1] / "demoData" / "synthetic" / "mandrels"
Y = np.array([0.0, 1.0, 0.0])


def load(name):
    """The synthetic mandrel `name` (cylinder, elliptic, vessel, torus, dimple)."""
    truth = json.loads((DATA / name / "truth.json").read_text())
    return SHAPES[truth["shape"]](truth, DATA / name)


SURFACES = {}


def surface(name, r_nonwind=20.0, mesh_size=1.0):
    """The planning surface of `name` (build_surface from its STL), built once per
    test session and shared by the planning tests. The default non-wind radius
    (20 mm) covers the vessel's polar openings (radius 15)."""
    key = (name, r_nonwind, mesh_size)
    if key not in SURFACES:
        m = load(name)
        SURFACES[key] = build_surface(
            m.folder / "mesh.stl",
            (m.axis_point, m.axis_dir),
            r_nonwind,
            mesh_size=mesh_size,
        )
    return SURFACES[key]


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


class Mandrel:
    """Common part: truth, mesh and the generic quantities."""

    def __init__(self, truth, folder):
        self.truth = truth
        self.folder = folder
        self.name = truth["name"]
        self.shape = truth["shape"]
        self.params = truth["parameters"]
        self.axis_point = np.array(truth["axis"]["point"], float)
        self.axis_dir = np.array(truth["axis"]["direction"], float)

    def mesh(self):
        """Vertices (n, 3) and faces (m, 3) of the committed STL, duplicates merged."""
        import open3d as o3d

        mesh = o3d.io.read_triangle_mesh(str(self.folder / "mesh.stl"))
        mesh.remove_duplicated_vertices()
        return np.asarray(mesh.vertices), np.asarray(mesh.triangles)

    def kappa_n(self, points, directions):
        """Normal curvature of tangent directions (Euler's formula)."""
        k1, k2, d1, _ = self.principal(points)
        c = np.sum(_unit(directions) * d1, axis=-1)
        return k1 * c**2 + k2 * (1 - c**2)

    def gaussian(self, points):
        k1, k2, _, _ = self.principal(points)
        return k1 * k2

    def _revolution(self):
        """Axis (point, unit direction) of the surface of revolution, if any."""
        raise ValueError(f"{self.shape} is not a surface of revolution")

    def clairaut(self, points, directions):
        """Clairaut constant rho * sin(angle to the meridian) = |d . (a x (p - p0))|.

        Constant along every geodesic of a surface of revolution about (p0, a).
        """
        p0, a = self._revolution()
        return np.abs(
            np.sum(_unit(directions) * np.cross(a, np.asarray(points) - p0), axis=-1)
        )


def _tube_ends(points, length):
    """True on the open end rings y = 0 and y = length of a tube about +Y."""
    y = np.asarray(points)[..., 1]
    return (np.abs(y) < 1e-3) | (np.abs(y - length) < 1e-3)


class Cylinder(Mandrel):
    """Circular cylinder about +Y, y = 0 ... length, open ends."""

    def __init__(self, truth, folder):
        super().__init__(truth, folder)
        self.r = self.params["radius"]
        self.length = self.params["length"]

    def _rho(self, p):
        p = np.asarray(p, float)
        return np.hypot(p[..., 0], p[..., 2])

    def distance(self, points):
        return np.abs(self._rho(points) - self.r)

    def normal(self, points):
        p = np.asarray(points, float)
        return _unit(np.stack([p[..., 0], np.zeros(p.shape[:-1]), p[..., 2]], axis=-1))

    def principal(self, points):
        n = self.normal(points)
        d1 = np.broadcast_to(Y, n.shape).copy()
        d2 = np.cross(n, d1)  # around the axis
        k1 = np.zeros(n.shape[:-1])
        return k1, k1 - 1 / self.r, d1, d2

    def on_open_edge(self, points):
        return _tube_ends(points, self.length)

    def _revolution(self):
        return self.axis_point, self.axis_dir


class Elliptic(Mandrel):
    """Elliptic cylinder about +Y: x = a cos t, z = b sin t, y = 0 ... length."""

    def __init__(self, truth, folder):
        super().__init__(truth, folder)
        self.a = self.params["semi_axis_x"]
        self.b = self.params["semi_axis_z"]
        self.length = self.params["length"]
        self.perimeter = float(self._arc(np.array([2 * np.pi]))[0])

    def _speed(self, t):
        return np.hypot(self.a * np.sin(t), self.b * np.cos(t))

    def _arc(self, t):
        """Arc length from t = 0 (the +X point) to t, Gauss-Legendre per 1 degree."""
        x, w = np.polynomial.legendre.leggauss(12)
        t = np.asarray(t, float)
        out = np.empty_like(t)
        for i, ti in np.ndenumerate(t):
            edges = np.linspace(0.0, ti, max(2, int(abs(ti) / np.radians(1.0)) + 2))
            lo, hi = edges[:-1, None], edges[1:, None]
            nodes = (hi - lo) / 2 * x + (hi + lo) / 2
            out[i] = np.sum((hi - lo) / 2 * w * self._speed(nodes))
        return out

    def _nearest_t(self, points):
        p = np.asarray(points, float)
        x, z = p[..., 0], p[..., 2]
        a, b = self.a, self.b
        t = np.arctan2(a * z, b * x)
        for _ in range(50):
            f = (
                (a * a - b * b) * np.sin(t) * np.cos(t)
                - x * a * np.sin(t)
                + z * b * np.cos(t)
            )
            df = (a * a - b * b) * np.cos(2 * t) - x * a * np.cos(t) - z * b * np.sin(t)
            t = t - f / df
        return t

    def _point(self, t, y):
        return np.stack(
            np.broadcast_arrays(self.a * np.cos(t), y, self.b * np.sin(t)), -1
        )

    def distance(self, points):
        p = np.asarray(points, float)
        return np.linalg.norm(p - self._point(self._nearest_t(p), p[..., 1]), axis=-1)

    def normal(self, points):
        t = self._nearest_t(points)
        return _unit(
            np.stack(
                np.broadcast_arrays(self.b * np.cos(t), 0.0, self.a * np.sin(t)), -1
            )
        )

    def principal(self, points):
        t = self._nearest_t(points)
        n = self.normal(points)
        d1 = np.broadcast_to(Y, n.shape).copy()
        kappa = self.a * self.b / self._speed(t) ** 3
        return np.zeros_like(kappa), -kappa, d1, np.cross(n, d1)

    def on_open_edge(self, points):
        return _tube_ends(points, self.length)

    def unroll(self, points):
        """(s, y): arc length around the ellipse from the +X point, towards +Z, and y."""
        p = np.asarray(points, float)
        t = np.mod(self._nearest_t(p), 2 * np.pi)
        return np.stack([self._arc(t), p[..., 1]], -1)

    def roll(self, s, y):
        """Point on the surface at unrolled coordinates (s, y); s is periodic."""
        s = np.asarray(s, float)
        turns, rest = np.divmod(s, self.perimeter)
        t = 2 * np.pi * rest / self.perimeter
        for _ in range(50):
            t = t - (self._arc(t) - rest) / self._speed(t)
        return self._point(t + 2 * np.pi * turns, y)


class Vessel(Cylinder):
    """Cylinder radius R, y = 0 ... cylinder_length, hemispherical domes beyond,
    open at the polar openings (radius r0 around the axis)."""

    def __init__(self, truth, folder):
        Mandrel.__init__(self, truth, folder)
        self.r = self.params["radius"]
        self.cyl = self.params["cylinder_length"]
        assert self.params["dome_radius"] == self.r  # hemispherical domes
        self.r0 = self.params["polar_opening_radius"]

    def _centre(self, p):
        """Dome centre for points beyond the cylinder (NaN rows on the cylinder)."""
        y = p[..., 1]
        c = np.full(p.shape, np.nan)
        c[y < 0] = [0.0, 0.0, 0.0]
        c[y > self.cyl] = [0.0, self.cyl, 0.0]
        return c

    def distance(self, points):
        p = np.asarray(points, float)
        c = self._centre(p)
        dome = np.abs(np.linalg.norm(p - c, axis=-1) - self.r)
        return np.where(np.isnan(c[..., 0]), super().distance(p), dome)

    def normal(self, points):
        p = np.asarray(points, float)
        c = self._centre(p)
        on_dome = ~np.isnan(c[..., 0])
        n = super().normal(p)
        n[on_dome] = _unit(p[on_dome] - c[on_dome])
        return n

    def principal(self, points):
        p = np.asarray(points, float)
        k1, k2, d1, d2 = super().principal(p)
        on_dome = ~np.isnan(self._centre(p)[..., 0])
        # Sphere: umbilic; d1 along the meridian.
        k1[on_dome] = k2[on_dome] = -1 / self.r
        n = self.normal(p)
        around = _unit(np.cross(Y, n[on_dome]))
        d2[on_dome] = around
        d1[on_dome] = np.cross(around, n[on_dome])
        return k1, k2, d1, d2

    def on_open_edge(self, points):
        p = np.asarray(points, float)
        beyond = (p[..., 1] < 0) | (p[..., 1] > self.cyl)
        return beyond & (np.abs(self._rho(p) - self.r0) < 1e-3)

    def turnaround_radius(self, alpha_deg):
        """Radius where a geodesic at alpha on the cylinder turns around (Clairaut)."""
        return self.r * np.sin(np.radians(alpha_deg))


class Torus(Mandrel):
    """Torus segment: bend radius R, tube r, sweep; chord on the Y axis from y = 0,
    bend bulging towards -Z. u: angle along the bend (0 in the middle), v: angle
    around the tube (0 on the outer side, pi on the concave inner side)."""

    def __init__(self, truth, folder):
        super().__init__(truth, folder)
        self.R = self.params["bend_radius"]
        self.r = self.params["tube_radius"]
        self.half = np.radians(self.params["sweep_deg"]) / 2
        self.centre = np.array(
            [0.0, self.R * np.sin(self.half), self.R * np.cos(self.half)]
        )

    def _frame(self, points):
        """u, v, e_rho (away from the torus axis), e_u (along the bend), spine point."""
        p = np.asarray(points, float)
        q = p - self.centre
        u = np.arctan2(q[..., 1], -q[..., 2])
        zero = np.zeros_like(u)
        e_rho = np.stack([zero, np.sin(u), -np.cos(u)], -1)
        e_u = np.stack([zero, np.cos(u), np.sin(u)], -1)
        spine = self.centre + self.R * e_rho
        w = p - spine
        v = np.arctan2(w[..., 0], np.sum(w * e_rho, -1))
        return u, v, e_rho, e_u, spine

    def distance(self, points):
        _, _, _, _, spine = self._frame(points)
        return np.abs(np.linalg.norm(np.asarray(points) - spine, axis=-1) - self.r)

    def normal(self, points):
        _, _, _, _, spine = self._frame(points)
        return _unit(np.asarray(points, float) - spine)

    def principal(self, points):
        """k1 along the parallel (-cos v / rho), k2 along the tube circle (-1 / r)."""
        _, v, _, e_u, _ = self._frame(points)
        rho = self.R + self.r * np.cos(v)
        n = self.normal(points)
        return -np.cos(v) / rho, np.full_like(v, -1 / self.r), e_u, np.cross(n, e_u)

    def on_open_edge(self, points):
        u = self._frame(points)[0]
        return np.abs(np.abs(u) - self.half) * self.R < 1e-3

    def section_centroid(self, y):
        """Area centroid of the full tube section in the plane y (perpendicular to
        the winding axis), as (0, y, z); valid where the plane misses the open ends.

        In the plane, rho = sqrt(d^2 + (z - cz)^2) with d = y - cy is the distance
        from the torus axis; the section is x^2 + (rho - R)^2 <= r^2 on the side
        z < cz. With rho = R + r sin(phi) its width is 2 r cos(phi), and the area
        and first moment are integrals over phi (Gauss-Legendre, 200 nodes).
        """
        y = np.atleast_1d(np.asarray(y, float))
        x, w = np.polynomial.legendre.leggauss(200)
        phi = x * np.pi / 2
        rho = self.R + self.r * np.sin(phi)
        d = (y - self.centre[1])[:, None]
        root = np.sqrt(rho**2 - d**2)
        weight = w * 2 * self.r**2 * np.cos(phi) ** 2 * rho / root  # dA / dphi
        z = self.centre[2] - root
        zc = np.sum(weight * z, axis=1) / np.sum(weight, axis=1)
        return np.stack([np.zeros_like(y), y, zc], -1)

    def _revolution(self):
        return self.centre, np.array([1.0, 0.0, 0.0])

    def kappa_g_constant_angle(self, points, alpha_deg):
        """Geodesic curvature (b = n x t, Fu et al. 2017) of the path that keeps the
        angle alpha to the parallels, i.e. to the spine (Liouville): cos a sin v / rho."""
        _, v, _, _, _ = self._frame(points)
        return np.cos(np.radians(alpha_deg)) * np.sin(v) / (self.R + self.r * np.cos(v))


class Dimple(Cylinder):
    """Cylinder about +Y with one spherical dimple: the body is the cylinder minus
    the sphere (centre outside the cylinder), so the cap is concave everywhere."""

    def __init__(self, truth, folder):
        super().__init__(truth, folder)
        self.rs = self.params["sphere_radius"]
        self.c = np.array(self.params["centre"], float)
        self.depth = self.r - (np.hypot(self.c[0], self.c[2]) - self.rs)

    def _on_cap(self, p):
        """True where the cap is the nearer piece of the surface (and that distance).

        Each piece counts only on its side of the other, with a 1e-4 mm margin for
        the float32 rounding of STL vertices on the rim."""
        to_c = np.linalg.norm(p - self.c, axis=-1)
        d_cap = np.where(self._rho(p) <= self.r + 1e-4, np.abs(to_c - self.rs), np.inf)
        d_cyl = np.where(to_c >= self.rs - 1e-4, np.abs(self._rho(p) - self.r), np.inf)
        return d_cap < d_cyl, np.minimum(d_cap, d_cyl)

    def distance(self, points):
        return self._on_cap(np.asarray(points, float))[1]

    def normal(self, points):
        p = np.asarray(points, float)
        cap = self._on_cap(p)[0]
        n = super().normal(p)
        n[cap] = _unit(self.c - p[cap])  # outward: out of the body, towards the centre
        return n

    def principal(self, points):
        p = np.asarray(points, float)
        k1, k2, d1, d2 = super().principal(p)
        cap = self._on_cap(p)[0]
        k1[cap] = k2[cap] = 1 / self.rs  # concave in every direction
        n = self.normal(p)[cap]
        d1[cap] = _unit(Y - (n @ Y)[:, None] * n)
        d2[cap] = np.cross(n, d1[cap])
        return k1, k2, d1, d2

    def _revolution(self):
        return Mandrel._revolution(self)

    def rim(self, n):
        """n points on each half of the rim (intersection of sphere and cylinder)."""
        # Points (R cos t, y, R sin t) on the sphere: (y - cy)^2 = rs^2 - |(R cos t, R sin t) - (cx, cz)|^2.
        cx, cy, cz = self.c
        phi = np.arctan2(cz, cx)
        half = np.arccos(
            (self.r**2 + cx * cx + cz * cz - self.rs**2)
            / (2 * self.r * np.hypot(cx, cz))
        )
        t = phi + np.linspace(-half, half, n)
        dy = np.sqrt(
            np.clip(
                self.rs**2
                - (self.r * np.cos(t) - cx) ** 2
                - (self.r * np.sin(t) - cz) ** 2,
                0,
                None,
            )
        )
        t, y = np.concatenate([t, t]), np.concatenate([cy + dy, cy - dy])
        return np.stack([self.r * np.cos(t), y, self.r * np.sin(t)], -1)


SHAPES = {
    "cylinder": Cylinder,
    "elliptic": Elliptic,
    "vessel": Vessel,
    "torus": Torus,
    "dimple": Dimple,
}
