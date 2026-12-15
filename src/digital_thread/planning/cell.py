"""Cell frame (notebook 02, P8a, P7): the mandrel placed in BASE 1 by `machine.json`,
and a P3 path as moves of the cell (the machine path).

`cell_transform`, the constants S_MAX to PICK_TOL and the functions from
`axis_distance` to `free_fibre_hits` are the production copies of the notebook
cells `# Cell frame` and `# Machine path` (kept identical by the reference test). Package only: `Machine` (the `machine.json`
values, read and written; a missing file or value gives the defaults, other content
of the file is kept on writing), `MachinePath` with its summary and `machine_path`.
"""

import json
from dataclasses import asdict, dataclass, fields, replace
from itertools import pairwise
from pathlib import Path

import numpy as np
import open3d as o3d

from digital_thread.geometry import mesh_scene
from digital_thread.planning.engine import TowPath
from digital_thread.planning.surface import Surface
from digital_thread.touch_down import body_angle

MAX_YAW = 20.0  # deg: the head's yaw A at most
ROLLER_MARGIN = 10.0  # mm: the roller closer than the contact offset less this flags
MAX_MANDREL_SPEED = 36.0  # deg/s: 0.1 rev/s, the limit of the monitoring capture


def cell_transform(
    axis_point, axis_dir, y_offset, axis_flip, e1_offset, e1_sign, eye_side, e1
):
    """4x4 homogeneous transform (STEP frame -> BASE 1, mm) of the mandrel at
    E1 = e1 (deg). The axis point goes to (0, y_offset, 0); the oriented axis
    axis_dir to +Y (to -Y with axis_flip). A point at body angle phi lies at the
    cell angle phi - e1_offset + e1_sign * e1, counted counter-clockwise about
    the oriented axis from the eye side (eye_side * X); so at E1 = 0 body angle
    e1_offset faces the payout roller, and with e1_sign = -1 decreasing E1 turns
    the mandrel counter-clockwise about its oriented axis (notebook 01
    convention)."""
    a = np.asarray(axis_dir, dtype=float)
    a = a / np.linalg.norm(a)
    zero = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = zero - (zero @ a) * a  # body angle 0 (touch-down model of notebook 01)
    u /= np.linalg.norm(u)
    v = np.cross(a, u)  # body angle 90 deg
    x, y = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    axis = -y if axis_flip else y  # the oriented axis in BASE 1
    eye = 0.0 if eye_side > 0 else 180.0  # cell angle of the eye side from +X
    theta = np.radians(e1_sign * e1 - e1_offset + eye)  # cell angle of body angle 0
    cu = np.cos(theta) * x + np.sin(theta) * np.cross(axis, x)
    cv = np.cross(axis, cu)
    rotation = np.column_stack([cu, cv, axis]) @ np.vstack([u, v, a])
    m = np.eye(4)
    m[:3, :3] = rotation
    m[:3, 3] = y_offset * y - rotation @ np.asarray(axis_point, dtype=float)
    return m


S_MAX = 1000.0  # mm: the longest free fibre looked for
S_STEP = 2.0  # mm: the free fibre lengths tried before the root is refined
ROLLER_POINTS = 9  # points along the roller axis checked against the surface
FIBRE_START = 1.0  # mm after the touch-down point: the free fibre ray starts
FIBRE_LIFT = 0.1  # mm off the surface: the samples lie up to 0.1 mm off the facets
PICK_TOL = 1e-4  # mm: float32 picks the closest triangle to within about this


def axis_distance(points, axis_point, axis_dir):
    """Distance (k,) (mm) of points (k, 3) from the winding axis (unit axis_dir)."""
    rel = points - axis_point
    return np.linalg.norm(rel - np.outer(rel @ axis_dir, axis_dir), axis=1)


def roller_pose(points, tangents, normals, radius, side):
    """Free fibre direction t (k, 3), band side b = n x t (k, 3) and the TCP at a free
    fibre of length 0 (k, 3) of each path sample (points, tangents, unit normals;
    STEP frame, mm). P7 Specs, Kinematics, first clause: t is the path tangent in the
    tangent plane of the normal (the smooth mandrel's, not the facet's the path was
    marched on); TCP(s) = p + side R (t x b) + s t, side +1 with the tow under the
    roller."""
    t = tangents - np.sum(tangents * normals, axis=1)[:, None] * normals
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    b = np.cross(normals, t)
    return t, b, points + side * radius * np.cross(t, b)


def free_fibre_length(scene, base, fibre, offset):
    """Free fibre length s (k,) (mm) solving dist(base + s fibre, surface) = offset
    (P7 Specs, Kinematics, second clause; the surface of the raycasting `scene`): the
    smallest s in [0, S_MAX], from S_STEP steps refined by bisection; and the mask
    (k,) of the samples where there is one (else s of the distance nearest the
    offset)."""
    s = np.arange(0.0, S_MAX + S_STEP / 2, S_STEP)

    def gap(lengths):
        points = base[:, None] + lengths[..., None] * fibre[:, None]
        query = o3d.core.Tensor(points.reshape(-1, 3).astype(np.float32))
        return scene.compute_distance(query).numpy().reshape(lengths.shape) - offset

    g = gap(np.broadcast_to(s, (len(base), len(s))))
    reached = g >= 0
    solved = reached.any(axis=1)
    first = np.where(solved, reached.argmax(axis=1), np.abs(g).argmin(axis=1))
    hi = s[first]
    lo = np.where(solved & (first > 0), hi - S_STEP, hi)
    for _ in range(20):  # S_STEP / 2^20: 2e-6 mm
        mid = (lo + hi) / 2
        above = gap(mid[:, None])[:, 0] >= 0
        lo, hi = np.where(above, lo, mid), np.where(above, mid, hi)
    return hi, solved


def cap_free_fibre(length, solved, cap):
    """Free fibre lengths (k,) (mm) at most `cap` (mm; None: no cap) and the mask
    (k,) of the capped samples (P7 Specs, Kinematics, free fibre cap): where the
    contact offset needs a longer free fibre, or is not reached (`solved` False),
    the TCP moves along the free fibre towards the touch-down point until it is
    `cap` long."""
    if cap is None:
        return length, np.zeros(len(length), dtype=bool)
    capped = (length > cap) | ~solved
    return np.where(capped, cap, length), capped


def facing_direction(vertices, faces, scene, tcp):
    """Unit facing direction (k, 3): from the facing point (the TCP's closest point
    on the mesh vertices, faces) to the TCP (k, 3), the direction the contact offset
    is measured along (P7 Specs, Kinematics, third clause). The raycasting `scene`
    (float32) finds the triangle; the closest point on it is found in float64: the
    projection onto its plane if inside (or outside by less than PICK_TOL, where
    float32 may have picked the neighbour of the triangle it lies in), else the
    nearest point of its edges."""
    query = o3d.core.Tensor(tcp.astype(np.float32))
    ids = scene.compute_closest_points(query)["primitive_ids"].numpy()
    corners = vertices[faces[ids.astype(np.int64)]]  # (k, 3, 3)
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    closest = tcp - np.sum((tcp - a) * n, axis=1)[:, None] * n
    edges = ((a, b), (b, c), (c, a))
    inside = np.ones(len(tcp), dtype=bool)
    for u, v in edges:  # on the inner side of every edge, within PICK_TOL
        side = np.sum(np.cross(v - u, closest - u) * n, axis=1)
        inside &= side >= -PICK_TOL * np.linalg.norm(v - u, axis=1)
    best = np.full(len(tcp), np.inf)
    on_edge = closest.copy()
    for u, v in edges:
        d = v - u
        t = np.clip(np.sum((tcp - u) * d, axis=1) / np.sum(d * d, axis=1), 0, 1)
        point = u + t[:, None] * d
        gap = np.linalg.norm(tcp - point, axis=1)
        nearer = gap < best
        best, on_edge[nearer] = np.where(nearer, gap, best), point[nearer]
    away = tcp - np.where(inside[:, None], closest, on_edge)
    return away / np.linalg.norm(away, axis=1, keepdims=True)


def mandrel_angle(tcp, axis_point, axis_dir, e1_sign, eye_side, axis_flip, height):
    """E1 (k,) (deg) that turns each TCP (STEP frame) into the plane Z = height of
    BASE 1 on the eye side, 0 at the first, and the start body angle (deg, in
    [0, 360)): the body angle that faces the roller at E1 = 0. P7 Specs,
    Kinematics, third clause: theta = asin(eye_side c h / rho),
    E1 = e1_sign (theta - phi + phi_0 - theta_0), body angles phi of notebook 01's
    touch-down model, unwrapped along the path."""
    phi = body_angle(tcp, axis_point, axis_dir)
    rho = axis_distance(tcp, axis_point, axis_dir / np.linalg.norm(axis_dir))
    c = 1 if axis_flip else -1  # Z of the oriented axis x X in BASE 1
    theta = np.degrees(np.arcsin(eye_side * c * height / rho))
    start = phi[0] - theta[0]
    return e1_sign * (theta - phi + start), start % 360.0


def eye_frame(eye_side):
    """Diagonal (3,) turning BASE 1 into the eye frame and back: BASE 1 itself for
    the eye side -X, turned 180 deg about Z for +X, so that the head lies at -X and
    its axis at A = 0 points along +X to the winding axis."""
    return np.array([-eye_side, -eye_side, 1.0])


def head_angles(fibre, facing, eye_side, max_yaw):
    """E2, A and the yaw beyond the limit (k,) (deg) of the head for free fibre
    directions (k, 3) and facing directions (k, 3) (BASE 1). P7 Specs, Kinematics,
    fourth and fifth clauses, in the eye frame: A turns the head axis (+X at A = 0,
    towards the winding axis) onto the inward facing direction projected into the
    plane of the TCP height, at most `max_yaw`; E2 turns the roller axis
    Rz(A) Rx(E2) (0, 1, 0) perpendicular to the fibre, along e x t with e the head
    axis, continuous along the path (the roller axis is a line: E2 and E2 + 180 are
    the same)."""
    q = eye_frame(eye_side)
    f, t = facing * q, fibre * q
    wanted = np.degrees(np.arctan2(-f[:, 1], -f[:, 0]))
    yaw = np.clip(wanted, -max_yaw, max_yaw) + 0.0  # no -0
    a = np.radians(yaw)
    r = np.cross(np.column_stack([np.cos(a), np.sin(a), np.zeros_like(a)]), t)
    along = -np.sin(a) * r[:, 0] + np.cos(a) * r[:, 1]  # Rz(-A) r, its Y
    e2 = (np.degrees(np.arctan2(r[:, 2], along)) + 90.0) % 180.0 - 90.0
    return np.unwrap(e2, period=180.0), yaw, np.abs(wanted) - np.abs(yaw)


def roller_axis(yaw, e2, eye_side):
    """Unit roller axis (k, 3) in BASE 1 at A = yaw and E2 (k,) (deg): the eye
    frame's Rz(A) Rx(E2) (0, 1, 0) (P7 Specs, Kinematics, fifth clause)."""
    a, e = np.radians(yaw), np.radians(e2)
    axis = np.column_stack([-np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)])
    return axis * eye_frame(eye_side)


def join_lines(tcp, e1, arc_length, radius, tolerance):
    """Sample indices (j,) of the program lines (P7 Specs, Lines): from the first
    sample, each line as far as every skipped sample k keeps the TCP's deviation
    relative to the mandrel within `tolerance` (mm), bounded by its deviation from
    the linear TCP move (k, 3) plus its E1 (k,) (deg) deviation from the linear E1
    times radius[k] (the TCP's distance from the winding axis, mm); the sample taken
    at its fraction of the move's arc length. The last sample is always a line."""
    lines, i, n = [0], 0, len(tcp)
    while i < n - 1:
        j = i + 1
        while j + 1 < n:
            k = np.arange(i + 1, j + 1)  # skipped by the move i -> j + 1
            f = (arc_length[k] - arc_length[i]) / (arc_length[j + 1] - arc_length[i])
            off = tcp[k] - tcp[i] - f[:, None] * (tcp[j + 1] - tcp[i])
            turn = e1[k] - e1[i] - f * (e1[j + 1] - e1[i])
            bound = np.linalg.norm(off, axis=1) + np.abs(np.radians(turn)) * radius[k]
            if (bound > tolerance).any():
                break
            j += 1
        lines.append(j)
        i = j
    return np.array(lines)


def move_deviation(transform, tcp, e1, lines, tcp_step, sides, steps):
    """Deviation (mm) of the moves between program lines from the plan, each
    (j - 1, steps - 1) at `steps` - 1 points inside each move (P7 Specs, Lines): the
    TCP (k, 3) (BASE 1) and E1 (k,) linear between the lines (sample indices),
    turned back to the mandrel by transform(E1) (4x4, STEP -> BASE 1); its distance
    from the polyline of the planned TCPs tcp_step (k, 3) (STEP frame) of the move,
    and the component of that offset along the band side (sides (k, 3),
    interpolated): the estimated touch-down deviation (to first order the
    touch-down point moves sideways with the free fibre; not simulated)."""
    f = np.arange(1, steps) / steps
    full, lateral = [], []
    for i, j in pairwise(lines):
        for x in f:
            m = transform(e1[i] + x * (e1[j] - e1[i]))
            q = (tcp[i] + x * (tcp[j] - tcp[i]) - m[:3, 3]) @ m[:3, :3]
            a, b = tcp_step[i:j], tcp_step[i + 1 : j + 1]
            d = b - a
            s = np.clip(np.sum((q - a) * d, axis=1) / np.sum(d * d, axis=1), 0, 1)
            near = a + s[:, None] * d
            g = np.argmin(np.linalg.norm(q - near, axis=1))
            side = (1 - s[g]) * sides[i + g] + s[g] * sides[i + g + 1]
            full.append(np.linalg.norm(q - near[g]))
            lateral.append(abs((q - near[g]) @ side) / np.linalg.norm(side))
    shape = (-1, steps - 1)
    return np.reshape(full, shape), np.reshape(lateral, shape)


def mandrel_speed(tcp, e1, vel_cp, vel_extax, max_e1_speed):
    """Mandrel speed (deg/s) of each move between program lines (TCP (j, 3) mm, E1
    (j,) deg; P7 Specs, Speed): |dE1| over the larger of the TCP's time at $VEL.CP
    (m/s) and E1's at $VEL_EXTAX[1] (% of the maximum E1 speed, deg/s); NaN without a
    maximum."""
    turn = np.abs(np.diff(e1))
    if max_e1_speed is None:
        return turn * np.nan
    travel = np.linalg.norm(np.diff(tcp, axis=0), axis=1) / 1000.0  # m
    duration = np.maximum(travel / vel_cp, turn / (vel_extax / 100.0 * max_e1_speed))
    return np.divide(turn, duration, out=np.zeros_like(turn), where=duration > 0)


def roller_distance(scene, tcp, axes, length):
    """Distance (k,) (mm) from the roller's axis (of `length` about its unit axes
    (k, 3) through the TCPs (k, 3)) to the surface of the raycasting `scene`: the
    smallest of ROLLER_POINTS points along it (P7 Specs, Checks)."""
    along = np.linspace(-length / 2, length / 2, ROLLER_POINTS)
    points = tcp[:, None] + along[None, :, None] * axes[:, None]
    query = o3d.core.Tensor(points.reshape(-1, 3).astype(np.float32))
    distance = scene.compute_distance(query).numpy()
    return distance.reshape(len(tcp), ROLLER_POINTS).min(axis=1)


def free_fibre_hits(scene, points, tangents, normals, lengths):
    """Mask (k,): the free fibre from FIBRE_START (mm) after the touch-down point
    along the tangent up to the roller (lengths (k,), mm) cuts the surface of the
    scene (P7 Specs, Checks); the ray starts FIBRE_LIFT off the surface along the
    normal."""
    origins = points + FIBRE_START * tangents + FIBRE_LIFT * normals
    rays = np.hstack([origins, tangents]).astype(np.float32)
    hit = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
    return hit < lengths - FIBRE_START


@dataclass(frozen=True)
class Machine:
    """`machine.json`: the mandrel's placement in BASE 1 (P8a) and the cell (P7)."""

    y_offset: float = 0.0  # mm: the STEP axis point on BASE 1's Y axis
    axis_flip: bool = False  # oriented winding axis along -Y instead of +Y
    e1_offset: float = 0.0  # deg: body angle facing the payout roller at E1 = 0
    e1_sign: int = -1  # -1: decreasing E1 turns the mandrel CCW (notebook 01); +1
    eye_side: int = -1  # the TCP at -X (-1, as in the example) or +X (+1) of BASE 1
    roller_diameter: float = 50.0  # mm, payout roller
    roller_length: float = 40.0  # mm (to be measured)
    roller_side: str = "under"  # the tow leaves the roller's underside, or "over"
    hang_up: tuple = (-150.0, 410.0, 0.0, 0.0)  # X, Y, Z (mm), E2 (deg)
    max_e1_speed: float | None = None  # deg/s at $VEL_EXTAX[1] = 100; None: unknown
    contact_offset: float = 50.0  # mm: TCP from the surface along the facing normal
    tcp_height: float = 0.0  # mm: Z of the TCP in BASE 1
    retract: float = 200.0  # mm: the head moves away from the mandrel before the cut
    max_free_fibre: float | None = 200.0  # mm: free fibre cap (None: no cap)

    def __post_init__(self):
        if self.e1_sign not in (-1, 1):
            raise ValueError(f"e1_sign must be -1 or 1, not {self.e1_sign!r}")
        if self.eye_side not in (-1, 1):
            raise ValueError(f"eye_side must be -1 or 1, not {self.eye_side!r}")
        if self.roller_side not in ("under", "over"):
            raise ValueError(
                f"roller_side must be 'under' or 'over', not {self.roller_side!r}"
            )

    def transform(self, axis_point, axis_dir, e1=0.0):
        """STEP -> BASE 1 transform (4x4) of the mandrel at E1 = e1 (deg)."""
        return cell_transform(
            axis_point,
            axis_dir,
            self.y_offset,
            self.axis_flip,
            self.e1_offset,
            self.e1_sign,
            self.eye_side,
            e1,
        )

    @classmethod
    def load(cls, path):
        """The values of `machine.json` at `path`; the defaults where the file or
        a value is missing. Other content of the file is ignored."""
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        values = {}
        for f in fields(cls):
            if f.name in data:
                value, default = data[f.name], f.default
                if isinstance(default, tuple):
                    value = tuple(float(x) for x in value)
                elif default is not None and value is not None:
                    value = type(default)(value)
                values[f.name] = value
        return cls(**values)

    def save(self, path):
        """Write the values to `machine.json` at `path`, keeping any other content
        of an existing file."""
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        data.update(asdict(self))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def as_machine(value):
    """A Machine from a Machine, a `machine.json` path or None (the defaults)."""
    if value is None:
        return Machine()
    if isinstance(value, Machine):
        return value
    return Machine.load(value)


@dataclass
class MachinePath:
    """A P3 path as program lines of the cell (BASE 1, mm and deg). Per line (j,):
    the path sample it reaches and the head there; the flags of the move that ends
    there (line 0: of the start)."""

    path: TowPath
    machine: Machine  # e1_offset: the start body angle (faces the roller at E1 = 0)
    axis_point: np.ndarray  # (3,) winding axis of the surface (STEP frame)
    axis_dir: np.ndarray  # (3,) unit
    vel_cp: float  # m/s, $VEL.CP
    vel_extax: float  # % of the maximum E1 speed, $VEL_EXTAX[1]
    # Per path sample (k,)
    sample_tcp: np.ndarray  # (k, 3) BASE 1
    sample_e1: np.ndarray  # (k,) deg, 0 at the start
    free_fibre_length: np.ndarray  # (k,) mm
    fibre: np.ndarray  # (k, 3) unit free fibre direction (STEP frame)
    tcp_step: np.ndarray  # (k, 3) the TCP in the STEP frame
    sides: np.ndarray  # (k, 3) band side b = n x t
    # Per program line (j,)
    lines: np.ndarray  # (j,) sample index
    tcp: np.ndarray  # (j, 3) mm
    e1: np.ndarray  # (j,) deg
    e2: np.ndarray  # (j,) deg
    yaw: np.ndarray  # (j,) deg, A
    yaw_excess: np.ndarray  # (j,) deg, largest yaw beyond MAX_YAW the head needed
    roller_distance: np.ndarray  # (j,) mm, smallest from the roller axis to the surface
    short_fibre: np.ndarray  # (j,) bool: free fibre shorter than the roller radius
    fibre_hits: np.ndarray  # (j,) bool: the free fibre cuts into the surface
    unsolved: np.ndarray  # (j,) bool: no free fibre length gives the contact offset
    capped: np.ndarray  # (j,) bool: free fibre capped (the TCP nearer than the offset)
    mandrel_speed: np.ndarray  # (j,) deg/s, NaN at line 0 or not checked
    e1_increase: np.ndarray  # (j,) bool: E1 increases within the move

    @property
    def start_body_angle(self):
        """deg: the body angle that faces the payout roller at E1 = 0."""
        return self.machine.e1_offset

    @property
    def roller_close(self):
        """(j,) bool: the roller closer than the contact offset less ROLLER_MARGIN."""
        limit = self.machine.contact_offset - ROLLER_MARGIN
        return self.roller_distance < limit

    @property
    def collision(self):
        """(j,) bool: the roller too close, the free fibre too short or cutting into
        the surface, or no contact offset reached."""
        return self.roller_close | self.short_fibre | self.fibre_hits | self.unsolved

    @property
    def yaw_limit(self):
        """(j,) bool: the head needed more yaw than MAX_YAW."""
        return self.yaw_excess > 1e-9

    @property
    def speed_limit(self):
        """(j,) bool: mandrel speed above MAX_MANDREL_SPEED."""
        return np.nan_to_num(self.mandrel_speed) > MAX_MANDREL_SPEED

    def positions(self):
        """(j, 8) absolute X, Y, Z, A, B, C, E1, E2 per line (kuka.AXES order)."""
        zero = np.zeros(len(self.lines))
        return np.column_stack([self.tcp, self.yaw, zero, zero, self.e1, self.e2])

    def roller_axes(self, yaw, e2):
        """Unit roller axes (k, 3) (BASE 1) at A = yaw and E2 (k,) (deg)."""
        return roller_axis(yaw, e2, self.machine.eye_side)

    def deviation(self, steps=10):
        """The TCP's deviation relative to the mandrel and the estimated touch-down
        deviation (mm), each (j - 1, steps - 1) inside the moves (`move_deviation`)."""
        return move_deviation(
            lambda e1: self.machine.transform(self.axis_point, self.axis_dir, e1),
            self.sample_tcp,
            self.sample_e1,
            self.lines,
            self.tcp_step,
            self.sides,
            steps,
        )

    def summary(self) -> str:
        """On-screen text: lines, axes, free fibre, flags."""
        n, m = len(self.lines), self.machine
        s = self.free_fibre_length
        lines = [
            (
                f"Machine path: {n} lines for {len(self.sample_e1)} samples "
                f"({self.path.arc_length[-1]:.1f} mm), E1 0 to {self.e1.min():.1f} "
                f"deg ({-self.e1.min() / max(n - 1, 1):.1f} deg per line); start "
                f"body angle {self.start_body_angle:.1f} deg"
            ),
            (
                f"  A {self.yaw.min():.1f} to {self.yaw.max():.1f} deg, E2 "
                f"{self.e2.min():.1f} to {self.e2.max():.1f} deg, free fibre "
                f"{s.min():.1f} to {s.max():.1f} mm"
            ),
            (
                f"  yaw limit on {self.yaw_limit.sum()} lines (up to "
                f"{self.yaw_excess.max():.1f} deg beyond {MAX_YAW:g})"
            ),
            (
                f"  collisions on {self.collision.sum()} lines: roller within "
                f"{m.contact_offset - ROLLER_MARGIN:g} mm on {self.roller_close.sum()} "
                f"(closest {self.roller_distance.min():.1f} mm), free fibre short on "
                f"{self.short_fibre.sum()}, cutting in on {self.fibre_hits.sum()}, "
                f"no contact offset on {self.unsolved.sum()}"
            ),
        ]
        if self.capped.any():
            lines.append(
                f"  free fibre capped at {m.max_free_fibre:g} mm on "
                f"{self.capped.sum()} lines"
            )
        if m.max_e1_speed is None:
            lines.append("  speed not checked (no maximum E1 speed in machine.json)")
        else:
            lines.append(
                f"  speed limit ({MAX_MANDREL_SPEED:g} deg/s) on "
                f"{self.speed_limit.sum()} lines (up to "
                f"{np.nanmax(self.mandrel_speed, initial=0.0):.1f} deg/s)"
            )
        if self.e1_increase.any():
            lines.append(f"  E1 increases on {self.e1_increase.sum()} lines")
        return "\n".join(lines)


def machine_path(
    path: TowPath,
    surface: Surface,
    machine=None,
    chord_tolerance=3.0,
    vel_cp=1.0,
    vel_extax=100.0,
    check_surfaces=None,
) -> MachinePath:
    """The program lines of the cell for a P3 path on `surface` (the surface it was
    planned on, bare or built up): `machine` a Machine, a `machine.json` path or None
    (the defaults; its contact offset and TCP height place the head),
    `chord_tolerance` (mm) for joining samples into moves, the speeds $VEL.CP (m/s)
    and $VEL_EXTAX[1] (%) for the speed check. `check_surfaces`: the surfaces of
    the checks (roller, free fibre) as (first sample, Surface) pairs in sample
    order, each for the samples from its first one on (P5: each part of a plan on
    the surface it was marched on, `plies.Plan.marched_on`); None: `surface`.
    ValueError for a failed path (no program is written from it)."""
    if path.failure is not None:
        raise ValueError(f"the path failed ({path.failure}): no machine path")
    m, s = as_machine(machine), surface
    radius = m.roller_diameter / 2
    side = 1 if m.roller_side == "under" else -1
    scene = mesh_scene(s.vertices, s.faces)
    fibre, sides, base = roller_pose(
        path.points, path.tangents, path.normals, radius, side
    )
    length, solved = free_fibre_length(scene, base, fibre, m.contact_offset)
    length, capped = cap_free_fibre(length, solved, m.max_free_fibre)
    tcp_step = base + length[:, None] * fibre
    facing = facing_direction(s.vertices, s.faces, scene, tcp_step)
    e1, start = mandrel_angle(
        tcp_step,
        s.axis_point,
        s.axis_dir,
        m.e1_sign,
        m.eye_side,
        m.axis_flip,
        m.tcp_height,
    )
    m = replace(m, e1_offset=start)
    t = np.array([m.transform(s.axis_point, s.axis_dir, e) for e in e1])
    rotation = t[:, :3, :3]
    tcp = np.einsum("kij,kj->ki", rotation, tcp_step) + t[:, :3, 3]
    e2, yaw, excess = head_angles(
        np.einsum("kij,kj->ki", rotation, fibre),
        np.einsum("kij,kj->ki", rotation, facing),
        m.eye_side,
        MAX_YAW,
    )
    rho = axis_distance(tcp_step, s.axis_point, s.axis_dir)
    lines = join_lines(tcp, e1, path.arc_length, rho, chord_tolerance)
    # Checks per sample, with the roller axis the head reaches (back to STEP).
    roller = np.einsum("kji,kj->ki", rotation, roller_axis(yaw, e2, m.eye_side))
    checked = [(0, s)] if check_surfaces is None else list(check_surfaces)
    ends = [first for first, _ in checked[1:]] + [len(path.points)]
    near, hits = np.empty(len(e1)), np.empty(len(e1), dtype=bool)
    for (first, on), last in zip(checked, ends, strict=True):
        part = slice(first, last)
        on_scene = scene if on is s else mesh_scene(on.vertices, on.faces)
        near[part] = roller_distance(
            on_scene, tcp_step[part], roller[part], m.roller_length
        )
        hits[part] = free_fibre_hits(
            on_scene, path.points[part], fibre[part], path.normals[part], length[part]
        )
    # Per line: the samples of the move ending there.
    starts = np.r_[0, lines[:-1] + 1]
    increase = np.r_[False, np.diff(e1) > 0]
    speed = mandrel_speed(tcp[lines], e1[lines], vel_cp, vel_extax, m.max_e1_speed)
    return MachinePath(
        path=path,
        machine=m,
        axis_point=s.axis_point,
        axis_dir=s.axis_dir,
        vel_cp=float(vel_cp),
        vel_extax=float(vel_extax),
        sample_tcp=tcp,
        sample_e1=e1,
        free_fibre_length=length,
        fibre=fibre,
        tcp_step=tcp_step,
        sides=sides,
        lines=lines,
        tcp=tcp[lines],
        e1=e1[lines],
        e2=e2[lines],
        yaw=yaw[lines],
        yaw_excess=np.maximum.reduceat(excess, starts),
        roller_distance=np.minimum.reduceat(near, starts),
        short_fibre=np.logical_or.reduceat(length < radius, starts),
        fibre_hits=np.logical_or.reduceat(hits, starts),
        unsolved=np.logical_or.reduceat(~solved & ~capped, starts),
        capped=np.logical_or.reduceat(capped, starts),
        mandrel_speed=np.r_[np.nan, speed],
        e1_increase=np.logical_or.reduceat(increase, starts),
    )
