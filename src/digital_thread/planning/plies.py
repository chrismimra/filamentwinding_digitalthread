"""Ply mode (notebook 02, P5): a winding of plies, circuit by circuit, as one path.

Copy of the notebook cell `# Ply mode` (kept identical by the reference test): the
band width and the circuit count, the perimeter of a spine section, positions on
the start cross-section, where a circuit returns to it, the coverage shares of a
ply, the landing target and its secant iteration, the hoop angle and revolutions,
a point's spine station and the spine's length (a hoop's range) and a connector's
sweep. Package only: `winding.json` (`read_winding`, `Ply`), the
circuits and hoop revolutions marched with P3 and P4 (`march`) on the surface built
up by the tows before them (P1), the connectors between plies, all joined into one
path, `Plan` with its summary, `plan.npz` (`Plan.save`, `Plan.load`) and
`plan_plies`.
"""

import json
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import NamedTuple

import numpy as np

from digital_thread.mapping import axis_frame
from digital_thread.planning.analysis import section_points
from digital_thread.planning.buildup import band_faces
from digital_thread.planning.curvature import face_areas
from digital_thread.planning.engine import TowPath, checkpoint, march
from digital_thread.planning.spine import spine_curve
from digital_thread.planning.surface import TOW_WIDTH, Surface
from digital_thread.planning.turnaround import ConnectorTarget, Extension

# The role of each sample of a plan (P5 Specs): indices into ROLES.
ROLES = ("leg", "turnaround", "extension", "connector")
LEG, TURNAROUND, EXTENSION, CONNECTOR = range(len(ROLES))


def band_width(width, alpha):
    """b = w / cos(alpha) (mm): the width a tow of width w (mm) at the winding angle
    alpha (deg) takes on the start cross-section (P5 Specs, Band width and circuit
    count)."""
    return width / np.cos(np.radians(alpha))


def circuit_count(perimeter, width, alpha):
    """n = ceil(P_max cos(alpha) / w): the circuits of a helical ply at alpha (deg)
    that cover the largest section perimeter P_max (mm) with bands of tows of width
    w (mm), b = w / cos(alpha) each (P5 Specs, Band width and circuit count). A
    ratio within 1e-9 of a whole number is that number."""
    return int(np.ceil(perimeter * np.cos(np.radians(alpha)) / width - 1e-9))


def section_perimeter(vertices, faces, axis_point, axis_dir, station):
    """Perimeter (mm) of the section of the surface by the plane perpendicular to the
    winding axis at the axial coordinate `station` (a spine section, P1): the summed
    length of the segments where the plane cuts the faces (`section_points`; all
    loops, the winding surface has no inner ones)."""
    points = section_points(vertices, faces, axis_point, axis_dir, station)[0]
    half = len(points) // 2
    return float(np.linalg.norm(points[:half] - points[half:], axis=1).sum())


def section_positions(
    vertices, faces, axis_point, axis_dir, station, centre, origin, points
):
    """Positions (j,) (mm) of points (j, 3) on the start cross-section, the section at
    the axial coordinate `station` (as `section_perimeter`): the arc length along the
    section from the origin (3,) (the ply's first start) to the point, in the
    direction of decreasing body angle, in [0, perimeter) (P5 Specs, Start
    cross-section); and the perimeter (mm). The section's corners are ordered by
    their angle about the centre (3,) (the spine point of the section), so the
    section must be star-shaped about it; a point counts at its angle."""
    a, e1, e2 = axis_frame(axis_dir)
    corners = section_points(vertices, faces, axis_point, a, station)[0]

    def plane(p):
        rel = np.asarray(p, dtype=float).reshape(-1, 3) - axis_point
        return np.stack([rel @ e1, rel @ e2], axis=1)

    c, o = plane(centre)[0], plane(origin)[0]

    def turned(q):  # rad from the origin, clockwise about the axis: in [0, 2 pi)
        q = q - c
        return (np.arctan2(*(o - c)[::-1]) - np.arctan2(q[:, 1], q[:, 0])) % (2 * np.pi)

    order = np.argsort(turned(corners), kind="stable")
    chain = np.concatenate([o[None], corners[order], o[None]])
    angle = np.concatenate([[0.0], turned(corners)[order], [2 * np.pi]])
    length = np.concatenate(
        [[0.0], np.cumsum(np.linalg.norm(np.diff(chain, axis=0), axis=1))]
    )
    perimeter = length[-1]
    return np.interp(turned(plane(points)), angle, length) % perimeter, perimeter


def circuit_end(points, arc_length, axis_point, axis_dir, station, heading, width):
    """Arc length (mm) where a circuit (points (k, 3), arc lengths (k,)), started on
    the start cross-section (the plane perpendicular to the winding axis at the
    axial coordinate `station`) with the heading +1 (towards +axis) or -1, returns
    to it: its first crossing of the plane in that heading after it has come more
    than `width` (mm) behind it (P5 Specs, Circuit), linear between the points.
    None if it does not return."""
    d = heading * ((points - axis_point) @ axis_dir - station)
    behind = np.flatnonzero(d < -width)
    if not behind.size:
        return None
    ahead = np.flatnonzero(d[behind[0] :] >= 0)
    if not ahead.size:
        return None
    i = behind[0] + ahead[0]
    t = -d[i - 1] / (d[i] - d[i - 1])
    return float(arc_length[i - 1] + t * (arc_length[i] - arc_length[i - 1]))


def coverage_shares(added, area, outside):
    """The rough coverage of a ply (P5 Specs, Coverage map): the shares (3,) of the
    area of the faces `outside` (m,) the non-wind area (face areas (m,), mm^2) that
    the ply covers with 0, 1 and 2+ tows; `added` (m,) is the tow count per face
    the ply added to the build-up record (face centroid in band, P1)."""
    count = np.minimum(added[outside], 2)
    return np.bincount(count, area[outside], minlength=3) / area[outside].sum()


LANDING_TOL = 0.5  # mm: a landing this close to its target is reached
LANDING_STEPS = 10  # landings tried per circuit (secant iteration)


def landing_target(free, band, wound, perimeter, tol=LANDING_TOL):
    """The index k of the position k b on the start cross-section (b the band
    width, mm; around the section of the given perimeter, mm) where a circuit
    that lands free at the position `free` (mm) is to land (P5 Specs, Landing
    "extend"): the next of the n positions ahead of it (increasing position; one
    up to tol behind counts as reached) that is not wound (wound (n,) bool); the
    ply's first start (k = 0) when all are wound (the last circuit)."""
    ahead = (np.arange(len(wound)) * band - free + tol) % perimeter - tol
    if wound.all():
        return 0
    return int(np.argmin(np.where(wound, np.inf, ahead)))


def landing_secant(miss, first, tol=LANDING_TOL, steps=LANDING_STEPS):
    """The extension e (mm, at least 0) of a circuit's second turnaround that lands
    it on its target (P5 Specs, Landing "extend"): miss(e) (mm, positive ahead of
    the target) within tol, by the secant method from e = first, its second step
    at the slope 1 (on a cylinder the extension moves the landing along by its
    length; also where the slope found is not positive); a step below 0 is taken
    at 0, the same extension twice ends the iteration. At most `steps` calls of
    miss. Returns the extension tried with the smallest |miss|, that miss, the
    number of calls and whether it is within tol."""
    tried, misses = [float(first)], [miss(first)]
    while abs(misses[-1]) > tol and len(tried) < steps:
        slope = 1.0
        if len(tried) > 1:
            found = (misses[-1] - misses[-2]) / (tried[-1] - tried[-2])
            slope = found if found > 0 else 1.0
        e = max(tried[-1] - misses[-1] / slope, 0.0)
        if e in tried:
            break
        tried.append(e)
        misses.append(miss(e))
    best = int(np.argmin(np.abs(misses)))
    return tried[best], misses[best], len(tried), abs(misses[best]) <= tol


CONNECTOR_SWEEP = 180.0  # deg of body angle: a connector that sweeps more is flagged


def hoop_angle(perimeter, width):
    """The winding angle alpha (deg) of a hoop ply on a spine section of the given
    perimeter P (mm): tan(alpha) = P / w, so that the hoop advances one tow width
    w (mm) along the spine per revolution (P5 Specs, Hoop ply)."""
    return float(np.degrees(np.arctan2(perimeter, width)))


def hoop_revolutions(length, width):
    """The revolutions n = ceil(L / w) of a hoop ply over its range, L (mm) the
    length of the spine between the ends of the range (`spine_length`), one tow
    width w (mm) along the spine per revolution (the last one cut at the far end).
    A ratio within 1e-9 of a whole number is that number."""
    return int(np.ceil(length / width - 1e-9))


SPINE_STEPS = 8  # Newton steps of spine_station


def spine_station(points, curve, axis_point, axis_dir, steps=SPINE_STEPS):
    """The spine station (mm, the axial coordinate of a spine point, P1) of the foot
    of each point (k, 3) on the spine: the x where the plane perpendicular to the
    spine at its point c(x) passes through the point, f(x) = (p - c(x)) . t(x) = 0,
    with curve(x) -> (c, t) the spine and its unit tangent (`spine_curve`). By
    Newton's method from the point's axial coordinate along the winding axis a
    (unit), the spine's curvature left out of the derivative: f'(x) = -|dc/dx| =
    -1 / (t . a), as dc/dx is a plus a vector perpendicular to a (P5 Specs, Hoop
    ply). On a straight spine along the axis it is the axial coordinate."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    x = (points - axis_point) @ axis_dir
    for _ in range(steps):
        c, t = curve(x)
        x = x + np.sum((points - c) * t, axis=1) * (t @ axis_dir)
    return x


def spine_length(curve, axis_dir, x0, x1, step=1.0):
    """The length (mm) of the spine (curve(x) -> (points, unit tangents), as in
    `spine_station`) between the stations x0 and x1 (mm): the integral of
    |dc/dx| = 1 / (t . a) (a the winding axis) by the trapezoidal rule, at about
    `step` (mm)."""
    x = np.linspace(x0, x1, max(int(np.ceil(abs(x1 - x0) / step)), 1) + 1)
    return float(abs(np.trapezoid(1.0 / (curve(x)[1] @ axis_dir), x)))


def swept_angle(points, axis_point, axis_dir):
    """The body angle (deg) that a path (points (k, 3)) sweeps about the winding
    axis from its first point to its last (unwrapped, unsigned): a connector that
    sweeps more than CONNECTOR_SWEEP is flagged (P5 Specs, Connector)."""
    _, e1, e2 = axis_frame(axis_dir)
    rel = np.asarray(points, dtype=float) - axis_point
    turned = np.unwrap(np.arctan2(rel @ e2, rel @ e1))
    return float(np.degrees(abs(turned[-1] - turned[0])))


# Package only ---------------------------------------------------------------------

DEFAULTS = {"tow_width": TOW_WIDTH, "tow_thickness": 0.25, "mu": [0.2, 0.15]}
REQUIRED = ("start", "plies")
PLY_KEYS = {
    "helical": (
        {"alpha"},
        {"priority": "geodesic", "landing": "extend", "circuits": None},
    ),
    "hoop": ({"range"}, {}),
}
CHOICES = {"priority": ("geodesic", "angle"), "landing": ("extend", "free")}
MARGIN = 2  # tow widths a circuit is marched beyond the length of the one before
GROWTH = 1.5  # a circuit that does not return is marched again this much longer
TRIES = 6  # ... at most this many times
# Per ply of `Plan`, from the ply's `Laid` (and its connector, start offset)
PER_PLY = ("band", "section", "perimeter", "alpha", "connector_sweep", "start_offset")


@dataclass(frozen=True)
class Ply:
    """A ply of `winding.json` (P5 Specs), completed with its defaults: helical at
    alpha (deg) with its priority, landing and circuits (None: computed), or hoop
    over its range (axial coordinates, mm), wound with angle priority."""

    type: str  # "helical" or "hoop"
    alpha: float | None = None
    priority: str = "angle"
    landing: str = "free"
    circuits: int | None = None
    range: tuple | None = None

    @property
    def hoop(self) -> bool:
        return self.type == "hoop"

    def name(self, k, alpha) -> str:
        """The name of ply k (from 0): "Ply 1 helical ±45°", "Ply 2 hoop 88.8°" (a
        hoop by its set alpha, deg, of its first revolution)."""
        if self.hoop:
            return f"Ply {k + 1} hoop {alpha:.1f}°"
        return f"Ply {k + 1} helical ±{self.alpha:g}°"

    def to_json(self) -> dict:
        """The ply as in `winding.json`."""
        if self.hoop:
            return {"type": "hoop", "range": list(self.range)}
        keys = ("type", "alpha", "priority", "landing", "circuits")
        return {key: getattr(self, key) for key in keys}


def read_winding(winding) -> dict:
    """The winding (P5 Specs, `winding.json`): a path to `winding.json` (or to the
    folder holding it) or the same dict, completed with the defaults: tow width
    6.35 mm, tow thickness 0.25 mm, mu (mandrel-tow, tow-tow) 0.2, 0.15; per helical
    ply priority "geodesic", landing "extend", circuits None (computed); the plies
    as `Ply`. `start` and `plies` are required, and per ply `type` and `alpha`
    (helical) or `range` (hoop). ValueError naming a missing or unknown key or a
    wrong value."""
    if not isinstance(winding, dict):
        file = Path(winding)
        if file.is_dir():
            file = file / "winding.json"
        winding = json.loads(file.read_text(encoding="utf-8"))
    _check_keys(winding, set(REQUIRED), DEFAULTS, "winding.json")
    out = {**DEFAULTS, **winding}
    start = np.asarray(out["start"], dtype=float)
    if start.shape != (3,):
        raise ValueError(f"winding.json: 'start' must be [x, y, z], not {out['start']}")
    mu = np.asarray(out["mu"], dtype=float)
    if mu.shape != (2,) or not (mu > 0).all():
        raise ValueError(
            f"winding.json: 'mu' must be two positive values, not {out['mu']}"
        )
    out.update(
        start=start.tolist(),
        tow_width=float(out["tow_width"]),
        tow_thickness=float(out["tow_thickness"]),
        mu=mu.tolist(),
    )
    if not isinstance(out["plies"], list) or not out["plies"]:
        raise ValueError("winding.json: 'plies' must be a list of at least one ply")
    out["plies"] = [_read_ply(ply, k + 1) for k, ply in enumerate(out["plies"])]
    return out


def _check_keys(given, required, optional, where):
    """ValueError naming the first missing or unknown key of the dict `given`."""
    if not isinstance(given, dict):
        # A ValueError as every error of winding.json (P5 Specs).
        raise ValueError(f"{where}: expected an object, not {given!r}")  # noqa: TRY004
    for key in sorted(required - set(given)):
        raise ValueError(f"{where}: missing key '{key}'")
    for key in sorted(set(given) - required - set(optional)):
        raise ValueError(f"{where}: unknown key '{key}'")


def _read_ply(ply, number) -> Ply:
    """A ply of `winding.json`, checked and completed with its defaults."""
    where = f"winding.json, ply {number}"
    if not isinstance(ply, dict) or "type" not in ply:
        raise ValueError(f"{where}: missing key 'type'")
    if ply["type"] not in PLY_KEYS:
        raise ValueError(
            f"{where}: type must be 'helical' or 'hoop', not {ply['type']!r}"
        )
    required, defaults = PLY_KEYS[ply["type"]]
    _check_keys(ply, required | {"type"}, defaults, where)
    out = {**defaults, **ply}
    for key, choices in CHOICES.items():
        if key in out and out[key] not in choices:
            raise ValueError(
                f"{where}: {key} must be one of {choices}, not {out[key]!r}"
            )
    if out["type"] == "hoop":
        return Ply("hoop", range=tuple(float(y) for y in out["range"]))
    alpha = float(out["alpha"])
    if not 0 < alpha < 90:
        raise ValueError(f"{where}: alpha must be within 0 to 90 deg, not {alpha:g}")
    circuits = out["circuits"]
    if circuits is not None and (int(circuits) != circuits or circuits < 1):
        raise ValueError(f"{where}: circuits must be a positive whole number or null")
    return Ply(
        "helical",
        alpha,
        out["priority"],
        out["landing"],
        None if circuits is None else int(circuits),
    )


@dataclass
class Plan:
    """A winding of plies as one continuous path (P5 Specs, Interface). Per sample of
    the path its ply, circuit and role; per ply the planned circuits, band width,
    start cross-section and its perimeter; per circuit where it returns to its ply's
    start cross-section and its landing flag; the build-up record after the last
    tow, the tows that each part of the path recorded (for the surface it was
    marched on) and per ply its coverage.

    `save` and `load` handle every field generically (arrays in the NPZ, the rest as
    JSON, the path's fields prefixed `path_`), so a new field needs only its
    declaration here."""

    path: TowPath  # the whole plan
    ply: np.ndarray  # (k,) ply index of each sample, from 0
    circuit: np.ndarray  # (k,) circuit index within its ply, from 0
    role: np.ndarray  # (k,) index into ROLES (LEG, TURNAROUND, EXTENSION, CONNECTOR)
    winding: dict  # winding.json, completed with the defaults (`read_winding`)
    p_max: float  # mm: the largest perimeter of the spine sections
    circuits: np.ndarray  # (p,) circuits planned per ply (n, or the override)
    band: np.ndarray  # (p,) mm: band width b = w / cos(alpha) per ply
    section: np.ndarray  # (p,) mm: axial coordinate of each ply's start cross-section
    perimeter: np.ndarray  # (p,) mm: perimeter of it
    alpha: np.ndarray  # (p,) deg: the set alpha of each ply (a hoop's at its start)
    # (p,) deg: the body angle swept by the connector into each ply (NaN: the first)
    connector_sweep: np.ndarray
    # (p,) mm: where a hoop ply starts, in spine stations from the end of its range
    # it starts at into the range (NaN for a helical ply)
    start_offset: np.ndarray
    # (p,) the positions k b of a helical ply with landing "extend" not wound after
    # its circuits (0 for the other plies)
    unwound: np.ndarray
    circuit_ply: np.ndarray  # (c,) ply index of each circuit laid
    # (c,) mm: where each circuit returns to its ply's start cross-section (position
    # from the ply's first start, decreasing body angle); NaN if it does not
    landing: np.ndarray
    landing_miss: np.ndarray  # (c,) mm: a flagged landing's miss, NaN if not flagged
    extension: np.ndarray  # (c,) mm: the landing extension of each circuit (0: none)
    landing_steps: np.ndarray  # (c,) landings tried per circuit (secant iteration)
    # The build-up record (P1) of the surface after the last tow: thickness (m,) mm
    # and tow count (m,) per face (the record the surface had before included);
    # `built_up` gives the surface the next tow would be marched on.
    thickness: np.ndarray
    tow_count: np.ndarray
    # (q,) the first sample of each part of the path (connector, circuit or hoop
    # revolution); (r, 2) per tow and face recorded the part it was recorded with
    # (q: after the last part) and the face (`marched_on`)
    part_first: np.ndarray
    records: np.ndarray
    coverage: np.ndarray  # (p, m) tow count per face added by each ply
    # (p, 3) shares of the winding surface outside the non-wind area with 0, 1 and
    # 2+ tows of each ply (`coverage_shares`)
    coverage_shares: np.ndarray
    failure: str | None  # why the plan ended early; None if complete

    def ply_name(self, k) -> str:
        """The name of ply k (from 0), `Ply.name`: "Ply 1 helical ±45°"."""
        return self.winding["plies"][k].name(k, self.alpha[k])

    def summary(self, machine_path=None) -> str:
        """On-screen text: the plan's length and end, and per ply its name, priority
        and landing (a hoop: its range), the circuits (revolutions) laid of those
        planned, its length, its connector's sweep (flagged over CONNECTOR_SWEEP),
        the landing flags and the positions left open (a hoop: its start off its
        range end, flagged beyond LANDING_TOL), its turnarounds (those short), why
        the plan ended in it (e.g. no room to turn around), its slipping and
        bridging points and its coverage (shares with 0, 1 and 2+ tows). With the
        P7 machine path of the plan's path (`cell.machine_path`), per ply its lines
        (a line belongs to the ply of the sample it reaches) and their flags: yaw
        limit, collisions, free fibre capped, speed limit, E1 increases.
        ValueError for a machine path not of the plan's path."""
        path, lines = self.path, None
        if machine_path is not None:
            if len(machine_path.path.points) != len(self.ply):
                raise ValueError("the machine path is not of this plan's path")
            lines = self.ply[machine_path.lines]
        end = "complete" if self.failure is None else f"FAILED: {self.failure}"
        out = [f"Plan: {len(self.circuits)} plies, {path.arc_length[-1]:.0f} mm, {end}"]
        for k, ply in enumerate(self.winding["plies"]):
            on = self.ply == k
            if not on.any():
                out.append(f"  {self.ply_name(k)}: not laid")
                continue
            laid = int((self.circuit_ply == k).sum())
            arc = path.arc_length[on]
            n = self.circuits[k]
            if ply.hoop:
                y0, y1 = ply.range
                kind = f"range {y0:g} to {y1:g} mm: {laid} of {n} revolutions"
                detail = f"(one tow width, {self.winding['tow_width']:g} mm, each)"
                off = self.start_offset[k]
                landing = f"start {off:.2f} mm into its range"
                landing += " FLAGGED" if abs(off) > LANDING_TOL else ""
            else:
                kind = f"{ply.priority}, landing {ply.landing}: {laid} of {n} circuits"
                detail = f"(P_max {self.p_max:.1f} mm, b {self.band[k]:.2f} mm)"
                missed = ~np.isnan(self.landing_miss[self.circuit_ply == k])
                landing = "landing " + (
                    "none flagged" if not missed.any() else f"{missed.sum()} FLAGGED"
                )
                if ply.landing == "extend":
                    landing += (
                        f", {self.unwound[k]} of {n} positions OPEN, FLAGGED"
                        if self.unwound[k]
                        else f", all {n} positions wound"
                    )
            out.append(
                f"  {self.ply_name(k)}: {kind} {detail}, {arc[-1] - arc[0]:.0f} mm"
            )
            if k:
                sweep = self.connector_sweep[k]
                flag = ""
                if sweep > CONNECTOR_SWEEP:
                    flag = ", FLAGGED: over half a revolution"
                out.append(f"    connector: {sweep:.0f}° of body angle{flag}")
            mine = np.isin(path.turnarounds[:, 0], np.flatnonzero(on))
            short = (path.shortfall[mine] > 0).sum()
            ended = ""
            if self.failure is not None and k == self.ply[-1]:
                ended = f"; FAILED here: {self.failure}"
            out.append(
                f"    {landing}; {mine.sum()} turnarounds, {short} SHORT{ended}; "
                f"{path.slips[on].sum()} slipping, {path.bridges[on].sum()} bridging "
                "points"
            )
            zero, one, more = (f"{100 * x:.1f} %" for x in self.coverage_shares[k])
            out.append(
                f"    coverage {zero} no tow, {one} 1 tow, {more} 2+ tows "
                "(of the winding surface outside the non-wind area)"
            )
            if lines is not None:
                out.append(_machine_flags(machine_path, lines == k))
        return "\n".join(out)

    def built_up(self, surface: Surface) -> Surface:
        """The bare `surface` (that the plan was planned on) built up by the plan's
        tows: offset by its build-up record (`Surface.offset_surface`, smoothed over
        the tow width)."""
        bare = replace(surface, thickness=self.thickness, tow_count=self.tow_count)
        return bare.offset_surface(self.winding["tow_width"])

    def marched_on(self, surface: Surface) -> list:
        """Per part of the path (connector, circuit or hoop revolution) its first
        sample and the surface it was marched on: the bare `surface` (that the plan
        was planned on) built up by the tows recorded before it, without its own or
        later ones (P5 Specs, Program): the surfaces of the checks of the plan's
        machine path (`cell.machine_path`, `check_surfaces`)."""
        part, face = self.records.T
        t, out = self.winding["tow_thickness"], []
        for j, first in enumerate(self.part_first):
            later = np.bincount(face[part >= j], minlength=len(self.tow_count))
            before = replace(
                surface,
                thickness=np.round(self.thickness - t * later, 9),
                tow_count=self.tow_count - later,
            )
            out.append((int(first), _built_up(before, self.winding["tow_width"])))
        return out

    def save(self, folder):
        """Write the plan as `plan.npz` into the plan folder; returns its path."""
        file = Path(folder) / "plan.npz"
        arrays, meta = {}, {}
        for owner, prefix in ((self.path, "path_"), (self, "")):
            for f in fields(owner):
                value = getattr(owner, f.name)
                if f.name == "path" and owner is self:
                    continue
                if isinstance(value, np.ndarray):
                    arrays[prefix + f.name] = value
                else:
                    meta[prefix + f.name] = value
        file.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(meta, default=Ply.to_json)
        np.savez_compressed(file, meta=np.array(text), **arrays)
        return file

    @classmethod
    def load(cls, folder) -> "Plan":
        """The plan saved by `save`, from the plan folder or the `plan.npz` path."""
        file = Path(folder)
        if file.suffix != ".npz":
            file = file / "plan.npz"
        with np.load(file) as data:
            values = {k: data[k] for k in data.files if k != "meta"}
            values.update(json.loads(str(data["meta"])))
        values["winding"] = read_winding(values["winding"])
        path = {k[5:]: values.pop(k) for k in list(values) if k.startswith("path_")}
        return cls(path=TowPath(**path), **values)


def _machine_flags(machine_path, mine):
    """The summary line of the flags of a machine path's lines `mine` (j,) bool."""
    mp = machine_path
    speed = "speed not checked"
    if mp.machine.max_e1_speed is not None:
        speed = f"speed limit on {(mp.speed_limit & mine).sum()}"
    return (
        f"    machine path: {mine.sum()} lines; yaw limit on "
        f"{(mp.yaw_limit & mine).sum()}, collisions on {(mp.collision & mine).sum()}, "
        f"free fibre capped on {(mp.capped & mine).sum()}, {speed}, E1 increases on "
        f"{(mp.e1_increase & mine).sum()}"
    )


def plan_plies(surface: Surface, winding, progress=None, cancel=None) -> Plan:
    """The plan of the plies of `winding` (`read_winding`: a path to `winding.json`
    or the same dict) on the surface (P5 Specs); the surface is not changed.

    A helical ply lays its circuits one after the other as one path: each from its
    ply's start cross-section (the spine section through the ply's start) towards
    the far end, a P4 turnaround, back past the start cross-section, a P4
    turnaround at the near end and back to the start cross-section, where it ends
    (`circuit_end`), marched with the ply's priority (`march` with turnarounds and
    the tow width of `winding.json`); its number of circuits
    n = ceil(P_max cos(alpha) / w) (`circuit_count`) unless given. Each circuit is
    marched on the surface built up by the tows before it (P1: the bare surface
    offset by the build-up record, to which each circuit adds its tow), so mu is
    tow-tow on the faces with tows. The first ply starts at `start` (snapped as in
    P3) and a helical ply heads towards the end of the spine farther from its
    start. Each circuit starts where the one before returned, at the |alpha| it
    returned with (geodesic priority) or at the ply's alpha (angle priority). With
    landing "free" the circuits land where they land; with landing "extend" the
    second turnaround of each circuit holds alpha = 90 deg for the extension that
    lands it on the next free one of the n positions k b (`landing_target`, b the
    band width) within LANDING_TOL (`landing_secant`); where it cannot (no
    turnaround to extend, or not reached in LANDING_STEPS landings) the circuit
    lands free, its miss is flagged and its target stays open (`Plan.unwound`).

    A hoop ply runs from the end of its range nearer the previous ply's end (the
    first ply: `start`, moved along the axis to that end) to the other end and
    stops there, revolution by revolution (`_lay_hoop`) with angle priority at
    tan(alpha) = P / w (`hoop_angle`), its n = ceil(L / w) revolutions
    (`hoop_revolutions`, L the length of the spine over the range); its range is
    taken in spine stations (`spine_station`). Each later ply starts where the
    previous one ended, through a connector (role CONNECTOR, ply and circuit 0 of
    the next ply): the P4 turn at |lambda| = mu to the next ply's start course
    (`_connect`; a hoop's at its alpha at the near end of its range), its sweep of
    body angle flagged over CONNECTOR_SWEEP. A circuit, revolution or connector
    that fails or does not return ends the plan (`Plan.failure`).

    `progress(done, total, text)` is called after each circuit, hoop revolution
    and connector (done and total count all three) and `cancel()` checked there:
    when true, `engine.Cancelled` is raised and no plan is returned."""
    winding = read_winding(winding)
    s, width = surface, winding["tow_width"]
    plies = winding["plies"]
    p_max = max(
        section_perimeter(s.vertices, s.faces, s.axis_point, s.axis_dir, station)
        for station in s.spine_stations
    )
    curve = spine_curve(s.spine_stations, s.spine_centroids, s.axis_point, s.axis_dir)
    # The build-up record of a copy: the caller's surface keeps its own.
    bare = replace(s, thickness=s.thickness.copy(), tow_count=s.tow_count.copy())
    tows = _Tows(bare, width, winding["tow_thickness"], len(plies))
    total = (
        len(plies)
        - 1
        + sum(
            hoop_revolutions(spine_length(curve, s.axis_dir, *ply.range), width)
            if ply.hoop
            else ply.circuits or circuit_count(p_max, width, ply.alpha)
            for ply in plies
        )
    )

    def laid(k):
        n = tows.laid
        text = f"ply {k + 1} of {len(plies)}: {n} of {max(n, total)} parts laid"
        checkpoint(progress, cancel, n, max(n, total), text)

    tows.step = laid
    parts, part_ply, part_circuit, joining = [], [], [], []
    per_ply = {name: np.full(len(plies), np.nan) for name in PER_PLY}
    planned = np.zeros(len(plies), dtype=np.int64)
    unwound = np.zeros(len(plies), dtype=np.int64)
    per_circuit = {name: [] for name in ("landing", "miss", "extension", "steps")}
    circuit_ply = []
    end, failure = None, None  # where the plan has come to (`Laid.end`)
    stations = s.spine_stations
    for k, ply in enumerate(plies):
        start = np.asarray(winding["start"]) if end is None else end[0]
        if ply.hoop:
            at = spine_station(start, curve, s.axis_point, s.axis_dir)[0]
            near, far = sorted(ply.range, key=lambda y: abs(y - at))
            heading = 1 if far > near else -1
            on = _built_up(bare, width)
            perimeter = section_perimeter(
                on.vertices, on.faces, s.axis_point, s.axis_dir, near
            )
            alpha = hoop_angle(perimeter, width)
            length = spine_length(curve, s.axis_dir, near, far)
            planned[k] = hoop_revolutions(length, width)
        else:
            axial = _axial(s, start)
            heading = 1 if stations[-1] - axial >= axial - stations[0] else -1
            alpha, near = ply.alpha, None
            planned[k] = ply.circuits or circuit_count(p_max, width, alpha)
        if end is not None:
            target = (alpha, heading)
            path, on = _connect(bare, end, target, near, winding, p_max, curve)
            tows.lay(path, k)
            parts.append(path)
            part_ply.append(k)
            part_circuit.append(0)
            joining.append(True)
            per_ply["connector_sweep"][k] = swept_angle(
                path.points, s.axis_point, s.axis_dir
            )
            if path.failure is not None:
                failure = path.failure
                break
            built = _built_up(bare, width)
            start = _carried(path.points[-1], path.faces[-1], s.faces, on, built)
        elif ply.hoop:  # tied on at the near end of its range
            start = start + (near - at) * s.axis_dir
        if ply.hoop:
            laid = _lay_hoop(bare, start, (near, far), winding, tows, k, curve)
            first = laid.paths[0].points[0]
            first = spine_station(first, curve, s.axis_point, s.axis_dir)[0]
            per_ply["start_offset"][k] = heading * (first - near)
        else:
            laid = _lay_helical(bare, ply, start, heading, planned[k], winding, tows, k)
        values = (band_width(width, laid.alpha), laid.station, laid.perimeter)
        for name, value in zip(PER_PLY, (*values, laid.alpha)):
            per_ply[name][k] = value
        unwound[k] = laid.unwound
        parts += laid.paths
        part_ply += [k] * len(laid.paths)
        part_circuit += list(range(len(laid.paths)))
        joining += [False] * len(laid.paths)
        circuit_ply += [k] * len(laid.paths)
        for name, values in per_circuit.items():
            values += getattr(laid, name)
        if laid.failure is not None:
            failure = laid.failure
            break
        end = laid.end
    tows.flush()
    path = TowPath.join(parts)
    counts = [len(q.points) for q in TowPath.parts(parts)]
    role = np.where(path.in_turnaround, TURNAROUND, LEG)
    role[path.in_extension] = EXTENSION
    role[np.repeat(joining, counts)] = CONNECTOR
    area = face_areas(s.vertices, s.faces)
    return Plan(
        path=path,
        ply=np.repeat(part_ply, counts).astype(np.int64),
        circuit=np.repeat(part_circuit, counts).astype(np.int64),
        role=role.astype(np.int8),
        winding=winding,
        p_max=p_max,
        circuits=planned,
        **per_ply,
        unwound=unwound,
        circuit_ply=np.array(circuit_ply, dtype=np.int64),
        landing=np.array(per_circuit["landing"], dtype=float),
        landing_miss=np.array(per_circuit["miss"], dtype=float),
        extension=np.array(per_circuit["extension"], dtype=float),
        landing_steps=np.array(per_circuit["steps"], dtype=np.int64),
        thickness=bare.thickness,
        tow_count=bare.tow_count,
        part_first=np.cumsum([0, *counts[:-1]]).astype(np.int64),
        records=np.array(tows.records, dtype=np.int64).reshape(-1, 2),
        coverage=tows.coverage,
        coverage_shares=np.array(
            [coverage_shares(a, area, ~s.nonwind) for a in tows.coverage]
        ),
        failure=failure,
    )


def _axial(surface, points):
    """The axial coordinate (mm) of the points (k, 3) or the point (3,) along the
    surface's winding axis."""
    return (np.asarray(points) - surface.axis_point) @ surface.axis_dir


def _built_up(bare, width):
    """The surface the next tow is marched on: the bare surface offset by its
    build-up record (smoothed over the tow width, mm); itself without a record."""
    return bare.offset_surface(width) if bare.thickness.any() else bare


class Laid(NamedTuple):
    """The circuits of a helical ply (`_lay_helical`) or the revolutions of a hoop
    ply (`_lay_hoop`): per circuit its path (up to where it returns), its landing
    position (mm, NaN if it does not return; a hoop: NaN), its flagged miss (mm,
    NaN if not flagged), its extension (mm) and the landings tried; the axial
    coordinate and perimeter of the start cross-section; why the ply ended early
    (None); the ply's set alpha (deg; a hoop's at its start), where it ended: its
    last point carried onto the surface built up by it (3,), its |alpha| (deg),
    heading and priority there (the course the connector to the next ply starts
    with); and the positions k b left open (landing "extend"; else 0)."""

    paths: list
    landing: list
    miss: list
    extension: list
    steps: list
    station: float
    perimeter: float
    failure: str | None
    alpha: float = np.nan
    end: tuple | None = None
    unwound: int = 0


@dataclass
class _Helical:
    """A helical ply being laid (`_lay_helical`): the bare surface with its build-up
    record, the ply and the winding, the heading; the surface the next circuit is
    marched on, its start, its alpha and the length (mm) it is marched without its
    extension; the start cross-section, from the first circuit's start: its axial
    coordinate, its spine point and its origin (positions from there)."""

    bare: Surface
    ply: Ply
    winding: dict
    heading: int
    on: Surface
    start: np.ndarray
    alpha: float
    length: float
    station: float | None = None
    centre: np.ndarray | None = None
    origin: np.ndarray | None = None

    def circuit(self, extension):
        """The next circuit with the landing extension (mm, 0: none) marched on
        `on` (P3, P4) up to where it returns (`circuit_end`), marched again
        GROWTH times longer (at most TRIES times) where it does not return; and
        the arc length where it returns (None if it does not)."""
        s, width = self.bare, self.winding["tow_width"]
        for _ in range(TRIES):
            path = march(
                self.on,
                self.start,
                self.alpha,
                self.heading,
                self.length + extension,
                self.ply.priority,
                mu=self.winding["mu"],
                turnarounds=True,
                width=width,
                extension=Extension(self.heading, extension) if extension else None,
            )
            if self.station is None:
                self.origin = path.points[0]
                self.station = _axial(s, self.origin)
                self.centre = np.array(
                    [
                        np.interp(self.station, s.spine_stations, c)
                        for c in s.spine_centroids.T
                    ]
                )
            end = circuit_end(
                path.points,
                path.arc_length,
                s.axis_point,
                s.axis_dir,
                self.station,
                self.heading,
                width,
            )
            if end is not None:
                return path.up_to(end), end
            if path.failure is not None:
                return path, None
            self.length *= GROWTH
        return path, None

    @property
    def perimeter(self):
        """The perimeter (mm) of the start cross-section."""
        return self.position(self.origin)[1]

    def position(self, point):
        """The position (mm) of a point on the start cross-section, and the
        section's perimeter (mm) (`section_positions`)."""
        s = self.bare
        positions, perimeter = section_positions(
            s.vertices,
            s.faces,
            s.axis_point,
            s.axis_dir,
            self.station,
            self.centre,
            self.origin,
            point[None],
        )
        return float(positions[0]), float(perimeter)


class _Failed(Exception):
    """A circuit that fails or does not return, with its path."""

    def __init__(self, path):
        super().__init__()
        self.path = path


class Landing(NamedTuple):
    """A circuit of a helical ply (`_land`, `_lay_helical`): its path, the arc
    length where it returns (None: it fails or does not return), its extension
    (mm), its flagged miss (mm; NaN if not flagged), the landings tried, the
    position k it wound (landing "extend"; None if missed or free) and its advance
    on the start cross-section without the extension (mm; None if free)."""

    path: TowPath
    end: float | None
    extension: float
    miss: float
    steps: int
    target: int | None
    advance: float | None


def _land(helical, start, advance, band, wound) -> Landing:
    """The next circuit of a helical ply with landing "extend" (P5 Specs), from the
    position `start` (mm). The first circuit (`advance` None) is marched without
    extension and its target taken from where it lands (`landing_target`). A later
    one is marched first with the extension that its free landing needs as
    predicted from the advance (mm) of the circuit before without its extension;
    its target is then taken again from the free landing this march measured (its
    landing less its extension: the extension moves the landing along by about
    its length). The extension by `landing_secant` from the first one tried, or
    the circuit without one where the target is not reached or there is no
    turnaround to extend (its miss flagged)."""
    tried = {}

    def landed(e):
        if e not in tried:
            tried[e] = helical.circuit(e)
            if tried[e][1] is None:
                raise _Failed(tried[e][0])
        return tried[e]

    def ahead(position, e=0.0):
        """mm from the free landing to the position, about e."""
        return e + (position - free - e + perimeter / 2) % perimeter - perimeter / 2

    def made(e):
        """mm from the free landing to the landing with the extension e, less e."""
        return ahead(helical.position(landed(e)[0].points[-1])[0], e) - e

    def miss(e):
        return made(e) + e - need

    def target(free):
        k = landing_target(free, band, wound, perimeter)
        return k, (k * band - free + LANDING_TOL) % perimeter - LANDING_TOL

    try:
        if advance is None:
            free, perimeter = helical.position(landed(0.0)[0].points[-1])
            k, need = target(free)
            first = max(need, 0.0)
        else:
            perimeter = helical.perimeter
            free = (start + advance) % perimeter  # predicted
            first = max(target(free)[1], 0.0)
            free = (free + made(first)) % perimeter  # measured
            k, need = target(free)
        e, _, _, reached = landing_secant(miss, first)
        path, end = landed(e)
        advance = (free + made(e) - start) % perimeter
        if reached and (e == 0 or path.in_extension.any()):
            return Landing(path, end, e, np.nan, len(tried), k, advance)
        path, end = landed(0.0)  # lands free
        return Landing(path, end, 0.0, miss(0.0), len(tried), None, advance)
    except _Failed as failed:
        return Landing(failed.path, None, 0.0, np.nan, len(tried), None, advance)


def _lay_helical(bare, ply, start, heading, n, winding, tows, index) -> Laid:
    """The n circuits of a helical ply from start (3,) at the heading, each marched
    on the surface `bare` built up by the tows before it (its build-up record,
    which each circuit's tow is added to), with landing "free" or "extend"
    (`_land`), as `Laid`. The next circuit starts where the circuit returned,
    carried onto the surface built up by the circuit (`_carried`); a circuit that
    fails or does not return ends the ply. The record gets each circuit's tow as
    the ply `index`'s (`_Tows.lay`). With landing "extend" a missed target stays
    open: the ply lays its n circuits all the same, and the positions not wound
    after them are counted (`Laid.unwound`)."""
    s, width = bare, winding["tow_width"]
    span = s.spine_stations[-1] - s.spine_stations[0]
    helical = _Helical(
        s,
        ply,
        winding,
        heading,
        _built_up(s, width),
        start,
        ply.alpha,
        4 * span / np.cos(np.radians(ply.alpha)),  # mm: a first guess
    )
    band = band_width(width, ply.alpha)
    wound = np.zeros(n, dtype=bool)
    wound[0] = True  # by the first circuit's start
    laid = Laid([], [], [], [], [], np.nan, np.nan, None)
    position, advance = 0.0, None
    for _ in range(n):
        if ply.landing == "extend":
            circuit = _land(helical, position, advance, band, wound)
            advance = circuit.advance
            if circuit.target is not None:
                wound[circuit.target] = True
        else:
            circuit = Landing(*helical.circuit(0.0), 0.0, np.nan, 1, None, None)
        path = circuit.path
        tows.lay(path, index)
        laid.paths.append(path)
        laid.extension.append(circuit.extension)
        laid.miss.append(circuit.miss)
        laid.steps.append(circuit.steps)
        if circuit.end is None:
            laid.landing.append(np.nan)
            failure = path.failure or "a circuit does not return"
            break
        position = helical.position(path.points[-1])[0]
        laid.landing.append(position)
        if ply.priority == "geodesic":  # on at the angle it returned with
            helical.alpha = float(np.clip(abs(path.alpha[-1]), 0.0, 90.0))
        helical.length = circuit.end - circuit.extension + MARGIN * width
        built = s.offset_surface(width)
        helical.start = _carried(
            path.points[-1], path.faces[-1], s.faces, helical.on, built
        )
        helical.on = built
    else:
        failure = None
    return laid._replace(
        station=helical.station,
        perimeter=helical.perimeter,
        failure=failure,
        alpha=ply.alpha,
        end=(helical.start, helical.alpha, heading, ply.priority),
        unwound=int((~wound).sum()) if ply.landing == "extend" else 0,
    )


def _lay_hoop(bare, start, ends, winding, tows, k, curve) -> Laid:
    """The revolutions of a hoop ply (P5 Specs, Hoop ply) from start (3,) over its
    range from the spine station ends[0] to ends[1] (mm; `spine_station` on the
    spine `curve`), as `Laid`: each marched with angle priority at
    tan(alpha) = P / w (`hoop_angle`, P the perimeter of the spine section where it
    starts, on the surface it is marched on; w the tow width) for the length of
    one revolution, sqrt(P^2 + w^2), on the surface `bare` built up by the tows
    before it (its record, which each revolution's tow is added to as the ply k's,
    `_Tows.lay`); the next one starts where it ended, carried onto the surface
    built up by it (`_carried`). The revolution whose spine station crosses
    ends[1] is cut there and ends the ply; one that fails ends it too, as does
    running out of revolutions (`hoop_revolutions` + 2: the hoop does not
    advance)."""
    s, width = bare, winding["tow_width"]
    near, far = ends
    heading = 1 if far > near else -1
    on = _built_up(s, width)
    laid = Laid([], [], [], [], [], np.nan, np.nan, None)
    point, alphas = start, []
    length = spine_length(curve, s.axis_dir, near, far)
    for _ in range(hoop_revolutions(length, width) + 2):
        station = spine_station(point, curve, s.axis_point, s.axis_dir)[0]
        perimeter = section_perimeter(
            on.vertices, on.faces, s.axis_point, s.axis_dir, station
        )
        alpha = hoop_angle(perimeter, width)
        path = march(
            on,
            point,
            alpha,
            heading,
            float(np.hypot(perimeter, width)),
            "angle",
            mu=winding["mu"],
            width=width,
        )
        if not laid.paths:
            laid = laid._replace(station=station, perimeter=perimeter)
        d = spine_station(path.points, curve, s.axis_point, s.axis_dir) - far
        d *= heading
        over = np.flatnonzero(d >= 0)
        if over.size and over[0] > 0:  # crosses the far end: cut there
            i, arc = over[0], path.arc_length
            at = arc[i - 1] - d[i - 1] / (d[i] - d[i - 1]) * (arc[i] - arc[i - 1])
            path = path.up_to(at)
        tows.lay(path, k)
        laid.paths.append(path)
        alphas.append(alpha)
        if path.failure is not None:
            failure = path.failure
            break
        built = s.offset_surface(width)
        point = _carried(path.points[-1], path.faces[-1], s.faces, on, built)
        on = built
        if over.size:
            failure = None
            break
    else:
        failure = "the hoop does not reach the end of its range"
    c = len(laid.paths)
    return laid._replace(
        landing=[np.nan] * c,
        miss=[np.nan] * c,
        extension=[0.0] * c,
        steps=[1] * c,
        failure=failure,
        alpha=alphas[0],
        end=(point, alphas[-1], heading, "angle"),
    )


def _connect(bare, end, target, near, winding, p_max, curve):
    """The connector from where the plan has come to (`Laid.end`: point, |alpha|,
    heading, priority) to the next ply's start course target (alpha, heading)
    (P5 Specs, Connector), marched (`march` with a `ConnectorTarget`) on the
    surface `bare` built up by the tows before it: the P4 turn at |lambda| = mu,
    at most 10 P_max (mm) long. For a hoop ply, whose range starts at the spine
    station `near` (mm; `spine_station` on the spine `curve`; None: a helical
    ply), where the turn alone ends short of it: a lead-in on the course it starts
    with, its length along the axis by `landing_secant`, so that the connector
    ends within LANDING_TOL of it. Returns its path and the surface it was
    marched on."""
    s, width = bare, winding["tow_width"]
    point, alpha, heading, priority = end
    on = _built_up(s, width)
    along = max(np.cos(np.radians(alpha)), 1e-3)  # along the axis per mm of lead
    tried = {}

    def connector(lead):  # lead: mm along the axis
        if lead not in tried:
            tried[lead] = march(
                on,
                point,
                alpha,
                heading,
                10 * p_max + lead / along,
                priority,
                mu=winding["mu"],
                width=width,
                connector=ConnectorTarget(*target, lead / along),
            )
        return tried[lead]

    def miss(lead):  # mm ahead of the range's start, in spine stations
        last = connector(lead).points[-1]
        return heading * (
            spine_station(last, curve, s.axis_point, s.axis_dir)[0] - near
        )

    lead = 0.0
    short = near is not None and connector(0.0).failure is None
    if short and miss(0.0) < -LANDING_TOL:
        lead = landing_secant(miss, -miss(0.0))[0]
    return connector(lead), on


class _Tows:
    """The tow being laid into the build-up record of the surface (P1; tow width
    and thickness in mm), the tow count per face that each of the plies added
    (`coverage`, (plies, m)) and per tow and face recorded the path it was
    recorded with (`records`: rows (path, face), the paths counted from 0 in the
    order laid; the last tow width of the last path: one more). Each path's band
    (`band_faces`) is recorded but the part only its last tow width reaches, until
    the next path is laid: that path continues the same tow there and does not lie
    on its end (`flush` at the end)."""

    def __init__(self, surface, width, thickness, plies):
        self.surface, self.width, self.thickness = surface, width, thickness
        self.tail = np.zeros(len(surface.faces), dtype=bool)
        self.tail_ply = 0
        self.coverage = np.zeros((plies, len(surface.faces)), dtype=np.int64)
        self.records, self.laid = [], 0
        self.step = None  # step(ply) after each path laid (progress and cancel)

    def lay(self, path, ply):
        """Record the path's tow as the ply's, but its last tow width; then
        `step(ply)`."""
        s, width = self.surface, self.width
        whole = band_faces(s.vertices, s.faces, path.points, width)
        arc = path.arc_length
        head = arc <= arc[-1] - width
        if head.any():
            head = band_faces(s.vertices, s.faces, path.points[head], width)
        else:
            head = np.zeros(len(s.faces), dtype=bool)
        self._record(self.tail.astype(int) + head)
        self.coverage[self.tail_ply] += self.tail
        self.coverage[ply] += head
        self.tail, self.tail_ply = whole & ~head, ply
        if self.step is not None:
            self.step(ply)

    def flush(self):
        """Record the last tow width of the last path."""
        self._record(self.tail.astype(int))
        self.coverage[self.tail_ply] += self.tail
        self.tail = np.zeros_like(self.tail)

    def _record(self, count):
        """Add `count` (m,) tows per face to the build-up record of the surface (as
        `Surface.add_tow`) and to `records`, as the path being laid."""
        s = self.surface
        s.thickness = s.thickness + self.thickness * count
        s.tow_count = s.tow_count + count
        faces = np.repeat(np.arange(len(count)), count)
        self.records += [(self.laid, face) for face in faces.tolist()]
        self.laid += 1


def _carried(point, face, faces, before, after):
    """The point (3,) near the face `face` of the surface `before`, carried to the
    same barycentric coordinates in that face of `after` (the same faces, built up
    further): where the next circuit starts, on the tows laid there, rather than
    at the nearest point of a steep flank of them."""
    a, b, c = before.vertices[faces[face]]
    n = np.cross(b - a, c - a)
    u = np.cross(c - b, point - b) @ n / (n @ n)
    v = np.cross(a - c, point - c) @ n / (n @ n)
    return np.array([u, v, 1 - u - v]) @ after.vertices[faces[face]]
