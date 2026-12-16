"""Plan session (notebook 02, P8b): the GUI-free project of the guided app.

Package only. `PlanSession(folder)` holds the inputs of one plan folder and reads and
writes them in the files the notebook and a text editor use too:
- `winding.json`: material (tow width, thickness, mu), start point and plies;
- `waypoints.csv`: the waypoint rows (X, Y, Z, turnaround, wraps);
- `machine.json`: the `Machine`;
- `project.json`: the mandrel inputs (file, axis, non-wind radius and range, mesh
  size, Y distance) and the mode, which no planner file holds;
- `surface.npz` (the surface cache of `build_surface`), `plan.npz`, the program
  `winding.src`, `touchdown_e1.npz`, `runs/`.
`touchdown_e1.npz` (P9, written by `write_program()` next to the program): `e1`
(k,) float, deg: the E1 at which each of the k samples of `plan.npz` (same order)
touches down under the roller (`MachinePath.sample_e1`; the program lines take the
values of their samples); `start_body_angle` (deg, the machine e1_offset of the
program); `e1_sign` (the machine's); `plan_sha256` and `program_sha256` (hex
SHA-256 of `plan.npz`'s and `winding.src`'s bytes). It is current only while both
fingerprints match (`touchdown_e1()`); `write_program()` removes the old one first,
so a failed write leaves none. Record needs it.
Cell frame (P9): `surface()` is the mandrel in BASE 1 at home position (E1 = 0):
the winding axis on +Y through (0, Y distance, 0), body angle 0 on +X. The start
point, the waypoints, `plan.npz` and the machine path are in this frame; the
machine path only turns the mandrel by E1 about its axis. An old project without
the Y distance takes `machine.json`'s `y_offset` (or 0).
`available()` says per step function what data is missing and `done()` per step
whether its outputs exist (`processed(run)` per run); planner ValueErrors are
raised as `InputError` with the key or the waypoint row they name. `plan()` runs the
planner of the mode with progress and cancel and writes the inputs and `plan.npz`
only when it completes; `machine_path()` and `write_program()` follow from the plan.
For the app's forms: `numbers`, `text_of`, `ply_texts`, `ply_from_texts` and
`waypoint_from_texts` convert field texts (InputError with the field's key or the
waypoint row), `move_waypoint` reorders the rows, `machine_texts` and
`set_machine_texts` the machine; `snap` puts a picked point on the surface;
`load_waypoints` and `save_waypoints` read and write a waypoint CSV.
"""

import contextlib
import csv
import functools
import hashlib
import json
import os
import re
import shutil
import tempfile
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime
from pathlib import Path

import numpy as np

from digital_thread.dataset import EXPORT_FOLDER
from digital_thread.planning.cell import Machine, cell_transform
from digital_thread.planning.engine import Cancelled, TowPath
from digital_thread.planning.surface import TOW_WIDTH, Surface, build_surface

MODES = ("plies", "waypoints")
WAYPOINT_COLUMNS = ("X", "Y", "Z", "turnaround", "wraps")
RUN_NAME = "%Y-%m-%d_%H-%M-%S"
PROGRAM = "winding"  # the program's name: `winding.src` in the plan folder
TOUCHDOWN = "touchdown_e1.npz"  # E1 at touch-down per plan sample, with the program
NO_TOUCHDOWN = "E1 at touch-down (write the program first)"
MACHINE_KEYS = tuple(f.name for f in fields(Machine))
# The machine form: without y_offset, which is the mandrel's Y distance now
MACHINE_FORM_KEYS = tuple(k for k in MACHINE_KEYS if k != "y_offset")

PLY_COLUMNS = ("type", "alpha", "priority", "landing", "circuits", "range")

__all__ = ["Cancelled", "InputError", "Mandrel", "Material", "PlanSession"]


class InputError(ValueError):
    """An input error at a key of the inputs (e.g. "start", "mu", "plies[1].alpha",
    "mode") or at a waypoint row (from 0, as in the table)."""

    def __init__(self, message, key=None, row=None):
        super().__init__(message)
        self.key = key
        self.row = row


@dataclass(frozen=True)
class Mandrel:
    """The mandrel inputs of `build_surface`: file (STEP or STL), winding axis (point
    and direction, STEP frame), non-wind radius and axial range (None: none), mesh
    size (mm), and the Y distance (mm) of the axis point from BASE 1's origin along
    its Y axis (the cell frame's placement)."""

    file: Path | None = None
    axis_point: tuple | None = None
    axis_dir: tuple | None = None
    r_nonwind: float | None = None
    nonwind_range: tuple | None = None
    mesh_size: float = 5.0
    y_distance: float = 0.0

    def __post_init__(self):
        def floats(v):
            return None if v is None else tuple(float(x) for x in v)

        set_ = object.__setattr__
        set_(self, "file", None if self.file is None else Path(self.file))
        set_(self, "axis_point", floats(self.axis_point))
        set_(self, "axis_dir", floats(self.axis_dir))
        set_(self, "nonwind_range", floats(self.nonwind_range))
        set_(
            self, "r_nonwind", None if self.r_nonwind is None else float(self.r_nonwind)
        )
        set_(self, "mesh_size", float(self.mesh_size))
        set_(self, "y_distance", float(self.y_distance))


@dataclass(frozen=True)
class Material:
    """Tow width and thickness (mm), mu mandrel-tow and tow-tow."""

    tow_width: float = TOW_WIDTH
    tow_thickness: float = 0.25
    mu: tuple = (0.2, 0.15)

    def __post_init__(self):
        object.__setattr__(self, "tow_width", float(self.tow_width))
        object.__setattr__(self, "tow_thickness", float(self.tow_thickness))
        object.__setattr__(self, "mu", tuple(float(m) for m in self.mu))


@dataclass
class WaypointRow:
    """A row of the waypoint table: cell-frame point (mm), turnaround mark and the
    wraps of the segment to the next waypoint."""

    x: float
    y: float
    z: float
    turnaround: bool = False
    wraps: int = 0


@dataclass
class PlanSession:
    """The inputs of a plan folder (see the module docstring); `open` on creation."""

    folder: Path
    mandrel: Mandrel = field(default_factory=Mandrel)
    material: Material = field(default_factory=Material)
    machine: Machine = field(default_factory=Machine)
    mode: str = "plies"
    start: list | None = None
    plies: list = field(default_factory=list)
    waypoints: list = field(default_factory=list)

    def __post_init__(self):
        self.open(self.folder)

    # Plan folder ------------------------------------------------------------------

    def open(self, folder):
        """Read the inputs of the plan folder; the defaults where a file is missing.
        InputError naming the row of a waypoint that is not a number."""
        self.folder = Path(folder)
        self._surface = None
        self._plan = self._machine_path = None
        self.machine = Machine.load(self.folder / "machine.json")
        project = self._read_json("project.json")
        mandrel = dict(project.get("mandrel", {}))
        if mandrel.get("file") is not None:
            mandrel["file"] = self.folder / mandrel["file"]
        mandrel.setdefault("y_distance", self.machine.y_offset)  # an old project
        self.mandrel = Mandrel(**mandrel)
        self.mode = project.get("mode", "plies")
        winding = self._read_json("winding.json")
        own = ("tow_width", "tow_thickness", "mu", "start", "plies")
        self._winding_other = {k: v for k, v in winding.items() if k not in own}
        defaults = Material()
        self.material = Material(
            winding.get("tow_width", defaults.tow_width),
            winding.get("tow_thickness", defaults.tow_thickness),
            winding.get("mu", defaults.mu),
        )
        self.start = winding.get("start")
        self.plies = list(winding.get("plies", []))
        machine = self._read_json("machine.json")
        self._machine_other = {
            k: v for k, v in machine.items() if k not in MACHINE_KEYS
        }
        self.waypoints = _read_rows(self.folder / "waypoints.csv")

    def save(self):
        """Write the inputs into the plan folder."""
        self.folder.mkdir(parents=True, exist_ok=True)
        mandrel = dict(vars(self.mandrel))
        if self.mandrel.file is not None:
            file = self.mandrel.file
            with contextlib.suppress(ValueError):
                file = file.relative_to(self.folder)
            mandrel["file"] = file.as_posix()
        project = {"mode": self.mode, "mandrel": mandrel}
        self._write_json("project.json", project)
        self._write_json("winding.json", self._winding())
        self._write_json(
            "machine.json", {**self._machine_other, **asdict(self.machine)}
        )
        _write_rows(self.folder / "waypoints.csv", self.waypoints)

    def save_as(self, folder):
        """Save into another plan folder, which becomes the session's; the surface
        cache and `plan.npz` are copied, the program and the runs stay behind."""
        old, self.folder = self.folder, Path(folder)
        self.save()
        for name in ("surface.npz", "plan.npz"):
            if (old / name).is_file():
                shutil.copy2(old / name, self.folder / name)

    def load_waypoints(self, file):
        """Replace the waypoint rows by those of a CSV file; InputError naming a
        missing column or a row."""
        self.waypoints = _read_rows(Path(file))

    def save_waypoints(self, file):
        """Write the waypoint rows into a CSV file."""
        _write_rows(file, self.waypoints)

    def move_waypoint(self, i, step):
        """Swap waypoint row `i` with row `i + step`; False (nothing moved) when
        either is outside the rows."""
        rows = self.waypoints
        if not (0 <= i < len(rows) and 0 <= i + step < len(rows)):
            return False
        rows[i], rows[i + step] = rows[i + step], rows[i]
        return True

    # Form texts (the app's fields) -------------------------------------------------

    def machine_texts(self) -> dict:
        """Per `Machine` field but y_offset (the mandrel's Y distance), its value as
        the text of a form field."""
        return {k: text_of(getattr(self.machine, k)) for k in MACHINE_FORM_KEYS}

    def set_machine_texts(self, texts):
        """Set the machine from form texts (`machine_texts`); InputError with the
        key `machine.<field>`; y_offset is kept."""
        values = {"y_offset": self.machine.y_offset}
        for f in fields(Machine):
            if f.name not in MACHINE_FORM_KEYS:
                continue
            text, key = texts.get(f.name, ""), f"machine.{f.name}"
            if isinstance(f.default, str):
                values[f.name] = text.strip()
            elif isinstance(f.default, tuple):
                values[f.name] = numbers(text, key, len(f.default))
            elif isinstance(f.default, bool):
                values[f.name] = text.strip().lower() in ("1", "true", "yes")
            else:
                number = numbers(text, key, 1)
                if number is None and f.default is not None:
                    raise InputError(f"{f.name} needs a number", key=key)
                if number is not None:
                    number = type(f.default or 0.0)(number[0])
                values[f.name] = number
        try:
            self.machine = Machine(**values)
        except ValueError as error:
            raise InputError(
                str(error), key=f"machine.{str(error).split()[0]}"
            ) from None

    def snap(self, point) -> tuple:
        """The point of the winding surface nearest to `point` (mm, cell frame)."""
        from digital_thread.geometry import closest_points

        s = self.surface()
        nearest, _ = closest_points(s.vertices, s.faces, s.vertex_normals, [point])
        return tuple(float(x) for x in nearest[0])

    # Surface ------------------------------------------------------------------------

    def surface(self) -> Surface:
        """The winding surface of the mandrel inputs in the cell frame at home
        position (`home_transform`), built or loaded from the plan folder's cache
        (`surface.npz`, STEP frame) and kept placed. InputError naming missing
        mandrel inputs."""
        missing = self._missing_surface()
        if missing:
            raise InputError(f"the surface needs: {', '.join(missing)}", key="mandrel")
        m = self.mandrel
        stat = m.file.stat()
        key = m, stat.st_mtime_ns, stat.st_size  # the inputs, the file's version
        if self._surface is None or self._surface[0] != key:
            surface = build_surface(
                m.file,
                (m.axis_point, m.axis_dir),
                m.r_nonwind,
                m.nonwind_range,
                m.mesh_size,
                cache=self.folder,
            )
            self._surface = key, placed(surface, home_transform(m))
        return self._surface[1]

    def calibration_mandrel(self):
        """The mandrel of the monitoring calibration: ((vertices, faces, normals),
        axis point, axis direction) of the full STEP mesh as the calibration loads
        it (`step_to_mesh`), moved by `home_transform` into the cell frame at home
        position, so the camera pose and everything downstream are in cell-frame
        mandrel coordinates. InputError if the mandrel inputs are missing."""
        missing = self._missing_surface()
        if missing:
            raise InputError(f"the mandrel needs: {', '.join(missing)}", key="mandrel")
        from digital_thread.step_import import step_to_mesh

        m = self.mandrel
        vertices, faces, normals = step_to_mesh(m.file)
        transform = home_transform(m)
        r, t = transform[:3, :3], transform[:3, 3]
        direction = np.asarray(m.axis_dir, float)
        return (
            (vertices @ r.T + t, faces, normals @ r.T),
            np.asarray(m.axis_point, float) @ r.T + t,
            direction / np.linalg.norm(direction) @ r.T,
        )

    # Plan and program ---------------------------------------------------------------

    def plan(self, progress=None, cancel=None):
        """Plan the mode's inputs on the surface (`plan_plies`: a `plies.Plan`;
        `plan_waypoints`: a TowPath) with `progress(done, total, text)` and the
        `cancel()` predicate of the planners. Only when the plan completes are the
        inputs saved and `plan.npz` written; cancelled, `Cancelled` is raised and
        nothing written. InputError with the key or the waypoint row named."""
        self.check()
        missing = self.available()["plan"]
        if missing:
            names = {
                "start point": "start",
                "plies": "plies",
                "two waypoints": "waypoints",
            }
            key = next((names[m] for m in missing if m in names), "mandrel")
            raise InputError(f"the plan needs: {', '.join(missing)}", key=key)
        surface = self.surface()
        with input_errors():
            if self.mode == "plies":
                from digital_thread.planning.plies import plan_plies

                result = plan_plies(surface, self._winding(), progress, cancel)
            else:
                from digital_thread.planning.waypoints import plan_waypoints

                with self._waypoints_csv() as file:
                    result = plan_waypoints(
                        surface, file, self._winding(), progress, cancel
                    )
        self.save()
        _save_plan(result, self.folder / "plan.npz")
        self._plan, self._machine_path = result, None
        return result

    def load_plan(self):
        """The plan of `plan.npz` (a `plies.Plan` or a waypoint TowPath); None
        without one."""
        if self._plan is None and (self.folder / "plan.npz").is_file():
            self._plan = _load_plan(self.folder / "plan.npz")
        return self._plan

    def machine_path(self):
        """The machine path (`cell.machine_path`) of the plan on the cell-frame
        surface with the session's machine, placed so that it only turns the
        mandrel by E1 about its axis (y_offset the Y distance, no axis flip); a
        plies plan is checked on the surfaces its parts were marched on.
        InputError without a plan."""
        from digital_thread.planning.cell import machine_path
        from digital_thread.planning.plies import Plan

        plan = self.load_plan()
        if plan is None:
            raise InputError("the machine path needs a plan", key="plan")
        key = self.machine, self.mandrel
        if self._machine_path is None or self._machine_path[0] != key:
            surface = self.surface()
            machine = replace(
                self.machine, y_offset=self.mandrel.y_distance, axis_flip=False
            )
            if isinstance(plan, Plan):
                mp = machine_path(
                    plan.path,
                    surface,
                    machine,
                    check_surfaces=plan.marched_on(surface),
                )
            else:
                mp = machine_path(plan, surface, machine)
            self._machine_path = key, mp
        return self._machine_path[1]

    def write_program(self) -> Path:
        """Write the KUKA program of the machine path into the plan folder as
        `winding.src` (`kuka.write_program`, one FOLD per ply of a plies plan);
        returns its path."""
        from digital_thread.planning.kuka import write_program
        from digital_thread.planning.plies import Plan

        mp, plan = self.machine_path(), self.load_plan()
        plan = plan if isinstance(plan, Plan) else None
        (self.folder / TOUCHDOWN).unlink(missing_ok=True)
        file = write_program(mp, self.folder, PROGRAM, plan=plan)
        _save_touchdown(mp, self.folder / "plan.npz", file, self.folder / TOUCHDOWN)
        return file

    def touchdown_e1(self):
        """The current `touchdown_e1.npz` as a dict (e1, start_body_angle, e1_sign,
        plan_sha256, program_sha256); None without it or when it is of another
        `plan.npz` or `winding.src`."""
        file, plan = self.folder / TOUCHDOWN, self.folder / "plan.npz"
        program = self.folder / f"{PROGRAM}.src"
        if not (file.is_file() and plan.is_file() and program.is_file()):
            return None
        with np.load(file) as data:
            values = {k: data[k] for k in data.files}
        for key, source in (("plan_sha256", plan), ("program_sha256", program)):
            if key not in values or str(values[key]) != _sha256(source):
                return None
            values[key] = str(values[key])
        values["start_body_angle"] = float(values["start_body_angle"])
        values["e1_sign"] = int(values["e1_sign"])
        return values

    # Checks -------------------------------------------------------------------------

    def available(self) -> dict:
        """Per step function, the list of its missing data (empty: available):
        surface, plan, machine_path, write_program, record (the E1 at touch-down of
        the current plan), results."""
        surface = self._missing_surface()
        if self.mode == "waypoints":
            mode = [] if len(self.waypoints) >= 2 else ["two waypoints"]
        else:
            mode = ["start point"] * (self.start is None) + ["plies"] * (not self.plies)
        planned = [] if (self.folder / "plan.npz").is_file() else ["plan"]
        touchdown = [] if self.touchdown_e1() is not None else [NO_TOUCHDOWN]
        return {
            "surface": surface,
            "plan": surface + mode,
            "machine_path": planned,
            "write_program": planned,
            "record": planned or touchdown,
            "results": [] if self.runs() else ["recorded runs"],
        }

    def done(self) -> dict:
        """Per step, whether its outputs exist: surface (the mandrel inputs),
        plan (`plan.npz`), program (`winding.src`), recorded (a run), processed (a
        processed run)."""
        runs = self.runs()
        return {
            "surface": not self._missing_surface(),
            "plan": (self.folder / "plan.npz").is_file(),
            "program": (self.folder / f"{PROGRAM}.src").is_file(),
            "recorded": bool(runs),
            "processed": any(self.processed(run) for run in runs),
        }

    def check(self):
        """Check the planner inputs of the mode with the planners' own readers;
        writes nothing. InputError with the key or the waypoint row named."""
        if self.mode not in MODES:
            raise InputError(
                f"mode must be 'plies' or 'waypoints', not {self.mode!r}", key="mode"
            )
        with input_errors():
            if self.mode == "plies":
                from digital_thread.planning.plies import read_winding

                read_winding(self._winding())
            else:
                from digital_thread.planning.waypoints import read_waypoints

                with self._waypoints_csv() as file:
                    read_waypoints(file)

    # Runs -------------------------------------------------------------------------

    def new_run(self) -> Path:
        """A new, empty run folder `runs/<date-time>/` of the plan folder."""
        base = self.folder / "runs" / datetime.now().strftime(RUN_NAME)
        run, n = base, 1
        while run.exists():
            n += 1
            run = base.with_name(f"{base.name}_{n}")
        run.mkdir(parents=True)
        return run

    def plan_source(self):
        """The path source of a run of the plan: `plan.npz` with its current E1 at
        touch-down (the recorder copies both into the run), else None."""
        if self.touchdown_e1() is None:
            return None
        from digital_thread.path_source import PlanSource

        return PlanSource(self.folder, "plan.npz", TOUCHDOWN)

    def runs(self) -> list:
        """The run folders of the plan folder, oldest first."""
        runs = self.folder / "runs"
        if not runs.is_dir():
            return []
        return sorted(p for p in runs.iterdir() if p.is_dir())

    @staticmethod
    def processed(run) -> bool:
        """Whether a run folder holds its processed export."""
        return (Path(run) / EXPORT_FOLDER).is_dir()

    # Internals --------------------------------------------------------------------

    @contextlib.contextmanager
    def _waypoints_csv(self):
        """A temporary waypoints CSV of the rows, for the planners' readers."""
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "waypoints.csv"
            _write_rows(file, self.waypoints)
            yield file

    def _missing_surface(self):
        m, missing = self.mandrel, []
        if m.file is None:
            missing.append("mandrel file")
        elif not m.file.is_file():
            missing.append(f"mandrel file {m.file.name} not found")
        if m.axis_point is None or m.axis_dir is None:
            missing.append("winding axis")
        return missing

    def _winding(self) -> dict:
        """The `winding.json` content of the inputs (other keys of the file kept)."""
        winding = {
            **self._winding_other,
            "tow_width": self.material.tow_width,
            "tow_thickness": self.material.tow_thickness,
            "mu": list(self.material.mu),
        }
        if self.start is not None:
            winding["start"] = list(self.start)
        if self.plies:
            winding["plies"] = list(self.plies)
        return winding

    def _read_json(self, name) -> dict:
        file = self.folder / name
        return json.loads(file.read_text(encoding="utf-8")) if file.is_file() else {}

    def _write_json(self, name, data):
        text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
        (self.folder / name).write_text(text, encoding="utf-8")


def home_transform(mandrel) -> np.ndarray:
    """4x4 STEP -> cell frame (BASE 1) transform of the mandrel at home position:
    `cell_transform` at E1 = 0 with no E1 offset, no axis flip and the eye side
    +X, so the winding axis lies on +Y through (0, y_distance, 0) and body angle 0
    on +X. An axis along +Y through the STEP origin with Y distance 0: identity."""
    m = mandrel
    return cell_transform(
        m.axis_point, m.axis_dir, m.y_distance, False, 0.0, -1, 1, 0.0
    )


def placed(surface, transform) -> Surface:
    """The surface moved by a rigid 4x4 transform: points, directions and normals
    (curvatures, stations along the axis and the rest unchanged)."""
    r, t = transform[:3, :3], transform[:3, 3]

    def point(x):
        return np.asarray(x, float) @ r.T + t

    def vector(x):
        return np.asarray(x, float) @ r.T

    s = surface
    return replace(
        s,
        vertices=point(s.vertices),
        axis_point=point(s.axis_point),
        spine_centroids=point(s.spine_centroids),
        axis_dir=vector(s.axis_dir),
        vertex_normals=vector(s.vertex_normals),
        face_normals=vector(s.face_normals),
        d1=vector(s.d1),
        spine_tangents=vector(s.spine_tangents),
        face_tangents=vector(s.face_tangents),
    )


def numbers(text, key, count=None):
    """The numbers of a form text ("1, 2, 3"; spaces also separate) as a tuple of
    `count` floats, None when empty; InputError with `key` otherwise."""
    parts = text.replace(",", " ").split()
    if not parts:
        return None
    try:
        values = tuple(float(p) for p in parts)
    except ValueError:
        raise InputError(f"{key}: not a number in {text!r}", key=key) from None
    if count is not None and len(values) != count:
        raise InputError(f"{key}: {count} numbers needed, not {text!r}", key=key)
    return values


def text_of(value) -> str:
    """A value as the text of a form field (None: empty)."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (tuple, list)):
        return ", ".join(text_of(v) for v in value)
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def ply_texts(ply) -> dict:
    """A ply dict of `winding.json` as the texts of a ply table row (PLY_COLUMNS)."""
    return {c: text_of(ply.get(c)) for c in PLY_COLUMNS}


def ply_from_texts(texts, index) -> dict:
    """The `winding.json` ply dict of a ply table row's texts (empty: default);
    the keys of its type only. InputError with the key `plies[index].<column>`."""
    ply = {"type": texts.get("type", "").strip() or "helical"}
    keys = ("range",) if ply["type"] == "hoop" else PLY_COLUMNS[1:5]
    for key in keys:
        text, name = texts.get(key, "").strip(), f"plies[{index}].{key}"
        if not text:
            continue
        if key in ("priority", "landing"):
            ply[key] = text
        elif key == "range":
            ply[key] = list(numbers(text, name, 2))
        elif key == "circuits":
            value = numbers(text, name, 1)[0]
            ply[key] = int(value) if value == int(value) else value
        else:
            ply[key] = numbers(text, name, 1)[0]
    return ply


def waypoint_from_texts(texts, index) -> WaypointRow:
    """The `WaypointRow` of a waypoint table row's texts (WAYPOINT_COLUMNS; an
    empty wraps: 0; turnaround "true", "1" or "yes"). InputError with `row=index`."""
    try:
        x, y, z = (numbers(texts.get(c, ""), c, 1)[0] for c in "XYZ")
        wraps = (numbers(texts.get("wraps", ""), "wraps", 1) or (0,))[0]
        if wraps != int(wraps):
            raise ValueError
    except (InputError, TypeError, ValueError):
        message = f"waypoint row {index + 1}: X, Y, Z and wraps must be numbers"
        raise InputError(message, row=index) from None
    turnaround = texts.get("turnaround", "").strip().lower() in ("1", "true", "yes")
    return WaypointRow(x, y, z, turnaround, int(wraps))


@contextlib.contextmanager
def input_errors():
    """Raise a planner ValueError naming a key of `winding.json` or a row of the
    waypoints CSV as an InputError with that key or row (from 0); others as is."""
    try:
        yield
    except InputError:
        raise
    except ValueError as error:
        key, row = _named(str(error))
        if key is None and row is None:
            raise
        raise InputError(str(error), key=key, row=row) from error


def _named(message):
    """(key, row) named by a planner error message, or (None, None)."""
    if m := re.match(r"waypoints CSV row (\d+)", message):
        return None, int(m[1]) - 2  # the header is row 1
    if m := re.match(r"waypoints CSV: missing column '(\w+)'", message):
        return m[1], None
    if message.startswith("waypoints CSV:"):
        return "waypoints", None
    if m := re.match(r"winding\.json, ply (\d+): (.*)", message):
        ply = f"plies[{int(m[1]) - 1}]"
        name = re.search(r"key '(\w+)'|^(\w+) must", m[2])
        return (f"{ply}.{name[1] or name[2]}" if name else ply), None
    if m := re.match(r"winding\.json: (.*)", message):
        name = re.search(r"'(\w+)'", m[1])
        return (name[1] if name else "winding"), None
    return None, None


def _save_plan(plan, file):
    """Write a plan to `file` (`plan.npz`) through a temporary file, so that the
    folder never holds a half one: a `plies.Plan` with `Plan.save`, a waypoint
    TowPath as its fields and its waypoints' (prefixed `path_`, `waypoints_`)."""
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=file.parent) as tmp:
        if isinstance(plan, TowPath):
            arrays, meta = {}, {"mode": "waypoints"}
            for owner, prefix in ((plan, "path_"), (plan.waypoints, "waypoints_")):
                for f in fields(owner):
                    value = getattr(owner, f.name)
                    if f.name == "waypoints" and owner is plan:
                        continue
                    if isinstance(value, np.ndarray):
                        arrays[prefix + f.name] = value
                    else:
                        meta[prefix + f.name] = value
            text = json.dumps(meta, default=lambda v: v.item())
            written = Path(tmp) / "plan.npz"
            np.savez_compressed(written, meta=np.array(text), **arrays)
        else:
            written = plan.save(tmp)
        os.replace(written, file)


@functools.lru_cache(maxsize=8)
def _sha256_of(file, mtime_ns, size):
    digest = hashlib.sha256()
    with open(file, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256(file) -> str:
    """Hex SHA-256 of a file's bytes, hashed again only when it changed."""
    stat = Path(file).stat()
    return _sha256_of(str(file), stat.st_mtime_ns, stat.st_size)


def _save_touchdown(machine_path, plan_file, program_file, file):
    """Write `touchdown_e1.npz` (module docstring) of a machine path of the plan in
    `plan_file` and its program `program_file`, through a temporary file."""
    with tempfile.TemporaryDirectory(dir=Path(file).parent) as tmp:
        written = Path(tmp) / Path(file).name
        np.savez(
            written,
            e1=np.asarray(machine_path.sample_e1, dtype=float),
            start_body_angle=np.float64(machine_path.start_body_angle),
            e1_sign=np.int64(machine_path.machine.e1_sign),
            plan_sha256=np.array(_sha256(plan_file)),
            program_sha256=np.array(_sha256(program_file)),
        )
        os.replace(written, file)


def _load_plan(file):
    """The plan written by `_save_plan`."""
    from digital_thread.planning.plies import Plan
    from digital_thread.planning.waypoints import Waypoints

    with np.load(file) as data:
        meta = json.loads(str(data["meta"]))
        if meta.get("mode") != "waypoints":
            return Plan.load(file)
        values = {k: data[k] for k in data.files if k != "meta"}
    values.update(meta)
    parts = {"path_": {}, "waypoints_": {}}
    for k, v in values.items():
        for prefix, part in parts.items():
            if k.startswith(prefix):
                part[k[len(prefix) :]] = v
    path = TowPath(**parts["path_"])
    path.waypoints = Waypoints(**parts["waypoints_"])
    return path


def _read_rows(file) -> list:
    """The waypoint rows of a CSV (header X, Y, Z, turnaround, optional wraps),
    without the planner's checks; InputError naming a missing column or the row
    of a value that is not a number."""
    if not file.is_file():
        return []
    rows = []
    with file.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        reader.fieldnames = [c.strip() for c in reader.fieldnames or []]
        for column in WAYPOINT_COLUMNS[:4]:
            if column not in reader.fieldnames:
                raise InputError(
                    f"waypoints CSV: missing column {column!r}", key=column
                )
        for row in reader:
            if not any((v or "").strip() for v in row.values()):
                continue
            at = len(rows)
            try:
                rows.append(
                    WaypointRow(
                        *(float(row[c]) for c in "XYZ"),
                        bool(int(float(row["turnaround"]))),
                        int((row.get("wraps") or "0").strip() or 0),
                    )
                )
            except (TypeError, ValueError):
                raise InputError(
                    f"waypoints CSV row {reader.line_num}: not a number in {row}",
                    row=at,
                ) from None
    return rows


def _write_rows(file, rows):
    with Path(file).open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(WAYPOINT_COLUMNS)
        for r in rows:
            writer.writerow([r.x, r.y, r.z, int(r.turnaround), r.wraps])
