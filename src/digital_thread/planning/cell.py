"""Cell frame (notebook 02, P8a): the mandrel placed in BASE 1 by `machine.json`.

`cell_transform` is the production copy of the notebook cell `# Cell frame`
(kept identical by the reference test). `Machine` holds the four `machine.json`
values P8a reads (P8a Specs, Implementation decisions) and reads and writes them;
a missing file gives the defaults. Further content of the file (P7's) is kept on
writing.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


def cell_transform(axis_point, axis_dir, y_offset, axis_flip, e1_offset, e1_sign, e1):
    """4x4 homogeneous transform (STEP frame -> BASE 1, mm) of the mandrel at
    E1 = e1 (deg). The axis point goes to (0, y_offset, 0); the oriented axis
    axis_dir to +Y (to -Y with axis_flip). A point at body angle phi lies at the
    cell angle phi - e1_offset + e1_sign * e1, counted counter-clockwise about
    the oriented axis from +X; so at E1 = 0 body angle e1_offset faces +X, the
    eye side, and with e1_sign = -1 decreasing E1 turns the mandrel
    counter-clockwise about its oriented axis (notebook 01 convention)."""
    a = np.asarray(axis_dir, dtype=float)
    a = a / np.linalg.norm(a)
    zero = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = zero - (zero @ a) * a  # body angle 0 (touch-down model of notebook 01)
    u /= np.linalg.norm(u)
    v = np.cross(a, u)  # body angle 90 deg
    x, y = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    axis = -y if axis_flip else y  # the oriented axis in BASE 1
    theta = np.radians(e1_sign * e1 - e1_offset)  # cell angle of body angle 0
    cu = np.cos(theta) * x + np.sin(theta) * np.cross(axis, x)
    cv = np.cross(axis, cu)
    rotation = np.column_stack([cu, cv, axis]) @ np.vstack([u, v, a])
    m = np.eye(4)
    m[:3, :3] = rotation
    m[:3, 3] = y_offset * y - rotation @ np.asarray(axis_point, dtype=float)
    return m


@dataclass(frozen=True)
class Machine:
    """The minimal `machine.json` of P8a: places the mandrel in BASE 1."""

    y_offset: float = 0.0  # mm: the STEP axis point on BASE 1's Y axis
    axis_flip: bool = False  # oriented winding axis along -Y instead of +Y
    e1_offset: float = 0.0  # deg: body angle facing the eye (+X) at E1 = 0
    e1_sign: int = -1  # -1: decreasing E1 turns the mandrel CCW (notebook 01); +1

    def __post_init__(self):
        if self.e1_sign not in (-1, 1):
            raise ValueError(f"e1_sign must be -1 or 1, not {self.e1_sign!r}")

    def transform(self, axis_point, axis_dir, e1=0.0):
        """STEP -> BASE 1 transform (4x4) of the mandrel at E1 = e1 (deg)."""
        return cell_transform(
            axis_point,
            axis_dir,
            self.y_offset,
            self.axis_flip,
            self.e1_offset,
            self.e1_sign,
            e1,
        )

    @classmethod
    def load(cls, path):
        """The values of `machine.json` at `path`; the defaults where the file or
        a value is missing. Other content of the file is ignored."""
        path = Path(path)
        if not path.is_file():
            return cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        default = cls()
        return cls(
            y_offset=float(data.get("y_offset", default.y_offset)),
            axis_flip=bool(data.get("axis_flip", default.axis_flip)),
            e1_offset=float(data.get("e1_offset", default.e1_offset)),
            e1_sign=int(data.get("e1_sign", default.e1_sign)),
        )

    def save(self, path):
        """Write the four values to `machine.json` at `path`, keeping any other
        content of an existing file."""
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        data.update(asdict(self))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def machine(value):
    """A Machine from a Machine, a `machine.json` path or None (the defaults)."""
    if value is None:
        return Machine()
    if isinstance(value, Machine):
        return value
    return Machine.load(value)
