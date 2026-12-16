"""The path source of a run: where its planned path comes from.

Exactly one per run: a plan (`plan.npz` with its `touchdown_e1.npz`, the cell
frame), a tow file (the STEP frame) or none. In `run.json` it is the keys
`plan`, `e1_file` and `tow_file` (`dataset.Run`); `from_fields` builds the source
from them, `copy_into` copies its files into a run folder and returns them.
`check_frame` refuses a calibration in the other frame.
"""

import shutil
from dataclasses import dataclass
from pathlib import Path

from digital_thread import dataset, geometry

PLAN_FILE = "plan.npz"
E1_FILE = "touchdown_e1.npz"


@dataclass(frozen=True)
class PlanSource:
    """A plan and its E1 at touch-down in `folder` (a project's or a run's)."""

    folder: Path
    plan: str = PLAN_FILE
    e1_file: str = E1_FILE
    frame = "cell"

    def planned_path(self, cal, tow_width_mm):
        samples = dataset.plan_samples(
            self.folder / self.plan, self.folder / self.e1_file
        )
        return geometry.plan_path(cal, samples, tow_width_mm)

    def copy_into(self, run_folder) -> dict:
        for name in (self.plan, self.e1_file):
            _copy(Path(self.folder) / name, Path(run_folder) / name)
        return {"plan": self.plan, "e1_file": self.e1_file, "tow_file": None}


@dataclass(frozen=True)
class TowFileSource:
    """A tow placement file (`dataset.read_path`)."""

    file: Path
    frame = "step"

    def planned_path(self, cal, tow_width_mm):
        return geometry.planned_path(cal, dataset.read_path(self.file), tow_width_mm)

    def copy_into(self, run_folder) -> dict:
        name = Path(self.file).name
        _copy(Path(self.file), Path(run_folder) / name)
        return {"plan": None, "e1_file": None, "tow_file": name}


@dataclass(frozen=True)
class NoPathSource:
    frame = None

    def planned_path(self, cal, tow_width_mm):
        raise ValueError("the run has no planned path")

    def copy_into(self, run_folder) -> dict:
        return {"plan": None, "e1_file": None, "tow_file": None}


PathSource = PlanSource | TowFileSource | NoPathSource


def from_fields(folder, plan=None, e1_file=None, tow_file=None) -> PathSource:
    """The source named by run.json's fields of the run in `folder`."""
    if plan is not None and tow_file is not None:
        raise ValueError(f"{Path(folder) / 'run.json'}: both a plan and a tow file")
    if (plan is None) != (e1_file is None):
        raise ValueError(
            f"{Path(folder) / 'run.json'}: a plan needs its E1 file and back"
        )
    if plan is not None:
        return PlanSource(Path(folder), plan, e1_file)
    if tow_file is not None:
        return TowFileSource(Path(folder) / tow_file)
    return NoPathSource()


def check_frame(source: PathSource, cal):
    """Refuse a calibration whose mandrel frame is not the one the source needs."""
    if source.frame == "cell" and cal.frame != "cell":
        raise ValueError(
            "the calibration is not in the project's cell frame: "
            "calibrate with the project mandrel first"
        )
    if source.frame == "step" and cal.frame != "step":
        raise ValueError(
            "the calibration is in a project's cell frame, the tow file in the "
            "STEP frame: use a calibration of the STEP mandrel"
        )


def _copy(source: Path, target: Path):
    if source.resolve() != target.resolve():
        shutil.copyfile(source, target)
