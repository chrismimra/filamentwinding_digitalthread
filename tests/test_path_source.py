"""The path source of a run: a plan, a tow file or none (one table over all three)."""

import dataclasses

import numpy as np
import pytest

from digital_thread import dataset, touch_down
from digital_thread.path_source import (
    NoPathSource,
    PlanSource,
    TowFileSource,
    check_frame,
)


def _plan_project(run, cal, folder):
    """A project folder with the cylinder's tow file as plan and constant-touch-down
    E1 angles."""
    points = dataset.read_path(run.folder / run.tow_file)
    phi = touch_down.body_angle(points, cal.axis_point, cal.axis_dir)
    folder.mkdir()
    np.savez(folder / "plan.npz", path_points=points, ply=np.zeros(len(points), int))
    np.savez(folder / "touchdown_e1.npz", e1=-(phi[0] - phi))
    return PlanSource(folder)


SOURCES = {
    "plan": (lambda run, cal, tmp: _plan_project(run, cal, tmp / "project"), "cell"),
    "tow file": (
        lambda run, cal, tmp: TowFileSource(run.folder / run.tow_file),
        "step",
    ),
    "none": (lambda run, cal, tmp: NoPathSource(), None),
}
FIELDS = {
    "plan": {"plan": "plan.npz", "e1_file": "touchdown_e1.npz", "tow_file": None},
    "tow file": {"plan": None, "e1_file": None, "tow_file": "planned_path.csv"},
    "none": {"plan": None, "e1_file": None, "tow_file": None},
}


@pytest.mark.parametrize("kind", SOURCES)
def test_a_path_source_builds_checks_copies_and_reads_back(
    kind, cylinder_geometry, tmp_path
):
    run, cal, _ = cylinder_geometry
    make, frame = SOURCES[kind]
    source = make(run, cal, tmp_path)
    assert source.frame == frame
    fits = dataclasses.replace(cal, frame=frame or "step")

    # frame check both ways: the other frame is refused
    check_frame(source, fits)
    other = dataclasses.replace(cal, frame="step" if frame == "cell" else "cell")
    if frame is None:
        check_frame(source, other)
    else:
        with pytest.raises(ValueError, match="calibrat"):
            check_frame(source, other)

    # planned path built or refused
    if frame is None:
        with pytest.raises(ValueError, match="no planned path"):
            source.planned_path(fits, run.tow_width_mm)
    else:
        planned = source.planned_path(fits, run.tow_width_mm)
        assert planned.revolution.max() >= 2
        assert (planned.ply >= 0).all() == (kind == "plan")

    # copy into a run folder, written to and read back from run.json
    folder = tmp_path / "run"
    folder.mkdir()
    fields = source.copy_into(folder)
    assert fields == FIELDS[kind]
    for name in filter(None, fields.values()):
        assert (folder / name).is_file()
    dataset.write_run(folder, dataclasses.replace(run, **fields, folder=None))
    back = dataset.read_run(folder).path_source
    assert type(back) is type(source) and back.frame == frame
    if frame is not None:
        np.testing.assert_array_equal(
            back.planned_path(fits, run.tow_width_mm).point,
            planned.point,
        )


def test_a_plan_refuses_a_step_calibration_with_a_hint():
    cal = type("Cal", (), {"frame": "step"})()
    with pytest.raises(ValueError, match="calibrate with the project mandrel first"):
        check_frame(PlanSource("project"), cal)
