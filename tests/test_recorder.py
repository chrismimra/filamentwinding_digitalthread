"""Recording a run (slice 3) with the replay camera.

The replay camera serves the frames of the committed cylinder run; the
recorded run folder must follow the frame log rules of section 3 and be
processable by `process_run` like the committed run.
"""

import dataclasses

import numpy as np
import pytest

from digital_thread import dataset, geometry, process
from digital_thread.camera import ReplayCamera
from digital_thread.path_source import PlanSource, TowFileSource
from digital_thread.recorder import Recorder, RecordSettings


def _settings(run, run_id="recorded"):
    return RecordSettings(
        run_id=run_id,
        calibration_folder=run.calibration_folder,
        path_source=TowFileSource(run.folder / run.tow_file),
        tow_width_mm=run.tow_width_mm,
        nominal_period_s=run.nominal_period_s,
        processing=run.processing,
    )


def _record(camera, folder, run, cal, check=None):
    """Capture reference, record every further frame, stop."""
    rec = Recorder(folder, _settings(run), cal, camera.polar_pattern, camera.settings())
    rec.capture_reference()
    rec.on_frame(*camera.grab())  # the next triggered frame is the reference
    rec.start()
    while (grab := camera.grab()) is not None:
        rec.on_frame(*grab)
        if check:
            check(rec)
    rec.stop()
    return rec


def test_double_trigger_within_half_a_second_is_dropped(cylinder_geometry, tmp_path):
    run, cal, _ = cylinder_geometry
    t = {f.name: f.timestamp_s for f in run.frames}
    events = [
        ("reference", t["reference"]),
        ("rev000", t["rev000"]),
        ("rev000", t["rev000"] + 0.2),  # double trigger
        ("rev002", t["rev002"]),  # a slow revolution: simply the next frame
    ]
    camera = ReplayCamera(run.folder, events)
    logged = []

    def check(rec):  # run.json is readable after every frame
        logged.append([f.name for f in dataset.read_run(tmp_path).frames])

    _record(camera, tmp_path, run, cal, check)

    rec_run = dataset.read_run(tmp_path)
    assert [f.name for f in rec_run.frames] == ["reference", "rev000", "rev001"]
    assert [f.timestamp_s for f in rec_run.frames] == [0.0, 12.0, 36.0]
    assert rec_run.missed_revolutions == []
    assert rec_run.dropped_bounces_s == pytest.approx([12.2])
    assert logged == [
        ["reference", "rev000"],
        ["reference", "rev000"],
        ["reference", "rev000", "rev001"],
    ]
    assert rec_run.tow_file == run.tow_file
    assert (tmp_path / rec_run.tow_file).read_bytes() == (
        run.folder / run.tow_file
    ).read_bytes()


def test_a_plan_run_names_its_plan_and_e1_in_place_of_a_tow_file(
    cylinder_geometry, tmp_path
):
    run, cal, _ = cylinder_geometry
    project = tmp_path / "project"
    project.mkdir()
    for name in ("plan.npz", "touchdown_e1.npz"):
        (project / name).write_bytes(name.encode())
    settings = dataclasses.replace(_settings(run), path_source=PlanSource(project))
    folder = tmp_path / "run"
    camera = ReplayCamera(run.folder, [("reference", 0.0)])
    rec = Recorder(folder, settings, cal, camera.polar_pattern, camera.settings())
    rec.capture_reference()
    rec.on_frame(*camera.grab())

    rec_run = dataset.read_run(folder)
    assert (rec_run.plan, rec_run.e1_file) == ("plan.npz", "touchdown_e1.npz")
    assert rec_run.tow_file is None


def test_pixels_outside_the_crop_polygon_are_zero(cylinder_geometry, tmp_path):
    run, cal, _ = cylinder_geometry
    camera = ReplayCamera(run.folder)
    _record(camera, tmp_path, run, cal)
    inside = np.repeat(np.repeat(geometry.crop_mask(cal), 2, 0), 2, 1)
    rec_run = dataset.read_run(tmp_path)
    for name in ("reference", "rev001"):
        raw, source = dataset.read_frame(rec_run, name), dataset.read_frame(run, name)
        assert raw.shape == (3000, 4096) and raw.dtype == np.uint16
        assert not raw[~inside].any()
        np.testing.assert_array_equal(raw[inside], source[inside])


def test_recorded_run_processes_like_the_committed_run(
    cylinder_geometry, processed_committed, tmp_path
):
    run, cal, geo = cylinder_geometry
    recorded, out = tmp_path / "recorded", tmp_path / "out"
    _record(ReplayCamera(run.folder), recorded, run, cal)
    out.mkdir()
    dataset.write_geometry(out, geo)
    rec = dataset.read_export(process.process_run(recorded, out))[0]
    committed = dataset.read_export(processed_committed("cylinder")[1])[0]
    assert len(rec) == len(committed) == 3
    for a, b in zip(committed, rec, strict=True):
        for key, value in a.items():
            if isinstance(value, float):
                np.testing.assert_allclose(b[key], value, atol=1e-9)
            else:
                assert b[key] == value


def test_frames_are_kept_whatever_the_period(cylinder_geometry, tmp_path):
    run, cal, _ = cylinder_geometry
    # Periods of 7.2, 6.5 and 0.6 s against a nominal 12 s: all are revolutions.
    events = [
        ("reference", 0.0),
        ("rev000", 12.0),
        ("rev001", 19.2),
        ("rev002", 25.7),
        ("rev002", 26.3),
    ]
    _record(ReplayCamera(run.folder, events), tmp_path, run, cal)
    rec_run = dataset.read_run(tmp_path)
    names = ["reference", "rev000", "rev001", "rev002", "rev003"]
    assert [f.name for f in rec_run.frames] == names
    assert rec_run.dropped_bounces_s == []


def test_new_reference_restarts_the_frame_log(cylinder_geometry, tmp_path):
    run, cal, _ = cylinder_geometry
    camera = ReplayCamera(run.folder)
    rec = _record(camera, tmp_path, run, cal)
    events = [("reference", 100.0), ("rev000", 112.0)]
    camera = ReplayCamera(run.folder, events)
    rec.capture_reference()
    rec.on_frame(*camera.grab())
    rec.start()
    rec.on_frame(*camera.grab())
    rec_run = dataset.read_run(tmp_path)
    assert [(f.name, f.timestamp_s) for f in rec_run.frames] == [
        ("reference", 0.0),
        ("rev000", 12.0),
    ]
    assert rec_run.missed_revolutions == [] and rec_run.dropped_bounces_s == []


def test_run_carries_its_calibration_bundle(cylinder_geometry, tmp_path):
    run, cal, _ = cylinder_geometry
    camera = ReplayCamera(run.folder)
    rec = Recorder(tmp_path / "run", _settings(run), cal, camera.polar_pattern, {})
    rec.capture_reference()
    rec.on_frame(*camera.grab())
    recorded = dataset.read_run(tmp_path / "run")
    # A recalibration later must not change the run: the bundle is a copy.
    assert recorded.calibration == "calibration"
    assert recorded.calibration_folder == (tmp_path / "run" / "calibration").resolve()
    for name in ("calibration.json", "mesh.npz"):
        copy = recorded.calibration_folder / name
        assert copy.read_bytes() == (run.calibration_folder / name).read_bytes()
