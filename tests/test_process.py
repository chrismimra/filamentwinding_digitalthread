"""Processing a finished run into an export package (slices 4-7 end to end).

Outputs go to a temporary folder seeded with the run geometry of the session
fixtures, so processing reuses it and the committed runs stay unchanged.
Expected values come from the committed ground truth.
"""

import dataclasses
import json

import numpy as np
import pytest

from digital_thread import dataset, geometry, process, touch_down, viewer


@pytest.fixture(scope="module", params=["cylinder", "banana"])
def processed(request):
    run, cal, _ = request.getfixturevalue(f"{request.param}_geometry")
    out, export = request.getfixturevalue("processed_committed")(request.param)
    truth = json.loads((run.folder / "truth.json").read_text(encoding="utf-8"))
    return run, cal, out, export, truth["revolutions"]


def test_export_package_is_complete(processed):
    _, _, out, export, truth = processed
    assert export == out / "export"
    for name in ("tow_table.csv", "export.json"):
        assert (export / name).exists()
    for r in truth:
        k = r["revolution"]
        assert (export / dataset.overlay_file(k)).exists()
        flat = dataset.read_flat(export, k)
        assert flat.fibre_deg.shape == flat.tow.shape and flat.tow.dtype == bool
        assert flat.spacing == pytest.approx(0.1)


def test_tow_table_matches_the_truth_with_frame_timestamps(processed):
    run, _, _, export, truth = processed
    rows, _ = dataset.read_export(export)
    stamps = {f.name: f.timestamp_s for f in run.frames}
    for row, r in zip(rows, truth, strict=True):
        assert row["timestamp_s"] == stamps[f"rev{r['revolution']:03d}"]
        assert row["visible"] == r["visible"]
        if r["visible"]:
            assert row["delta_position_mm"] == pytest.approx(r["offset_mm"], abs=1.0)
            assert row["delta_angle_deg"] == pytest.approx(
                r["angle_error_deg"], abs=1.0
            )
        else:
            assert np.isnan(row["delta_position_mm"])


def test_export_json_describes_the_run(processed):
    run, cal, _, export, _ = processed
    _, meta = dataset.read_export(export)
    assert meta["run_id"] == run.run_id
    assert meta["part"] == run.calibration_folder.parent.name  # cylinder / banana
    assert meta["tow_file"] == run.tow_file
    assert meta["processing"] == {
        "dolp_threshold": 0.1,
        "incidence_limit_deg": run.processing.incidence_limit_deg,
    }
    assert meta["camera"]["centre"] == pytest.approx(-cal.R.T @ cal.t)
    assert {"frame", "units", "fibre_angle", "delta_position"} <= set(
        meta["conventions"]
    )


def test_processing_twice_gives_identical_results(cylinder_geometry, tmp_path):
    run, _, geo = cylinder_geometry
    dataset.write_geometry(tmp_path, geo)
    first = process.process_run(run.folder, tmp_path)
    rows_a, _ = dataset.read_export(first)
    flats_a = [dataset.read_flat(first, k) for k in range(len(rows_a))]
    second = process.process_run(run.folder, tmp_path)
    rows_b, _ = dataset.read_export(second)
    assert [r.pop("frame") for r in rows_a] == [r.pop("frame") for r in rows_b]
    as_array = lambda rows: np.array([[float(v) for v in r.values()] for r in rows])
    np.testing.assert_array_equal(as_array(rows_a), as_array(rows_b))  # NaN == NaN
    for k, a in enumerate(flats_a):
        b = dataset.read_flat(second, k)
        np.testing.assert_array_equal(a.fibre_deg, b.fibre_deg)
        np.testing.assert_array_equal(a.tow, b.tow)


def test_viewer_steps_through_all_revolutions(processed):
    run, _, out, _, truth = processed
    tow_viewer = viewer.TowViewer(run.folder, out)
    rows, _ = dataset.read_export(out / "export")
    assert tow_viewer.revolution == 0
    for row, r in zip(rows, truth, strict=True):
        assert tow_viewer.revolution == r["revolution"]
        if r["visible"]:
            assert f"{row['delta_position_mm']:+.2f} mm" in tow_viewer.text
            assert f"{row['delta_angle_deg']:+.2f}" in tow_viewer.text
        else:
            assert "not visible" in tow_viewer.text
        tow_viewer.next()
    assert tow_viewer.revolution == 0  # wraps around
    tow_viewer.previous()
    assert tow_viewer.revolution == len(rows) - 1
    tow_viewer.close()


# Runs processed from the plan (P9 ticket 4) -------------------------------------------


def _cell(cal):
    """The calibration as one of a project's mandrel in the cell frame."""
    return dataclasses.replace(cal, frame="cell")


def _plan_run(run, folder, extra_e1=0.0):
    """The committed cylinder run as a plan run: its tow file as the plan samples
    (one ply, a circuit per 120 samples) with the E1 of a constant touch-down
    angle (E1 = -(phi_0 - phi), the machine's sign), frames and calibration
    referred to by absolute paths, a copy of the calibration in the cell frame. extra_e1 (deg, per sample) is added to E1:
    mandrel turns the touch-down model does not see."""
    points = dataset.read_path(run.folder / run.tow_file)
    cal = dataset.read_calibration(run.calibration_folder)
    phi = touch_down.body_angle(points, cal.axis_point, cal.axis_dir)
    folder.mkdir(parents=True, exist_ok=True)
    dataset.write_calibration(folder / "calibration", _cell(cal))
    np.savez(
        folder / "plan.npz",
        path_points=points,
        ply=np.zeros(len(points), dtype=int),
        circuit=np.arange(len(points)) // 120,
    )
    np.savez(folder / "touchdown_e1.npz", e1=-(phi[0] - phi) + 3.0 + extra_e1)
    frames = [
        dataset.Frame(f.name, str(run.folder / f.file), f.timestamp_s)
        for f in run.frames
    ]
    plan_run = dataclasses.replace(
        run,
        calibration="calibration",
        tow_file=None,
        plan="plan.npz",
        e1_file="touchdown_e1.npz",
        frames=frames,
        folder=None,
    )
    dataset.write_run(folder, plan_run)
    return dataset.read_run(folder)


def test_a_plan_path_with_constant_touch_down_equals_the_tow_file_path(
    cylinder_geometry, tmp_path
):
    run, cal, _ = cylinder_geometry
    plan_run = _plan_run(run, tmp_path / "run")
    from_file = geometry.planned_path(
        cal, dataset.read_path(run.folder / run.tow_file), run.tow_width_mm
    )

    planned = process.planned_path(plan_run, _cell(cal))

    np.testing.assert_array_equal(planned.point, from_file.point)
    np.testing.assert_array_equal(planned.revolution, from_file.revolution)
    assert planned.revolution.max() >= 2
    assert (planned.ply == 0).all()
    assert set(planned.circuit.tolist()) == set(range(9))
    assert (np.diff(planned.circuit) >= 0).all()
    assert (from_file.ply == -1).all() and (from_file.circuit == -1).all()


def test_a_plan_run_gives_the_tow_table_of_its_tow_file(
    cylinder_geometry, processed_committed, tmp_path
):
    run, cal, geo = cylinder_geometry
    plan_run = _plan_run(run, tmp_path / "run")
    out = tmp_path / "out"
    out.mkdir()
    dataset.write_geometry(out, geo)

    export = process.process_run(plan_run.folder, out)

    rows, meta = dataset.read_export(export)
    expected, _ = dataset.read_export(processed_committed("cylinder")[1])
    assert meta["plan"] == "plan.npz" and meta["tow_file"] is None
    # ply and circuit from the plan (P9 ticket 5): those of the revolution's points
    # and -1 from the tow file; everything else equal
    planned = process.planned_path(plan_run, _cell(cal))
    for row in rows:
        circuits = planned.circuit[planned.revolution == row["revolution"]]
        assert row.pop("ply") == 0
        assert row.pop("circuit") == np.bincount(circuits).argmax()
    assert {(r.pop("ply"), r.pop("circuit")) for r in expected} == {(-1, -1)}
    assert len({r["circuit"] for r in dataset.read_export(export)[0]}) > 1
    assert [r.pop("frame") for r in rows] == [r.pop("frame") for r in expected]
    as_array = lambda rows: np.array([[float(v) for v in r.values()] for r in rows])
    np.testing.assert_array_equal(as_array(rows), as_array(expected))


def test_a_plan_run_counts_revolutions_from_e1_where_the_touch_down_angle_varies(
    cylinder_geometry, tmp_path
):
    run, cal, geo = cylinder_geometry
    points = dataset.read_path(run.folder / run.tow_file)
    phi = touch_down.body_angle(points, cal.axis_point, cal.axis_dir)
    # Half a mandrel turn more from mid-plan (a dwell as at a turnaround), ramped
    # over 20 samples: the touch-down body angle drifts by 180 deg.
    n = len(points)
    extra = -180.0 * np.clip((np.arange(n) - n // 2) / 20, 0.0, 1.0)
    plan_run = _plan_run(run, tmp_path / "run", extra)

    planned = process.planned_path(plan_run, _cell(cal))

    # Known counts: E1 along the polyline at every PATH_STEP_MM (all samples kept).
    length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    s = np.arange(0.0, length[-1], geometry.PATH_STEP_MM)
    assert len(s) == len(planned.point)
    e1 = -(phi[0] - phi) + 3.0 + extra
    expected = touch_down.revolution_from_e1(
        np.r_[e1[0], np.interp(s, length, e1)],
        phi[0],
        cal.touch_down_deg,
        cal.pin_phase_deg,
    )[1:]
    np.testing.assert_array_equal(planned.revolution, expected)
    model = touch_down.revolution_index(
        planned.point,
        cal.axis_point,
        cal.axis_dir,
        cal.touch_down_deg,
        cal.pin_phase_deg,
    )
    assert (planned.revolution != model).any()
    assert (planned.revolution[: len(s) // 4] == model[: len(s) // 4]).all()

    out = tmp_path / "out"
    out.mkdir()
    dataset.write_geometry(out, geo)
    rows, _ = dataset.read_export(process.process_run(plan_run.folder, out))
    for row in rows:  # labelled by the E1 revolutions
        circuits = planned.circuit[planned.revolution == row["revolution"]]
        assert row["circuit"] == (
            np.bincount(circuits).argmax() if len(circuits) else -1
        )


def test_the_revolution_layer_colours_the_planned_path_by_revolution(
    cylinder_geometry, tmp_path
):
    import pyvista as pv

    from digital_thread.planning.viewer_layers import add_revolutions

    run, cal, _ = cylinder_geometry
    planned = process.planned_path(_plan_run(run, tmp_path / "run"), _cell(cal))
    plotter = pv.Plotter(off_screen=True)

    mesh = add_revolutions(plotter, planned)

    np.testing.assert_array_equal(mesh.point_data["revolution"], planned.revolution)
    assert mesh.n_points == len(planned.point)
    assert "revolution" in plotter.scalar_bars
    plotter.close()


def test_a_run_reads_its_plan_or_its_tow_file_not_both(cylinder_geometry, tmp_path):
    run, _, _ = cylinder_geometry
    folder = tmp_path / "run"
    plan_run = _plan_run(run, folder)
    assert (plan_run.plan, plan_run.e1_file) == ("plan.npz", "touchdown_e1.npz")
    assert dataset.read_run(run.folder).plan is None  # an old run.json

    dataset.write_run(folder, dataclasses.replace(plan_run, tow_file="path.csv"))
    with pytest.raises(ValueError, match="both"):
        dataset.read_run(folder)
    dataset.write_run(folder, dataclasses.replace(plan_run, e1_file=None))
    with pytest.raises(ValueError, match="E1"):
        dataset.read_run(folder)
