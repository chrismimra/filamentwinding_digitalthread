"""Plan session (notebook 02, P8b tickets 1 and 2): the GUI-free project of the app.

Tests go through `PlanSession` only: a plan folder is opened, its inputs set, saved
and read back, `available()` checked before and after, runs created and listed,
and input errors raised with their key or row. The mandrel is a tiny open cylinder
(r 50 about +Y, 24 facets, 10 mm mesh), so building its surface is cheap. The plans
(ticket 2) run on a longer one (L 150, 48 facets, 5 mm mesh) at mu 1.0, as P5's
tests: one helical ply of two circuits, and two waypoints; each is planned once per
module, and a cancelled plan is checked to write nothing. P9 ticket 3: the program
comes with the E1 at touch-down per plan sample, which Record needs and a new plan
makes stale.
"""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import open3d as o3d
import pytest

from digital_thread.dataset import EXPORT_FOLDER, Run, read_plan_samples
from digital_thread.planning import surface as surface_module
from digital_thread.planning.cell import Machine
from digital_thread.planning.kuka import read_program
from digital_thread.planning.plies import Plan, read_winding
from digital_thread.planning.session import (
    Cancelled,
    InputError,
    Mandrel,
    Material,
    PlanSession,
    WaypointRow,
    waypoint_from_texts,
)
from digital_thread.planning.waypoints import read_waypoints

AXIS = ([0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
PLIES = [{"type": "helical", "alpha": 30, "landing": "free"}]
ROWS = [WaypointRow(50.0, 10.0, 0.0), WaypointRow(0.0, 50.0, 50.0, wraps=1)]


def _cylinder(path, r=50.0, length=60.0, n=24):
    t = np.radians(np.arange(n) * 360.0 / n)
    rings = [
        np.stack([r * np.cos(t), np.full(n, y), r * np.sin(t)], 1) for y in (0, length)
    ]
    j = np.arange(n)
    a, b = j, (j + 1) % n
    faces = np.concatenate([np.stack([a, a + n, b], 1), np.stack([b, a + n, b + n], 1)])
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.concatenate(rings)),
        o3d.utility.Vector3iVector(faces),
    )
    mesh.compute_triangle_normals()
    o3d.io.write_triangle_mesh(str(path), mesh)
    return path


def _filled(folder):
    """A session on `folder` with every input set (ply mode), not saved."""
    session = PlanSession(folder)
    session.mandrel = Mandrel(
        _cylinder(folder / "cylinder.stl"), *AXIS, 20.0, (5.0, 55.0), 10.0
    )
    session.material = Material(6.0, 0.3, (0.25, 0.1))
    session.machine = Machine(y_offset=12.0, e1_offset=30.0)
    session.mode = "plies"
    session.start = [50.0, 30.0, 0.0]
    session.plies = [dict(p) for p in PLIES]
    session.waypoints = list(ROWS)
    return session


def test_plan_folder_round_trip_in_the_existing_file_formats(tmp_path):
    folder = tmp_path / "part"
    folder.mkdir()
    _filled(folder).save()

    winding = read_winding(folder)
    assert winding["tow_width"] == 6.0
    assert winding["mu"] == [0.25, 0.1]
    assert winding["start"] == [50.0, 30.0, 0.0]
    assert winding["plies"][0].alpha == 30
    points, turnaround, wraps, _ = read_waypoints(folder / "waypoints.csv")
    np.testing.assert_allclose(points, [[50, 10, 0], [0, 50, 50]])
    assert not turnaround.any()
    assert wraps.tolist() == [0]
    assert Machine.load(folder / "machine.json").y_offset == 12.0

    again = PlanSession(folder)
    expected = _filled(tmp_path)  # same values, other folder
    assert again.mandrel == Mandrel(
        folder / "cylinder.stl", *AXIS, 20.0, (5.0, 55.0), 10.0
    )
    assert again.material == expected.material
    assert again.machine == expected.machine
    assert again.mode == "plies"
    assert again.start == expected.start
    assert again.plies == expected.plies
    assert again.waypoints == ROWS


def test_files_edited_outside_the_app_are_read_and_their_other_keys_kept(tmp_path):
    session = _filled(tmp_path)
    session.save()
    file = tmp_path / "winding.json"
    data = json.loads(file.read_text(encoding="utf-8"))
    data["tow_width"] = 3.0
    data["note"] = "by hand"
    file.write_text(json.dumps(data), encoding="utf-8")

    again = PlanSession(tmp_path)
    assert again.material.tow_width == 3.0
    again.save()
    assert json.loads(file.read_text(encoding="utf-8"))["note"] == "by hand"


def test_save_as_moves_the_project_with_its_surface_cache(tmp_path):
    session = _filled(tmp_path)
    session.save()
    session.surface()
    other = tmp_path / "copy"
    session.save_as(other)

    assert session.folder == other
    assert (other / "surface.npz").is_file()
    copy = PlanSession(other)
    assert copy.mandrel.file == tmp_path / "cylinder.stl"  # outside: kept absolute
    assert copy.plies == PLIES


def test_available_names_what_is_missing_before_the_inputs(tmp_path):
    missing = PlanSession(tmp_path).available()

    assert set(missing["surface"]) == {"mandrel file", "winding axis"}
    assert {"mandrel file", "start point", "plies"} <= set(missing["plan"])
    assert missing["machine_path"] == ["plan"]
    assert missing["write_program"] == ["plan"]
    assert missing["results"] == ["recorded runs"]


def test_available_after_the_inputs_and_in_waypoint_mode(tmp_path):
    session = _filled(tmp_path)
    assert session.available()["surface"] == []
    assert session.available()["plan"] == []

    session.mode = "waypoints"
    session.waypoints = ROWS[:1]
    assert session.available()["plan"] == ["two waypoints"]
    session.waypoints = list(ROWS)
    assert session.available()["plan"] == []

    session.mandrel = Mandrel(tmp_path / "gone.stl", *AXIS)
    assert session.available()["surface"] == ["mandrel file gone.stl not found"]


def test_surface_is_built_once_and_then_loaded_from_the_cache(tmp_path, monkeypatch):
    session = _filled(tmp_path)
    session.save()
    built = session.surface()
    assert (tmp_path / "surface.npz").is_file()
    assert built.settings["r_nonwind"] == 20.0
    assert built.settings["nonwind_range"] == [5.0, 55.0]

    def no_build(*_):
        raise AssertionError("rebuilt instead of loaded from the cache")

    monkeypatch.setattr(surface_module, "_read_stl", no_build)
    loaded = PlanSession(tmp_path).surface()
    np.testing.assert_array_equal(loaded.faces, built.faces)


def test_runs_are_created_and_listed(tmp_path):
    session = PlanSession(tmp_path)
    assert session.runs() == []

    first, second = session.new_run(), session.new_run()

    assert first != second
    assert first.is_dir() and second.is_dir()
    assert first.parent == tmp_path / "runs"
    assert session.runs() == [first, second]
    assert session.available()["results"] == []


@pytest.mark.parametrize(
    ("change", "key"),
    [
        (lambda s: setattr(s, "start", None), "start"),
        (lambda s: setattr(s, "plies", []), "plies"),
        (
            lambda s: setattr(s, "plies", [PLIES[0], {"type": "helical"}]),
            "plies[1].alpha",
        ),
        (lambda s: setattr(s, "plies", [{**PLIES[0], "alpha": 95}]), "plies[0].alpha"),
        (lambda s: setattr(s, "material", Material(mu=(0.2, -1))), "mu"),
        (lambda s: setattr(s, "mode", "spiral"), "mode"),
    ],
)
def test_an_input_error_names_its_key(tmp_path, change, key):
    session = _filled(tmp_path)
    change(session)
    with pytest.raises(InputError) as error:
        session.check()
    assert error.value.key == key
    assert error.value.row is None
    assert isinstance(error.value, ValueError)


def test_a_waypoint_error_names_its_row(tmp_path):
    session = _filled(tmp_path)
    session.mode = "waypoints"
    session.waypoints = [ROWS[0], WaypointRow(1.0, 2.0, 3.0, wraps=-1), ROWS[1]]
    with pytest.raises(InputError, match="row 3") as error:
        session.check()
    assert error.value.row == 1  # the table row, from 0


def test_a_hand_edited_waypoint_csv_error_names_its_row(tmp_path):
    (tmp_path / "waypoints.csv").write_text(
        "X,Y,Z,turnaround,wraps\n1,2,3,0,\n4,five,6,0,\n", encoding="utf-8"
    )
    with pytest.raises(InputError) as error:
        PlanSession(tmp_path)
    assert error.value.row == 1


@pytest.mark.parametrize(
    ("change", "key"),
    [
        (lambda s: setattr(s, "start", None), "start"),
        (lambda s: setattr(s, "plies", []), "plies"),
        (lambda s: setattr(s, "waypoints", ROWS[:1]), "waypoints"),
        (lambda s: setattr(s, "mandrel", Mandrel()), "mandrel"),
    ],
)
def test_the_plan_needs_error_names_the_missing_key(tmp_path, change, key):
    session = _filled(tmp_path)
    if key == "waypoints":
        session.mode = "waypoints"
    change(session)
    session.check = lambda: None  # past the planners' readers to `available`
    with pytest.raises(InputError, match="the plan needs") as error:
        session.plan()
    assert error.value.key == key


def test_waypoint_texts_become_rows_and_errors_name_the_row():
    texts = {"X": "1", "Y": "2.5", "Z": "-3", "turnaround": "true", "wraps": ""}
    assert waypoint_from_texts(texts, 0) == WaypointRow(1.0, 2.5, -3.0, True, 0)
    for bad in ({**texts, "Y": "two"}, {**texts, "Z": ""}, {**texts, "wraps": "1.5"}):
        with pytest.raises(InputError) as error:
            waypoint_from_texts(bad, 4)
        assert error.value.row == 4
        assert error.value.key is None


def test_move_waypoint_swaps_rows_within_the_table(tmp_path):
    session = _filled(tmp_path)
    assert session.move_waypoint(0, 1)
    assert session.waypoints == [ROWS[1], ROWS[0]]
    assert not session.move_waypoint(1, 1)
    assert not session.move_waypoint(-1, 1)
    assert session.waypoints == [ROWS[1], ROWS[0]]


def test_done_says_which_step_outputs_exist(tmp_path):
    session = _filled(tmp_path)
    assert session.done() == {
        "surface": True,
        "plan": False,
        "program": False,
        "recorded": False,
        "processed": False,
    }
    (tmp_path / "plan.npz").touch()
    (tmp_path / "winding.src").touch()
    run = session.new_run()
    assert not session.processed(run)
    (run / EXPORT_FOLDER).mkdir()
    assert session.processed(run)
    assert all(session.done().values())


def test_extra_machine_keys_are_kept_on_save_and_save_as(tmp_path):
    (tmp_path / "machine.json").write_text(
        json.dumps({"y_offset": 5.0, "home": [1, 2, 3]}), encoding="utf-8"
    )
    session = PlanSession(tmp_path)
    session.machine = Machine(y_offset=7.0)
    session.save()
    session.save_as(tmp_path / "copy")

    for folder in (tmp_path, tmp_path / "copy"):
        data = json.loads((folder / "machine.json").read_text(encoding="utf-8"))
        assert data["home"] == [1, 2, 3]
        assert data["y_offset"] == 7.0


def test_surface_is_rebuilt_when_the_mandrel_inputs_change(tmp_path):
    session = _filled(tmp_path)
    first = session.surface()
    assert session.surface() is first

    session.mandrel = Mandrel(session.mandrel.file, *AXIS, None, None, 10.0)
    assert session.surface().settings["r_nonwind"] is None
    _cylinder(session.mandrel.file, r=60.0)  # the file changed on disk
    radius = np.hypot(*session.surface().vertices[:, [0, 2]].T)
    np.testing.assert_allclose(radius.max(), 60.0, rtol=1e-6)


# Plan, cancel and program (ticket 2) ------------------------------------------------


def _on(phi, y, r=50.0):
    """The point at body angle phi (deg, CCW about +Y from +X) and y on the cylinder."""
    a = np.radians(phi)
    return r * np.cos(a), y, -r * np.sin(a)


def _ready(folder, mode):
    """A session with a tiny plan's inputs on the long cylinder, not saved."""
    folder.mkdir(parents=True, exist_ok=True)
    session = PlanSession(folder)
    stl = _cylinder(folder / "cylinder.stl", length=150.0, n=48)
    session.mandrel = Mandrel(stl, *AXIS, None, None, 5.0)
    session.material = Material(mu=(1.0, 1.0))
    session.mode = mode
    session.start = [50.0, 75.0, 0.0]
    session.plies = [{**PLIES[0], "circuits": 2}]
    session.waypoints = [WaypointRow(*_on(30, 20)), WaypointRow(*_on(-60, 120))]
    return session


def _planned(folder, mode):
    session = _ready(folder, mode)
    calls = []
    plan = session.plan(progress=lambda *call: calls.append(call))
    return session, plan, calls


@pytest.fixture(scope="module")
def plies_planned(tmp_path_factory):
    return _planned(tmp_path_factory.mktemp("plies"), "plies")


@pytest.fixture(scope="module")
def waypoints_planned(tmp_path_factory):
    return _planned(tmp_path_factory.mktemp("waypoints"), "waypoints")


def test_a_helical_ply_of_two_circuits_is_planned_with_progress(plies_planned):
    session, plan, calls = plies_planned

    assert isinstance(plan, Plan)
    assert plan.failure is None
    assert plan.circuit_ply.tolist() == [0, 0]
    assert [c[:2] for c in calls] == [(1, 2), (2, 2)]
    assert "ply 1 of 1" in calls[-1][2]
    assert (session.folder / "plan.npz").is_file()
    assert read_winding(session.folder)["plies"][0].circuits == 2  # inputs saved
    assert session.available()["machine_path"] == []


def test_two_waypoints_are_planned_with_progress(waypoints_planned):
    session, path, calls = waypoints_planned

    assert path.failure is None
    assert len(path.waypoints.points) == 2
    assert [c[:2] for c in calls] == [(1, 2), (2, 2)]
    assert (session.folder / "plan.npz").is_file()


@pytest.mark.parametrize("mode", ["plies", "waypoints"])
def test_a_cancelled_plan_writes_nothing(tmp_path, mode):
    session = _ready(tmp_path, mode)
    before = sorted(p.name for p in tmp_path.iterdir())
    calls = []

    with pytest.raises(Cancelled):
        session.plan(progress=lambda *call: calls.append(call), cancel=lambda: True)

    assert len(calls) == 1  # stopped at the first check
    after = sorted(p.name for p in tmp_path.iterdir() if p.name != "surface.npz")
    assert after == before
    assert session.available()["machine_path"] == ["plan"]


@pytest.mark.parametrize("planned", ["plies_planned", "waypoints_planned"])
def test_the_program_is_written_from_the_saved_plan(planned, request):
    session, plan, _ = request.getfixturevalue(planned)
    reopened = PlanSession(session.folder)  # the plan read back from plan.npz

    file = reopened.write_program()

    assert file == session.folder / "winding.src"
    assert len(read_program(file)) >= len(reopened.machine_path().lines) > 0

    def points(p):
        return p.path.points if isinstance(p, Plan) else p.points

    np.testing.assert_allclose(points(reopened.load_plan()), points(plan))


# E1 at touch-down (P9 ticket 3) -----------------------------------------------------


def test_the_e1_at_touch_down_is_written_with_the_program(tmp_path):
    session, plan, _ = _planned(tmp_path, "plies")
    assert not (tmp_path / "touchdown_e1.npz").exists()
    assert "write the program first" in session.available()["record"][0]

    file = session.write_program()

    assert (tmp_path / "touchdown_e1.npz").is_file()
    assert session.available()["record"] == []
    touchdown = PlanSession(tmp_path).touchdown_e1()  # read back
    e1, mp = touchdown["e1"], session.machine_path()
    assert e1.shape == (len(plan.path.points),)  # one per plan sample
    assert touchdown["e1_sign"] == mp.machine.e1_sign
    assert touchdown["start_body_angle"] == pytest.approx(mp.start_body_angle)
    # A helical ply winds E1 down (e1_sign -1): monotonic but for sub-degree steps
    # back on the faceted cylinder (the machine path's e1_increase lines).
    assert e1[-1] < -360.0
    assert np.all(e1 - np.minimum.accumulate(e1) < 1.0)
    np.testing.assert_allclose(e1[mp.lines], mp.e1)
    program_e1 = read_program(file).positions[:, 6]
    nearest = np.abs(program_e1[None, :] - mp.e1[:, None]).min(axis=1)
    assert nearest.max() < 1e-3  # the program's E1 at its lines' samples

    run = session.new_run()  # a run of the plan: processed from its copies
    session.plan_source().copy_into(run)
    for name in ("plan.npz", "touchdown_e1.npz"):
        assert (run / name).read_bytes() == (tmp_path / name).read_bytes()
    samples = read_plan_samples(
        Run(
            "r",
            "",
            None,
            6.35,
            (0, 0, 0, 0),
            {},
            1.0,
            plan="plan.npz",
            e1_file="touchdown_e1.npz",
            folder=run,
        )
    )
    np.testing.assert_array_equal(samples.e1, e1)
    np.testing.assert_array_equal(samples.circuit, plan.circuit)

    session.plies = [{**PLIES[0], "circuits": 1}]
    session.plan()  # a new plan.npz: the E1 angles are stale

    assert session.touchdown_e1() is None
    assert "write the program first" in session.available()["record"][0]
    assert session.plan_source() is None  # no stale plan in a new run


def test_the_e1_file_is_current_only_with_its_program(tmp_path, monkeypatch):
    from digital_thread.planning import session as session_module

    session, _, _ = _planned(tmp_path, "plies")
    program = session.write_program()
    first = (tmp_path / "touchdown_e1.npz").read_bytes()

    session.machine = replace(session.machine, hang_up=(-160.0, 400.0, 0.0, 0.0))
    session.write_program()  # another program of the same plan: a fresh E1 file

    assert (tmp_path / "touchdown_e1.npz").read_bytes() != first
    assert (
        session.touchdown_e1()["program_sha256"]
        == hashlib.sha256(program.read_bytes()).hexdigest()
    )
    program.write_text(program.read_text() + "\n;edited\n")  # by hand: stale
    assert session.touchdown_e1() is None

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(session_module, "_save_touchdown", fail)
    with pytest.raises(OSError):
        session.write_program()  # the program written, its E1 file not

    assert program.is_file()
    assert not (tmp_path / "touchdown_e1.npz").exists()
    assert session.touchdown_e1() is None


def test_record_needs_a_plan_first(tmp_path):
    assert _filled(tmp_path).available()["record"] == ["plan"]


# Cell frame (P9 ticket 1) -----------------------------------------------------------


def test_the_surface_lies_in_the_cell_frame_at_the_y_distance(tmp_path):
    session = _filled(tmp_path)
    at_zero = session.surface()
    session.mandrel = Mandrel(
        session.mandrel.file, *AXIS, 20.0, (5.0, 55.0), 10.0, y_distance=40.0
    )

    shifted = session.surface()

    np.testing.assert_allclose(shifted.axis_point, [0.0, 40.0, 0.0])
    np.testing.assert_allclose(shifted.axis_dir, [0.0, 1.0, 0.0])
    np.testing.assert_allclose(shifted.vertices, at_zero.vertices + [0, 40.0, 0])
    np.testing.assert_allclose(shifted.vertex_normals, at_zero.vertex_normals)


def test_a_reversed_axis_is_placed_on_cell_y_with_body_angle_zero_on_x(tmp_path):
    session = _filled(tmp_path)
    point, direction = (0.0, 60.0, 0.0), (0.0, -1.0, 0.0)  # the far end, inwards
    session.mandrel = Mandrel(
        session.mandrel.file, point, direction, None, None, 10.0, 7.0
    )

    s = session.surface()

    np.testing.assert_allclose(s.axis_point, [0.0, 7.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(s.axis_dir, [0.0, 1.0, 0.0], atol=1e-12)
    # STEP -Y onto cell +Y, body angle 0 (STEP +X) onto cell +X, so body angle 90
    # (STEP -Y x X = +Z) onto cell Y x X = -Z: a half turn about X.
    rel = (
        surface_module.build_surface(
            session.mandrel.file, (point, direction), None, mesh_size=10.0
        ).vertices
        - point
    )
    expected = np.column_stack([rel[:, 0], 7.0 - rel[:, 1], -rel[:, 2]])
    np.testing.assert_allclose(s.vertices, expected, atol=1e-9)


def test_an_old_project_opens_with_the_machine_y_offset_as_y_distance(tmp_path):
    mandrel = {"file": "cylinder.stl", "axis_point": [0, 0, 0], "axis_dir": [0, 1, 0]}
    (tmp_path / "project.json").write_text(
        json.dumps({"mode": "plies", "mandrel": mandrel}), encoding="utf-8"
    )
    assert PlanSession(tmp_path).mandrel.y_distance == 0.0

    (tmp_path / "machine.json").write_text(
        json.dumps({"y_offset": 12.0}), encoding="utf-8"
    )
    session = PlanSession(tmp_path)
    assert session.mandrel.y_distance == 12.0
    assert "y_offset" not in session.machine_texts()  # an Import input now

    session.save()
    project = json.loads((tmp_path / "project.json").read_text(encoding="utf-8"))
    assert project["mandrel"]["y_distance"] == 12.0


def test_a_y_distance_shifts_the_plan_and_the_program_tcp_along_y(
    plies_planned, tmp_path
):
    d = 40.0
    base, plan, _ = plies_planned
    session = _ready(tmp_path / "shifted", "plies")
    m = session.mandrel
    session.mandrel = Mandrel(m.file, *AXIS, None, None, m.mesh_size, y_distance=d)
    session.start = [50.0, 75.0 + d, 0.0]

    shifted = session.plan()

    shift = np.array([0.0, d, 0.0])
    np.testing.assert_allclose(shifted.path.points, plan.path.points + shift, atol=1e-6)
    a, b = base.machine_path(), session.machine_path()
    assert len(a.lines) == len(b.lines)
    np.testing.assert_allclose(b.tcp, a.tcp + shift, atol=1e-6)
    for name in ("e1", "e2", "yaw"):
        np.testing.assert_allclose(getattr(b, name), getattr(a, name), atol=1e-6)


def test_a_calibration_from_the_project_is_the_step_mesh_in_the_cell_frame(
    tmp_path,
):
    from digital_thread import calibration

    step = Path(__file__).parents[1] / "demoData" / "WindingDummieY.step"
    from_step = calibration.Session()
    from_step.load_mandrel(step, *AXIS)
    session = PlanSession(tmp_path)
    session.mandrel = Mandrel(step, *AXIS)
    at_zero = calibration.Session()
    at_zero.load_mandrel(*session.calibration_mandrel())
    session.mandrel = Mandrel(step, *AXIS, y_distance=40.0)
    shifted = calibration.Session()
    shifted.load_mandrel(*session.calibration_mandrel())

    assert len(at_zero.mesh[1]) == len(from_step.mesh[1])
    for a, b in zip(at_zero.mesh, from_step.mesh, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-9)
    np.testing.assert_allclose(shifted.mesh[0], at_zero.mesh[0] + [0, 40.0, 0])
    np.testing.assert_array_equal(shifted.mesh[1], at_zero.mesh[1])
    np.testing.assert_allclose(shifted.mesh[2], at_zero.mesh[2])
    np.testing.assert_allclose(shifted.axis_point, at_zero.axis_point + [0, 40.0, 0])
    np.testing.assert_allclose(shifted.axis_dir, at_zero.axis_dir)
