"""Waypoint mode (notebook 02, P6): a waypoint path on Banana2 through the program.

Banana2 (gmsh; axis +Y through the origin, non-wind radius 25 mm beyond the axial
range -97.5 to 697.5, 5 mm planning mesh; the session fixture), planned once from
four waypoints over the underside of the body (as the usage cell): the body angle
decreasing from the -X side to the +X side, a turnaround waypoint at y = 400 whose
turn runs towards +Y and back, and the last waypoint at y = 300.

Banana2's axis runs within 1 mm of the top of its body near y = 300, so the body
angle is not defined there: the touch-down body angle is checked where the path
lies more than 10 mm from the axis (as P5's Banana2 tests).
"""

import numpy as np
import pytest
import pyvista as pv

from digital_thread.planning import plan_waypoints
from digital_thread.planning.cell import machine_path
from digital_thread.planning.kuka import read_program, write_program
from digital_thread.planning.surface import _in_nonwind
from digital_thread.planning.viewer import Viewer
from digital_thread.planning.viewer_layers import (
    TURNAROUND_COLOUR,
    WAYPOINT_COLOUR,
    add_waypoints,
)
from digital_thread.touch_down import body_angle

# X, Y, Z (mm, on the 5 mm mesh) and turnaround: the usage cell's waypoints.
WAYPOINTS = [
    [-65.2, 102.5, -153.6, 0],
    [-17.8, 253.1, -199.7, 0],
    [35.2, 399.3, -192.9, 1],
    [98.1, 298.3, -155.0, 0],
]
NEAR_AXIS = 10.0  # mm: the body angle is not checked closer to the axis
HALF = 6.35 / 2  # mm: half the default tow width


def write_csv(folder):
    file = folder / "waypoints.csv"
    rows = ["X,Y,Z,turnaround"] + [",".join(f"{v:g}" for v in w) for w in WAYPOINTS]
    file.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return file


@pytest.fixture(scope="module")
def csv(tmp_path_factory):
    return write_csv(tmp_path_factory.mktemp("banana2_waypoints"))


@pytest.fixture(scope="module")
def path(banana2_surface, csv):
    return plan_waypoints(banana2_surface, csv)


@pytest.fixture(scope="module")
def moves(banana2_surface, path):
    return machine_path(path, banana2_surface)


def test_path_passes_every_waypoint_and_turns_at_the_turnaround_one(path):
    assert path.failure is None, path.failure
    w = path.waypoints
    given = np.array(WAYPOINTS)[:, :3]
    assert np.linalg.norm(path.points[w.samples] - w.points, axis=1).max() < 0.1
    assert np.linalg.norm(w.points - given, axis=1).max() < 0.1  # mesh vertices
    np.testing.assert_array_equal(w.turnaround, [False, False, True, False])
    assert len(path.turnarounds) == 1 and path.turnarounds[0, 0] == w.samples[2]
    assert w.samples[0] == 0 and w.samples[-1] == len(path.points) - 1


def test_path_keeps_clear_of_the_non_wind_area(banana2_surface, path):
    s, w = banana2_surface, path.waypoints
    assert not w.failed and w.clearance >= HALF
    inside = _in_nonwind(path.points, s.axis_point, s.axis_dir, s.settings)
    assert not inside.any()


def test_touch_down_body_angle_only_decreases(banana2_surface, path):
    s, p = banana2_surface, path.points
    phi = body_angle(p, s.axis_point, s.axis_dir)
    rho = np.linalg.norm(np.cross(p - s.axis_point, s.axis_dir), axis=1)
    away = (rho[1:] > NEAR_AXIS) & (rho[:-1] > NEAR_AXIS)
    assert away.mean() > 0.9
    assert (np.diff(phi)[away] < 0).all()


def test_two_runs_give_identical_paths_and_programs(
    banana2_surface, csv, path, moves, tmp_path
):
    again = plan_waypoints(banana2_surface, csv)
    for name in ("points", "alpha", "lam", "turnarounds"):
        np.testing.assert_array_equal(getattr(path, name), getattr(again, name))
    for name in ("samples", "auxiliary", "growth"):
        np.testing.assert_array_equal(
            getattr(path.waypoints, name), getattr(again.waypoints, name)
        )
    texts = [
        write_program(mp, tmp_path / f"{k}.src", "P6").read_text("latin-1")
        for k, mp in enumerate([moves, machine_path(again, banana2_surface)])
    ]
    assert texts[0] == texts[1]


def test_program_round_trip_as_one_fold(path, moves, tmp_path):
    assert moves.lines[0] == 0 and moves.lines[-1] == len(path.points) - 1
    program = read_program(write_program(moves, tmp_path, "P6_WAYPOINTS"))
    p, q = program.positions[1:-1], moves.positions()
    assert len(p) == len(q) > 20
    np.testing.assert_allclose(p[:, :3], q[:, :3], atol=0.01)
    np.testing.assert_allclose(p[:, 3:], q[:, 3:], atol=0.001)
    folds = set(program.folds[1:-1])
    assert len(folds) == 1 and None not in folds


def _centres(actor, n):
    """The centres (n, 3) of the n spheres an actor draws (glyphs of equal size)."""
    actor.mapper.Update()
    return actor.mapper.dataset.points.reshape(n, -1, 3).mean(axis=1)


def test_viewer_shows_the_waypoint_layers(banana2_surface, path):
    v = Viewer(banana2_surface, off_screen=True)
    add_waypoints(v, path)
    w = path.waypoints
    assert {"path", "path turnarounds", "path waypoints"} <= set(v.layers)
    plain, turn = v.layers["path waypoints"].actors
    np.testing.assert_allclose(_centres(plain, 3), w.points[~w.turnaround], atol=0.05)
    np.testing.assert_allclose(_centres(turn, 1), w.points[w.turnaround], atol=0.05)
    assert plain.prop.color == pv.Color(WAYPOINT_COLOUR)
    assert turn.prop.color == pv.Color(TURNAROUND_COLOUR)
    assert "path auxiliary waypoints" not in v.layers  # none on this path
    # The curve, coloured by |lambda|/mu, grows with the slider.
    ribbon = v.layers["path"].actors[0]
    v.step(10)
    ribbon.mapper.Update()
    assert ribbon.mapper.dataset.n_cells == 20
    assert "4 waypoints (1 turnaround)" in v.layers["path summary"].actors[0].GetText(3)
    assert v.screenshot().std() > 0
    v.plotter.close()
