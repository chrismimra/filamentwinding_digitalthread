"""Ply mode (notebook 02, P5): a plan on Banana2 through the machine path to the program.

Banana2 (gmsh; axis +Y through the origin, non-wind radius 25 mm beyond the axial
range -97.5 to 697.5, 5 mm planning mesh; the session fixture), planned once: a
hoop ply over [300, 260] (tied on at the top of the body, y = 300), then a helical
ply at 43 deg with angle priority (landing free, 3 circuits by the override), which
turns around at both ends. The hoop comes first: the connector from a helical ply
on Banana2 runs about 600 mm along the axis before it reaches the hoop angle, so a
hoop after it could only lie on the bent ends (P5 Specs, Testing decisions).

Banana2's axis runs within 1 mm of the top of its body near y = 300, so the body
angle is not defined there: the touch-down body angle is checked where the path
lies more than 10 mm from the axis.
"""

import numpy as np
import pytest

from digital_thread.planning.cell import machine_path
from digital_thread.planning.kuka import read_program, write_program
from digital_thread.planning.plies import ROLES, plan_plies
from digital_thread.touch_down import body_angle

WINDING = {
    "start": [0.0, 300.0, 0.6],
    "plies": [
        {"type": "hoop", "range": [300.0, 261.0]},
        {
            "type": "helical",
            "alpha": 43.0,
            "priority": "angle",
            "landing": "free",
            "circuits": 3,
        },
    ],
}
NEAR_AXIS = 10.0  # mm: the body angle is not checked closer to the axis
BACK = 0.01  # deg: largest step back of the body angle allowed (carried starts)
ENDS = (-97.5, 697.5)  # mm: the non-wind range


@pytest.fixture(scope="module")
def plan(banana2_surface):
    return plan_plies(banana2_surface, WINDING)


@pytest.fixture(scope="module")
def moves(plan, banana2_surface):
    """The machine path of the plan, on the bare surface, each part checked on the
    surface it was marched on (P5 Specs, Program)."""
    return machine_path(
        plan.path, banana2_surface, check_surfaces=plan.marched_on(banana2_surface)
    )


def test_plan_lays_a_hoop_and_a_helical_ply_turning_at_both_ends(plan):
    assert plan.failure is None, plan.failure
    assert plan.circuits.tolist() == [7, 3]  # ceil(40 / 6.35) revolutions
    assert plan.circuit_ply.tolist() == [0] * 7 + [1] * 3
    y = plan.path.points[:, 1]
    hoop = plan.ply == 0
    assert y[hoop].min() >= 260.0 - 1e-6 and y[hoop].max() <= 300.0 + 1.0
    # The helical ply turns around (P4) at both ends, none short.
    turns = plan.path.turnarounds
    assert (plan.ply[turns[:, 0]] == 1).all()
    ends = y[turns.mean(axis=1).astype(int)]
    assert (ends < 0).any() and (ends > 600).any()
    assert (plan.path.shortfall == 0).all() and not plan.path.slips.any()
    connector = plan.role == ROLES.index("connector")
    assert connector.any() and (plan.ply[connector] == 1).all()
    assert plan.connector_sweep[1] < 180.0


def test_touch_down_body_angle_only_decreases(plan, banana2_surface):
    s, p = banana2_surface, plan.path.points
    phi = body_angle(p, s.axis_point, s.axis_dir)
    rho = np.linalg.norm(np.cross(p - s.axis_point, s.axis_dir), axis=1)
    away = (rho[1:] > NEAR_AXIS) & (rho[:-1] > NEAR_AXIS)
    step = np.diff(phi)[away]
    assert away.mean() > 0.98  # measured 98.5 %
    assert step.max() <= BACK
    assert (step <= 1e-6).mean() > 0.999


def test_two_runs_give_identical_plans_and_programs(
    plan, moves, banana2_surface, tmp_path
):
    again = plan_plies(banana2_surface, WINDING)
    for name in ("points", "alpha", "turnarounds"):
        np.testing.assert_array_equal(
            getattr(plan.path, name), getattr(again.path, name)
        )
    for name in ("ply", "circuit", "role", "thickness"):
        np.testing.assert_array_equal(getattr(plan, name), getattr(again, name))
    texts = [
        write_program(mp, tmp_path / f"{k}.src", "B2", plan=p).read_text("latin-1")
        for k, (mp, p) in enumerate(
            [
                (moves, plan),
                (
                    machine_path(
                        again.path,
                        banana2_surface,
                        check_surfaces=again.marched_on(banana2_surface),
                    ),
                    again,
                ),
            ]
        )
    ]
    assert texts[0] == texts[1]


def test_program_round_trip_with_one_fold_per_ply(plan, moves, tmp_path):
    file = write_program(moves, tmp_path, "P5_BANANA2", plan=plan)
    text = file.read_text(encoding="latin-1")
    program = read_program(file)
    p, q = program.positions[1:-1], moves.positions()
    assert len(p) == len(q) > 100
    np.testing.assert_allclose(p[:, :3], q[:, :3], atol=0.01)
    np.testing.assert_allclose(p[:, 3:], q[:, 3:], atol=0.001)
    # One fold per ply, named by type and angle, in order; each line in the fold
    # of the ply of the sample it reaches.
    names = [f"Ply 1 hoop {plan.alpha[0]:.1f}°", "Ply 2 helical ±43°"]
    assert [line for line in text.splitlines() if line.startswith(";FOLD Ply")] == [
        f";FOLD {name}" for name in names
    ]
    folds = program.folds[1:-1]
    expected = [names[k] for k in plan.ply[moves.lines]]
    assert folds == expected
    # One comment per circuit (the hoop's revolutions), the connector as the
    # second ply's circuit 0; one absolute LIN (the start) without E1.
    comments = [
        line
        for line in text.splitlines()
        if line.startswith((";Circuit", ";Connector"))
    ]
    assert comments == [f";Circuit {c} of 7" for c in range(1, 8)] + [
        ";Connector",
        *(f";Circuit {c} of 3" for c in range(1, 4)),
    ]
    absolute = [line for line in text.splitlines() if line.startswith("LIN {")]
    assert len(absolute) == 2 and "E1" not in absolute[1]  # hang-up, start
    assert text.count("START_TENSION") == 2 and text.count("SELECT_SPOOL,'b1111'") == 1


def test_free_fibre_is_checked_without_its_own_tow(plan, moves):
    # Checked on the surface built up by all tows, nearly every line cut into its
    # own build-up (643 of 645 measured); on the surface each part was marched on
    # only the real contacts remain (56 measured).
    assert moves.fibre_hits.mean() < 0.15


def test_plan_summary_splits_the_machine_flags_by_ply(plan, moves):
    rows = [r for r in plan.summary(moves).splitlines() if "machine path:" in r]
    counts = [int(r.split("machine path: ")[1].split(" lines")[0]) for r in rows]
    assert len(rows) == 2 and sum(counts) == len(moves.lines)
    collisions = [int(r.split("collisions on ")[1].split(",")[0]) for r in rows]
    assert sum(collisions) == moves.collision.sum()


def test_program_of_another_path_is_refused(plan, banana2_surface, tmp_path):
    from digital_thread.planning import march

    other = machine_path(
        march(banana2_surface, [0.0, 50.0, 20.0], 45, 1, 300.0), banana2_surface
    )
    with pytest.raises(ValueError, match="not of this plan"):
        write_program(other, tmp_path, "X", plan=plan)
