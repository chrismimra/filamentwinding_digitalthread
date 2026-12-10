"""KRL parser (notebook 02, P8a ticket 1): `parse_krl` on KRL texts built by the
test helper; the real example program is not used here."""

import numpy as np
import pytest
from krl_helper import (
    FOOTER_EVENTS,
    HEADER_EVENTS,
    PLY_EVENTS,
    ply,
    program,
    unrolled,
)

from digital_thread.planning.kuka import AXES, KRLError, parse_krl

# Rows (X, Y, Z, A, B, C, E1, E2); E1 of the first row is 0 (nothing turned yet).
HOOP = [
    [-150, 410, 0, 0, 0, 0, 0, 25.689],
    [-150.001, 420.859, 0, 0, 0, 0, -30.412, 23.011],
    [-150.0, 431.036, 0.5, -20, 0, 0, -61.197, 23.946],
]
# Starts where HOOP ends in E1 (the absolute LIN keeps E1).
HELICAL = [
    [-136, 1215, 0, 0, 0, 0, -61.197, -76],
    [-92.287, 1177.33, 0, 20, 0, 0, -108.262, -76],
    [-136, 1215, 0, 0, 0, 0, -155.327, -53.68],
]


def test_absolute_and_relative_moves_give_absolute_positions():
    prog = parse_krl(program(ply("Layer_0", HOOP)))
    np.testing.assert_allclose(prog.positions, unrolled(HOOP), atol=1e-9)
    assert AXES == ("X", "Y", "Z", "A", "B", "C", "E1", "E2")
    assert len(prog) == 3


def test_absolute_lin_keeps_e1():
    prog = parse_krl(program(ply("Layer_0", HOOP) + ply("Layer_1", HELICAL)))
    e1 = prog.axis("E1")
    # The absolute LIN of the second ply (step 3) does not reset E1.
    assert e1[3] == pytest.approx(HOOP[-1][6])
    np.testing.assert_allclose(prog.positions[3:], unrolled(HELICAL), atol=1e-9)


def test_absolute_lin_sets_e1_when_given_and_any_assignment_is_an_event():
    # P7's programs give E1 in absolute LINs and may set other system variables.
    prog = parse_krl("LIN_REL {E1 -45} C_DIS\n$OV_PRO=50\nLIN {X 1,E1 10} C_DIS")
    np.testing.assert_allclose(prog.positions[1], [1, 0, 0, 0, 0, 0, 10, 0])
    assert [(e.kind, e.text, e.line, e.step) for e in prog.events] == [
        ("assign", "$OV_PRO=50", 2, 0)
    ]


def test_lin_rel_with_some_fields_leaves_the_others():
    body = [
        "LIN {X 10,Y 20,Z 30,A 1,B 2,C 3,E2 4} C_DIS",
        "LIN_REL {E1 -45} C_DIS",
        "LIN_REL {X -200} C_DIS",
        "LIN_REL {Y 5.5,E2 -1}",
    ]
    prog = parse_krl(program(body))
    expected = [
        [10, 20, 30, 1, 2, 3, 0, 4],
        [10, 20, 30, 1, 2, 3, -45, 4],
        [-190, 20, 30, 1, 2, 3, -45, 4],
        [-190, 25.5, 30, 1, 2, 3, -45, 3],
    ]
    np.testing.assert_allclose(prog.positions, expected)


def test_all_axes_start_at_zero():
    prog = parse_krl(program(["LIN_REL {X 1,E1 2} C_DIS"]))
    np.testing.assert_allclose(prog.positions, [[1, 0, 0, 0, 0, 0, 2, 0]])


def test_for_loop_is_unrolled():
    prog = parse_krl(program(ply("Layer_0", HOOP) + ply("Layer_2", HELICAL, cycles=4)))
    assert len(prog) == 3 + 1 + 4 * 2
    np.testing.assert_allclose(prog.positions[3:], unrolled(HELICAL, 4), atol=1e-9)
    # Each cycle turns E1 by the same amount.
    assert prog.axis("E1")[-1] == pytest.approx(HELICAL[0][6] + 4 * (-94.13))


def test_empty_for_loop_gives_no_steps():
    body = ["LIN_REL {X 1} C_DIS", "FOR N_CYC=1 to 58", "   ", "ENDFOR"]
    prog = parse_krl(program(body))
    assert len(prog) == 1


def test_nested_for_loops():
    body = [
        "FOR I=1 TO 3",
        "  LIN_REL {E1 1} C_DIS",
        "  FOR J=2 to 3",
        "    LIN_REL {X 1} C_DIS",
        "  ENDFOR",
        "ENDFOR",
    ]
    prog = parse_krl(program(body))
    assert len(prog) == 3 * 3
    assert prog.positions[-1, AXES.index("X")] == 6
    assert prog.positions[-1, AXES.index("E1")] == 3


def test_each_step_carries_its_fold_name():
    body = ply("Layer_0_Circ", HOOP) + ply("Layer_2_Helical", HELICAL, cycles=2)
    body += ["LIN_REL {X -200} C_DIS"]
    prog = parse_krl(program(body))
    assert prog.folds == ["Layer_0_Circ"] * 3 + ["Layer_2_Helical"] * 5 + [None]


def test_innermost_fold_name_and_kuka_fold_suffix():
    body = [
        ";FOLD Ply 1",
        "  ;FOLD LIN P1 Vel=2 m/s;%{PE}%R 8.3",
        "  LIN_REL {X 1} C_DIS",
        "  ;ENDFOLD",
        "  LIN_REL {X 1} C_DIS",
        ";ENDFOLD",
    ]
    prog = parse_krl(program(body))
    assert prog.folds == ["LIN P1 Vel=2 m/s", "Ply 1"]


def test_events_at_their_step_without_motion():
    body = ply("Layer_0", HOOP)
    with_events = parse_krl(program(body))
    # The same moves without header, footer and ply events.
    moves_only = parse_krl(
        "\n".join(line for line in body if "LIN" in line or "FOLD" in line)
    )
    np.testing.assert_array_equal(with_events.positions, moves_only.positions)
    assert moves_only.events == []

    kinds = [e.kind for e in with_events.events]
    assert kinds == HEADER_EVENTS + PLY_EVENTS + FOOTER_EVENTS
    steps = [e.step for e in with_events.events]
    n_header = len(HEADER_EVENTS)
    # Before any motion: step -1 (the start, all axes 0).
    assert steps[:n_header] == [-1] * n_header
    # The tension ACTION precedes the ply's LIN; the speeds follow it (step 0).
    assert steps[n_header : n_header + 4] == [-1, 0, 0, 0]
    assert steps[-len(FOOTER_EVENTS) :] == [2] * len(FOOTER_EVENTS)


def test_event_text_and_line():
    text = program(["LIN_REL {X 1} C_DIS", "$VEL_EXTAX[1]=100"])
    prog = parse_krl(text)
    speed = next(e for e in prog.events if e.text.startswith("$VEL_EXTAX"))
    assert speed.kind == "assign"
    assert speed.text == "$VEL_EXTAX[1]=100"
    assert text.splitlines()[speed.line - 1] == "$VEL_EXTAX[1]=100"
    assert speed.step == 0
    halt = [e for e in prog.events if e.kind == "HALT"]
    assert [e.step for e in halt] == [-1, 0]
    notify = [e for e in prog.events if e.kind == "MsgNotify"]
    assert notify[-1].text == 'MsgNotify("Cut Fiber, Then push PLAY button")'


def test_step_source_lines():
    text = program(["LIN {X 1} C_DIS", "FOR N=1 to 2", "LIN_REL {X 1} C_DIS", "ENDFOR"])
    prog = parse_krl(text)
    lines = text.splitlines()
    assert lines[prog.lines[0] - 1] == "LIN {X 1} C_DIS"
    assert prog.lines[1] == prog.lines[2]
    assert lines[prog.lines[2] - 1] == "LIN_REL {X 1} C_DIS"


def test_windows_line_endings_and_trailing_comments():
    text = program(["LIN_REL {X 1} C_DIS ; first move", "HALT ;wait"])
    prog = parse_krl(text.replace("\n", "\r\n"))
    np.testing.assert_allclose(prog.positions, [[1, 0, 0, 0, 0, 0, 0, 0]])


@pytest.mark.parametrize(
    "statement",
    [
        "PTP {A1 0,A2 -90}",
        "LIN P1",
        "LIN_REL {X 1,Q 2} C_DIS",
        "FOR N=1 to K",
        "WAIT SEC 1",
        "N_CYC = 3",
    ],
)
def test_unknown_statement_raises_with_line_number(statement):
    text = program(["LIN_REL {X 1} C_DIS", statement])
    line = text.splitlines().index(statement) + 1
    with pytest.raises(KRLError, match=rf"line {line}\b"):
        parse_krl(text)


@pytest.mark.parametrize("body", [["FOR N=1 to 2", "LIN_REL {X 1}"], ["ENDFOR"]])
def test_unmatched_for_raises_with_line_number(body):
    text = program(body)
    line = text.splitlines().index(body[0]) + 1
    with pytest.raises(KRLError, match=rf"line {line}\b"):
        parse_krl(text)


# Sub-steps ----------------------------------------------------------------------


def test_substeps_respect_the_limits_and_hit_every_position():
    from digital_thread.planning.kuka import substeps

    p = np.array(
        [
            [-150, 410, 0, 0, 0, 0, 0, 25],
            [-150, 410, 0, 0, 0, 0, 0, 25],  # no move: one sub-step
            [-150, 430, 0, 0, 0, 0, -12, 20],  # 20 mm, 12 deg: travel decides
            [-150, 431, 0, 10, 0, 0, -372, 20],  # 360 deg: E1 decides
            [-120, 431, 40, 0, 0, 0, -372, -76],  # 50 mm, no E1
        ]
    )
    sub, step = substeps(p)
    d = np.diff(sub, axis=0)
    assert np.abs(d[:, AXES.index("E1")]).max() <= 5 + 1e-9
    assert np.linalg.norm(d[:, :3], axis=1).max() <= 5 + 1e-9
    assert len(sub) == 1 + 1 + 4 + 72 + 10
    ends = np.flatnonzero(np.r_[np.diff(step), 1])  # last sub-step of each step
    np.testing.assert_array_equal(step[ends], np.arange(len(p)))
    np.testing.assert_array_equal(sub[ends], p)  # exactly
    # Linear in all axes: each sub-step lies on its move, evenly spaced.
    move = np.diff(sub[ends[2] : ends[3] + 1], axis=0)
    np.testing.assert_allclose(move, np.tile((p[3] - p[2]) / 72, (72, 1)), atol=1e-9)
    assert substeps(np.zeros((0, 8)))[0].shape == (0, 8)
