"""Cell frame (notebook 02, P8a, P7): `machine.json` and the STEP -> BASE 1
placement on a simple case, the P0 cylinder's axis (+Y through the origin)."""

import json

import numpy as np
import pytest

from digital_thread.planning.cell import Machine

AXIS = (np.zeros(3), np.array([0.0, 1.0, 0.0]))
# STEP point at body angle 0 (STEP +X), 100 mm along the axis, radius 50.
POINT = np.array([50.0, 100.0, 0.0])


def _placed(machine, e1=0.0, point=POINT):
    m = machine.transform(*AXIS, e1)
    return m[:3, :3] @ point + m[:3, 3]


# The eye on the +X side: the STEP frame is BASE 1 at E1 = 0.
PLUS_X = Machine(eye_side=1)


def test_eye_on_plus_x_places_the_step_frame_on_base_1():
    np.testing.assert_allclose(_placed(PLUS_X), POINT, atol=1e-12)


def test_default_eye_side_faces_body_angle_0_to_minus_x():
    np.testing.assert_allclose(_placed(Machine()), [-50.0, 100.0, 0.0], atol=1e-12)


def test_e1_offset_faces_its_body_angle_to_the_eye():
    # Body angle 90 deg is Y x X = -Z of the STEP frame; at E1 = 0 it faces the eye.
    point = np.array([0.0, 100.0, -50.0])
    np.testing.assert_allclose(
        _placed(Machine(e1_offset=90), point=point), [-50.0, 100.0, 0.0], atol=1e-12
    )
    np.testing.assert_allclose(
        _placed(Machine(e1_offset=90, eye_side=1), point=point),
        [50.0, 100.0, 0.0],
        atol=1e-12,
    )


def test_e1_sign_turns_the_mandrel_the_chosen_way():
    # Counter-clockwise about +Y takes +X to -Z.
    ccw = [0.0, 100.0, -50.0]
    np.testing.assert_allclose(_placed(PLUS_X, e1=-90), ccw, atol=1e-12)
    plus = Machine(e1_sign=1, eye_side=1)
    np.testing.assert_allclose(_placed(plus, e1=90), ccw, atol=1e-12)
    np.testing.assert_allclose(_placed(plus, e1=-90), [0.0, 100.0, 50.0], atol=1e-12)
    # From the -X eye, counter-clockwise about +Y takes -X to +Z.
    np.testing.assert_allclose(
        _placed(Machine(), e1=-90), [0.0, 100.0, 50.0], atol=1e-12
    )
    with pytest.raises(ValueError, match="e1_sign"):
        Machine(e1_sign=0)
    with pytest.raises(ValueError, match="eye_side"):
        Machine(eye_side=0)


def test_axis_flip_and_y_offset():
    flipped = Machine(axis_flip=True, y_offset=200.0, eye_side=1)
    np.testing.assert_allclose(_placed(flipped), [50.0, 100.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(  # 100 mm along the axis is now -Y
        _placed(flipped, point=np.array([50.0, 150.0, 0.0])), [50.0, 50.0, 0.0]
    )
    # Counter-clockwise about -Y takes +X to +Z.
    np.testing.assert_allclose(_placed(flipped, e1=-90), [0.0, 100.0, 50.0], atol=1e-12)


def test_machine_json_round_trip_and_defaults(tmp_path):
    path = tmp_path / "plan" / "machine.json"
    default = Machine.load(path)  # missing file
    assert default == Machine(0.0, False, 0.0, -1, -1, 50.0, 40.0, "under")
    assert default.hang_up == (-150.0, 410.0, 0.0, 0.0)
    assert default.max_e1_speed is None
    assert (default.contact_offset, default.tcp_height, default.retract) == (50, 0, 200)
    assert default.max_free_fibre == 200.0
    machine = Machine(
        y_offset=12.5,
        axis_flip=True,
        e1_offset=-33.0,
        e1_sign=1,
        eye_side=1,
        roller_diameter=48.0,
        roller_length=36.5,
        roller_side="over",
        hang_up=(-120.0, 400.0, 5.0, 10.0),
        max_e1_speed=90.0,
        contact_offset=60.0,
        tcp_height=15.0,
        retract=150.0,
        max_free_fibre=None,
    )
    machine.save(path)
    assert Machine.load(path) == machine
    # Other content (P7's) is kept on writing; missing values take the defaults.
    path.write_text(json.dumps({"tool": 1, "e1_offset": 5.0}))
    assert Machine.load(path) == Machine(e1_offset=5.0)
    Machine(y_offset=1.0).save(path)
    assert json.loads(path.read_text())["tool"] == 1
