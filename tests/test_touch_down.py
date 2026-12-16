import numpy as np
import pytest

from digital_thread import touch_down

AXIS_POINT = np.zeros(3)
AXIS_DIR = np.array([0.0, 0.0, 1.0])


def on_circle(body_angles_deg):
    """Path points at the given body angles about +Z, advancing along Z."""
    a = np.radians(body_angles_deg)
    return np.column_stack([125 * np.cos(a), 125 * np.sin(a), np.arange(len(a)) * 10.0])


# The mandrel turns counter-clockwise about +Z, so later tow lies at smaller
# body angles. Hand-worked: with touch-down at 180 deg and the pin at 0 deg the
# first point (body angle 180) is laid at mandrel angle 0, the start of revolution 0.
PATH_DEG = [180, 90, 0, -90, -180, -270]


def test_revolution_counts_one_per_full_turn_from_the_first_point():
    k = touch_down.revolution_index(
        on_circle(PATH_DEG), AXIS_POINT, AXIS_DIR, touch_down_deg=180, pin_phase_deg=0
    )
    assert k.tolist() == [0, 0, 0, 0, 1, 1]


def test_pin_phase_moves_the_revolution_boundary():
    # Pin at 90 deg: the first point is laid 270 deg after the last pulse.
    k = touch_down.revolution_index(
        on_circle(PATH_DEG), AXIS_POINT, AXIS_DIR, touch_down_deg=180, pin_phase_deg=90
    )
    assert k.tolist() == [0, 1, 1, 1, 1, 2]


def test_touch_down_angle_moves_the_revolution_boundary():
    # Touch-down at 270 deg: the first point is laid at mandrel angle 90.
    k = touch_down.revolution_index(
        on_circle(PATH_DEG), AXIS_POINT, AXIS_DIR, touch_down_deg=270, pin_phase_deg=0
    )
    assert k.tolist() == [0, 0, 0, 1, 1, 1]


def test_mandrel_angle_when_laid():
    theta = touch_down.mandrel_angle(
        on_circle(PATH_DEG), AXIS_POINT, AXIS_DIR, touch_down_deg=180, pin_phase_deg=0
    )
    assert theta == pytest.approx([0, 90, 180, 270, 360, 450])


# Revolutions from E1 (P9 ticket 4): the mandrel's rotation since the program start.


@pytest.mark.parametrize("sign", [1, -1])  # E1 counts either way (the machine's sign)
@pytest.mark.parametrize(("touch_down_deg", "pin_phase_deg"), [(180, 0), (37, 12)])
def test_e1_count_equals_the_model_on_a_helix(sign, touch_down_deg, pin_phase_deg):
    phi = np.linspace(170.0, -1500.0, 400)  # a helix, later tow at smaller phi
    points = on_circle(phi)
    e1 = 25.0 + sign * (phi[0] - phi)  # constant touch-down: E1 follows phi

    k = touch_down.revolution_from_e1(e1, phi[0], touch_down_deg, pin_phase_deg)

    expected = touch_down.revolution_index(
        points, AXIS_POINT, AXIS_DIR, touch_down_deg, pin_phase_deg
    )
    np.testing.assert_array_equal(k, expected)
    assert k[-1] >= 4


def test_e1_steps_back_never_count_a_revolution_twice():
    # Touch-down at 180, pin at 0, first body angle 180: theta = rotation.
    e1 = [0.0, 359.8, 360.3, 359.6, 360.4, 700.0, 719.5, 720.2]
    k = touch_down.revolution_from_e1(e1, 180.0, 180.0, 0.0)
    assert k.tolist() == [0, 0, 1, 1, 1, 1, 1, 2]


def test_e1_counts_the_turns_where_the_touch_down_angle_varies():
    # A turnaround: the body angle reverses (180, 90, 0, 45, 90) while the mandrel
    # keeps turning; the constant-angle model stays in revolution 0.
    phi = [180.0, 90.0, 0.0, 45.0, 90.0, -45.0, -180.0]
    e1 = [0.0, 90.0, 180.0, 270.0, 360.0, 495.0, 630.0]
    k = touch_down.revolution_from_e1(e1, phi[0], 180.0, 0.0)
    assert k.tolist() == [0, 0, 0, 0, 1, 1, 1]
    model = touch_down.revolution_index(on_circle(phi), AXIS_POINT, AXIS_DIR, 180, 0)
    assert model.tolist() == [0, 0, 0, 0, 0, 0, 1]
