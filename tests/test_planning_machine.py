"""Machine path (notebook 02, P7): a P3 path as program lines of the KUKA cell.

Tests go from a mandrel file through `build_surface` and `march` to `machine_path`
(main seam) and `write_program` parsed back by `read_program` (second seam), and
compare what the cell receives (TCP, E1, E2, A, flags, the program) with exact
answers on the P0 cylinder (r 50 about +Y, 1 mm mesh). Defaults: eye side -X,
roller diameter 50, tow under the roller, contact offset 50, TCP height 0.
"""

from pathlib import Path

import numpy as np
import open3d as o3d
import planning_reference as ref
import pytest
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from digital_thread.planning import build_surface, march
from digital_thread.planning.cell import MAX_YAW, Machine, machine_path
from digital_thread.planning.kuka import read_program, write_program

R, RADIUS, OFFSET = 50.0, 25.0, 50.0  # mm: cylinder, roller, contact offset
DELTA = np.arccos((R + RADIUS) / (R + OFFSET))  # touch-down point round from the TCP


def _cylinder():
    return ref.surface("cylinder")


def _helix(alpha, heading=1, length=300.0):
    """A geodesic on the cylinder; its TCP stays on the cylinder (y 0 to 400)."""
    y = 30.0 if heading == 1 else 370.0
    if alpha < 30:  # the long free fibre runs far ahead
        y, length = (10.0, 200.0) if heading == 1 else (390.0, 200.0)
    return march(_cylinder(), [R, y, 0.0], alpha, heading, length)


# Main seam: exact answers on the cylinder -------------------------------------


@pytest.mark.parametrize("heading", [1, -1])
@pytest.mark.parametrize("alpha", [20, 45, 80, 90])
def test_cylinder_exact_answers(alpha, heading):
    path = _helix(alpha, heading)
    mp = machine_path(path, _cylinder())
    a = np.radians(np.abs(path.alpha))  # the path's own, within 0.1 deg (P3)
    x, _, z = mp.sample_tcp.T
    # The TCP a contact offset from the surface, in the plane of the axis, at -X.
    np.testing.assert_allclose(x, -(R + OFFSET), atol=0.05)
    np.testing.assert_allclose(z, 0.0, atol=1e-9)
    # The free fibre: from the touch-down point to the TCP's circle, tangentially.
    s = np.sqrt((R + OFFSET) ** 2 - (R + RADIUS) ** 2) / np.sin(a)
    np.testing.assert_allclose(mp.free_fibre_length, s, rtol=0.01)
    # A = 0; E2 turns the roller axis perpendicular to the free fibre:
    # tan E2 = heading cot(alpha) / cos(delta), near -(90 - alpha) towards -Y.
    assert np.abs(mp.yaw).max() < 1e-9  # rounding
    e2 = np.degrees(np.arctan(heading / np.tan(a) / np.cos(DELTA)))
    np.testing.assert_allclose(mp.e2, e2[mp.lines], atol=0.1)
    # E1 at the rate of the helix, only decreasing.
    assert mp.e1[0] == 0.0 and (np.diff(mp.sample_e1) <= 0).all()
    rate = -np.degrees(np.sin(np.radians(alpha)) / R)  # deg per mm of path
    slope = np.polyfit(path.arc_length, mp.sample_e1, 1)[0]
    assert slope == pytest.approx(rate, rel=0.001)
    # The roller never comes closer than the contact offset less 10 mm.
    assert not mp.collision.any() and not mp.yaw_limit.any()
    assert not mp.capped.any()  # the free fibre at most 194 mm (20 deg)
    assert mp.roller_distance.min() > OFFSET - 10.0


def test_tcp_height_lifts_the_tcp_out_of_the_plane_of_the_axis():
    mp = machine_path(_helix(45), _cylinder(), Machine(tcp_height=20.0))
    x, _, z = mp.sample_tcp.T
    np.testing.assert_allclose(z, 20.0, atol=1e-9)
    np.testing.assert_allclose(x, -np.sqrt((R + OFFSET) ** 2 - 20.0**2), atol=0.05)


@pytest.mark.parametrize("heading", [1, -1])
def test_eye_side_plus_x_on_the_cylinder(heading):
    # The head at +X faces the axis at A = 0; E2 as at -X.
    path = _helix(45, heading)
    mp = machine_path(path, _cylinder(), Machine(eye_side=1))
    np.testing.assert_allclose(mp.sample_tcp[:, 0], R + OFFSET, atol=0.05)
    assert np.abs(mp.yaw).max() < 1e-9 and (np.diff(mp.sample_e1) <= 0).all()
    a = np.radians(np.abs(path.alpha[mp.lines]))
    e2 = np.degrees(np.arctan(heading / np.tan(a) / np.cos(DELTA)))
    np.testing.assert_allclose(mp.e2, e2, atol=0.1)


def test_eye_side_plus_x_mirrors_the_head():
    # The +X cell is the -X cell turned 180 deg about the winding axis (BASE 1's Y):
    # the TCP at (-x, y, -z), the yaw mirrored (A -> -A), E2 and E1 the same, the
    # roller axis turned with it. On the vessel's domes, where A is not 0.
    m = ref.load("vessel")
    path = march(ref.surface("vessel"), [m.r, 150.0, 0.0], 45, 1, 1000.0)
    minus = machine_path(path, ref.surface("vessel"))
    plus = machine_path(path, ref.surface("vessel"), Machine(eye_side=1))
    turn = np.array([-1.0, 1.0, -1.0])
    np.testing.assert_allclose(plus.sample_tcp, minus.sample_tcp * turn, atol=1e-9)
    assert (np.abs(minus.yaw) > 5).any()
    np.testing.assert_allclose(plus.yaw, -minus.yaw, atol=1e-9)
    np.testing.assert_allclose(plus.e2, minus.e2, atol=1e-9)
    np.testing.assert_array_equal(plus.e1, minus.e1)
    turned = minus.roller_axes(minus.yaw, minus.e2) * turn  # a line: either sign
    along = np.sum(plus.roller_axes(plus.yaw, plus.e2) * turned, axis=1)
    np.testing.assert_allclose(np.abs(along), 1.0, atol=1e-12)


# Free fibre cap ---------------------------------------------------------------------


@pytest.mark.parametrize("heading", [1, -1])
def test_free_fibre_capped_on_a_near_axial_helix(heading):
    # At 17 deg the free fibre for the contact offset would be 226 mm: capped at
    # 200 mm, the TCP moves along the free fibre towards the touch-down point,
    # TCP = p + R n + 200 t, at rho = sqrt((r + R)^2 + (200 sin alpha)^2) from the
    # axis, still in the plane of the axis at -X and facing it (A = 0); E2 as P7's
    # with the touch-down point delta' = acos((r + R) / rho) round from the TCP.
    cap = 200.0
    path = _helix(17, heading)
    a = np.radians(np.abs(path.alpha))
    assert (np.sqrt((R + OFFSET) ** 2 - (R + RADIUS) ** 2) / np.sin(a) > cap).all()
    mp = machine_path(path, _cylinder())
    assert mp.machine.max_free_fibre == cap and mp.capped.all()
    np.testing.assert_allclose(mp.free_fibre_length, cap)
    # The 200 mm lever carries the path's wiggle of 0.05 deg in alpha to the TCP.
    rho = np.sqrt((R + RADIUS) ** 2 + (cap * np.sin(a)) ** 2)
    x, _, z = mp.sample_tcp.T
    np.testing.assert_allclose(x, -rho, atol=0.25)
    np.testing.assert_allclose(z, 0.0, atol=1e-9)
    assert np.abs(mp.yaw).max() < 1e-9
    delta = np.arccos((R + RADIUS) / rho)
    e2 = np.degrees(np.arctan(heading / np.tan(a) / np.cos(delta)))
    np.testing.assert_allclose(mp.e2, e2[mp.lines], atol=0.1)
    rate = -np.degrees(np.sin(np.radians(17)) / R)
    assert (np.diff(mp.sample_e1) <= 0).all()
    assert np.polyfit(path.arc_length, mp.sample_e1, 1)[0] == pytest.approx(
        rate, rel=0.001
    )
    assert not mp.collision.any() and not mp.yaw_limit.any()
    assert f"free fibre capped at {cap:g} mm on {len(mp.lines)} lines" in mp.summary()


def test_free_fibre_cap_off_gives_the_contact_offset():
    path = _helix(17)
    mp = machine_path(path, _cylinder(), Machine(max_free_fibre=None))
    assert (mp.free_fibre_length > 210.0).all()
    # Until the TCP, 216 mm ahead, passes the cylinder's end (y 400).
    np.testing.assert_allclose(mp.sample_tcp[:80, 0], -(R + OFFSET), atol=0.05)
    assert not mp.capped.any() and "capped" not in mp.summary()


# Yaw -----------------------------------------------------------------------------


def _closest_on_mesh(vertices, faces, points, near=10.0):
    """Closest points (k, 3) on the mesh in float64, by brute force over the facets
    with a corner within `near` (mm) of the closest vertex: on each facet the
    projection onto its plane where it lies inside, else the nearest edge point."""
    tree = cKDTree(vertices)
    corner_of = csr_matrix(
        (np.ones(faces.size), (faces.ravel(), np.repeat(np.arange(len(faces)), 3)))
    )
    out = []
    for p in points:
        corners = tree.query_ball_point(vertices[tree.query(p)[1]], near)
        a, b, c = np.moveaxis(vertices[faces[corner_of[corners].indices]], 1, 0)
        n = np.cross(b - a, c - a)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        foot = p - np.sum((p - a) * n, axis=1)[:, None] * n
        inside = np.ones(len(a), dtype=bool)
        candidates = []
        for u, v in ((a, b), (b, c), (c, a)):
            d = v - u
            inside &= np.sum(np.cross(d, foot - u) * n, axis=1) >= 0
            t = np.clip(np.sum((p - u) * d, axis=1) / np.sum(d * d, axis=1), 0, 1)
            candidates.append(u + t[:, None] * d)
        candidates.append(foot[inside])
        q = np.concatenate(candidates)
        out.append(q[np.argmin(np.linalg.norm(q - p, axis=1))])
    return np.array(out)


def test_yaw_follows_the_dome_up_to_the_limit():
    # Over the vessel's domes the head axis follows the facing direction; the
    # profile turns beyond 20 deg there.
    m = ref.load("vessel")
    path = march(ref.surface("vessel"), [m.r, 150.0, 0.0], 45, 1, 1000.0)
    mp = machine_path(path, ref.surface("vessel"))
    assert np.abs(mp.yaw).max() == MAX_YAW and mp.yaw_limit.any()
    assert ((np.abs(mp.yaw) > 1.0) & (np.abs(mp.yaw) < MAX_YAW)).any()
    # The yaw is the angle of the facing direction (from the TCP's closest point on
    # the mesh to the TCP), projected onto the plane Z = 0 of BASE 1, from -X.
    s = ref.surface("vessel")
    facing = mp.tcp_step - _closest_on_mesh(s.vertices, s.faces, mp.tcp_step)
    turn = [
        mp.machine.transform(s.axis_point, s.axis_dir, e)[:3, :3] for e in mp.sample_e1
    ]
    n = np.einsum("kij,kj->ki", np.array(turn), facing)
    wanted = np.degrees(np.arctan2(-n[:, 1], -n[:, 0]))
    np.testing.assert_allclose(
        np.abs(mp.yaw), np.minimum(np.abs(wanted[mp.lines]), 20.0), atol=1e-4
    )
    # The excess: the largest over each move.
    excess = np.maximum(np.abs(wanted) - 20.0, 0.0)
    starts = np.r_[0, mp.lines[:-1] + 1]
    np.testing.assert_allclose(
        mp.yaw_excess, np.maximum.reduceat(excess, starts), atol=1e-4
    )
    assert "yaw limit on" in mp.summary()


# Lines within the chord tolerance ------------------------------------------------


@pytest.mark.parametrize("alpha", [14, 45, 90])
def test_cylinder_moves_stay_within_the_chord_tolerance(alpha):
    # The TCP relative to the mandrel (and so the estimated touch-down point).
    path = _helix(alpha)
    mp = machine_path(path, _cylinder())
    tcp, touch_down = mp.deviation()
    assert tcp.max() <= 3.0 and (touch_down <= tcp + 1e-9).all()
    assert len(mp.lines) < len(path.points) / 5
    assert mp.lines[0] == 0 and mp.lines[-1] == len(path.points) - 1


# Speed ---------------------------------------------------------------------------


def test_speed_flags_above_36_deg_per_s():
    path = _helix(90, length=300.0)
    fast = machine_path(path, _cylinder(), Machine(max_e1_speed=60.0))
    assert fast.speed_limit[1:].all() and not fast.speed_limit[0]
    np.testing.assert_allclose(
        fast.mandrel_speed[1:], 60.0
    )  # E1 sets the pace of a hoop
    slow = machine_path(path, _cylinder(), Machine(max_e1_speed=60.0), vel_extax=50)
    assert not slow.speed_limit.any()
    np.testing.assert_allclose(slow.mandrel_speed[1:], 30.0)
    # The TCP sets the pace where it travels further: 1 mm/s.
    crawl = machine_path(path, _cylinder(), Machine(max_e1_speed=60.0), vel_cp=0.001)
    travel = np.linalg.norm(np.diff(crawl.tcp, axis=0), axis=1)
    np.testing.assert_allclose(
        crawl.mandrel_speed[1:], np.minimum(60.0, np.abs(np.diff(crawl.e1)) / travel)
    )
    assert "speed limit (36 deg/s) on" in fast.summary()


def test_speed_is_not_checked_without_a_maximum():
    mp = machine_path(_helix(90), _cylinder())
    assert np.isnan(mp.mandrel_speed).all() and not mp.speed_limit.any()
    assert "speed not checked" in mp.summary()


# Collisions ----------------------------------------------------------------------


def _revolved(folder, profile, n=180):
    """STL of the open surface of revolution about +Y of a profile (radius, y)."""
    r, y = np.asarray(profile, dtype=float).T
    t = np.radians(np.arange(n) * 360.0 / n)
    v = np.stack(
        [
            r[:, None] * np.cos(t),
            np.broadcast_to(y[:, None], (len(r), n)),
            r[:, None] * np.sin(t),
        ],
        -1,
    ).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(len(r) - 1), np.arange(n), indexing="ij")
    a, b = i * n + j, i * n + (j + 1) % n
    faces = np.concatenate(
        [np.stack([a, a + n, b], -1), np.stack([b, a + n, b + n], -1)]
    ).reshape(-1, 3)
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(faces)
    )
    mesh.compute_triangle_normals()
    path = Path(folder) / "mandrel.stl"
    o3d.io.write_triangle_mesh(str(path), mesh)
    return build_surface(path, ([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]), None, mesh_size=2)


def test_roller_passing_a_flange_flags(tmp_path):
    # A hoop at y = 100 beside a flange of radius 110 at y = 150 to 160: the roller
    # (along Y, 40 mm long) comes within 30 mm of its face.
    s = _revolved(
        tmp_path, [(50, 0), (50, 150), (110, 150), (110, 160), (50, 160), (50, 300)]
    )
    path = march(s, [R, 100.0, 0.0], 90, 1, 300.0)
    mp = machine_path(path, s)
    assert mp.roller_close.all() and (mp.roller_distance < 40).all()
    assert not mp.fibre_hits.any() and mp.collision.all()
    assert "roller within 40 mm on" in mp.summary()


def test_free_fibre_over_a_concave_step_flags(tmp_path):
    # A helix ending 30 mm before a step from radius 50 to 60: the free fibre runs
    # into the step's face.
    s = _revolved(tmp_path, [(50, 0), (50, 200), (60, 200), (60, 300)])
    length = (200.0 - 30.0 - 50.0) / np.cos(np.radians(45))
    mp = machine_path(march(s, [R, 50.0, 0.0], 45, 1, length), s)
    assert mp.fibre_hits[-1] and not mp.fibre_hits[0]


def test_short_free_fibre_flags():
    # 26 mm of contact offset leave 12.3 mm of free fibre for a hoop, less than
    # the roller radius.
    mp = machine_path(_helix(90), _cylinder(), Machine(contact_offset=26.0))
    assert (mp.free_fibre_length < RADIUS).all()
    assert mp.short_fibre.all() and "free fibre short on" in mp.summary()


# Second seam: the program parsed back ------------------------------------------


def test_program_round_trip(tmp_path):
    mp = machine_path(_helix(45, length=300.0), _cylinder())
    file = write_program(mp, tmp_path, "P7_TEST")
    assert file == tmp_path / "P7_TEST.src"
    text = file.read_text(encoding="latin-1")
    program = read_program(file)
    # Step 0 is the hang-up LIN, step 1 the absolute LIN to the start.
    hang_up = Machine().hang_up
    np.testing.assert_allclose(program.positions[0, [0, 1, 2, 7]], hang_up)
    p, q = program.positions[1:-1], mp.positions()
    assert len(p) == len(q)
    # The last step: the retract, 200 mm away from the mandrel (-X) before the cut.
    np.testing.assert_allclose(
        program.positions[-1] - p[-1], [-200, 0, 0, 0, 0, 0, 0, 0]
    )
    np.testing.assert_allclose(p[:, :3], q[:, :3], atol=0.01)
    np.testing.assert_allclose(p[:, 3:], q[:, 3:], atol=0.001)
    assert "FOR" not in text.upper().replace("FORMAT", "")
    start = text.splitlines()[program.lines[1] - 1]
    assert start.startswith("LIN {") and "E1" not in start
    assert f"Start body angle {mp.start_body_angle:.3f} deg" in text
    assert text.count("LIN_REL") == len(q)
    kinds = [e.kind for e in program.events]
    assert kinds.count("HALT") == 2 and kinds[-1] == "HomePos"


# Banana2 (gmsh) ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def banana2(banana2_surface):
    s = banana2_surface
    return s, march(s, [0.0, 50.0, 20.0], 45, 1, 800.0)


def test_banana2_e1_only_decreases_and_repeats(banana2, tmp_path):
    s, path = banana2
    mp = machine_path(path, s)
    assert (np.diff(mp.sample_e1) <= 0).all() and not mp.e1_increase.any()
    texts = [
        write_program(machine_path(path, s), tmp_path / f"{k}.src", "B2").read_text()
        for k in range(2)
    ]
    assert texts[0] == texts[1]


def test_banana2_moves_stay_within_the_chord_tolerance(banana2):
    s, path = banana2
    mp = machine_path(path, s)
    tcp, touch_down = mp.deviation()
    assert tcp.max() <= 3.0 and (touch_down <= tcp + 1e-9).all()
    assert len(mp.lines) < len(path.points) / 5


# Banana2: several circuits with turnarounds (P4) as one program ---------------------


@pytest.fixture(scope="module")
def circuits(banana2_circuits):
    s, path, _ = banana2_circuits
    return s, path, machine_path(path, s)


def test_banana2_circuits_as_one_program(circuits, tmp_path):
    _, path, mp = circuits
    assert len(path.turnarounds) == 3
    # One program from the first sample to the last, turnarounds included.
    assert mp.lines[0] == 0 and mp.lines[-1] == len(path.points) - 1
    program = read_program(write_program(mp, tmp_path, "P4_CIRCUITS"))
    p, q = program.positions[1:-1], mp.positions()
    assert len(p) == len(q) > 100
    np.testing.assert_allclose(p[:, :3], q[:, :3], atol=0.01)
    np.testing.assert_allclose(p[:, 3:], q[:, 3:], atol=0.001)
    assert (np.diff(mp.e1) < 0).sum() > 0.8 * len(q)


@pytest.mark.xfail(
    strict=True,
    reason="P7 open problem: with the free fibre capped at 200 mm (P5 ticket 5) E1 "
    "still steps back on 23 lines (31 without the cap), by up to 1.4 deg between "
    "samples: over Banana2's rounded ends and at low angles on the concave side of "
    "the body the TCP, ahead of the touch-down point, turns back about the axis, "
    "though the touch-down point winds one way (test_planning_turnaround)",
)
def test_banana2_circuits_e1_only_decreases(circuits):
    _, _, mp = circuits
    assert not mp.e1_increase.any()
