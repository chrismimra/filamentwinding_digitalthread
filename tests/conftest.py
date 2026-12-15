import os

# Tests run without a display; set before anything imports matplotlib.
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # Qt without a window
# Parallel workers (pytest-xdist, tools/ci.py): one thread each for the numeric
# libraries, so that the workers do not oversubscribe the cores.
if "PYTEST_XDIST_WORKER" in os.environ:
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")

from pathlib import Path

import numpy as np
import pytest

from digital_thread import dataset, geometry

SYNTHETIC = Path(__file__).parents[1] / "demoData" / "synthetic"


def _load_with_geometry(name):
    run = dataset.read_run(SYNTHETIC / name / "run")
    cal = dataset.read_calibration(run.calibration_folder)
    return run, cal, geometry.compute(cal)


@pytest.fixture(scope="session", autouse=True)
def savez_compressed():
    """NPZ files are saved uncompressed in the tests (compression took minutes).
    The value is the real `np.savez_compressed`."""
    real = np.savez_compressed
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(np, "savez_compressed", np.savez)
        yield real


@pytest.fixture
def gpio():
    """gpiozero mock pins in place of the Pi's GPIO: the GPIO27 mock pin."""
    from gpiozero import Device
    from gpiozero.pins.mock import MockFactory

    from digital_thread import pin

    old, Device.pin_factory = Device.pin_factory, MockFactory()
    yield Device.pin_factory.pin(pin.GPIO_PIN)
    Device.pin_factory.reset()
    Device.pin_factory = old


@pytest.fixture
def no_gpio(monkeypatch):
    """A computer without GPIO (as gpiozero reports it on Windows)."""
    from gpiozero import Device
    from gpiozero.exc import BadPinFactory

    def no_factory():
        raise BadPinFactory("Unable to load any default pin factory!")

    monkeypatch.setattr(Device, "pin_factory", None)
    monkeypatch.setattr(Device, "_default_pin_factory", staticmethod(no_factory))


@pytest.fixture(scope="session")
def cylinder_geometry():
    """Run, calibration and run geometry of the synthetic cylinder (computed once)."""
    return _load_with_geometry("cylinder")


@pytest.fixture(scope="session")
def banana_geometry():
    """Run, calibration and run geometry of the synthetic banana (computed once)."""
    return _load_with_geometry("banana")


@pytest.fixture(scope="session")
def processed_committed(tmp_path_factory, request):
    """Process a committed synthetic run once per session: name -> (out, export)."""
    from digital_thread import process

    cache = {}

    def get(name):
        if name not in cache:
            run, _, geo = request.getfixturevalue(f"{name}_geometry")
            out = tmp_path_factory.mktemp(f"processed_{name}")
            dataset.write_geometry(out, geo)
            cache[name] = out, process.process_run(run.folder, out)
        return cache[name]

    return get


# Banana2 (gmsh), the planning tests' real mandrel ---------------------------------

# Several circuits on Banana2 (P4): a geodesic from the usage cell's start point at
# 55 deg towards -y, 7000 mm: it reverses on its own at the rounded ends three
# times, then turns around at the +y end, the -y end and once more (3 turnarounds,
# about 3.5 circuits). At lower alpha the geodesic on the curved body passes
# alpha = 0 and winds back (the body angle increases); at higher alpha it reverses
# on its own at both ends.
BANANA2_CIRCUITS = ([0.0, 50.0, 20.0], 55.0, -1, 7000.0)


@pytest.fixture(scope="session")
def banana2_surface():
    """Banana2's winding surface (test_planning_surface_step), built once."""
    pytest.importorskip("gmsh", reason="gmsh runs on the processing station only")
    from test_planning_surface_step import banana2

    return banana2()


@pytest.fixture(scope="session")
def banana2_circuits(banana2_surface):
    """The Banana2 circuits path with turnarounds (P4), marched once: the surface,
    the path and the march's inputs (start, alpha, heading, length)."""
    from digital_thread.planning import march

    path = march(banana2_surface, *BANANA2_CIRCUITS, turnarounds=True)
    return banana2_surface, path, BANANA2_CIRCUITS


# The short open cylinder of the ply tests (P5) ------------------------------------

SHORT_CYLINDER = 50.0, 150.0  # mm: radius and length along +Y


@pytest.fixture(scope="session")
def short_cylinder(tmp_path_factory):
    """The surface of an open cylinder about +Y (r 50, y 0 to 150, 180 facets
    around, no non-wind area), from its STL at a 2 mm planning mesh, built once."""
    import open3d as o3d

    from digital_thread.planning import build_surface

    r, length, n = *SHORT_CYLINDER, 180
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
    path = tmp_path_factory.mktemp("short_cylinder") / "cylinder.stl"
    o3d.io.write_triangle_mesh(str(path), mesh)
    return build_surface(path, ([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]), None, mesh_size=2)
