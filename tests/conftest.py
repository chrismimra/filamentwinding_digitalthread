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
