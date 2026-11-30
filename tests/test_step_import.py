"""STEP import (slice 2): the mandrel mesh keeps only the outer surface."""

import threading
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gmsh", reason="gmsh runs on the processing station only")

from digital_thread.step_import import step_to_mesh

STEP = Path(__file__).parents[1] / "demoData" / "Banana 1.STEP"


def test_joint_between_banana_segments_is_dropped():
    # The banana is built from segments; the solid middle ones touch at y = 300.
    keep = lambda name, bbox: "Banana-part" in name
    vertices, faces, normals = step_to_mesh(STEP, keep)
    centres = vertices[faces].mean(axis=1)
    face_normals = normals[faces].mean(axis=1)
    joint = (np.abs(centres[:, 1] - 300) < 0.01) & (np.abs(face_normals[:, 1]) > 0.99)
    assert not joint.any()
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-6)
    assert centres[:, 2].min() < -195  # the bulge bottom (z = -200) is there


def test_step_import_works_in_a_worker_thread():
    # The processing station solves calibration jobs in a worker thread.
    result = {}

    def run():
        try:
            result["mesh"] = step_to_mesh(STEP, mesh_size=40.0)
        except Exception as error:  # noqa: BLE001 (reported by the assertion)
            result["error"] = error

    worker = threading.Thread(target=run)
    worker.start()
    worker.join()
    assert "error" not in result, result.get("error")
    assert len(result["mesh"][1]) > 0
