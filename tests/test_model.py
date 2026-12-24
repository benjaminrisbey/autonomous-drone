"""The drone's 3D model, in full and as the windows draw it, against BETAFPV's published sizes."""

import json
import struct

import numpy as np
import pytest

from air65.paths import MODEL, SMALL_MODEL
from air65.physics.params import AIR65


def test_the_full_model_has_its_motors_where_the_simulator_does():
    data = MODEL.read_bytes()
    size = struct.unpack("<I", data[12:16])[0]
    nodes = json.loads(data[20 : 20 + size])["nodes"]
    props = np.array([n["translation"] for n in nodes if n["name"].startswith("Propeller")])
    assert len(props) == 4
    across = np.hypot(props[:, 0], props[:, 2])
    assert across == pytest.approx(np.full(4, AIR65.quad.arm_length_m), abs=1e-5)


def test_the_swarms_model_is_as_big_as_the_real_one():
    mesh = np.load(SMALL_MODEL)
    assert mesh.dtype == np.float32 and mesh.shape[1] == 9 and len(mesh) % 3 == 0
    corners, normals, paint = mesh[:, :3], mesh[:, 3:6], mesh[:, 6:]
    # 65 mm between opposite motors, and ducts of 34.9 mm with walls of half a millimetre
    wide = 0.065 / 2**0.5 + 0.0359
    assert np.ptp(corners[:, 1]) == pytest.approx(wide, abs=1e-3)
    assert np.linalg.norm(normals, axis=1) == pytest.approx(np.ones(len(mesh)), abs=1e-3)
    assert paint.min() >= 0 and paint.max() <= 1
    # Down is positive: the antenna is the highest, the camera is at the front.
    assert corners[:, 2].min() < -0.025 and corners[:, 2].max() < 0.01
