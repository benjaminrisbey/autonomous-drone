"""A blackbox file's sticks in the simulator. The file is of a flight of the simulator itself, so
what comes back has to agree with it."""

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from air65.physics import quat
from air65.physics.sim import Sim
from air65.records import blackbox
from air65.trials import blackbox_run
from betaflight_writer import FIELDS, NAMES, OVER, headers, packed
from blackbox_flight import floor_to_floor

HZ = 500
TUNE = {"rollPID": "45,80,30", "pitchPID": "47,84,34", "yawPID": "45,80,0"}
TUNE |= {
    "ff_weight": "120,125,120",
    "d_max": "40,46,0",
    "Firmware revision": "Betaflight 4.6.0 (x)",
}


def flown(
    folder: Path, late: int = 0, size: float = 1.0
) -> tuple[blackbox.Blackbox, list[list[float]]]:
    """A flight that turns every way, as a file. The gyro may be written some rows late."""
    path = folder / "LOG00001.BFL"
    path.write_bytes(headers(**TUNE))
    drone = blackbox_run.tuned_as(blackbox.read(path)[0])
    sim = Sim(drone, 1, stick_hz=HZ, substeps=2)
    control = sim.controller
    control.center = control.max_rate = torch.full_like(control.center, 2000.0)
    control.k_stick = 1.0
    sim.reset(position=torch.tensor([[0.0, 0.0, -5.0]]))
    rows, true, gyros = [], [], []
    for i in range(3 * HZ):
        t = i / HZ
        asked = tuple(size * a * math.sin(f * t) for a, f in ((250, 7), (180, 5), (120, 3)))
        throttle = 0.6 + 0.1 * math.sin(4 * t)
        sim.step(torch.tensor([[*(a / 2000 for a in asked), throttle]]))
        _, x, y, z = (sim.attitude[0] * (1 if sim.attitude[0, 0] >= 0 else -1)).tolist()
        roll, pitch, yaw = torch.rad2deg(sim.rate[0]).tolist()
        gyros.append((roll, -pitch, -yaw))
        values = dict.fromkeys(NAMES, 0.0) | {"loopIteration": i, "time": 1e6 * (1 + t)}
        values |= {"vbatLatest": 100 * sim.voltage.item(), "setpoint[3]": 1000 * throttle}
        values |= {f"motor[{k}]": 48 + 1999 * m for k, m in enumerate(sim.commands[0].tolist())}
        # Stick forward is nose down, which is + for Betaflight. Yaw to the right is -.
        for k, sign in enumerate((1, 1, -1)):
            values[f"setpoint[{k}]"] = sign * asked[k]
            values[f"gyroADC[{k}]"] = gyros[max(0, i - late)][k]
            values[f"imuQuaternion[{k}]"] = 0x7FFF * (x, -y, -z)[k]
        rows.append([round(values[name]) for name, *_ in FIELDS])
        true.append((sim.position[0] - torch.tensor([0.0, 0.0, -5.0])).tolist())
    path.write_bytes(headers(**TUNE) + b"".join(packed(np.array(rows))) + OVER)
    return blackbox.read(path)[0], true


def test_the_simulator_agrees_with_itself(tmp_path):
    log, _ = flown(tmp_path)
    told = blackbox_run.told(log)
    for axis in told["apart"]:
        assert axis["dps"] < 5  # of up to 250
        assert abs(axis["later_ms"]) <= 2
    rows = told["rows"]
    assert np.abs(np.array(rows["motors"]) - rows["sim_motors"])[50:].mean() < 0.03


@pytest.mark.parametrize(("heavier", "off_m"), [(1.0, 0.2), (1.05, 0.2), (1.15, 0.2)])
def test_the_path_leads_from_the_floor_back_to_it(tmp_path, heavier, off_m):
    file = tmp_path / "one.bbl"
    really = floor_to_floor(file, 5.0, heavier, noise_dps=5.0)[::5]
    (log,) = blackbox.read(file)
    times = np.arange(int(log.times[-1] / blackbox_run.DT) + 1) * blackbox_run.DT
    place, speed, weight = blackbox_run.path(log, blackbox_run.tuned_as(log), times)
    really = really[: len(place)]
    assert np.linalg.norm(really, axis=1).max() > 1.5  # it got around
    assert np.linalg.norm(place - really, axis=1).max() < off_m
    assert weight == pytest.approx(heavier, abs=0.03)
    assert place[-1, 2] == pytest.approx(0.0, abs=0.01)
    assert not speed[-1].any()


def test_the_path_of_a_file_that_ends_in_the_air(tmp_path):
    log, true = flown(tmp_path, size=0.2)
    times = np.arange(0, 2.9, 0.01)
    place, _, weight = blackbox_run.path(log, blackbox_run.tuned_as(log), times)
    really = np.array(true)[:: HZ // 100][: len(times)]
    assert really[-1, 2] < -3  # it climbed
    assert np.linalg.norm(place - really, axis=1).max() < 0.1 * np.linalg.norm(really[-1])
    assert weight is None


def test_a_drone_that_answers_late_is_told_so(tmp_path):
    log, _ = flown(tmp_path, late=5)
    assert [axis["later_ms"] for axis in blackbox_run.told(log)["apart"]] == pytest.approx(
        [10] * 3, abs=2
    )


def test_without_its_attitude_the_turning_gives_it(tmp_path):
    log, _ = flown(tmp_path)
    times = np.arange(0, 2.5, 0.01)
    told = torch.tensor(blackbox_run._turned(log, times))  # noqa: SLF001
    for i in range(3):
        del log.columns[f"imuQuaternion[{i}]"]
    assert log.attitude is None
    worked_out = torch.tensor(blackbox_run._turned(log, times))  # noqa: SLF001
    assert quat.degrees_between(told, worked_out).max() < 5


def test_the_tune_of_the_file_is_flown(tmp_path):
    path = tmp_path / "LOG00001.BFL"
    path.write_bytes(headers(**TUNE | {"rollPID": "90,80,30"}))
    control = blackbox_run.tuned_as(blackbox.read(path)[0]).controller
    assert control.kp[0] == pytest.approx(2 * control.kp[2])
    assert control.kd[0] == pytest.approx(35 * 0.000529e-3)  # between its least and its most
    assert blackbox_run.summary(blackbox.read(path)[0])["firmware"] == "Betaflight 4.6.0"


def test_the_simulated_drone_flies_beside_the_real_one(tmp_path):
    log, _ = flown(tmp_path)
    drone = blackbox_run.tuned_as(log)
    times = np.arange(int(log.times[-1] / blackbox_run.DT) + 1) * blackbox_run.DT
    place, moved, _ = blackbox_run.path(log, drone, times)
    beside_it, attitude = blackbox_run.beside(log, drone, place, moved)
    assert beside_it.shape == place.shape
    assert np.abs(beside_it - place).max() < 0.25
    assert np.linalg.norm(attitude, axis=1) == pytest.approx(1.0)
    assert np.linalg.norm(np.diff(beside_it, axis=0), axis=1).max() < 0.2  # it never jumps
    assert (beside_it[:, 2] <= 1e-6).all()  # nor goes into the ground
