"""A flight of the simulator from the floor and back to it, as a blackbox file."""

import dataclasses
import math
from pathlib import Path

import numpy as np
import torch

from air65.physics import quat
from air65.physics.sim import Sim
from air65.records import blackbox
from air65.trials import blackbox_run
from betaflight_writer import FIELDS, NAMES, OVER, headers, packed

HZ = 500
FULL_DPS = 2000.0
TUNE = {"rollPID": "45,80,30", "pitchPID": "47,84,34", "yawPID": "45,80,0"}
TUNE |= {
    "ff_weight": "120,125,120",
    "d_max": "40,46,0",
    "Firmware revision": "Betaflight 4.6.0 (0000000) TEST",
}
FLOOR = np.array([0.0, 0.0, -50.0])  # so high up, or touching the simulator's own would be a crash
STANDS_S = 0.5  # before it takes off, and after it has landed


def _goal(t: float, seconds: float) -> np.ndarray:
    """Eights over the floor, that grow from nothing and shrink again."""

    def grown(since: float, over: float) -> float:
        share = min(max(since / over, 0.0), 1.0)
        return share * share * (3 - 2 * share)

    height = min(grown(t, 1.5), grown(seconds - t, 1.5))
    size = min(grown(t - 1.0, 2.0), grown(seconds - 1.2 - t, 2.0))
    turn = 1.4 * t
    north, east = 2.0 * size * math.sin(turn), 1.0 * size * math.sin(2 * turn)
    sinks = 0.4 * max(t - seconds, 0.0)  # until it touches the floor
    return np.array([north, east, sinks - 1.1 * height - 0.3 * size * math.sin(1.3 * turn)])


def floor_to_floor(
    path: Path, seconds: float = 8.0, heavier: float = 1.0, noise_dps: float = 0.0
) -> np.ndarray:
    """Writes the file. Returns where the drone was (k, 3), every 1 / HZ s. It may be `heavier`
    than the simulator believes the drone to be, by this factor."""
    path.write_bytes(headers(**TUNE))
    drone = blackbox_run.tuned_as(blackbox.read(path)[0])
    quad = dataclasses.replace(drone.quad, mass_kg=heavier * drone.quad.mass_kg)
    sim = Sim(dataclasses.replace(drone, quad=quad), 1, stick_hz=HZ, substeps=2)
    control = sim.controller
    control.center = control.max_rate = torch.full_like(control.center, FULL_DPS)
    control.k_stick = 1.0
    sim.reset(position=torch.tensor(FLOOR[None], dtype=torch.float32))
    random, down = np.random.default_rng(0), np.array([0.0, 0.0, 1.0])
    rows, places = [], []
    still, landed_at = round(STANDS_S * HZ), None
    throttle = 0.0
    for i in range(round((seconds + 6) * HZ)):
        t = (i - still) / HZ
        place, moved = (v[0].double().numpy() for v in (sim.position, sim.velocity))
        place = place - FLOOR
        if t > 1.0 and landed_at is None and place[2] >= 0.0:
            landed_at = i
        standing = t < 0.0 or landed_at is not None
        asked = np.zeros(3)
        if standing:
            throttle = 0.0
        else:
            ahead, now = _goal(t + 0.02, seconds), _goal(t, seconds)
            before = _goal(t - 0.02, seconds)
            goes, bends = (ahead - before) / 0.04, (ahead - 2 * now + before) / 0.0004
            push = np.clip(bends, -15, 15) + 3.5 * (goes - moved) + 4.0 * (now - place)
            push = push - 9.81 * down
            push[2] = min(push[2], -3.0)
            body = quat.rotate_inverse(sim.attitude, torch.tensor(push[None], dtype=torch.float32))
            x, y, z = (body[0] / body.norm()).tolist()
            asked[0] = np.clip(math.degrees(9.0 * y), -500, 500)
            asked[1] = np.clip(math.degrees(-9.0 * x), -500, 500)
            asked[2] = 40.0 * math.sin(t)
            lift = quad.mass_kg * float(np.linalg.norm(push)) * max(-z, 0.2)
            throttle = min(math.sqrt(lift / (4 * quad.max_thrust_n)) * 0.9, 1.0)
        sim.step(torch.tensor([[*(asked * (1, -1, 1) / FULL_DPS), throttle]], dtype=torch.float32))
        if standing:
            place = place * [1.0, 1.0, 0.0]
            sim.reset(position=torch.tensor((place + FLOOR)[None], dtype=torch.float32))
        places.append(sim.position[0].double().numpy() - FLOOR)
        rows.append(_row(i, sim, asked, throttle, random.normal(0, noise_dps, 3)))
        if landed_at is not None and i > landed_at + still:
            break
    path.write_bytes(headers(**TUNE) + b"".join(packed(np.array(rows))) + OVER)
    return np.array(places)


def _row(i: int, sim: Sim, asked: np.ndarray, throttle: float, noise: np.ndarray) -> list[int]:
    """What Betaflight writes. For it nose down is + and yaw to the right is -."""
    _, x, y, z = (sim.attitude[0] * (1 if sim.attitude[0, 0] >= 0 else -1)).tolist()
    gyro = torch.rad2deg(sim.rate[0]).numpy() + noise
    values = dict.fromkeys(NAMES, 0.0) | {"loopIteration": i, "time": 1e6 * (1 + i / HZ)}
    values |= {"vbatLatest": 100 * sim.voltage.item(), "setpoint[3]": 1000 * throttle}
    values |= {f"motor[{k}]": 48 + 1999 * m for k, m in enumerate(sim.commands[0].tolist())}
    for k, sign in enumerate((1, -1, -1)):
        values[f"setpoint[{k}]"] = sign * asked[k]
        values[f"gyroADC[{k}]"] = sign * gyro[k]
        values[f"imuQuaternion[{k}]"] = 0x7FFF * (x, -y, -z)[k]
    return [round(values[name]) for name, *_ in FIELDS]
