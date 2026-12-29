"""Flies the sticks of a Betaflight blackbox file in the simulator, beside what the drone did.

The simulated drone gets the drone's own tune from the file, is asked for the same turn rates and
the same throttle, and starts anew from the drone's attitude every half a second: they are compared
by how they turn and what their motors do, and a small error may not grow into a large one.

Nothing in such a file says where the drone was. The path that is shown is worked out from its tilt
and its motors with the simulator's drone, and bent so that it ends on the floor. It drifts, by
metres in a long flight.
"""

from dataclasses import replace
from typing import Any

import numpy as np
import torch
from torch import Tensor

from air65.hardware.settings import AXES, MASTER, TUNING, Settings
from air65.physics import quat
from air65.physics.params import AIR65, Drone
from air65.physics.sim import Sim
from air65.records.blackbox import Blackbox

DT = 0.01  # s, from one row to the next
STEP_HZ, SUBSTEPS = 500, 2
PIECE_S, WARM_UP_S = 0.5, 0.3  # how long it flies from each start, and before that counts
FULL_DPS = 2000.0  # what full stick asks for here: sticks are only a way to say a rate
HIGH_UP_M = 1000.0  # where the pieces are flown, so that no ground is in the way
FLYING = 0.15  # throttle: from the first time it is above this to the last, it counts as in the air
STANDS_UNTIL_S = 0.5  # after the throttle went up, a drone may still stand on the floor
WEIGHTS = [round(0.7 + 0.05 * i, 2) for i in range(15)]  # as many times as heavy as usual
BESIDE_S = 1.0  # how long each simulated drone flies that is shown beside the real one
LAGS_MS = range(-40, 41, 2)
UNCERTAIN_DPS = 60.0  # in turns as slow as this all through, nobody can tell a lag


def tuned_as(log: Blackbox) -> Drone[float]:
    """The simulator's Air65 with the flight controller settings that the file tells."""
    told, tuning = log.told, dict(TUNING)
    for axis in AXES:
        if f"{axis}PID" in told:
            names = ("p", "i", "d")
            values = told[f"{axis}PID"].split(",")
            tuning |= {f"{n}_{axis}": v for n, v in zip(names, values, strict=False)}
    for name, key in (("ff_weight", "f"), ("d_min", "d_min"), ("d_max", "d_max")):
        if name in told:
            values = told[name].split(",")
            tuning |= {f"{key}_{axis}": v for axis, v in zip(AXES, values, strict=False)}
    for (
        axis
    ) in AXES:  # newer versions give the least and the most, older ones the most and the least
        if (most := tuning.pop(f"d_max_{axis}", None)) is not None:
            least = tuning[f"d_{axis}"]
            tuning |= {f"d_min_{axis}": least, f"d_{axis}": max(most, least, key=int)}
    same = ("iterm_relax_cutoff", "tpa_rate", "tpa_breakpoint", "dyn_idle_min_rpm")
    tuning |= {name: told[name] for name in same if name in told}
    master = dict(MASTER)
    if idle := told.get("dshot_idle_value") or told.get("motor_idle"):  # as newer versions say
        master["dshot_idle_value"] = idle
    if told.get("dshot_bidir") == "1":
        master["dshot_bidir"] = "ON"
    if told.get("yaw_motors_reversed") == "1":
        master["yaw_motors_reversed"] = "ON"
    settings = Settings(None, (), master, tuning, {}, 0)
    return replace(AIR65, controller=settings.controller())


def _at(times: np.ndarray, rows: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """These rows at other times."""
    if rows.ndim == 1:
        return np.interp(wanted, times, rows)
    return np.stack([np.interp(wanted, times, column) for column in rows.T], -1)


def _turned(log: Blackbox, wanted: np.ndarray) -> np.ndarray:
    """Its attitude at these times, from its turning alone if the file doesn't tell it."""
    if (told := log.attitude) is not None:
        flips = np.cumprod(np.where((told[1:] * told[:-1]).sum(1) < 0, -1.0, 1.0))
        rows = _at(log.times, told * np.concatenate(([1.0], flips))[:, None], wanted)
        return rows / np.linalg.norm(rows, axis=1, keepdims=True)
    rates = np.radians(_at(log.times, log.rates, wanted))
    out, now = [], torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
    gap = float(wanted[1] - wanted[0]) if len(wanted) > 1 else 0.0
    for rate in rates:
        out.append(now[0].numpy())
        now = quat.integrate(now, torch.tensor(rate)[None], gap)
    return np.array(out)


def _tensor(rows: np.ndarray) -> Tensor:
    return torch.tensor(rows, dtype=torch.float32)


def _flown_like(log: Blackbox, drone: Drone[float], times: np.ndarray) -> tuple[Sim, Tensor]:
    """Simulated drones, one for each row of `times`, that begin as the real one was then, and the
    sticks for each of those times. They are high up, where no ground is in the way."""
    count, flat = len(times), times.reshape(-1)
    asked = _tensor(_at(log.times, log.asked, flat)).reshape(*times.shape, 3)
    throttle = _tensor(_at(log.times, log.throttle, flat)).reshape(*times.shape, 1)
    sticks = torch.cat((asked / FULL_DPS * torch.tensor([1.0, -1.0, 1.0]), throttle), -1)
    sim = Sim(drone, count, stick_hz=STEP_HZ, substeps=SUBSTEPS)
    # The file has the rates after the sticks were smoothed, so here they are taken as they are.
    control = sim.controller
    control.max_rate = control.center = torch.full_like(control.center, FULL_DPS)
    control.k_stick = 1.0
    everyone = torch.ones(count, dtype=torch.bool)
    place = torch.tensor([0.0, 0.0, -HIGH_UP_M]).expand(count, 3)
    sim.reset(everyone, place, attitude=_tensor(_turned(log, times[:, 0])))
    sim.rate = torch.deg2rad(_tensor(_at(log.times, log.rates, times[:, 0])))
    sim.rotor = throttle[:, 0].expand(count, 4).clone()
    return sim, sticks


def _volts(log: Blackbox, times: np.ndarray) -> Tensor | None:
    """Of one cell, at each of these times, if the file tells it."""
    if log.volts is None or log.volts.max(initial=0.0) < 2.5:
        return None
    return _tensor(_at(log.times, log.volts / log.cells, times.reshape(-1))).reshape(times.shape)


@torch.no_grad()
def simulated(log: Blackbox, drone: Drone[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """When, how fast the simulated drone turns (degrees a second) and what its motors are told."""
    piece, warm = round(PIECE_S * STEP_HZ), round(WARM_UP_S * STEP_HZ)
    count = max(1, int(log.times[-1] * STEP_HZ) // piece)
    # A row for each piece, from before it counts until its end.
    steps = np.arange(count)[:, None] * piece + np.arange(-warm, piece)[None]
    times = np.clip(steps / STEP_HZ, 0.0, log.times[-1])
    (sim, sticks), volts = _flown_like(log, drone, times), _volts(log, times)
    rates, motors = [], []
    for k in range(piece + warm):
        if volts is not None:
            sim.voltage = volts[:, k]
        sim.step(sticks[:, k])
        if k >= warm:
            rates.append(torch.rad2deg(sim.rate))
            motors.append(sim.commands)
    kept = times[:, warm:].reshape(-1) + 1 / STEP_HZ
    turned, told = (
        torch.stack(rows, 1).reshape(count * piece, -1).numpy() for rows in (rates, motors)
    )
    return kept, turned, told


def in_the_air(log: Blackbox) -> tuple[float, float]:
    """From when to when, by the throttle."""
    up = np.flatnonzero(log.throttle > FLYING)
    return (float(log.times[up[0]]), float(log.times[up[-1]])) if len(up) else (0.0, 0.0)


@torch.no_grad()
def path(
    log: Blackbox, drone: Drone[float], times: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float | None]:
    """Where the drone went and how fast it was, worked out from its tilt and its motors, and how
    many times as heavy as the simulator's it seems to be for the pull of its motors.

    A drone that is 5 % heavier than believed would be 10 m too high after 14 seconds. But one that
    has landed is on the floor again and stands still. So several drones of different weights fly
    at once, the weight is the one that brings it down there, and what is then still wrong with
    its speed over the floor is taken away evenly. If the file
    ends in the air, the weight is not known: None."""
    motors = log.motors
    if motors is None:
        raise ValueError(f"{log} doesn't say what the motors were told")
    told, turned = _tensor(_at(log.times, motors, times)), _tensor(_turned(log, times))
    volts = _volts(log, times)
    rate = torch.deg2rad(_tensor(_at(log.times, log.rates, times)))
    begins, lands = (min(round(t / DT), len(times) - 1) for t in in_the_air(log))
    if lands <= begins:  # it never flew
        return np.zeros((len(times), 3)), np.zeros((len(times), 3)), None
    count = len(WEIGHTS)
    sim = Sim(drone, count, stick_hz=1 / DT, substeps=2)
    sim.set_mass(sim.quad.mass_kg * torch.tensor(WEIGHTS))
    everyone = torch.ones(count, dtype=torch.bool)
    high_up = torch.tensor([0.0, 0.0, -HIGH_UP_M]).expand(count, 3)
    sim.reset(everyone, high_up, attitude=turned[:1])
    moved = torch.zeros(len(times), count, 3)
    for i in range(begins, lands):
        for _ in range(2):
            sim.attitude, sim.rate = turned[i].expand(count, 4), rate[i].expand(count, 3)
            if volts is not None:
                sim.voltage = volts[i].expand(count)
            sim.step_physics(told[i].expand(count, 4))
        if sim.velocity[:, 2].max() > 0 and i - begins < STANDS_UNTIL_S / DT:
            sim.velocity = torch.where(sim.velocity[:, 2:] > 0, 0.0, sim.velocity)  # on the floor
        moved[i + 1] = sim.velocity
    speeds = moved.double().numpy()
    usual = WEIGHTS.index(1.0)
    if lands >= len(times) - 1:  # it was still flying
        return _way(speeds[:, usual]), speeds[:, usual], None
    ends = speeds[:, :, 2].sum(0) * DT  # how far below the floor: less than 0 is above it
    weight = float(np.interp(0.0, ends, WEIGHTS))  # the heavier, the lower
    above = min(max(int(np.searchsorted(WEIGHTS, weight)), 1), count - 1)
    share = (weight - WEIGHTS[above - 1]) / (WEIGHTS[above] - WEIGHTS[above - 1])
    speed = (1 - share) * speeds[:, above - 1] + share * speeds[:, above]
    part = np.clip((np.arange(len(times)) - begins) / (lands - begins), 0.0, 1.0)[:, None]
    speed = speed - part * speed[lands] * [1.0, 1.0, 0.0]  # it may come down hard
    speed[lands:] = 0.0
    # Back to the floor's height, without a change of its speed when it takes off or lands.
    bend = 6 * part * (1 - part) / ((lands - begins) * DT)
    speed = speed - bend * np.array([0.0, 0.0, _way(speed)[-1, 2]])
    place = _way(speed)
    place[:, 2] = np.minimum(place[:, 2], 0.0)
    return place, speed, weight


def _way(speed: np.ndarray) -> np.ndarray:
    return np.concatenate((np.zeros((1, 3)), np.cumsum(speed, 0)[:-1] * DT))


@torch.no_grad()
def beside(
    log: Blackbox, drone: Drone[float], place: np.ndarray, moved: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Where a simulated drone with the same sticks would be, and its attitude, for each of the
    drone's places (one every DT).

    Flown from the start to the end, it would soon be somewhere else altogether, by small errors
    that add up. So every half a second another one takes off from the drone's own place, and what
    is shown goes over smoothly from the one before to it. It is what the simulator makes of the
    last half a second or so."""
    long, row = round(BESIDE_S * STEP_HZ), round(DT * STEP_HZ)
    half = long // row // 2  # rows from one drone to the next
    begins = np.arange(0, len(place), half)
    times = np.clip(begins[:, None] * DT + np.arange(long)[None] / STEP_HZ, 0.0, log.times[-1])
    (sim, sticks), volts = _flown_like(log, drone, times), _volts(log, times)
    sim.velocity, here = _tensor(moved[begins]), _tensor(place[begins])
    places, attitudes = [], []
    for k in range(long):
        if k % row == 0:
            places.append(here)
            attitudes.append(sim.attitude)
        if volts is not None:
            sim.voltage = volts[:, k]
        sim.step(sticks[:, k])
        here = here + sim.velocity / STEP_HZ
        ground = (here[:, 2:] >= 0.0) & (sim.velocity[:, 2:] >= 0.0)
        here = torch.where(ground, here * torch.tensor([1.0, 1.0, 0.0]), here)
        sim.velocity = torch.where(ground, 0.0, sim.velocity)
    where, turned = (torch.stack(rows, 1).numpy() for rows in (places, attitudes))
    which, age = np.divmod(np.arange(len(place)), half)
    old = np.maximum(which - 1, 0), np.where(which > 0, age + half, age)
    share = (age / half)[:, None]
    away = (turned[old] * turned[which, age]).sum(1, keepdims=True) < 0
    attitude = (1 - share) * turned[old] + share * np.where(away, -1, 1) * turned[which, age]
    attitude /= np.linalg.norm(attitude, axis=1, keepdims=True)
    return (1 - share) * where[old] + share * where[which, age], attitude


def _lag_ms(drone: np.ndarray, sim: np.ndarray) -> int | None:
    """How much later the drone turns than the simulated one, by what fits best."""
    if np.abs(drone).max(initial=0.0) < UNCERTAIN_DPS:
        return None
    steps = [round(ms * STEP_HZ / 1000) for ms in LAGS_MS]
    edge = max(steps)
    if len(drone) < 4 * edge:
        return None
    middle = slice(edge, len(drone) - edge)
    apart = [float(np.abs(np.roll(drone, -s)[middle] - sim[middle]).mean()) for s in steps]
    return LAGS_MS[int(np.argmin(apart))]


def _rounded(rows: np.ndarray, digits: int) -> list[Any]:
    return np.round(rows, digits).tolist()


def summary(log: Blackbox) -> dict[str, Any]:
    """What a list says of it, without reading its frames."""
    return {
        "file": log.path.name,
        "number": log.number,
        "firmware": " ".join(log.told.get("Firmware revision", "unknown").split()[:2]),
    }


def told(log: Blackbox) -> dict[str, Any]:
    """All that is told of a flight, and of the same sticks in the simulator."""
    drone = tuned_as(log)
    sim_times, sim_rates, sim_motors = simulated(log, drone)
    times = np.arange(int(log.times[-1] / DT) + 1) * DT
    place, velocity, weight = path(log, drone, times)
    sim_place, sim_attitude = beside(log, drone, place, velocity)
    throttle, asked = log.throttle, log.asked
    air = in_the_air(log)
    flying = (sim_times >= air[0]) & (sim_times <= air[1])
    real = _at(log.times, log.rates, sim_times[flying])
    apart = [
        {
            "dps": round(float(np.median(np.abs(real[:, i] - sim_rates[flying, i]))), 1),
            "later_ms": _lag_ms(real[:, i], sim_rates[flying, i]),
        }
        for i in range(3)
        if flying.any()
    ]
    most = np.maximum(np.abs(asked).max(0), 100.0)
    sticks = _at(log.times, np.column_stack((asked / most * (1, -1, 1), throttle)), times)
    rows: dict[str, Any] = {
        "position": _rounded(place, 3),
        "velocity": _rounded(velocity, 3),
        "attitude": _rounded(_turned(log, times), 4),
        "sticks": _rounded(sticks, 3),
        "asked": _rounded(_at(log.times, asked, times), 1),
        "rate": _rounded(_at(log.times, log.rates, times), 1),
        "sim_position": _rounded(sim_place, 3),
        "sim_attitude": _rounded(sim_attitude, 4),
        "sim_rate": _rounded(_at(sim_times, sim_rates, times), 1),
        "sim_motors": _rounded(_at(sim_times, sim_motors, times), 3),
    }
    more = {"motors": (log.motors, 3), "rpm": (log.rpm, 0), "volts": (log.volts, 2)}
    more["amps"] = (log.amps, 2)
    rows |= {
        name: None if there is None else _rounded(_at(log.times, there, times), digits)
        for name, (there, digits) in more.items()
    }
    return summary(log) | {
        "kind": "blackbox",
        "seconds": round(float(log.times[-1]), 2),
        "air": [round(t, 2) for t in air],
        "weight": None if weight is None else round(weight, 2),
        "apart": apart,
        "own_attitude": log.attitude is not None,
        "damaged": log.damaged,
        "cells": log.cells,
        "frames": len(log.times),
        "events": [[round(t, 2), what] for t, what in log.events if what != "end"],
        "full_rpm": drone.quad.full_rotor_speed_rpm,
        "dt": DT,
        "rows": rows,
        "film": None,
    }
