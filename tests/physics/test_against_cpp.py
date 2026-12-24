"""The PyTorch simulator against drone-project's C++ one, flown with the same sticks.

Builds reference/reference.cpp against a drone-project checkout, which is only read
(DRONE_PROJECT, default ~/drone-project). Skipped where there isn't one.
"""

import math
import os
import shutil
import subprocess
from dataclasses import astuple, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from air65.physics.params import AIR65, FIVE_INCH, ControllerParams, Drone
from air65.physics.sim import Sim
from shared import ROOT

PROJECT = Path(os.environ.get("DRONE_PROJECT", Path.home() / "drone-project"))

# Same model as the C++ one: no battery, straight throttle.
# The C++ propellers only turn the usual way, which isn't the Air65's.
AIR65_PLAIN = replace(
    AIR65,
    quad=replace(AIR65.quad, command_exponent=1.0),
    battery=None,
    controller=replace(AIR65.controller, props_out=False),
)
DRONES = {"five_inch": (FIVE_INCH, 1.0), "air65": (AIR65_PLAIN, 0.25)}


@pytest.fixture(scope="session")
def reference(tmp_path_factory) -> Path:
    if not (PROJECT / "sim/core").is_dir() or shutil.which("g++") is None:
        pytest.skip("needs a drone-project checkout and g++")
    out = tmp_path_factory.mktemp("reference") / "reference"
    sources = [
        ROOT / "reference/reference.cpp",
        *(PROJECT / "flight_core/src").glob("*.cpp"),
        PROJECT / "sim/core/src/quad.cpp",
        PROJECT / "sim/core/src/motor.cpp",
    ]
    includes = [f"-I{PROJECT / d}" for d in ("flight_core/include", "sim/core/include")]
    # Their CMake sets FC_VERSION; nothing here reads it.
    flags = ["-std=c++20", "-O2", '-DFC_VERSION="reference"']
    subprocess.run(["g++", *flags, *includes, *map(str, sources), "-o", out], check=True)
    return out


def flight(kind: str, hover: float, seconds: float = 3.0) -> np.ndarray:
    """Sticks, 100 readings a second."""
    n = int(seconds * 100)
    t = np.arange(n) / 100
    sticks = np.zeros((n, 4))
    sticks[:, 3] = hover
    if kind == "steps":  # one axis after another, each way
        for axis in range(3):
            sticks[(t >= 0.3 + axis * 0.9) & (t < 0.6 + axis * 0.9), axis] = 0.5
            sticks[(t >= 0.75 + axis * 0.9) & (t < 1.05 + axis * 0.9), axis] = -0.5
    elif kind == "smooth":  # everything at once
        for axis, hz in enumerate((0.9, 1.3, 0.7)):
            sticks[:, axis] = 0.6 * np.sin(2 * math.pi * hz * t)
        sticks[:, 3] = hover + 0.15 * np.sin(2 * math.pi * 0.5 * t)
    elif kind == "hard":  # full sticks and full throttle: the mixer runs out of room
        rng = np.random.default_rng(1)
        blocks = rng.uniform(-1, 1, (n // 20 + 1, 4)).repeat(20, 0)[:n]
        sticks[:, :3] = blocks[:, :3]
        sticks[:, 3] = 0.6 + 0.4 * blocks[:, 3]
    return sticks


def hover_command(drone: Drone[float]) -> float:
    q = drone.quad
    return math.sqrt(q.mass_kg * 9.80665 / 4 / q.max_thrust_n)


def fly_reference(
    exe: Path, drone: Drone[float], gain: float, sticks: np.ndarray, substeps: int
) -> np.ndarray:
    head = " ".join(f"{v:.9g}" for v in (*astuple(drone.quad)[:15], gain))
    lines = "\n".join(" ".join(f"{v:.9g}" for v in row) for row in sticks)
    done = subprocess.run(
        [exe, str(substeps)],
        check=False,
        input=f"{head}\n{lines}\n",
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    return np.array([[float(v) for v in line.split()] for line in done.stdout.splitlines()])


def fly_torch(drone: Drone[float], flights: list[np.ndarray], substeps: int) -> list[np.ndarray]:
    """Flies all of `flights` at once, one drone each."""
    n = len(flights)
    sim = Sim(drone, n, substeps=substeps, dtype=torch.float64)
    sim.reset(position=torch.tensor([[0.0, 0.0, -100.0]]))
    rows = []
    for row in torch.tensor(np.stack(flights, 1)):
        sim.step(row)
        state = (sim.position, sim.velocity, sim.attitude, sim.rate, sim.commands, sim.rotor)
        rows.append(torch.cat(state, -1).numpy())
    return [np.array(rows)[:, i] for i in range(n)]


def differences(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    dots = np.abs((a[:, 6:10] * b[:, 6:10]).sum(1)).clip(0, 1)
    return {
        "position_m": np.linalg.norm(a[:, :3] - b[:, :3], axis=1).max(),
        "velocity_mps": np.linalg.norm(a[:, 3:6] - b[:, 3:6], axis=1).max(),
        "attitude_deg": np.degrees(2 * np.arccos(dots)).max(),
        "rate_dps": np.degrees(np.abs(a[:, 10:13] - b[:, 10:13]).max()),
        "command": np.abs(a[:, 13:17] - b[:, 13:17]).max(),
    }


def report(label: str, diff: dict[str, float]) -> None:
    print(f"\n{label}: " + ", ".join(f"{k} {v:.2g}" for k, v in diff.items()))


@pytest.mark.parametrize("name", DRONES)
def test_same_flight_as_cpp(reference, name):
    drone, gain = DRONES[name]
    assert drone.controller == ControllerParams().scaled(gain)
    kinds = ["steps", "smooth", "hard"]
    flights = [flight(kind, hover_command(drone)) for kind in kinds]
    ours = fly_torch(drone, flights, 80)  # 8 kHz, as drone-project flies
    for kind, sticks, mine in zip(kinds, flights, ours, strict=True):
        cpp = fly_reference(reference, drone, gain, sticks, 80)
        diff = differences(cpp, mine)
        travelled = np.linalg.norm(np.diff(cpp[:, :3], axis=0), axis=1).sum()
        top = np.degrees(np.abs(cpp[:, 10:13]).max())
        report(f"{name} {kind}, {travelled:.1f} m flown, up to {top:.0f} deg/s", diff)
        assert diff["position_m"] < 0.01
        assert diff["velocity_mps"] < 0.01
        assert diff["attitude_deg"] < 0.1
        assert diff["rate_dps"] < 0.5


@pytest.mark.parametrize("name", DRONES)
@pytest.mark.parametrize("substeps", [40, 20, 10, 5])
def test_coarser_steps(reference, name, substeps):
    """How much is lost by taking bigger steps than 8 kHz, which training needs for speed."""
    drone, gain = DRONES[name]
    sticks = flight("smooth", hover_command(drone))
    cpp = fly_reference(reference, drone, gain, sticks, 80)
    diff = differences(cpp, fly_torch(drone, [sticks], substeps)[0])
    report(f"{name} {substeps * 100} Hz", diff)
    assert diff["position_m"] < 0.1
    assert diff["attitude_deg"] < 2.5
