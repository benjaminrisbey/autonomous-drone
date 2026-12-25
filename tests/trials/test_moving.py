"""What the page of flights says of the motors, against a simulated drone whose motors are known."""

import numpy as np
import pytest
import torch

from air65.physics.params import AIR65
from air65.physics.sim import Sim
from air65.trials.moving import moving

DT, FRAMES = 0.01, 330


@pytest.fixture(scope="module")
def flown():
    """The rows of a flight as a log has them, and what its motors were told."""
    sim, now = Sim(AIR65), torch.arange(FRAMES) * DT
    sim.reset(position=torch.tensor([[0.0, 0.0, -500.0]]))
    turns = [
        0.5 * torch.sin(14 * now).sign(),
        0.4 * torch.sin(9 * now + 1).sign(),
        0.2 * torch.sin(3 * now),
    ]
    sticks = torch.stack([*turns, 0.5 + 0.2 * torch.sin(5 * now)], -1)
    rows, told = {name: [] for name in ("attitude", "velocity", "rate")}, []
    volts = []
    for stick in sticks:
        for name, kept in rows.items():
            kept.append(getattr(sim, name)[0].tolist())
        volts.append(float(sim.voltage[0]))
        sim.step(stick[None])
        told.append(sim.commands[0].tolist())
    return rows | {"volts": volts, "sticks": sticks.tolist()}, np.array(told)


def test_the_motors_are_worked_out_from_the_sticks(flown):
    rows, told = flown
    found = np.array(moving(rows, DT)["motors"])
    assert found.shape == (FRAMES, 4)
    apart = np.abs(found - told)[20:]  # it begins with its props standing still
    assert np.median(apart) < 0.02
    assert np.quantile(apart, 0.95) < 0.06
    assert np.abs(told - told.mean(1, keepdims=True)).max() > 0.1  # and they did differ


def test_motors_that_are_off_are_told_nothing(flown):
    phases = ["look"] * 30 + ["race"] * (FRAMES - 60) + ["motors off"] * 30
    motors = np.array(moving(flown[0] | {"phase": phases}, DT)["motors"])
    assert not motors[:30].any() and not motors[-30:].any()
    assert motors[30:-30].min() > 0


def test_what_was_asked_for_is_what_the_drone_then_does(flown):
    out = {name: np.array(rows) for name, rows in moving(flown[0], DT).items()}
    later = 3  # rows, from the sticks to the turning
    apart = np.abs(out["asked"][30:-later] - out["turned"][30 + later :])
    assert np.median(apart) < 0.15 * np.abs(out["turned"]).max()
    assert np.abs(out["turned"]).max(0).min() > 30
