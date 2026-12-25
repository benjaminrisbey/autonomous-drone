"""What a flight's motors did and how fast it was asked to turn, neither of which is written down.

A flight log has the sticks, and the motors follow from them: the simulator's drone gets the same
sticks, beginning as the real one was, and what its flight controller tells its motors is shown.
That drone would soon turn otherwise than the real one, so it begins anew every half a second.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

from air65.physics.params import AIR65
from air65.physics.sim import Sim

PIECE_S, WARM_UP_S = 0.5, 0.3  # how long it flies from each start, and before that counts
OFF = ("look", "motors off")  # the phases of a log in which the motors stand still
HIGH_UP_M = 1000.0  # where the pieces are flown, so that no ground is in the way
SUBSTEPS = 5


@torch.no_grad()
def moving(rows: Mapping[str, Sequence[Any]], dt: float) -> dict[str, list[list[float]]]:
    """For each row what the motors are told ("motors", 0 to 1 each, in Betaflight's order), and how
    fast it is asked to turn and turns ("asked" and "turned", roll, pitch and yaw in degrees a
    second). `rows` are those of a log or a run that is played."""
    sticks, attitude, velocity, volts = (
        torch.tensor(np.array(rows[name]), dtype=torch.float32)
        for name in ("sticks", "attitude", "velocity", "volts")
    )
    frames, piece, warm = len(sticks), round(PIECE_S / dt), round(WARM_UP_S / dt)
    count = -(-frames // piece)
    # A row for each piece, from before it counts until its end.
    steps = torch.arange(count)[:, None] * piece + torch.arange(-warm, piece)[None]
    steps = steps.clamp(0, frames - 1)
    sim, first = Sim(AIR65, count, stick_hz=1 / dt, substeps=SUBSTEPS), steps[:, 0]
    place = torch.tensor([0.0, 0.0, -HIGH_UP_M]).expand(count, 3)
    sim.reset(position=place, velocity=velocity[first], attitude=attitude[first])
    sim.rotor = sticks[first, 3:].expand(count, 4).clone()
    motors = []
    for k in range(warm + piece):
        sim.voltage = volts[steps[:, k]]
        sim.step(sticks[steps[:, k]])
        if k >= warm:
            motors.append(sim.commands)
    told = torch.stack(motors, 1).flatten(0, 1)[:frames]
    if phases := rows.get("phase"):
        told[torch.tensor([phase in OFF for phase in phases])] = 0.0
    asked = sim.controller.rates_for(sticks[:, :3] * sim.controller.demand_sign)
    return {
        "motors": _told(told, 3),
        "asked": _told(asked, 1),
        "turned": _told(torch.rad2deg(torch.tensor(np.array(rows["rate"]))), 1),
    }


def _told(rows: torch.Tensor, digits: int) -> list[list[float]]:
    return np.round(rows.double().numpy(), digits).tolist()
