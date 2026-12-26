"""Puts drones on the floor where a real one would be put down."""

import math
from dataclasses import replace

import torch

from air65.physics import quat
from air65.physics.sim import Sim

from .circuit import Circuits
from .circuit_race import CircuitRace

Place = tuple[float, float, float]  # m north and east of the room's middle, and heading in degrees


def stand(course: Circuits, sim: Sim, place: Place | None = None, seed: int = 0) -> CircuitRace:
    """A race round the course, with all drones standing at `place` on its floor, which then is the
    start of the circuit. Without a place, they stand where the circuit has its start."""
    n, device = sim.n, sim.device
    if place:
        north, east, heading_deg = place
        start = torch.tensor([north, east, 0.0]).to(course.start)
        facing = torch.full_like(course.facing, math.radians(heading_deg))
        course = replace(course, start=start.expand_as(course.start), facing=facing)
    race = CircuitRace(sim, course.to(device), patience_s=math.inf, seed=seed)
    position, attitude = race.mine.start, quat.from_heading(race.mine.facing)
    sim.reset(position=position.expand(n, -1), attitude=attitude.expand(n, -1))
    return race
