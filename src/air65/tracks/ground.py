"""Puts drones on the floor where a real one would be put down."""

import math
from dataclasses import replace
from typing import overload

import torch

from air65.physics import quat
from air65.physics.sim import Sim

from .circuit import Circuits
from .circuit_race import CircuitRace
from .course import Tracks
from .race import Race

Place = tuple[float, float, float]  # m north and east of the room's middle, and heading in degrees


@overload
def stand(course: Tracks, sim: Sim, place: Place | None = None, seed: int = 0) -> Race: ...
@overload
def stand(course: Circuits, sim: Sim, place: Place | None = None, seed: int = 0) -> CircuitRace: ...
@overload
def stand(
    course: Tracks | Circuits, sim: Sim, place: Place | None = None, seed: int = 0
) -> Race | CircuitRace: ...
def stand(
    course: Tracks | Circuits, sim: Sim, place: Place | None = None, seed: int = 0
) -> Race | CircuitRace:
    """The course, with all drones standing at `place` on its floor: a race round gates for tracks,
    and one round pipes for circuits. Without a place, they stand at the start of the circuit, or
    under the line before gate 0 of a track. With one, the circuit has its start there.
    """
    n, device = sim.n, sim.device
    everyone = torch.ones(n, dtype=torch.bool, device=device)
    if isinstance(course, Circuits):
        if place:
            north, east, heading_deg = place
            start = torch.tensor([north, east, 0.0]).to(course.start)
            facing = torch.full_like(course.facing, math.radians(heading_deg))
            course = replace(course, start=start.expand_as(course.start), facing=facing)
        race = CircuitRace(sim, course.to(device), patience_s=math.inf, seed=seed)
        position, attitude = race.mine.start, quat.from_heading(race.mine.facing)
    else:
        race = Race(sim, course.to(device), patience_s=math.inf, seed=seed)
        before = torch.full((n,), -0.6, device=device) % race.tracks.count[0]
        race.begin(everyone, torch.zeros(n, dtype=torch.long, device=device), before)
        position, attitude = race.mine.on_floor(before)
        if place:
            north, east, heading_deg = place
            position = torch.tensor([[north, east, 0.0]], device=device)
            attitude = quat.from_heading(torch.tensor([math.radians(heading_deg)], device=device))
    sim.reset(position=position.expand(n, -1), attitude=attitude.expand(n, -1))
    return race
