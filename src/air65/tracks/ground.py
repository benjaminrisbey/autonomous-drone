"""Puts drones on the floor where a real one would be put down."""

import math
from typing import overload

import torch

from air65.physics import quat
from air65.physics.sim import Sim

from .circuit import START_M, Circuits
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
    and one round pipes for circuits. Without a place, they stand under the line before gate 0."""
    n, device = sim.n, sim.device
    everyone = torch.ones(n, dtype=torch.bool, device=device)
    if isinstance(course, Circuits):
        race = CircuitRace(sim, course.to(device), patience_s=math.inf, seed=seed)
        start, then = race.mine.on_guide(torch.tensor([[0.0, START_M]], device=device))[0]
        position = torch.cat((start[:2], start.new_zeros(1)))[None]
        heading = torch.atan2(then[1] - start[1], then[0] - start[0]) + race.mine.aside[:1]
        attitude = quat.from_heading(heading)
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
