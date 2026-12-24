"""Flies a pilot's test and keeps what racers.test() throws away: where each drone ended that did
not get round."""

from collections.abc import Callable
from dataclasses import dataclass

import torch

from .racers import Racers

FRAMES = 12000  # the longest a test flies, as in racers.test()
LOOK_EVERY = 100  # frames between two looks at whether every drone is done


@dataclass(frozen=True)
class Ending:
    """How a drone's test ended before it had flown its laps."""

    crashed: bool  # otherwise it gave up: no gate for too long, or its battery ran down
    gate: int  # the gate it was due at, counted from 0
    lap: int  # the full laps it had flown
    after_s: float
    position: tuple[float, float, float]  # m, where it was then


@dataclass(frozen=True)
class Flown:
    """A test with what became of each drone."""

    drones: int
    laps: int
    finished: int
    endings: tuple[Ending, ...]  # of the drones that did not finish

    def crashes_at(self, gates: int) -> list[int]:
        """How many crashed on the way to each of a circuit's gates."""
        found = [0] * gates
        for ending in self.endings:
            found[ending.gate] += ending.crashed
        return found


@torch.no_grad()
def fly(racers: Racers, laps: int = 10, heard: Callable[[float], None] | None = None) -> Flown:
    """Flies these racers as racers.test() does: a drone finishes when it has flown `laps` laps
    without crashing or giving up. `heard` is told now and then how far the test is, from 0 to 1:
    the share of its laps that the slowest drone still flying has behind it."""
    race, n = racers.race, racers.race.sim.n
    finished, failed = (torch.zeros(n, dtype=torch.bool, device=race.sim.device) for _ in range(2))
    endings = []
    for frame in range(FRAMES):
        out = racers.step()
        ended = out.done & ~finished & ~failed
        for i in ended.nonzero()[:, 0].tolist():
            where = tuple(round(x, 3) for x in race.sim.position[i].tolist())
            after = round((frame + 1) * race.sim.stick_dt, 2)
            endings.append(
                Ending(
                    bool(out.crashed[i]), int(race.next_gate[i]), int(race.laps[i]), after, where
                )
            )
        finished |= ~failed & ~out.done & (race.laps >= laps)
        failed |= out.done & ~finished
        if frame % LOOK_EVERY == 0:
            flying = ~finished & ~failed
            if not flying.any():
                break
            if heard:
                heard(race.laps[flying].min().item() / laps)
    return Flown(n, laps, int(finished.sum()), tuple(endings))
