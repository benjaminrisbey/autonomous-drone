"""Races a trained policy round circuits of pipes, and says how it did."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import override

import torch

from air65.physics.fast import quickest
from air65.physics.params import AIR65, Drone, Value
from air65.pilots.circuit_link import CIRCUIT_LOOK, CircuitLink
from air65.pilots.policy import Policy
from air65.pilots.real import REAL, Conditions, LearnedPilot, MakesLink, fleet
from air65.tracks.circuit import Circuits, load
from air65.tracks.circuit_race import LAPS_TIMED, CircuitRace, Starts
from air65.tracks.race import Outcome

from .evaluate import UNSEEN


@dataclass(frozen=True)
class Given:
    """What racers are given besides a policy and circuits to fly."""

    conditions: Conditions = REAL
    seed: int = UNSEEN
    drone: Drone[Value] = AIR65
    # What stands between the policy and the drones. A CircuitLink tells it where it is, and a
    # JointSight only what can be worked out from the joints it sees.
    link: MakesLink[CircuitRace] = CircuitLink
    device: str = "cuda"


USUAL = Given()


@dataclass(frozen=True)
class Raced:
    circuit: str
    drones: int
    laps: int
    finished: int
    run_s: float  # the best LAPS_TIMED laps in a row of the middle one of the finishers
    best_run_s: float  # and the quickest of all
    best_lap_s: float
    fastest_mps: float

    @override
    def __str__(self) -> str:
        return (
            f"{self.circuit}: {self.finished} of {self.drones} flew {self.laps} clean laps. "
            f"The middle one's best {LAPS_TIMED} laps in a row take {self.run_s:.2f} s, "
            f"{self.best_run_s:.2f} s at best. "
            f"Best lap {self.best_lap_s:.2f} s, top speed {self.fastest_mps:.1f} m/s."
        )


class Racers:
    """A policy flying drones unlike any it trained with, from a standstill with full batteries."""

    def __init__(self, path: Path, circuits: Circuits, n: int, given: Given = USUAL) -> None:
        conditions, seed = given.conditions, given.seed
        sim = quickest(fleet(given.drone, n, conditions, seed), n, given.device)
        self.race = CircuitRace(sim, circuits.to(sim.device), starts=Starts(1.0), seed=seed)
        policy = Policy.load(path, CIRCUIT_LOOK)
        self.pilot = LearnedPilot(self.race, policy, conditions, seed, link=given.link)
        everyone = torch.ones(n, dtype=torch.bool, device=sim.device)
        self.race.restart(everyone)
        sim.reset(position=sim.position, attitude=sim.attitude)  # battery full
        self.pilot.forget(everyone)

    def step(self) -> Outcome:
        """Flies one radio frame."""
        return self.race.step(self.pilot.sticks())


@torch.no_grad()
def test_all(
    path: Path,
    names: Sequence[str],
    n: int = 1000,
    laps: int = 10,
    given: Given = USUAL,
    circuits: Circuits | None = None,
) -> list[Raced]:
    """Tests a policy on each of these circuits with n drones, all of them at the same time: a GPU
    hardly takes longer for that than for one circuit. `circuits` are flown instead of the ones with
    these names: one for each name, or any number under a single one."""
    racers = Racers(path, circuits or load(list(names)), n * len(names), given)
    race = racers.race
    finished = failed = torch.zeros_like(race.sim.crashed)
    best_run, best_lap = (torch.full_like(race.time, torch.inf) for _ in range(2))
    fastest = torch.zeros_like(race.time)
    for frame in range(12000):
        out = racers.step()
        going = ~finished & ~failed & ~out.done
        for best, new in ((best_run, race.run_time), (best_lap, race.lap_time)):
            torch.where(going, torch.fmin(best, new), best, out=best)
        fastest = torch.maximum(fastest, race.sim.velocity.norm(dim=-1) * going)
        finished = finished | (going & (race.laps >= laps))
        failed = failed | (out.done & ~finished)
        if frame % 100 == 0 and (finished | failed).all():
            break
    raced = []
    for i, name in enumerate(names):
        its = torch.arange(len(finished), device=finished.device) % len(names) == i
        runs = best_run[its & finished]
        raced.append(
            Raced(
                name,
                n,
                laps,
                len(runs),
                runs.median().item() if len(runs) else float("nan"),
                best_run[its].min().item(),
                best_lap[its].min().item(),
                fastest[its].max().item(),
            )
        )
    return raced


def test(
    path: Path,
    circuit: str,
    n: int = 1000,
    laps: int = 10,
    given: Given = USUAL,
    circuits: Circuits | None = None,
) -> Raced:
    """The same for one circuit, or for all of `circuits` under one name."""
    return test_all(path, [circuit], n, laps, given, circuits)[0]
