"""Races a trained policy round circuits of pipes, and says how it did."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import override

import torch
from torch import Tensor

from air65.physics.fast import quickest
from air65.physics.params import AIR65, Drone, Value
from air65.pilots.circuit_link import CIRCUIT_LOOK, CircuitLink
from air65.pilots.policy import Policy
from air65.pilots.real import REAL, Conditions, LearnedPilot, MakesLink, fleet
from air65.tracks.circuit import Circuits, load
from air65.tracks.circuit_race import LAPS_TIMED, CircuitRace, Starts
from air65.tracks.layouts import about
from air65.tracks.layouts import names as with_layouts
from air65.tracks.race import Outcome

from .details import Details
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
    details: Details | None = None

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


class Watched:
    """What the details of a test need to have been noted while its drones flew, for each drone."""

    def __init__(self, race: CircuitRace) -> None:
        self.race = race
        like, whole = race.time, race.laps
        self.crashed = torch.zeros_like(race.sim.crashed)
        self.gate, self.lap = torch.zeros_like(whole), torch.zeros_like(whole)  # it ended at, in
        self.laps_s = torch.full((len(like), LAPS_TIMED), torch.nan).to(like)  # of its best run
        self.best_lap = torch.zeros_like(whole)  # which of its laps was its best
        self.best_lap_mps = torch.zeros_like(like)  # its top speed in that one
        self._lap_mps = torch.zeros_like(like)  # its top speed so far in the lap that it flies

    def step(self, out: Outcome, going: Tensor, best_run: Tensor, best_lap: Tensor) -> None:
        """After a radio frame. `going` are the drones that still fly, and the bests are those of
        before this frame."""
        race, ends = self.race, ~going & out.done & (self.gate == 0)
        self.crashed |= ends & out.crashed
        self.gate = torch.where(ends, race.next_gate + 1, self.gate)
        self.lap = torch.where(ends, race.laps + 1, self.lap)

        speed = race.sim.velocity.norm(dim=-1)
        self._lap_mps = torch.maximum(self._lap_mps, speed)
        quicker = going & (race.lap_time < best_lap)
        self.best_lap = torch.where(quicker, race.laps, self.best_lap)
        self.best_lap_mps = torch.where(quicker, self._lap_mps, self.best_lap_mps)
        begins = out.passed & (race.next_gate == 1)  # a lap goes from gate 0 to gate 0
        self._lap_mps = torch.where(begins, speed, self._lap_mps)

        laps = -race.starts_of_laps.diff(dim=1).flip(1)  # the starts are kept latest first
        ahead = going & (race.run_time < best_run)
        self.laps_s = torch.where(ahead[:, None], laps, self.laps_s)

    def details(
        self,
        name: str,
        its: Tensor,
        finished: Tensor,
        best_run: Tensor,
        best_lap: Tensor,
        alike: bool,
    ) -> Details:
        """Of the drones in `its`. `alike` says whether they all flew the same circuit: a gate's
        number means nothing across several."""
        runs = best_run[its & finished]
        ended = its & ~finished
        at = self.gate[ended & (self.gate > 0)]
        gate = int(at.mode().values) if alike and len(at) else None
        known = about(name)["records"].values() if name in with_layouts() else ()
        human = float(min(known)) if known else None
        spread = [None] * 3
        if len(runs):
            quarters = torch.tensor([0.25, 0.75, 1.0]).to(runs)
            spread = [round(s, 3) for s in runs.quantile(quarters).tolist()]
        run_by, lap_by = (
            int(torch.where(its, best, torch.inf).argmin()) for best in (best_run, best_lap)
        )
        ran, lapped = bool(best_run[run_by].isfinite()), bool(best_lap[lap_by].isfinite())
        return Details(
            circuit=name,
            crashed=int((ended & self.crashed).sum()),
            first_lap=int((ended & (self.lap == 1)).sum()),
            gate=gate,
            at_gate=0 if gate is None else int((at == gate).sum()),
            quarter_s=spread[0],
            three_quarters_s=spread[1],
            slowest_s=spread[2],
            human_s=human,
            beat_human=None if human is None else int((runs < human).sum()),
            fastest_laps_s=[round(s, 3) for s in self.laps_s[run_by].tolist()] if ran else [],
            fastest_finished=ran and bool(finished[run_by]),
            best_lap=int(self.best_lap[lap_by]) if lapped else None,
            best_lap_mps=round(float(self.best_lap_mps[lap_by]), 2) if lapped else None,
            best_lap_finished=lapped and bool(finished[lap_by]),
        )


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
    fastest, watched = torch.zeros_like(race.time), Watched(race)
    for frame in range(12000):
        out = racers.step()
        going = ~finished & ~failed & ~out.done
        watched.step(out, going, best_run, best_lap)
        for best, new in ((best_run, race.run_time), (best_lap, race.lap_time)):
            torch.where(going, torch.fmin(best, new), best, out=best)
        fastest = torch.maximum(fastest, race.sim.velocity.norm(dim=-1) * going)
        finished = finished | (going & (race.laps >= laps))
        failed = failed | (out.done & ~finished)
        if frame % 100 == 0 and (finished | failed).all():
            break
    raced, alike = [], circuits is None or len(circuits) == len(names)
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
                watched.details(name, its, finished, best_run, best_lap, alike),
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
