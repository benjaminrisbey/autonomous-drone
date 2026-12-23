"""Teaches a policy to race round pipes, as fast as it can:

    python -m air65.train_circuit --circuits track1 --updates 3000 --out runs/track1.pt
    python -m air65.train_circuit --test runs/track1.pt --circuits track1

With --by-camera the policy only knows what the drone can see, and with --draw as well, a test draws
every picture instead of guessing what the detector would find in it.

With --random 500 it trains on 500 made-up circuits as well, and is tested on others.

There is no speed limit. Start again from a saved policy with --carry-on to go on getting faster,
and if it is interrupted, run the same command again with --resume.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from .circuit import Circuits, built, load, names, together
from .circuit_race import (
    CIRCUIT_LOOK,
    LAPS_TIMED,
    CircuitLink,
    CircuitRace,
    Starts,
    circuit_look,
)
from .evaluate import UNSEEN
from .fast import FastSim
from .joint_sight import JointSight
from .params import AIR65
from .policy import Policy
from .ppo import DISCOUNT, ENTROPY, Budget, Crashes, Env, Learner, load_progress
from .race import Outcome
from .random_circuits import random_built, random_circuits
from .real import EXACT, REAL, Conditions, LearnedPilot, assorted

# Rewards. Metres flown along the guide earn one each, so that whoever is quicker earns more.
GATE = 0.5
SPIN = -0.00002  # per (rad/s)^2, each frame: enough against needless spinning, little against flips
JERKY = -0.002  # per unit^2 the action changes, each frame
FLIGHT_S = 8.0
LAST_CRASH = -5.0


class CircuitEnv(Env):
    race: CircuitRace

    def __init__(self, race: CircuitRace, link: CircuitLink | JointSight, first_crash: float):
        self._look, self._earn = torch.compile(circuit_look), torch.compile(_earn)
        super().__init__(race, link, first_crash, FLIGHT_S)

    def truth(self) -> Tensor:
        sim = self.race.sim
        return self._look(self.race.mine, sim, self.race.next_gate, sim.position, sim.velocity)

    def before(self) -> tuple[Tensor, ...]:
        return (self.race.to_go,)

    def reward(self, before: tuple[Tensor, ...], action: Tensor, last: Tensor, out: Outcome):
        (to_go,), race = before, self.race
        # Whoever went through the gate has none of that leg left.
        left = torch.where(out.passed, 0.0, race.to_go)
        return self._earn(to_go - left, race.sim.rate, action - last, out, self.crash)


def _earn(closer: Tensor, rate: Tensor, change: Tensor, out: Outcome, crash: Tensor) -> Tensor:
    return (
        closer
        + GATE * out.passed
        + crash * out.crashed
        + SPIN * rate.square().sum(-1)
        + JERKY * change.square().sum(-1)
    )


def train(
    circuits: list[str],
    budget: Budget,
    drones: int,
    seed: int,
    out: Path,
    carry_on: Path | None = None,
    conditions: Conditions = REAL,
    last_crash: float = LAST_CRASH,
    entropy: float = ENTROPY,
    resume: bool = False,
    by_camera: bool = False,
    discount: float = DISCOUNT,
    made_up: int = 0,
) -> Policy:
    """Saves to `out` every ten seconds. `carry_on` starts from a saved policy, and with the full
    cost for a crash. `made_up` is how many random circuits to add."""
    settings = repr(
        (
            circuits,
            budget,
            drones,
            seed,
            carry_on,
            conditions,
            last_crash,
            entropy,
            by_camera,
            discount,
            made_up,
        )
    )
    saved = load_progress(out, settings) if resume else None
    device = "cuda"
    torch.set_float32_matmul_precision("high")
    fresh_seed = seed + 7919 * (saved.updates if saved else 0)  # not the same chances again
    torch.manual_seed(fresh_seed)
    policy = Policy.load(carry_on, CIRCUIT_LOOK) if carry_on else Policy(look=CIRCUIT_LOOK)
    policy = policy.to(device)
    race = CircuitRace(
        FastSim(AIR65 if conditions == EXACT else assorted(AIR65, drones, seed), drones),
        _tracks(circuits, made_up, seed).to(device),
        seed=fresh_seed,
    )
    crashes = Crashes(last=last_crash)
    if carry_on:
        crashes = Crashes(first=last_crash, last=last_crash)
    kind = JointSight if by_camera else CircuitLink
    link = kind(race, policy.history, conditions, fresh_seed)
    env = CircuitEnv(race, link, crashes.first)
    Learner(env, policy, out, settings, saved, entropy, discount).learn(budget, crashes)
    return policy


def _tracks(circuits: list[str], made_up: int, seed: int) -> Circuits:
    """The named ones, and any made-up ones. The drones share them out evenly, so the
    named ones are in it often enough for a fifth of the drones."""
    named = built(circuits)
    if made_up:
        named = named * max(1, made_up // (4 * len(named)))
    return together(named + random_built(made_up, seed))


@dataclass(frozen=True)
class Raced:
    circuit: str
    drones: int
    laps: int
    finished: int
    run_s: float  # LAPS_TIMED laps in a row: the middle one of the finishers' best
    best_run_s: float  # and the quickest of all
    best_lap_s: float
    fastest_mps: float

    def __str__(self) -> str:
        return (
            f"{self.circuit}: {self.finished} of {self.drones} flew {self.laps} clean laps. "
            f"{LAPS_TIMED} laps in a row take {self.run_s:.2f} s, {self.best_run_s:.2f} s at best. "
            f"Best lap {self.best_lap_s:.2f} s, top speed {self.fastest_mps:.1f} m/s."
        )


class Racers:
    """A policy flying drones unlike any it trained with, from a standstill with full batteries."""

    def __init__(
        self,
        path: Path,
        circuits: Circuits,
        n: int,
        conditions: Conditions = REAL,
        seed: int = UNSEEN,
        sight: type = CircuitLink,  # what stands between it and the drones
        **more,  # for that
    ):
        drone = AIR65 if conditions == EXACT else assorted(AIR65, n, seed)
        sim = FastSim(drone, n)
        self.race = CircuitRace(sim, circuits.to(sim.device), starts=Starts(1.0), seed=seed)
        policy = Policy.load(path, CIRCUIT_LOOK)
        self.pilot = LearnedPilot(self.race, policy, conditions, seed, sight, **more)
        everyone = torch.ones(n, dtype=torch.bool, device=sim.device)
        self.race.restart(everyone)
        sim.reset(position=sim.position, attitude=sim.attitude)  # battery full
        self.pilot.forget(everyone)

    def step(self) -> Outcome:
        """Flies one radio frame."""
        return self.race.step(self.pilot.sticks())


@torch.no_grad()
def test(
    path: Path,
    circuit: str,
    n: int = 1000,
    laps: int = 10,
    conditions: Conditions = REAL,
    seed: int = UNSEEN,
    circuits: Circuits | None = None,
    **more,  # for Racers
) -> Raced:
    racers = Racers(path, circuits or load([circuit]), n, conditions, seed, **more)
    race = racers.race
    device = race.sim.device
    finished, failed = (torch.zeros(n, dtype=torch.bool, device=device) for _ in range(2))
    best_run, best_lap = (torch.full((n,), torch.inf, device=device) for _ in range(2))
    fastest = torch.zeros((), device=device)
    for frame in range(12000):
        out = racers.step()
        going = ~finished & ~failed & ~out.done
        for best, new in ((best_run, race.run_time), (best_lap, race.lap_time)):
            torch.where(going, torch.fmin(best, new), best, out=best)
        fastest = torch.maximum(fastest, (race.sim.velocity.norm(dim=-1) * going).max())
        finished |= going & (race.laps >= laps)
        failed |= out.done & ~finished
        if frame % 100 == 0 and (finished | failed).all():
            break
    run = best_run[finished].median().item() if finished.any() else float("nan")
    return Raced(
        circuit,
        n,
        laps,
        int(finished.sum()),
        run,
        best_run.min().item(),
        best_lap.min().item(),
        fastest.item(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--circuits", nargs="+", choices=names(), default=names())
    parser.add_argument("--random", type=int, default=0, help="made-up circuits to add")
    parser.add_argument("--updates", type=int, default=3000)
    parser.add_argument("--drones", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--carry-on", type=Path, help="start from this saved policy")
    parser.add_argument("--exact", action="store_true", help="no delays, errors or differences")
    parser.add_argument("--crash", type=float, default=LAST_CRASH, help="reward for a crash")
    parser.add_argument("--entropy", type=float, default=ENTROPY, help="how much to try things out")
    parser.add_argument(
        "--discount", type=float, default=DISCOUNT, help="what a reward is worth a frame later"
    )
    parser.add_argument("--by-camera", action="store_true", help="know only what it can see")
    parser.add_argument("--draw", action="store_true", help="test by drawing, with 64 drones")
    parser.add_argument("--resume", action="store_true", help="go on if it was interrupted")
    parser.add_argument("--out", type=Path, default=Path("runs/circuit.pt"))
    parser.add_argument("--test", type=Path, help="only test this saved policy")
    args = parser.parse_args()
    conditions = EXACT if args.exact else REAL
    if not args.test:
        train(
            args.circuits,
            Budget(updates=args.updates),
            args.drones,
            args.seed,
            args.out,
            args.carry_on,
            conditions,
            args.crash,
            args.entropy,
            args.resume,
            args.by_camera,
            args.discount,
            args.random,
        )
    camera = {"sight": JointSight, "draw": args.draw} if args.by_camera or args.draw else {}
    n = 64 if args.draw else 1000
    for circuit in args.circuits:
        raced = test(args.test or args.out, circuit, n, conditions=conditions, **camera)
        print(raced, flush=True)
    if args.random:
        unseen = random_circuits(200, UNSEEN)
        print(
            test(
                args.test or args.out, "unseen", n, conditions=conditions, circuits=unseen, **camera
            )
        )


if __name__ == "__main__":
    main()
