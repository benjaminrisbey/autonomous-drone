"""Teaches a policy to race round pipes, as fast as it can:

    python -m air65.train_circuit --circuits track1 --updates 3000 --out runs/track1.pt
    python -m air65.train_circuit --test runs/track1.pt --circuits track1

With --by-camera the policy only knows what the drone can see, and with --draw as well, a test draws
every picture instead of guessing what the detector would find in it.

With --random 500 it trains on 500 made-up circuits as well, and is tested on others. With --hard
those are closer to what people race.

For a real drone, say whose flight controller settings it has and how late its video and sticks may
be, in training and in tests alike. The longer the delays, the more it has to remember:

    ... --tune air65-ii-racing --video 3 6 --sticks 1 3 --remember 12 --camera-deg 35

There is no speed limit. Start again from a saved policy with --carry-on to go on getting faster,
and if it is interrupted, run the same command again with --resume.
"""

import argparse
from dataclasses import dataclass, replace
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
from .eyes import Draw
from .fast import FastSim, quickest
from .joint_sight import JointSight
from .params import AIR65, TUNES, Drone
from .policy import HISTORY, Policy
from .ppo import DISCOUNT, ENTROPY, Budget, Crashes, Env, Learner, load_progress
from .race import Outcome
from .random_circuits import HARD, PLAIN, Kind, random_built, random_circuits
from .real import EXACT, REAL, Conditions, LearnedPilot, assorted
from .settings import Settings, described

# Rewards. Metres flown along the guide earn one each, so that whoever is quicker earns more.
GATE = 0.5
SPIN = -0.00002  # per (rad/s)^2, each frame: enough against needless spinning, little against flips
JERKY = -0.002  # per unit^2 the action changes, each frame
MOST_DOUBT_M = 0.5  # being unsure of its position costs no more than this much doubt does
FLIGHT_S = 8.0
LAST_CRASH = -5.0


class CircuitEnv(Env):
    race: CircuitRace

    def __init__(
        self,
        race: CircuitRace,
        link: CircuitLink | JointSight,
        first_crash: float,
        unsure: float = 0.0,  # reward a second for each metre of doubt about its position
    ):
        self._look, self._earn = torch.compile(circuit_look), torch.compile(_earn)
        self.unsure = unsure * race.sim.stick_dt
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
        earned = self._earn(to_go - left, race.sim.rate, action - last, out, self.crash)
        if self.unsure:
            earned = earned + self.unsure * self.link.filter.doubt.clamp(max=MOST_DOUBT_M)
        return earned


def _earn(closer: Tensor, rate: Tensor, change: Tensor, out: Outcome, crash: Tensor) -> Tensor:
    return (
        closer
        + GATE * out.passed
        + crash * out.crashed
        + SPIN * rate.square().sum(-1)
        + JERKY * change.square().sum(-1)
    )


@dataclass(frozen=True)
class Lesson:
    """All that decides what a policy learns. A training can only be resumed with the same."""

    circuits: tuple[str, ...]
    made_up: int = 0  # random circuits to add
    hard: bool = False  # and those as hard as real ones
    updates: int = 3000
    drones: int = 16384
    seed: int = 0
    carry_on: Path | None = None  # a saved policy to start from, with the full cost for a crash
    remember: int | None = None  # of its last actions, if not as many as it did or HISTORY
    tune: str = "simulator"  # one of TUNES
    conditions: Conditions = REAL
    by_camera: bool = False  # it knows only what the filter works out from the joints it sees
    look_ahead: bool = False  # tell it where it will be when its actions take effect
    last_crash: float = LAST_CRASH
    unsure: float = 0.0  # reward a second for each metre of doubt about its position
    standing: float = Starts.standing  # share of flights that start from the floor, as races do
    entropy: float = ENTROPY  # how much to try things out
    discount: float = DISCOUNT  # what a reward is worth a frame later

    def policy(self) -> Policy:
        """As it is before the first update."""
        if self.carry_on:
            policy = Policy.load(self.carry_on, CIRCUIT_LOOK)
            policy = policy.remembering(self.remember) if self.remember else policy
        else:
            policy = Policy(self.remember or HISTORY, look=CIRCUIT_LOOK)
        policy.looks_ahead |= self.look_ahead
        return policy

    @property
    def kind(self) -> Kind:
        return HARD if self.hard else PLAIN

    def tracks(self) -> Circuits:
        """The named ones, and any made-up ones. The drones share them out evenly, so the
        named ones are in it often enough for a fifth of the drones."""
        named = built(self.circuits)
        if self.made_up:
            named = named * max(1, self.made_up // (4 * len(named)))
        return together(named + random_built(self.made_up, self.seed, self.kind))

    def race(self, seed: int) -> CircuitRace:
        sim = FastSim(
            _drones(tuned(self.tune), self.drones, self.conditions, self.seed), self.drones
        )
        starts = Starts(self.standing)
        return CircuitRace(sim, self.tracks().to(sim.device), starts=starts, seed=seed)


def tuned(tune: str) -> Drone:
    """An Air65 with these flight controller settings: of TUNES, or a file with a drone's own. A
    setup file for remote.py also has what else is known of it."""
    if tune in TUNES:
        return replace(AIR65, controller=TUNES[tune])
    if tune.endswith(".toml"):
        return described(Path(tune))
    return replace(AIR65, controller=Settings.load(Path(tune)).controller())


def _tune(told: str) -> str:
    """For argparse, so that a bad name or file is noticed before anything starts."""
    try:
        tuned(told)
    except (OSError, ValueError) as error:
        raise argparse.ArgumentTypeError(f"{told} is no name or settings file: {error}") from error
    return told


def _drones(drone: Drone, n: int, conditions: Conditions, seed: int) -> Drone:
    return drone if conditions == EXACT else assorted(drone, n, seed)


def train(
    lesson: Lesson, out: Path, resume: bool = False, keep_history: Path | None = None
) -> Policy:
    """Saves to `out` every ten seconds. `resume` picks up a training that was interrupted, if there
    is one. `keep_history` is a file for copies of the policy along the way, for live.py to show."""
    settings = repr(lesson)
    saved = load_progress(out, settings) if resume else None
    torch.set_float32_matmul_precision("high")
    # So that resuming doesn't repeat the same chances.
    seed = lesson.seed + 7919 * (saved.updates if saved else 0)
    torch.manual_seed(seed)
    policy, race = lesson.policy(), lesson.race(seed)
    policy = policy.to(race.sim.device)
    link = (JointSight if lesson.by_camera else CircuitLink)(
        race, policy.history, lesson.conditions, seed, looks_ahead=bool(policy.looks_ahead)
    )
    crashes = Crashes(last=lesson.last_crash)
    if lesson.carry_on:
        crashes = Crashes(first=lesson.last_crash, last=lesson.last_crash)
    env = CircuitEnv(race, link, crashes.first, lesson.unsure)
    learner = Learner(env, policy, out, settings, saved, lesson.entropy, lesson.discount)
    budget = Budget(updates=lesson.updates)
    if keep_history:
        learner.learn_and_keep(budget, crashes, keep_history)
    else:
        learner.learn(budget, crashes)
    return policy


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
        drone: Drone = AIR65,
        sight: type = CircuitLink,  # what stands between it and the drones
        device: str = "cuda",
        **more,  # for that
    ):
        sim = quickest(_drones(drone, n, conditions, seed), n, device)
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


def add_drone_options(parser: argparse.ArgumentParser) -> None:
    """What the drone is like, and what stands between it and the policy."""
    parser.add_argument(
        "--tune",
        type=_tune,
        default="simulator",
        help=f"whose flight controller settings: {', '.join(TUNES)}, or a file with what a "
        "drone's `diff all` printed",
    )
    parser.add_argument("--exact", action="store_true", help="no delays, errors or differences")
    for name, usual in (("--video", REAL.video_frames), ("--sticks", REAL.stick_frames)):
        parser.add_argument(
            name,
            type=int,
            nargs=2,
            default=usual,
            metavar=("LEAST", "MOST"),
            help="how late they may be, in frames of 10 ms",
        )
    parser.add_argument(
        "--measured-to",
        type=float,
        help="how far out the measured delay of each drone may be, in frames; else it is unknown",
    )
    parser.add_argument("--by-camera", action="store_true", help="know only what it can see")
    parser.add_argument(
        "--camera-deg", type=float, default=REAL.camera_deg, help="how far up its camera looks"
    )


def conditions_from(args: argparse.Namespace) -> Conditions:
    if args.exact:
        return EXACT
    return replace(
        REAL,
        video_frames=tuple(args.video),
        stick_frames=tuple(args.sticks),
        camera_deg=args.camera_deg,
        measured_to=args.measured_to,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    usual = Lesson(tuple(names()))
    parser.add_argument("--circuits", nargs="+", choices=names(), default=usual.circuits)
    parser.add_argument("--random", type=int, default=0, help="made-up circuits to add")
    parser.add_argument("--hard", action="store_true", help="make those as hard as real ones")
    parser.add_argument("--updates", type=int, default=usual.updates)
    parser.add_argument("--drones", type=int, default=usual.drones)
    parser.add_argument("--seed", type=int, default=usual.seed)
    parser.add_argument("--carry-on", type=Path, help="start from this saved policy")
    parser.add_argument("--remember", type=int, help="how many of its last actions it is told")
    parser.add_argument(
        "--look-ahead",
        action="store_true",
        help="tell it where it will be when its actions take effect; without --by-camera, that is "
        "the same as no delays",
    )
    add_drone_options(parser)
    parser.add_argument("--crash", type=float, default=usual.last_crash, help="reward for a crash")
    parser.add_argument(
        "--unsure",
        type=float,
        default=usual.unsure,
        help="reward a second for each metre that it is unsure of its position, such as -3; "
        "only with --by-camera",
    )
    parser.add_argument(
        "--standing",
        type=float,
        default=usual.standing,
        help="share of flights that start from the floor; the others start on the way",
    )
    parser.add_argument(
        "--entropy", type=float, default=usual.entropy, help="how much to try things out"
    )
    parser.add_argument(
        "--discount",
        type=float,
        default=usual.discount,
        help="what a reward is worth a frame later",
    )
    parser.add_argument("--resume", action="store_true", help="go on if it was interrupted")
    parser.add_argument("--keep-history", type=Path, help="also keep copies along the way here")
    parser.add_argument("--out", type=Path, default=Path("runs/circuit.pt"))
    parser.add_argument("--test", type=Path, help="only test this saved policy")
    parser.add_argument("--draw", action="store_true", help="test by drawing, with 64 drones")
    return parser


def _lesson(args: argparse.Namespace) -> Lesson:
    return Lesson(
        circuits=tuple(args.circuits),
        made_up=args.random,
        hard=args.hard,
        updates=args.updates,
        drones=args.drones,
        seed=args.seed,
        carry_on=args.carry_on,
        remember=args.remember,
        tune=args.tune,
        conditions=conditions_from(args),
        by_camera=args.by_camera,
        look_ahead=args.look_ahead,
        last_crash=args.crash,
        unsure=args.unsure,
        standing=args.standing,
        entropy=args.entropy,
        discount=args.discount,
    )


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    if args.unsure and not args.by_camera:
        parser.error("--unsure needs --by-camera: else it is told where it is")
    lesson = _lesson(args)
    if not args.test:
        train(lesson, args.out, args.resume, args.keep_history)
    like_that = {"n": 64 if args.draw else 1000, "conditions": lesson.conditions}
    like_that["drone"] = tuned(lesson.tune)
    if args.by_camera or args.draw:
        like_that |= {"sight": JointSight, "draw": Draw.ALL if args.draw else Draw.NONE}
    for circuit in lesson.circuits:
        print(test(args.test or args.out, circuit, **like_that), flush=True)
    if lesson.made_up:
        unseen = random_circuits(200, UNSEEN, lesson.kind)
        print(test(args.test or args.out, "unseen", circuits=unseen, **like_that))


if __name__ == "__main__":
    main()
