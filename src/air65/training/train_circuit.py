"""Teaches a policy to race round pipes, as fast as it can:

    air65 train-circuit --circuits track1 --updates 3000 --out runs/track1.pt
    air65 train-circuit --test runs/track1.pt --circuits track1

With --by-camera the policy only knows what the drone can see, and with --draw as well, a test draws
every picture instead of guessing what the detector would find in it.

With --random 500 it trains on 500 made-up circuits as well, and is tested on others. With --hard
those are closer to what people race.

For a real drone, say whose flight controller settings it has and how late its video and sticks may
be, in training and in tests alike. The longer the delays, the more it has to remember:

    ... --tune air65-ii-racing --video 3 6 --sticks 1 3 --remember 12 --camera-deg 35

There is no speed limit, unless --pace sets one. Start again from a saved policy with --carry-on to
go on getting faster, and if it is interrupted, run the same command again with --resume.
"""

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import override

import torch
from torch import Tensor

from air65.navigation.eyes import Draw
from air65.navigation.joint_sight import JointSight
from air65.navigation.sight import FIT, UNSURE_S
from air65.physics.fast import FastSim
from air65.pilots.circuit_link import CircuitLink, circuit_look
from air65.pilots.options import add_drone_options, conditions_from, tuned
from air65.pilots.policy import HISTORY, Policy, Wants, to_action
from air65.pilots.real import REAL, Conditions, fleet
from air65.tracks.circuit import Circuits, built, together
from air65.tracks.circuit_race import PATIENCE_S, CircuitRace, Outcome, Starts
from air65.tracks.layouts import PRACTISED, names
from air65.tracks.random_circuits import HARD, PLAIN, Kind, random_built, random_circuits
from air65.trials.racers import UNSEEN, Given, test, test_all
from air65.vision.detector import SURE
from air65.vision.real_rooms import RealRooms

from .figures import (
    DISCOUNT,
    DRONES,
    ENOUGH_AIR_M,
    ENTROPY,
    GATE,
    JERKY,
    LAST_CRASH,
    LAST_SPREAD,
    MISSED_S,
    MOST_DOUBT_M,
    SPIN,
    TOO_FAST,
    Crashes,
)
from .ppo import Budget, Env, Learner, load_progress
from .rival import FellBehind, Rival
from .saving import alone, new_name

NEVER_UNSURE = "only a policy that flies by camera is unsure of its position: else it is told it"
FLIGHT_S = 8.0


class CircuitEnv(Env):
    """Races round the pipes of circuits."""

    def __init__(
        self,
        race: CircuitRace,
        link: CircuitLink | JointSight,
        first_crash: float,
        unsure: float = 0.0,  # reward a second for each metre of doubt about its position
        pace: float | None = None,  # m/s: flying faster costs reward
        close: float = 0.0,  # reward for each metre flown right beside a pipe
        missed: float = 0.0,  # reward for not getting through the next gate in time
        guarded: bool = False,  # and for getting lost, which then ends the flight too
        waits_s: float = 0.0,  # the longest a drone on the floor is kept there first
    ) -> None:
        if (unsure or guarded) and not isinstance(link, JointSight):
            raise ValueError(NEVER_UNSURE)
        self._look, self._earn = torch.compile(circuit_look), torch.compile(_earn)
        self.unsure = unsure * race.sim.stick_dt
        self.pace, self.too_fast = pace, TOO_FAST * race.sim.stick_dt
        self.close, self.missed = close * race.sim.stick_dt, missed
        self.guarded = guarded
        self.lost_s = torch.zeros_like(race.time)  # since a picture last agreed
        self.waits_s, self.wait_s = waits_s, torch.zeros_like(race.time)
        if waits_s:
            self.wait_s = waits_s * torch.rand_like(race.time)
        super().__init__(race, link, first_crash, FLIGHT_S)

    @property
    def sight(self) -> JointSight:
        """What stands between the race and the policy, if that flies by camera: only then is
        there any doubt about where a drone is."""
        if not isinstance(self.link, JointSight):
            raise ValueError(NEVER_UNSURE)
        return self.link

    @override
    def truth(self) -> Tensor:
        sim = self.race.sim
        return self._look(self.race.mine, sim, self.race.next_gate, sim.position, sim.velocity)

    @override
    @torch.no_grad()
    def step(self, action: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """A real drone looks where it stands before it takes off (SeeingPilot), and by then it is
        surer of its place than one that starts at once. With `waits_s` these wait too."""
        if self.waits_s:
            race = self.race
            idle = to_action(torch.zeros_like(action))
            waiting = race.sim.on_ground & (race.time < self.wait_s)
            action = torch.where(waiting[:, None], idle, action)
            self.held = waiting
        moved = super().step(action)
        if self.waits_s:
            # Whoever has just been put back waits for another while.
            again = self.waits_s * torch.rand_like(self.wait_s)
            self.wait_s = torch.where(self.race.time == 0.0, again, self.wait_s)
        return moved

    @override
    def judged(self, out: Outcome) -> Outcome:
        """With `guarded`, being lost ends a flight as the guard of a real drone ends it
        (flight/remote.py), and costs as much as a missed gate."""
        if not self.guarded:
            return out
        sight, frame_s = self.sight, self.race.sim.stick_dt
        lost_s = self.lost_s + frame_s
        if sight.found:
            found, taken = sight.found
            seen = (found.sure > SURE).sum(-1)
            agrees = taken & (sight.filter.used >= (FIT * seen).clamp(min=2.0))
            lost_s = lost_s.masked_fill(agrees, 0.0)
        # A flight that has just begun is not lost yet.
        self.lost_s = lost_s.masked_fill(self.race.time < 1.5 * frame_s, 0.0)
        return replace(out, gave_up=out.gave_up | ((self.lost_s > UNSURE_S) & ~out.crashed))

    @override
    def before(self) -> tuple[Tensor, ...]:
        return (self.race.to_go,)

    @override
    def reward(
        self, before: tuple[Tensor, ...], action: Tensor, last: Tensor, out: Outcome
    ) -> Tensor:
        (to_go,), race = before, self.race
        # Whoever went through the gate has none of that leg left.
        left = torch.where(out.passed, 0.0, race.to_go)
        earned = self._earn(to_go - left, race.sim.rate, action - last, out, self.crash)
        if self.unsure:
            earned = earned + self.unsure * self.sight.filter.doubt.clamp(max=MOST_DOUBT_M)
        if self.pace is not None:
            speed = race.sim.velocity.norm(dim=-1)
            earned = earned + self.too_fast * (speed - self.pace).clamp(min=0.0)
        if self.close:
            earned = earned + self.close * _closeness(
                race.air(race.sim.position), race.sim.velocity
            )
        if self.missed:
            earned = earned + self.missed * out.gave_up
        return earned


def _closeness(air: Tensor, velocity: Tensor) -> Tensor:
    """Metres a second that count as flown right beside a pipe: all of them where it touches one,
    a quarter of them with half of ENOUGH_AIR_M left. By the metre, so that it doesn't pay to hurry
    past."""
    return (1 - air / ENOUGH_AIR_M).clamp(0.0, 1.0).square() * velocity.norm(dim=-1)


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
    drones: int = DRONES
    seed: int = 0
    carry_on: Path | None = None  # a saved policy to start from, with the full cost for a crash
    remember: int | None = None  # of its last actions, if not as many as it did or HISTORY
    tune: str = "simulator"  # one of TUNES
    conditions: Conditions = REAL
    by_camera: bool = False  # it knows only what the filter works out from the joints it sees
    look_ahead: bool = False  # tell it where it will be when its actions take effect
    know_itself: bool = False  # and what the filter works out about its own drone
    last_crash: float = LAST_CRASH
    unsure: float = 0.0  # reward a second for each metre of doubt about its position
    pace: float | None = None  # m/s: flying faster than this costs reward
    close: float = 0.0  # reward for each metre flown right beside a pipe
    missed: float = 0.0  # reward for not getting through the next gate within MISSED_S
    guarded: bool = False  # and for getting lost, which would end a real flight
    standing: float = Starts.standing  # share of flights that start from the floor, as races do
    start_off: tuple[float, float] = (0.0, 0.0)  # and up to how far from the spot, m and degrees
    waits_s: float = 0.0  # and the longest they are kept there before they may take off
    entropy: float = ENTROPY  # how much to try things out
    last_spread: float = LAST_SPREAD  # and the most it may do so in the second half
    discount: float = DISCOUNT  # what a reward is worth a frame later

    def policy(self) -> Policy:
        """As it is before the first update."""
        if self.carry_on:
            policy = Policy.load(self.carry_on)
            policy = policy.remembering(self.remember) if self.remember else policy
        else:
            policy = Policy(self.remember or HISTORY)
        policy.looks_ahead |= self.look_ahead
        return policy.knowing_itself() if self.know_itself else policy

    @property
    def patience_s(self) -> float:
        """How long a drone may take to the next gate, after its first one."""
        return MISSED_S if self.missed else PATIENCE_S

    @property
    def kind(self) -> Kind:
        return HARD if self.hard else PLAIN

    def tracks(self) -> Circuits:
        """The named ones, and any made-up ones. The drones share them out evenly, so the
        named ones are in it often enough for a fifth of the drones."""
        named = built(list(self.circuits))
        if self.made_up:
            named = named * max(1, self.made_up // (4 * len(named)))
        return together(named + random_built(self.made_up, self.seed, self.kind))

    def race(self, seed: int) -> CircuitRace:
        sim = FastSim(fleet(tuned(self.tune), self.drones, self.conditions, self.seed), self.drones)
        off_m, off_deg = self.start_off
        starts = Starts(self.standing, off_m=off_m, off_deg=off_deg)
        tracks = self.tracks().to(sim.device)
        return CircuitRace(sim, tracks, patience_s=self.patience_s, starts=starts, seed=seed)


def train(
    lesson: Lesson,
    out: Path,
    resume: bool = False,
    rival: Rival | None = None,
) -> Policy:
    """Saves to `out` every ten seconds. `resume` picks up a training that was interrupted, if there
    is one, and without it there may be none of that name. Raises FellBehind if it
    falls far behind `rival`."""
    if not resume:
        new_name(out)
    settings = repr(lesson)
    saved = load_progress(out, settings) if resume else None
    torch.set_float32_matmul_precision("high")
    # So that resuming doesn't repeat the same chances.
    seed = lesson.seed + 7919 * (saved.updates if saved else 0)
    torch.manual_seed(seed)
    policy, race = lesson.policy(), lesson.race(seed)
    policy = policy.to(race.sim.device)
    kind = JointSight if lesson.by_camera else CircuitLink
    link = kind(race, policy.wants, lesson.conditions, seed)
    crashes = Crashes(last=lesson.last_crash)
    if lesson.carry_on:
        crashes = Crashes(first=lesson.last_crash, last=lesson.last_crash)
    costs = lesson.unsure, lesson.pace, lesson.close, lesson.missed, lesson.guarded, lesson.waits_s
    env = CircuitEnv(race, link, crashes.first, *costs)
    how = lesson.entropy, lesson.discount, lesson.last_spread
    learner = Learner(env, policy, out, settings, saved, *how, rival)
    budget = Budget(updates=lesson.updates)
    learner.learn(budget, crashes)
    return policy


def in_real_rooms(
    race: CircuitRace, wants: Wants, conditions: Conditions, seed: int, rooms: RealRooms
) -> JointSight:
    """Flying by camera, with every picture drawn in one of these rooms."""
    sight = JointSight(race, wants, conditions, seed, Draw.ALL)
    sight.eyes.move_to(rooms)
    return sight


def _parser() -> argparse.ArgumentParser:
    # Whole names only: a batch for another computer looks its options up by them.
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    usual = Lesson(PRACTISED)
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
    parser.add_argument(
        "--know-itself",
        action="store_true",
        help="tell it what the filter works out about its own drone, such as how strong it is; "
        "only with --by-camera",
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
        "--pace",
        type=float,
        default=usual.pace,
        metavar="MPS",
        help="make flying faster than this cost reward, for a pilot that is easier on its drone",
    )
    parser.add_argument(
        "--close",
        type=float,
        default=usual.close,
        help="reward for each metre flown right beside a pipe, such as -2, and less of it the more "
        f"air there is, up to {100 * ENOUGH_AIR_M:.0f} cm",
    )
    parser.add_argument(
        "--missed",
        type=float,
        default=usual.missed,
        help="reward for flying past a gate, such as -15: for not getting through the next one "
        f"within {MISSED_S:g} s, where the flight then ends. Without it that costs nothing",
    )
    parser.add_argument(
        "--guarded",
        action="store_true",
        help=f"also end a flight when no picture has fitted for {UNSURE_S:g} s, as the guard of a "
        "real drone does, at the cost of --missed; only with --by-camera",
    )
    parser.add_argument(
        "--standing",
        type=float,
        default=usual.standing,
        help="share of flights that start from the floor; the others start on the way",
    )
    parser.add_argument(
        "--start-off",
        type=float,
        nargs=2,
        default=usual.start_off,
        metavar=("M", "DEG"),
        help="put the drones that start from the floor down up to so far from the spot of their "
        "track, and turned by up to so much either way, such as 1 90",
    )
    parser.add_argument(
        "--waits",
        type=float,
        default=usual.waits_s,
        metavar="SECONDS",
        help="keep the drones that start from the floor there for up to so long first, as a real "
        "one looks where it stands before it takes off, such as 0.6",
    )
    parser.add_argument(
        "--entropy", type=float, default=usual.entropy, help="how much to try things out"
    )
    parser.add_argument(
        "--last-spread",
        type=float,
        default=usual.last_spread,
        help="how far its sticks may be from what it means to do, by chance, in the second half: "
        "0.1 is little, so that it practises flying as it will in a race",
    )
    parser.add_argument(
        "--discount",
        type=float,
        default=usual.discount,
        help="what a reward is worth a frame later",
    )
    parser.add_argument("--resume", action="store_true", help="go on if it was interrupted")
    parser.add_argument(
        "--rival",
        type=Path,
        metavar="LOG",
        help="end early, from half of the updates on, if it loses 2.5 times as many flights at "
        "each gate as this earlier training of the same tracks did at the same point",
    )
    parser.add_argument("--out", type=Path, default=Path("runs/circuit.pt"))
    parser.add_argument("--test", type=Path, help="only test this saved policy")
    parser.add_argument("--draw", action="store_true", help="test by drawing, with 64 drones")
    parser.add_argument(
        "--rooms", type=Path, help="and draw real rooms, from this file that air65 rooms made"
    )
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
        know_itself=args.know_itself,
        last_crash=args.crash,
        unsure=args.unsure,
        pace=args.pace,
        close=args.close,
        missed=args.missed,
        guarded=args.guarded,
        standing=args.standing,
        start_off=tuple(args.start_off),
        waits_s=args.waits,
        entropy=args.entropy,
        last_spread=args.last_spread,
        discount=args.discount,
    )


def options(line: Sequence[str] | None = None) -> argparse.Namespace:
    """What this command line says, or the program's own. Refuses what doesn't go together."""
    parser = _parser()
    args = parser.parse_args(line)
    if args.unsure and not args.by_camera:
        parser.error("--unsure needs --by-camera: else it is told where it is")
    if args.guarded and not (args.by_camera and args.missed):
        parser.error("--guarded needs --by-camera, and --missed to say what it costs")
    if args.know_itself and not args.by_camera:
        parser.error("--know-itself needs --by-camera: only then is there a filter")
    if args.rooms and not args.draw:
        parser.error("--rooms needs --draw: only drawn pictures show a room")
    try:
        _ = args.rival and Rival(args.rival)
    except (OSError, ValueError) as error:
        parser.error(f"--rival: {error}")
    return args


def main() -> None:
    args = options()
    rival = Rival(args.rival) if args.rival else None
    lesson = _lesson(args)
    if not args.test:
        try:
            with alone(args.out):
                train(lesson, args.out, args.resume, rival)
        except FileExistsError as error:
            sys.exit(str(error))
        except FellBehind as why:
            print(why)
            return
    path, n = args.test or args.out, 64 if args.draw else 1000
    given = Given(lesson.conditions, drone=tuned(lesson.tune))
    if args.by_camera or args.draw:
        by_camera = partial(JointSight, draw=Draw.ALL if args.draw else Draw.NONE)
        given = replace(given, link=by_camera)
        if args.rooms:
            rooms = RealRooms.load(args.rooms, given.device)
            given = replace(given, link=partial(in_real_rooms, rooms=rooms))
    # Drawn pictures take too much of a GPU's memory to have them all at once.
    lots = [[name] for name in lesson.circuits] if args.draw else [lesson.circuits]
    for circuits in lots:
        for raced in test_all(path, circuits, n, given=given):
            print(raced, raced.details, sep="\n", flush=True)
    if lesson.made_up:
        unseen = random_circuits(200, UNSEEN, lesson.kind)
        raced = test(path, "unseen", n, given=given, circuits=unseen)
        print(raced, raced.details, sep="\n")


if __name__ == "__main__":
    main()
