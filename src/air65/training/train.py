"""Teaches a policy to race: air65 train --minutes 8 --out runs/mine.pt

How it learns is in ppo.py. Here is what it is taught, and what earns a reward.

If it is interrupted, run the same command again with --resume.
"""

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import override

import torch
from torch import Tensor

from air65.navigation.sight import GateSight
from air65.physics.fast import FastSim
from air65.physics.params import AIR65
from air65.pilots.policy import Policy, look
from air65.pilots.real import EXACT, REAL, Conditions, GateLink, assorted
from air65.tracks.course import Room, random_tracks
from air65.tracks.race import PRACTICE_FLOOR_STARTS, PRACTICE_PATIENCE_S, Outcome, Race
from air65.trials.evaluate import evaluate
from air65.trials.seeing import fly

from .figures import ENTROPY, Crashes
from .ppo import Budget, Env, Learner, load_progress
from .saving import new_name

TRACKS = 20_000  # to learn on

# Rewards. Metres flown towards the gate earn one each.
GATE = 1.0
# Giving up is not punished: the policy isn't told how long it has left, so that would be noise.
FLIGHT_S = 10.0  # flights are cut short at random, after this long on average, for more take-offs
TOO_FAST = -0.05  # for each m/s over the limit, each frame
SPIN = -0.0005  # per (rad/s)^2, each frame
JERKY = -0.002  # per unit^2 the action changes, each frame
LOOK_AWAY = -0.01  # each frame, times 0 facing the gate to 2 facing away: the camera must see it


class TrackEnv(Env[Race]):
    """Races through the gates of random tracks."""

    def __init__(
        self, race: Race, link: GateLink | GateSight, speed_limit_mps: float, first_crash: float
    ) -> None:
        self.speed_limit = speed_limit_mps
        self._look, self._earn = torch.compile(look), torch.compile(self._earn)
        super().__init__(race, link, first_crash, FLIGHT_S)

    @override
    def truth(self) -> Tensor:
        return self._look(self.race, self.race.mine)

    @override
    def before(self) -> tuple[Tensor, ...]:
        race = self.race
        row = race.next_gate[:, None, None].expand(-1, 1, 3)
        return race.sim.position.clone(), race.mine.middles.gather(1, row)[:, 0]

    @override
    def reward(
        self, before: tuple[Tensor, ...], action: Tensor, last: Tensor, out: Outcome
    ) -> Tensor:
        return self._earn(*before, action, last, out.passed, out.crashed, self.crash)

    def _earn(
        self,
        before: Tensor,
        gate: Tensor,
        action: Tensor,
        last: Tensor,
        passed: Tensor,
        crashed: Tensor,
        crash: Tensor,
    ) -> Tensor:
        sim = self.race.sim
        to_gate = gate - sim.position
        closer = (gate - before).norm(dim=-1) - to_gate.norm(dim=-1)
        w, x, y, z = sim.attitude.unbind(-1)
        nose = torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y + w * z)), -1)
        facing = torch.nn.functional.cosine_similarity(nose, to_gate[:, :2], dim=-1)
        return (
            closer
            + GATE * passed
            + crash * crashed
            + TOO_FAST * (sim.velocity.norm(dim=-1) - self.speed_limit).clamp(min=0.0)
            + SPIN * sim.rate.square().sum(-1)
            + JERKY * (action - last).square().sum(-1)
            + LOOK_AWAY * (1 - facing)
        )


@dataclass(frozen=True)
class Lesson:
    """All that decides what a policy learns. A training can only be resumed with the same."""

    minutes: float = 8.0
    drones: int = 16384
    seed: int = 0
    speed_limit_mps: float = 5.0
    carry_on: Path | None = None  # a saved policy to start from, with the full cost for a crash
    conditions: Conditions = REAL
    by_camera: bool = False  # it knows only what the filter works out from the gates it sees
    entropy: float = ENTROPY  # how much to try things out
    room: Room = field(default_factory=Room)

    def race(self, seed: int) -> Race:
        exact, n = self.conditions == EXACT, self.drones
        return Race(
            FastSim(AIR65 if exact else assorted(AIR65, n, self.seed), n),
            random_tracks(self.room, TRACKS, self.seed, "cuda"),
            patience_s=PRACTICE_PATIENCE_S,
            floor_starts=PRACTICE_FLOOR_STARTS,
            seed=seed,
        )


def train(
    lesson: Lesson, out: Path, resume: bool = False, keep_history: Path | None = None
) -> Policy:
    """Saves to `out` every ten seconds. `resume` picks up a training that was interrupted, if there
    is one, and without it there may be none of that name. `keep_history` is a file for copies of
    the policy along the way, for live.py to show."""
    if not resume:
        new_name(out)
    settings = repr(lesson)
    saved = load_progress(out, settings) if resume else None
    torch.set_float32_matmul_precision("high")
    # So that resuming doesn't repeat the same chances.
    seed = lesson.seed + 7919 * (saved.updates if saved else 0)
    torch.manual_seed(seed)
    policy = Policy.load(lesson.carry_on) if lesson.carry_on else Policy()
    race = lesson.race(seed)
    policy = policy.to(race.sim.device)
    kind = GateSight if lesson.by_camera else GateLink
    link = kind(race, policy.wants, lesson.conditions, seed)
    crashes = Crashes()
    if lesson.carry_on:
        crashes = Crashes(first=crashes.last)
    env = TrackEnv(race, link, lesson.speed_limit_mps, crashes.first)
    learner = Learner(env, policy, out, settings, saved, lesson.entropy)
    budget = Budget(minutes=lesson.minutes)
    if keep_history:
        learner.learn_and_keep(budget, crashes, keep_history)
    else:
        learner.learn(budget, crashes)
    return policy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    usual = Lesson()
    parser.add_argument("--minutes", type=float, default=usual.minutes)
    parser.add_argument("--drones", type=int, default=usual.drones)
    parser.add_argument("--seed", type=int, default=usual.seed)
    parser.add_argument("--speed-limit", type=float, default=usual.speed_limit_mps, help="m/s")
    parser.add_argument("--gate", type=float, default=usual.room.gate_opening_m, help="opening, m")
    parser.add_argument("--carry-on", type=Path, help="start from this saved policy")
    parser.add_argument("--exact", action="store_true", help="no delays, errors or differences")
    parser.add_argument("--by-camera", action="store_true", help="know only what it can see")
    parser.add_argument(
        "--entropy", type=float, default=usual.entropy, help="how much to try things out"
    )
    parser.add_argument("--resume", action="store_true", help="go on if it was interrupted")
    parser.add_argument("--keep-history", type=Path, help="also keep copies along the way here")
    parser.add_argument("--out", type=Path, default=Path("runs/policy.pt"))
    args = parser.parse_args()
    lesson = Lesson(
        minutes=args.minutes,
        drones=args.drones,
        seed=args.seed,
        speed_limit_mps=args.speed_limit,
        carry_on=args.carry_on,
        conditions=EXACT if args.exact else REAL,
        by_camera=args.by_camera,
        entropy=args.entropy,
        room=usual.room.with_gates(args.gate),
    )
    try:
        train(lesson, args.out, args.resume, args.keep_history)
    except FileExistsError as error:
        sys.exit(str(error))
    if lesson.by_camera:
        print(fly(args.out, room=lesson.room))
    else:
        print(evaluate(args.out, conditions=lesson.conditions, room=lesson.room))


if __name__ == "__main__":
    main()
