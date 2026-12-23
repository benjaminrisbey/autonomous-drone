"""Teaches a policy to race: python -m air65.train --minutes 8 --out runs/mine.pt

How it learns is in ppo.py. Here is what it is taught, and what earns a reward.

If it is interrupted, run the same command again with --resume.
"""

import argparse
from pathlib import Path

import torch
from torch import Tensor

from .course import Room, random_tracks
from .evaluate import evaluate
from .fast import FastSim
from .history import KEEP_AFTER, History
from .params import AIR65
from .policy import Policy, look
from .ppo import ENTROPY, FRAMES, Budget, Crashes, Env, Learner, load_progress
from .race import Outcome, Race
from .real import EXACT, REAL, Conditions, Link, assorted
from .seeing import fly
from .sight import Sight

# Rewards. Metres flown towards the gate earn one each.
GATE = 1.0
# Giving up is not punished: the policy isn't told how long it has left, so that would be noise.
PATIENCE_S = 4.0  # shorter than in a race: less time wasted on lost drones
# A good policy hardly ever crashes, so it would hardly ever practise taking off. Flights are cut
# short at random, after this long on average, and half of the new ones start from the floor.
FLIGHT_S = 10.0
FLOOR_STARTS = 0.5
TOO_FAST = -0.05  # for each m/s over the limit, each frame
SPIN = -0.0005  # per (rad/s)^2, each frame
JERKY = -0.002  # per unit^2 the action changes, each frame
LOOK_AWAY = -0.01  # each frame, times 0 facing the gate to 2 facing away: the camera must see it


class TrackEnv(Env):
    """Races through the gates of random tracks."""

    def __init__(self, race: Race, link: Link | Sight, speed_limit_mps: float, first_crash: float):
        self.speed_limit = speed_limit_mps
        self._look, self._earn = torch.compile(look), torch.compile(self._earn)
        super().__init__(race, link, first_crash, FLIGHT_S)

    def truth(self) -> Tensor:
        return self._look(self.race, self.race.mine)

    def before(self) -> tuple[Tensor, ...]:
        race = self.race
        row = race.next_gate[:, None, None].expand(-1, 1, 3)
        return race.sim.position.clone(), race.mine.middles.gather(1, row)[:, 0]

    def reward(self, before: tuple[Tensor, ...], action: Tensor, last: Tensor, out: Outcome):
        return self._earn(*before, action, last, out.passed, out.crashed, self.crash)

    def _earn(self, before, gate, action, last, passed, crashed, crash) -> Tensor:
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


def train(
    minutes: float,
    drones: int,
    seed: int,
    out: Path,
    speed_limit_mps: float = 5.0,
    carry_on: Path | None = None,
    conditions: Conditions = REAL,
    resume: bool = False,
    by_camera: bool = False,
    entropy: float = ENTROPY,
    room: Room | None = None,
    keep_history: Path | None = None,
) -> Policy:
    """Saves to `out` every ten seconds. `carry_on` starts from a saved policy, and with the full
    cost for a crash. `resume` picks up a training that was interrupted, if there is one. `by_camera`
    tells it only what the filter in estimator.py works out from the gates it sees. `keep_history`
    is a file for copies of the policy along the way, for live.py to show."""
    room = room or Room()
    settings = repr(
        (minutes, drones, seed, speed_limit_mps, carry_on, conditions, by_camera, entropy, room)
    )
    saved = load_progress(out, settings) if resume else None
    updates = saved.updates if saved else 0
    device = "cuda"
    torch.set_float32_matmul_precision("high")
    fresh_seed = seed + 7919 * updates  # so that resuming doesn't repeat the same chances
    torch.manual_seed(fresh_seed)
    policy = (Policy.load(carry_on) if carry_on else Policy()).to(device)
    race = Race(
        FastSim(AIR65 if conditions == EXACT else assorted(AIR65, drones, seed), drones),
        random_tracks(room, 20000, seed, device),
        patience_s=PATIENCE_S,
        floor_starts=FLOOR_STARTS,
        seed=fresh_seed,
    )
    link = (Sight if by_camera else Link)(race, policy.history, conditions, fresh_seed)
    crashes = Crashes()
    if carry_on:
        crashes = Crashes(first=crashes.last)
    env = TrackEnv(race, link, speed_limit_mps, crashes.first)
    learner = Learner(env, policy, out, settings, saved, entropy)

    history = History(drones, FRAMES)
    if saved and keep_history and keep_history.exists():
        history = History.load(keep_history)

    def keep() -> None:
        history.keep(policy, learner.updates, learner.elapsed_s)
        history.save(keep_history)

    def watch() -> None:
        if learner.updates in KEEP_AFTER:
            keep()

    learner.learn(Budget(minutes=minutes), crashes, watch if keep_history else None)
    if keep_history:
        keep()
    return policy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--minutes", type=float, default=8.0)
    parser.add_argument("--drones", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--speed-limit", type=float, default=5.0, help="m/s")
    parser.add_argument("--gate", type=float, default=Room().gate_opening_m, help="opening, m")
    parser.add_argument("--carry-on", type=Path, help="start from this saved policy")
    parser.add_argument("--exact", action="store_true", help="no delays, errors or differences")
    parser.add_argument("--by-camera", action="store_true", help="know only what it can see")
    parser.add_argument("--entropy", type=float, default=ENTROPY, help="how much to try things out")
    parser.add_argument("--resume", action="store_true", help="go on if it was interrupted")
    parser.add_argument("--keep-history", type=Path, help="also keep copies along the way here")
    parser.add_argument("--out", type=Path, default=Path("runs/policy.pt"))
    args = parser.parse_args()
    conditions = EXACT if args.exact else REAL
    room = Room().with_gates(args.gate)
    train(
        args.minutes,
        args.drones,
        args.seed,
        args.out,
        args.speed_limit,
        args.carry_on,
        conditions,
        args.resume,
        args.by_camera,
        args.entropy,
        room,
        args.keep_history,
    )
    if args.by_camera:
        print(fly(args.out, room=room))
    else:
        print(evaluate(args.out, conditions=conditions, room=room))


if __name__ == "__main__":
    main()
