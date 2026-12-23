"""Copies of a policy as it learns, in one file, so that live.py can show the learning.

train.py --keep-history writes the file. This adds how well each copy flies:

    air65 history policies/learning.pt
"""

import argparse
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from torch import Tensor

from air65.physics.fast import FastSim
from air65.physics.params import AIR65
from air65.physics.sim import STICK_HZ
from air65.pilots.policy import Policy
from air65.pilots.real import REAL, LearnedPilot, assorted
from air65.tracks.course import Room, random_tracks
from air65.tracks.race import PRACTICE_FLOOR_STARTS, PRACTICE_PATIENCE_S, Race

# The policy is kept after these many updates, and at the end. Most of the learning happens early
# on, so most of the copies are from then.
KEEP_AFTER = (0, 5, 10, 20, 35, 50, 75, 100, 150, 200, 300, 450, 700, 1000, 1500, 2200)

SETTLE_S, MEASURE_S = 3.0, 7.0


@dataclass
class Copy:
    """A policy as it was at one moment of its training."""

    updates: int
    elapsed_s: float
    act: dict[str, Tensor]  # the weights of the part that flies
    gates_per_s: float | None = None  # by each drone, once measured
    crashes_per_s: float | None = None

    def load_into(self, policy: Policy) -> None:
        policy.act.load_state_dict(self.act)


@dataclass
class History:
    drones: int  # that learned together
    frames: int  # each of them flew between updates
    copies: list[Copy] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path) -> "History":
        saved = torch.load(path, map_location="cpu", weights_only=True)
        copies = [Copy(**copy) for copy in saved.pop("copies")]
        return cls(**saved, copies=copies)

    def save(self, path: Path) -> None:
        write_whole(asdict(self), path)

    def keep(self, policy: Policy, updates: int, elapsed_s: float) -> None:
        """Adds a copy. A resumed training repeats a few updates: the new ones replace the old."""
        act = {
            name: value.detach().cpu().clone() for name, value in policy.act.state_dict().items()
        }
        self.copies = [c for c in self.copies if c.updates < updates]
        self.copies.append(Copy(updates, elapsed_s, act))

    def flown_s(self, copy: Copy) -> float:
        """How long the drones had flown by then, all added up."""
        return copy.updates * self.frames * self.drones / STICK_HZ


def write_whole(what: dict, path: Path) -> None:
    """Saves beside the file first, so that a crash can't leave half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    torch.save(what, part)
    part.replace(path)


@torch.no_grad()
def measure(history: History, drones: int = 4096, seed: int = 1_000_003) -> None:
    """Flies every copy on tracks that training never used, and notes gates and crashes."""
    tracks = random_tracks(Room(), drones, seed, "cuda")
    sim = FastSim(assorted(AIR65, drones, seed), drones)
    race = Race(
        sim,
        tracks,
        patience_s=PRACTICE_PATIENCE_S,
        floor_starts=PRACTICE_FLOOR_STARTS,
        seed=seed,
    )
    policy = Policy()
    pilot = LearnedPilot(race, policy, REAL, seed)
    everyone = torch.ones(drones, dtype=torch.bool, device=sim.device)
    for copy in history.copies:
        copy.load_into(policy)
        race.restart(everyone)
        pilot.forget(everyone)
        tally = torch.zeros(2, device=sim.device)
        for frame in range(round((SETTLE_S + MEASURE_S) / sim.stick_dt)):
            out = race.step(pilot.sticks())
            if frame * sim.stick_dt >= SETTLE_S:
                tally += torch.stack((out.passed.sum(), out.crashed.sum()))
            race.restart(out.done)
            pilot.forget(out.done)
        copy.gates_per_s, copy.crashes_per_s = (tally / (drones * MEASURE_S)).tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("history", type=Path)
    args = parser.parse_args()
    history = History.load(args.history)
    measure(history)
    history.save(args.history)
    for copy in history.copies:
        print(
            f"update {copy.updates:5}, {copy.elapsed_s:4.0f} s: "
            f"{copy.gates_per_s:.3f} gates and {copy.crashes_per_s:.3f} crashes a second"
        )


if __name__ == "__main__":
    main()
