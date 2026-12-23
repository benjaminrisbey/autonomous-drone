"""Tests a trained policy: python -m air65.evaluate policies/real.pt

One drone on each of 1,000 random tracks that training never used, from a standstill on the floor,
with a full battery. It has to fly ten laps without touching anything. Every drone differs, and has
its own delays and errors, unless --exact is given.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch

from .course import Room, random_tracks
from .fast import FastSim
from .params import AIR65, Drone
from .policy import Policy
from .race import Race
from .real import EXACT, REAL, Conditions, LearnedPilot, assorted

UNSEEN = 1_000_003  # seed for the tracks; training must not use it


@dataclass(frozen=True)
class Result:
    drones: int
    laps: int
    finished: int
    crashed: int
    lap_s: float  # the middle one of the finishers' last lap times
    fastest_mps: float  # the highest speed any drone reached

    def __str__(self) -> str:
        return (
            f"{self.finished} of {self.drones} unseen tracks: {self.laps} clean laps. "
            f"{self.crashed} crashed, {self.drones - self.finished - self.crashed} ran out of time. "
            f"Typical lap {self.lap_s:.2f} s, top speed {self.fastest_mps:.1f} m/s."
        )


@torch.no_grad()
def evaluate(
    path: Path,
    laps: int = 10,
    tracks: int = 1000,
    drone: Drone | None = None,
    room: Room | None = None,
    conditions: Conditions = REAL,
    seed: int = UNSEEN,
) -> Result:
    if drone is None:
        drone = AIR65 if conditions == EXACT else assorted(AIR65, tracks, seed)
    device = "cuda"
    # One more, because the first is always the oval.
    course = random_tracks(room or Room(), tracks + 1, seed, device, oval_share=0.0)
    race = Race(FastSim(drone, tracks), course.pick(torch.arange(1, tracks + 1, device=device)))
    everyone = torch.ones(tracks, dtype=torch.bool, device=device)
    race.start_on_floor(
        everyone, torch.arange(tracks, device=device), torch.full((tracks,), 0.4, device=device)
    )
    pilot = LearnedPilot(race, Policy.load(path), conditions, seed)
    finished, failed, crashed = (torch.zeros_like(everyone) for _ in range(3))
    lap_time, fastest = race.lap_time.clone(), torch.zeros((), device=device)
    for frame in range(20000):
        out = race.step(pilot.sticks())
        new = (race.laps >= laps) & ~finished & ~failed
        lap_time = torch.where(new, race.lap_time, lap_time)
        finished |= new
        crashed |= out.crashed & ~finished & ~failed
        failed |= out.done & ~finished
        fastest = torch.maximum(fastest, race.sim.velocity.norm(dim=-1).max())
        if frame % 100 == 0 and (finished | failed).all():
            break
    return Result(
        tracks,
        laps,
        int(finished.sum()),
        int(crashed.sum()),
        lap_time[finished].median().item() if finished.any() else float("nan"),
        fastest.item(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("policy", type=Path)
    parser.add_argument("--exact", action="store_true", help="no delays, errors or differences")
    parser.add_argument("--gate", type=float, default=Room().gate_opening_m, help="opening, m")
    args = parser.parse_args()
    room = Room().with_gates(args.gate)
    print(evaluate(args.policy, conditions=EXACT if args.exact else REAL, room=room))


if __name__ == "__main__":
    main()
