"""Tests a trained policy: air65 evaluate policies/real.pt

One drone on each of 1,000 random tracks that training never used, from a standstill on the floor,
with a full battery. It has to fly ten laps without touching anything. Every drone differs, and has
its own delays and errors, unless --exact is given.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import override

import torch

from air65.physics.fast import FastSim
from air65.physics.params import AIR65, Drone, Value
from air65.pilots.policy import Policy
from air65.pilots.real import EXACT, REAL, Conditions, GateLink, LearnedPilot, fleet
from air65.tracks.course import Room, random_tracks
from air65.tracks.race import PATIENCE_S, Race

UNSEEN = 1_000_003  # seed for the tracks; training must not use it
START_PHASE = 0.4  # where on the line each drone stands: some way before the second gate
LONGEST_S = 200.0  # when a test ends, whatever is still flying


def unseen_race(
    n: int,
    seed: int,
    drone: Drone[Value],
    room: Room | None = None,
    patience_s: float = PATIENCE_S,
) -> Race:
    """n drones standing on the floor, each on a random track of its own."""
    # One more track, because the first is always the oval.
    course = random_tracks(room or Room(), n + 1, seed, "cuda", oval_share=0.0)
    mine = torch.arange(1, n + 1, device="cuda")
    race = Race(FastSim(drone, n), course.pick(mine), patience_s=patience_s)
    everyone = torch.ones(n, dtype=torch.bool, device="cuda")
    race.start_on_floor(everyone, mine - 1, torch.full((n,), START_PHASE, device="cuda"))
    return race


@dataclass(frozen=True)
class Result:
    drones: int
    laps: int
    finished: int
    crashed: int
    lap_s: float  # the middle one of the finishers' last lap times
    fastest_mps: float  # the highest speed any drone reached

    @override
    def __str__(self) -> str:
        late = self.drones - self.finished - self.crashed
        return (
            f"{self.finished} of {self.drones} unseen tracks: {self.laps} clean laps. "
            f"{self.crashed} crashed, {late} ran out of time. "
            f"Typical lap {self.lap_s:.2f} s, top speed {self.fastest_mps:.1f} m/s."
        )


@torch.no_grad()
def evaluate(
    path: Path,
    laps: int = 10,
    tracks: int = 1000,
    drone: Drone[Value] | None = None,
    room: Room | None = None,
    conditions: Conditions = REAL,
    seed: int = UNSEEN,
) -> Result:
    if drone is None:
        drone = fleet(AIR65, tracks, conditions, seed)
    race = unseen_race(tracks, seed, drone, room)
    pilot = LearnedPilot(race, Policy.load(path), conditions, seed, link=GateLink)
    finished, failed, crashed = (torch.zeros_like(race.sim.crashed) for _ in range(3))
    lap_time, fastest = race.lap_time.clone(), torch.zeros((), device="cuda")
    for frame in range(round(LONGEST_S / race.sim.stick_dt)):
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
