"""Whole flights of many simulated drones like a real one, from the floor and back.

    air65 rehearsal --circuit track1 --tune air65-ii-racing                 slowly
    air65 rehearsal policies/pipes.pt --circuit track1 --tune my-drone.txt

They know only what their camera sees. Each is a little unlike the others, as in training.
"""

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import override

import torch

from air65.navigation.joint_sight import JointSight
from air65.navigation.landing import gentle
from air65.navigation.sight import GIVES_UP_S, GateSight, SeeingPilot, wanted_by
from air65.physics import quat
from air65.physics.fast import quickest
from air65.physics.params import Drone, Value
from air65.pilots.circuit_link import CIRCUIT_LOOK
from air65.pilots.options import add_drone_options, conditions_from, tuned
from air65.pilots.policy import LOOK, Policy
from air65.pilots.real import REAL, Conditions, fleet
from air65.tracks.circuit import Circuits, load
from air65.tracks.circuit_race import CircuitRace
from air65.tracks.course import Tracks
from air65.tracks.ground import Place, stand
from air65.tracks.layouts import names
from air65.trials.evaluate import UNSEEN

LONGEST_S = 120.0
HOVER_S = 2.0  # before the first slow lap


@dataclass(frozen=True)
class Plan:
    """What a flight is to do. Without a policy the drone takes off, hovers, flies its laps slowly,
    or none, and lands."""

    policy: Path | None
    laps: int
    hover_s: float = HOVER_S

    @override
    def __str__(self) -> str:
        if self.policy:
            return f"flew {self.laps} laps with {self.policy.name}"
        return f"flew {self.laps} slow laps" if self.laps else "hovered"


@dataclass(frozen=True)
class Rehearsal:
    plan: Plan
    drones: int
    flown: int  # so many went through every gate of their laps
    landed: int  # and so many of those then landed gently
    off_m: float = math.nan  # how far from where they started these are, typically
    turned_deg: float = math.nan  # and how far they are turned from how they stood

    @override
    def __str__(self) -> str:
        landed = f"{self.landed} of {self.drones} simulated drones {self.plan} and landed"
        if self.landed and not math.isnan(self.off_m):
            landed += (
                f", typically {100 * self.off_m:.0f} cm and {self.turned_deg:.0f}° off the start"
            )
        crashed = self.flown - self.landed
        return landed + (f". {crashed} more did but crashed at the end." if crashed else ".")


@torch.no_grad()
def rehearse(
    plan: Plan,
    course: Circuits | Tracks,
    drone: Drone[Value],
    n: int = 60,
    conditions: Conditions = REAL,
    place: Place | None = None,
    seed: int = UNSEEN,
    device: str = "cpu",
) -> Rehearsal:
    pipes, sim = (
        isinstance(course, Circuits),
        quickest(fleet(drone, n, conditions, seed), n, device),
    )
    race = stand(course, sim, place, seed)
    policy = Policy.load(plan.policy, CIRCUIT_LOOK if pipes else LOOK) if plan.policy else None
    flight = wanted_by(policy), conditions, seed
    if isinstance(race, CircuitRace):
        sight = JointSight(race, *flight, look_first=True, drone=drone)
    else:
        sight = GateSight(race, *flight, look_first=True, drone=drone)
    pilot = SeeingPilot(sight, policy, plan.laps, plan.hover_s)

    # A policy crosses the first gate once more, and its lap time ends there.
    count = race.mine.gates if isinstance(race, CircuitRace) else race.mine.count
    needs = plan.laps * count + (1 if policy else 0)
    began, facing = sim.position.clone(), sim.attitude.clone()
    over = torch.zeros(n, dtype=torch.bool, device=sim.device)
    off, turned = torch.zeros(2, n, device=sim.device)
    landed = over.clone()
    for frame in range(round(LONGEST_S / sim.stick_dt)):
        before = [x.clone() for x in (sim.position, sim.velocity, sim.attitude)]
        new = race.step(pilot.sticks()).crashed & ~over
        landed = landed | (new & gentle(*before) & pilot.lander.down)
        over = over | new
        off = torch.where(new, (before[0] - began)[:, :2].norm(dim=-1), off)
        turned = torch.where(new, quat.degrees_between(before[2], facing), turned)
        if frame * sim.stick_dt > GIVES_UP_S:
            over = over | pilot.looking  # they stay on the floor
        if frame % 100 == 0 and over.all():
            break
    flown = race.gates_passed >= needs if plan.laps else landed
    good = flown & landed
    typical = [x[good].median().item() if good.any() else math.nan for x in (off, turned)]
    return Rehearsal(plan, n, int(flown.sum()), int(good.sum()), *typical)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("policy", type=Path, nargs="?", help="without one they fly slowly")
    parser.add_argument("--circuit", choices=names(), default="track1")
    parser.add_argument("--laps", type=int, default=3, help="0 to only hover")
    parser.add_argument("--hover", type=float, default=HOVER_S, metavar="SECONDS")
    parser.add_argument("--drones", type=int, default=60)
    add_drone_options(parser)
    args = parser.parse_args()
    plan = Plan(args.policy, args.laps, args.hover)
    like_that = args.drones, conditions_from(args)
    print(rehearse(plan, load([args.circuit]), tuned(args.tune), *like_that))


if __name__ == "__main__":
    main()
