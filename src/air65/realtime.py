"""How long the computer needs for one drone, from a picture to the sticks.

    python -m air65.realtime policies/seeing.pt

Flies one simulated drone on drawn pictures, laps and landing, and times only the work there would be
with a real drone: finding the corners, the filter and the policy. Drawing and flying the simulated
drone are left out. A real drone needs new sticks every 10 ms and sends 60 pictures a second.
"""

import argparse
import time
from pathlib import Path

import torch

from .course import Room, random_tracks
from .detector import corners_in
from .evaluate import UNSEEN
from .fast import FastSim
from .params import AIR65
from .policy import Policy
from .race import Race
from .real import REAL, assorted
from .seeing import SeeingPilot

WARM_UP = 100  # frames: the first ones build the compiled parts


class Clock:
    """Adds up the time spent in some functions during each frame, waiting for the GPU to finish."""

    def __init__(self):
        self.spent: dict[str, float] = {}

    def time(self, name: str, do, before=lambda *args: args):
        def timed(*args):
            args = before(*args)
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = do(*args)
            torch.cuda.synchronize()
            self.spent[name] = self.spent.get(name, 0.0) + time.perf_counter() - start
            return result

        return timed


@torch.no_grad()
def measure(path: Path, laps: int = 3, seed: int = UNSEEN) -> dict[str, list[float]]:
    """Milliseconds in each frame, by part."""
    device = "cuda"
    race = Race(
        FastSim(assorted(AIR65, 1, seed), 1), random_tracks(Room(), 2, seed, device).pick([1])
    )
    one = torch.ones(1, dtype=torch.bool, device=device)
    start = torch.zeros(1, dtype=torch.long, device=device), torch.full((1,), 0.4, device=device)
    race.start_on_floor(one, *start)
    pilot = SeeingPilot(race, Policy.load(path), REAL, seed, laps, draw=True)
    clock, sight = Clock(), pilot.sight
    detector, act = sight.eyes.detector, pilot.policy.act

    def find(picture):  # it comes from the video receiver, so it starts outside the GPU
        answer = detector(picture.cuda().permute(0, 3, 1, 2).float() / 255)
        corners_in(answer)
        return answer

    def received(light):
        return ((light * 255).byte().permute(0, 2, 3, 1).cpu(),)

    sight.eyes.detector = clock.time("corners", find, received)
    sight.filter.correct = clock.time("filter, picture", sight.filter.correct)
    sight.filter.predict = clock.time("filter, sticks", sight.filter.predict)
    policy = clock.time("policy", lambda seen: act(seen).cpu())
    pilot.policy.act = None  # a module's part can't be replaced by a plain function
    object.__setattr__(pilot.policy, "act", lambda seen: policy(seen).cuda())

    frames: list[dict[str, float]] = []
    for frame in range(3000):
        clock.spent = {}
        done = race.step(pilot.sticks()).done
        if frame >= WARM_UP:
            frames.append({k: 1000 * v for k, v in clock.spent.items()})
        if frame % 20 == 0 and done.any():
            break
    parts = {name: [f[name] for f in frames if name in f] for name in frames[0] | frames[1]}
    parts["all, with a picture"] = [sum(f.values()) for f in frames if "corners" in f]
    parts["all, without"] = [sum(f.values()) for f in frames if "corners" not in f]
    return parts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("policy", type=Path)
    parts = measure(parser.parse_args().policy)
    print(f"{'milliseconds':22s} typical   99 in 100 under   longest")
    for name, spent in parts.items():
        spent = sorted(spent)
        middle, most = spent[len(spent) // 2], spent[int(0.99 * len(spent))]
        print(f"{name:22s} {middle:7.2f}   {most:15.2f}   {spent[-1]:7.2f}   ({len(spent)} times)")


if __name__ == "__main__":
    main()
