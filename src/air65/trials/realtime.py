"""How long the computer needs for one drone, from a picture to the sticks.

    air65 realtime policies/seeing.pt

Flies one simulated drone on drawn pictures, laps and landing, and times only the work there would
be with a real drone: finding the corners, the filter and the policy. Drawing and flying the
simulated drone are left out. A real drone needs new sticks every 10 ms and sends 60 pictures a
second.
"""

import argparse
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from functools import cached_property
from pathlib import Path
from typing import override

import torch
from torch import Tensor, nn

from air65.navigation.estimator import Filter
from air65.navigation.eyes import Draw
from air65.navigation.sight import GateSight, SeeingPilot, wanted_by
from air65.physics.params import AIR65
from air65.pilots.policy import Policy
from air65.pilots.real import REAL, assorted
from air65.tracks.course import Tracks
from air65.vision.detector import Found, corners_in

from .evaluate import UNSEEN, unseen_race

WARM_UP = 100  # frames: the first ones build the compiled parts
LONGEST = 3000  # frames


class Clock:
    """Adds up the time spent on each part of the work, waiting for the GPU to finish."""

    def __init__(self) -> None:
        self.spent: dict[str, float] = {}

    @contextmanager
    def timing(self, part: str) -> Generator[None]:
        torch.cuda.synchronize()
        start = time.perf_counter()
        yield
        torch.cuda.synchronize()
        self.spent[part] = self.spent.get(part, 0.0) + time.perf_counter() - start

    def read(self) -> dict[str, float]:
        """The milliseconds since the last time, by part."""
        spent, self.spent = self.spent, {}
        return {part: 1000 * seconds for part, seconds in spent.items()}


class TimedFilter(Filter):
    @cached_property
    def clock(self) -> Clock:
        return Clock()

    @override
    def predict(self, sent: Tensor, expected: float, moving: Tensor | None = None) -> None:
        with self.clock.timing("filter, sticks"):
            super().predict(sent, expected, moving)

    @override
    def correct(self, found: Found, tracks: Tracks | None, mask: Tensor) -> None:
        with self.clock.timing("filter, picture"):
            super().correct(found, tracks, mask)


class TimedSight(GateSight):
    filter_type = TimedFilter


class TimedDetector(nn.Module):
    """Gets its pictures as they come from a video receiver, so not on the GPU yet."""

    def __init__(self, detector: Callable[[Tensor], Tensor], clock: Clock) -> None:
        super().__init__()
        self.detector, self.clock = detector, clock  # the detector as it is, or compiled

    @override
    def forward(self, light: Tensor) -> Tensor:
        received = (light * 255).byte().permute(0, 2, 3, 1).cpu()
        with self.clock.timing("corners"):
            answer = self.detector(received.cuda().permute(0, 3, 1, 2).float() / 255)
            corners_in(answer)
        return answer


class TimedPolicy(nn.Sequential):
    """A policy's layers. Their actions have to reach the CPU, from where the sticks are sent."""

    def __init__(self, layers: nn.Sequential, clock: Clock) -> None:
        super().__init__(*layers)
        self.clock = clock

    @override
    def forward(self, input: Tensor) -> Tensor:
        with self.clock.timing("policy"):
            action = super().forward(input).cpu()
        return action.to(input.device)


@torch.no_grad()
def measure(path: Path, laps: int = 3, seed: int = UNSEEN) -> dict[str, list[float]]:
    """Milliseconds in each frame, by part."""
    race = unseen_race(1, seed, assorted(AIR65, 1, seed))
    policy = Policy.load(path)
    history, ahead = wanted_by(policy)
    sight = TimedSight(race, history, REAL, seed, draw=Draw.ALL, looks_ahead=ahead)
    pilot = SeeingPilot(sight, policy, laps)
    timed, eyes = sight.filter, sight.eyes
    if not isinstance(timed, TimedFilter):
        raise TypeError("a TimedSight was to make a filter that times itself")
    clock = timed.clock
    eyes.detector = TimedDetector(eyes.detector, clock)
    policy.act = TimedPolicy(policy.act, clock)

    frames: list[dict[str, float]] = []
    for frame in range(LONGEST):
        done = race.step(pilot.sticks()).done
        spent = clock.read()
        if frame >= WARM_UP:
            frames.append(spent)
        if frame % 20 == 0 and done.any():
            break
    names = dict.fromkeys(name for spent in frames for name in spent)
    parts = {name: [f[name] for f in frames if name in f] for name in names}
    parts["all, with a picture"] = [sum(f.values()) for f in frames if "corners" in f]
    parts["all, without"] = [sum(f.values()) for f in frames if "corners" not in f]
    return parts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("policy", type=Path)
    parts = measure(parser.parse_args().policy)
    print(f"{'milliseconds':22s} typical   99 in 100 under   longest")
    for name, times in parts.items():
        spent = sorted(times)
        middle, most = spent[len(spent) // 2], spent[int(0.99 * len(spent))]
        print(f"{name:22s} {middle:7.2f}   {most:15.2f}   {spent[-1]:7.2f}   ({len(spent)} times)")


if __name__ == "__main__":
    main()
