"""The last while of a flight, kept so that it can be wound back and looked at again."""

import math
from collections import deque

import numpy as np

from .crowd import Moment


class Film:
    """Moments, numbered from 0 on. `at` is the one that is shown, and may lie between two."""

    def __init__(self, moments: list[Moment], longest: int):
        self.moments: deque[Moment] = deque(moments, maxlen=longest)
        self.last = len(moments) - 1
        self.at = 0.0
        self.seen = 0  # the furthest that was ever shown: from here on it is live

    @property
    def first(self) -> int:
        return self.last - len(self.moments) + 1

    @property
    def ahead(self) -> float:
        """How many moments there are after the one that is shown."""
        return self.last - self.at

    def __getitem__(self, number: int) -> Moment:
        return self.moments[min(max(number, self.first), self.last) - self.first]

    def add(self, moments: list[Moment]) -> None:
        self.moments.extend(moments)
        self.last += len(moments)
        self.at = max(self.at, float(self.first))

    def go_to(self, number: float) -> range:
        """Shows this moment, or the nearest there is. Returns those that were never shown."""
        self.at = min(max(number, float(self.first)), float(self.last - 1))
        new = range(self.seen + 1, math.floor(self.at) + 1)
        self.seen = max(self.seen, math.floor(self.at))
        return new

    def poses(self) -> np.ndarray:
        """Where everyone is to be drawn, as in Moment.poses."""
        number = math.floor(self.at)
        return self[number].towards(self[number + 1], self.at - number)

    def earlier(self, drone: int, moments: float) -> np.ndarray:
        """Where a drone was this many moments before the one shown, but in the same flight."""
        number = math.floor(self.at)
        flight = self[number].flights[drone]
        for back in range(round(moments), 0, -1):
            then = self[number - back]
            if then.flights[drone] == flight:
                return then.poses[drone, 0, :3]
        return self[number].poses[drone, 0, :3]

    def route(self, drone: int, begin: int, end: int) -> np.ndarray:
        """Its places (k, 3) from one moment to another, as far as they are still known."""
        numbers = range(max(begin, self.first), min(end, self.last) + 1)
        return np.array([self[i].poses[drone, 0, :3] for i in numbers]).reshape(-1, 3)
