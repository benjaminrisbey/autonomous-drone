"""How the machine's numbers went through the last day.

They are kept in memory alone, so they begin when the dashboard does: it writes nothing of them
down.
"""

import math
from collections import deque
from dataclasses import dataclass

from .words import DAY, HOUR, MINUTE


@dataclass(frozen=True)
class Went:
    """How one number went."""

    hour: list[float | None]  # its average in each minute of the last hour, None where not known
    hour_since: float  # when the first of those minutes began
    highest: float  # in the last day
    highest_at: float
    since: float  # from when on it is known, a day back at most


@dataclass
class Minute:
    """One number through one minute."""

    start: float
    looks: int = 0
    total: float = 0.0
    highest: float = -math.inf
    highest_at: float = 0.0

    def add(self, number: float, at: float) -> None:
        self.looks += 1
        self.total += number
        if number > self.highest:
            self.highest, self.highest_at = number, at


class Past:
    """The numbers of the last day, minute by minute."""

    def __init__(self) -> None:
        self._minutes: dict[str, deque[Minute]] = {}

    def add(self, numbers: dict[str, float], at: float) -> dict[str, Went]:
        """Takes in the numbers of one moment, each by its name, and says how each has gone."""
        start = at // MINUTE * MINUTE
        found = {}
        for name, number in numbers.items():
            minutes = self._minutes.setdefault(name, deque())
            if not minutes or minutes[-1].start != start:
                minutes.append(Minute(start))
            minutes[-1].add(number, at)
            while minutes[0].start <= start - DAY:
                minutes.popleft()
            found[name] = _went(minutes)
        return found


def _went(minutes: deque[Minute]) -> Went:
    last, top = minutes[-1].start, max(minutes, key=lambda minute: minute.highest)
    first = max(minutes[0].start, last - HOUR + MINUTE)
    known = {minute.start: minute.total / minute.looks for minute in minutes}
    hour = [known.get(first + i * MINUTE) for i in range(round((last - first) / MINUTE) + 1)]
    return Went(hour, first, top.highest, top.highest_at, minutes[0].start)
