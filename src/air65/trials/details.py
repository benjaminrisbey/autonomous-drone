"""What a test says of itself beyond its one line: how the others ended, how far the times lie
apart, and what the fastest did.

It is a line of its own after that one, so that whatever reads only the first still can. Nothing
here needs torch: the dashboard reads these lines without it.
"""

import json
from dataclasses import asdict, dataclass
from typing import override

_SAYS = " in detail: "


@dataclass(frozen=True)
class Details:
    """All numbers of gates and laps count from 1, as they do on the screens."""

    circuit: str
    crashed: int  # and those that neither finished nor crashed found no way on to the next gate
    first_lap: int  # of those that did not finish, how many ended before their first lap was over
    gate: int | None  # the one that most of them ended on the way to, and how many did
    at_gate: int
    # The best laps in a row that are timed, of the finishers: a quarter took less than the first
    # of these, and a quarter more than the second. Then the slowest one's. All None if none
    # finished.
    quarter_s: float | None
    three_quarters_s: float | None
    slowest_s: float | None
    # The best human's time at the time of the test, and how many finishers were faster.
    human_s: float | None
    beat_human: int | None
    # The laps of the fastest drone, and whether it went on to finish.
    fastest_laps_s: list[float]
    fastest_finished: bool
    # Of the best lap: which lap of its drone it was, the top speed in it, and whether it finished.
    best_lap: int | None
    best_lap_mps: float | None
    best_lap_finished: bool

    @override
    def __str__(self) -> str:
        told = asdict(self)
        return told.pop("circuit") + _SAYS + json.dumps(told)


def details(line: str) -> Details | None:
    """The details in this line, if it has any that this version knows how to read."""
    circuit, says, told = line.strip().partition(_SAYS)
    if not says:
        return None
    try:
        return Details(circuit, **json.loads(told))
    except (ValueError, TypeError):
        return None
