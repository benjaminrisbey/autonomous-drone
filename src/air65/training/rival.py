"""An earlier training that a new one has to keep up with. One that falls far behind is not worth
its time on a graphics card to the end."""

from collections.abc import Sequence
from pathlib import Path

from .logs import GAVE_UP, Log, Step

SOONEST = 0.5  # share of a training that it is given in any case
OVER = 0.05  # share of a training that is looked at, up to now: one line of progress says little
# It is far behind if it loses this many times as many flights at each gate. Tried on 104 pairs of
# trainings that were over: at 2.5 times, all 5 it would have ended had turned out worse than their
# rival. At 2 times, 3 of 12 had turned out as good.
TIMES = 2.5


class FellBehind(Exception):  # noqa: N818 - nothing went wrong
    """The training ended early, for the reason that this says."""


def lost(steps: Sequence[Step], updates: float, share: float) -> float | None:
    """The part of its flights that a training of so many updates lost at each gate, just before
    this share of it was over: with a crash, or without finding the gate. None if nothing is known
    of that time."""
    then = [step.values for step in steps if share - OVER < step.update / updates <= share]
    gates = sum(values["gates"] for values in then)
    return sum(values["crashes"] + values["gave_up"] for values in then) / gates if gates else None


class Rival:
    """The earlier training, from its log. It has to have practised the same tracks in the same
    conditions, or the two can't be compared."""

    def __init__(self, path: Path) -> None:
        self.path, log = path, Log()
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            log.take(line)
        if not log.steps or not log.tests:
            raise ValueError(f"{path} is not the log of a pilot's training that got to its end")
        self.steps = log.steps

    def check(self, steps: Sequence[Step], updates: float) -> None:
        """Raises FellBehind if a training of so many updates is far behind this one. The two are
        compared when the same share of them is over, as that is what a training's rules change
        with."""
        share = steps[-1].update / updates
        mine = lost(steps, updates, share)
        # Its last line is from a few updates before its end.
        its = lost(self.steps, self.steps[-1].update, share)
        if share >= SOONEST and mine is not None and its is not None and mine > TIMES * its:
            raise FellBehind(
                f"{GAVE_UP} {100 * share:.0f} % of its updates: it loses {100 * mine:.1f} % of "
                f"its flights at each gate, and {self.path} lost {100 * its:.1f} % then. To go on "
                "all the same: --resume, and no --rival"
            )
