"""How long the simulated drones have flown in training: those of each run, and of all together.

A training flies thousands of drones at once and faster than the clock, so in an hour they fly for
months. Its log says every few seconds how far it is. In between, one that learns is taken to go on
at the pace of its last lines, so that a page can count along.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from air65.physics.timing import STICK_HZ
from air65.training.figures import FRAMES

from .runs import LEARNING, Run
from .words import lasting


@dataclass(frozen=True)
class Airtime:
    """How long some drones have flown by now, one after the other, and how much longer that gets
    with every second that goes by."""

    s: float
    a_second: float = 0.0


def flown(run: Run, now: float) -> Airtime | None:
    """That of a run's drones. None for a run that has none, as a detector's, or that does not say
    how many."""
    drones, last = run.settings.get("drones"), run.last
    if run.kind != "pilot" or not drones or not last:
        return None
    an_update = FRAMES * drones / STICK_HZ
    pace, left = run.pace(), run.left_s()
    if run.state(now) not in LEARNING or not pace or left is None:
        return Airtime(run.update * an_update)
    since = max(now - run.written, 0.0)
    done = run.update + pace * min(since, left)
    return Airtime(done * an_update, pace * an_update if since < left else 0.0)


def flying(run: Run, now: float) -> int | None:
    """How many drones a run flies at once at this moment. None for one that isn't learning."""
    return run.settings["drones"] if flown(run, now) and run.state(now) in LEARNING else None


def together(runs: Sequence[Run], now: float) -> dict[str, Any] | None:
    """That of all runs, with what the Runs screen says beside it: how many drones are flying, and
    how long the runs trained for it. None as long as nothing has flown."""
    each = [(run, told) for run in runs if (told := flown(run, now))]
    seconds, a_second = sum(told.s for _, told in each), sum(told.a_second for _, told in each)
    if not seconds:
        return None
    return {
        "s": seconds,
        "a_second": a_second,
        "adds": lasting(a_second) if a_second else None,
        "drones": sum(run.settings["drones"] for run, told in each if told.a_second),
        "trained": lasting(sum(run.last.elapsed_s for run in runs if run.progress and run.last)),
    }
