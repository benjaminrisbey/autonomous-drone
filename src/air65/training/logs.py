"""Reads what a training prints into its log: a line every few seconds, and at the end how its
pilot did in the tests.

The lines are the ones that ppo.py, train_detector.py and racers.py print. A log is read a little
at a time as it grows, and nothing here needs torch.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Protocol

from air65.trials.details import Details, details

_NUMBER = r"-?(?:\d+\.?\d*(?:e[+-]?\d+)?|nan|inf)"
_STEP = re.compile(rf"^\s*(\d+) s\s+update\s+(\d+)\s+({_NUMBER}) (M frames|pictures)/s\s+(.+)$")
_PAIR = re.compile(rf"([a-z][a-z ]*?)\s+({_NUMBER})(?=[,\s]|$)")
_RESUMED = re.compile(r"^resuming after \d+ s, update (\d+)$")
_TESTED = re.compile(
    r"(?P<circuit>[\w-]+): (?P<finished>\d+) of (?P<drones>\d+) flew (?P<laps>\d+) clean laps\. "
    # Logs from before 24 December 2026 don't say whose laps these are.
    rf"(?:The middle one's best )?(?P<laps_timed>\d+) laps in a row take (?P<run_s>{_NUMBER}) s, "
    rf"(?P<best_run_s>{_NUMBER}) s at best\. "
    rf"Best lap (?P<best_lap_s>{_NUMBER}) s, top speed (?P<fastest_mps>{_NUMBER}) m/s\."
)
GAVE_UP = "gave up after"  # what rival.py ends a training with starts with this
_ERROR_STARTS = "Traceback (most recent call last)"
SAID_KEPT = 30  # of the lines that are neither of those
ERROR_KEPT = 60
HEAD = 64  # bytes: the start of a file, by which one that was written anew is told apart


@dataclass(frozen=True)
class Step:
    """One line of progress: how the last few seconds of training went."""

    elapsed_s: float  # of training, without the time it stood still
    update: int
    speed: float  # in `counts` a second
    counts: str  # "M frames" for a pilot, "pictures" for a detector
    values: dict[str, float]  # by name, such as reward and gates, or loss


@dataclass(frozen=True)
class Tested:
    """How a pilot did in a test, as racers.Raced says it."""

    label: str  # whatever the line says first, such as "stand-in"; usually nothing
    circuit: str
    finished: int
    drones: int
    laps: int
    laps_timed: int
    run_s: float  # the best that many laps in a row of the middle one of the finishers
    best_run_s: float
    best_lap_s: float
    fastest_mps: float
    details: Details | None = None  # tests of before 26 December 2026 say none


def step(line: str) -> Step | None:
    """The line of progress that this is, if it is one."""
    found = _STEP.match(line)
    if not found:
        return None
    elapsed, update, speed, counts, rest = found.groups()
    values = {name.replace(" ", "_"): float(value) for name, value in _PAIR.findall(rest)}
    return Step(float(elapsed), int(update), float(speed), counts, values)


def tested(line: str) -> Tested | None:
    """The test result in this line, if it has one."""
    found = _TESTED.search(line)
    if not found:
        return None
    said = found.groupdict()
    whole = {name: int(said[name]) for name in ("finished", "drones", "laps", "laps_timed")}
    times = {
        name: float(said[name]) for name in ("run_s", "best_run_s", "best_lap_s", "fastest_mps")
    }
    label = line[: found.start()].strip().removesuffix(":")
    return Tested(label=label, circuit=said["circuit"], details=None, **whole, **times)


@dataclass
class Log:
    """What one training has printed so far."""

    steps: list[Step] = field(default_factory=list)
    tests: list[Tested] = field(default_factory=list)
    resumed: list[int] = field(default_factory=list)  # the updates it went on from after a stop
    started: int = 0  # how many trainings began in this log, each from its first update
    said: list[str] = field(default_factory=list)  # its last other lines, without warnings
    error: list[str] = field(default_factory=list)  # the error it ended with, if it did
    gave_up: str = ""  # why it ended early, if it did because it fell far behind another

    def take(self, line: str) -> None:
        """Adds the next line."""
        line = line.rstrip()
        if not line.strip():
            return
        if now := step(line):
            self._step(now)
        elif went_on := _RESUMED.match(line):
            # Whatever it printed after the progress it resumes from was lost with the stop.
            self.resumed.append(int(went_on[1]))
            self.steps = [s for s in self.steps if s.update <= self.resumed[-1]]
            self.error = []
        elif result := tested(line):
            self.tests.append(result)
        elif more := details(line):
            # They stand in the line after the test they are of.
            if self.tests and self.tests[-1].circuit == more.circuit:
                self.tests[-1] = replace(self.tests[-1], details=more)
        elif line.startswith(_ERROR_STARTS) or self.error:
            self.error = [*self.error, line][-ERROR_KEPT:]
        elif "Warning" not in line and not line.lstrip().startswith("warn_once("):
            self.said = [*self.said, line][-SAID_KEPT:]
            if line.startswith(GAVE_UP):
                self.gave_up = line

    def _step(self, now: Step) -> None:
        if not self.steps or now.update <= self.steps[-1].update:
            # The same file was written to again by a training that began anew.
            self.steps, self.tests, self.resumed = [], [], []
            self.started += 1
        self.steps.append(now)
        self.error, self.gave_up = [], ""

    @property
    def broke(self) -> str | None:
        """The last line of the error it ended with."""
        return self.error[-1].strip() if self.error else None


class Takes(Protocol):
    """Whatever is filled a line at a time."""

    def take(self, line: str) -> None: ...


class Reader[T: Takes]:
    """Reads a file of lines as it grows, and remembers how far it got. `fresh` makes what its
    lines fill: a Log for what a training prints, a journal's Told for its journal."""

    def __init__(self, path: Path, fresh: Callable[[], T]) -> None:
        self.path, self._fresh = path, fresh
        self._start()

    def _start(self) -> None:
        self.told, self._at, self._rest, self._head = self._fresh(), 0, b"", b""

    def read(self) -> T:
        """What the file says now. Only what was added since the last call is read."""
        try:
            size = self.path.stat().st_size
        except FileNotFoundError:
            self._start()
            return self.told
        if size < self._at:  # it was written anew
            self._start()
        if size > self._at:
            with self.path.open("rb") as file:
                if file.read(len(self._head)) != self._head:  # anew, and longer than it was
                    self._start()
                file.seek(self._at)
                new = file.read(size - self._at)
            if not self._at:
                self._head = new[:HEAD]
            self._at += len(new)
            # The last line may still be half written.
            *lines, self._rest = (self._rest + new).split(b"\n")
            for line in lines:
                self.told.take(line.decode("utf-8", errors="replace"))
        return self.told
