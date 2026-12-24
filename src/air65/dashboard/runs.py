"""Every training in some folders of runs: how far each one is and what state it is in, worked
out from the files it writes. Nothing is written here, and nothing is asked of a training.

A run NAME is what `air65 train-circuit --out runs/NAME.pt ... >> runs/NAME.log` leaves in its
folder: NAME.log, NAME.pt and NAME.progress, and NAME.journal if its training keeps one.
"""

import re
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import Any

from air65.training import journal as journals
from air65.training.ppo import Crashes

from . import lessons, saved
from .logs import Log, Reader, Step, Tested

# A training prints every 10 or 20 s. Silent for this long, it has stalled.
QUIET_S = 60.0
QUIET_STARTING_S = 600.0  # before its first line it builds its simulator
QUIET_TESTING_S = 1800.0  # and a test prints nothing until it is over
SETTLED_S = 15.0  # this long after its last line, what it saved says whether it is in its tests
LEVEL_LINES = 60  # ten minutes of a pilot's lines, to tell whether it still gets better
LEVEL = 0.01  # a best that is no more than this share above the one before is no news
RECENT_LINES = 6  # a minute of lines: how it is doing now
SISTERS_DIFFER_IN = 2  # settings at most
PAIRS = 100_000  # of trainings, for which it is kept what they were told differently
# A training adds to its journal seconds before it saves its pilot. A journal that is further
# behind the pilot than this was left there by an earlier training of the same name.
JOURNAL_BEHIND_S = 120.0

# Each state: its word on the banner, and its look as in the ground station: n grey, y yellow,
# b blue, g green, w a panel's own colour with a border, r red. Yellow and blue are the ones that
# have the card.
STATES = {
    "starting": ("Starting", "n"),
    "learning": ("Learning", "y"),
    "levelling off": ("Levelling off", "b"),
    "testing": ("Testing", "b"),
    "finished": ("Finished", "g"),
    "stopped": ("Stopped early", "w"),
    "ended": ("Ended", "w"),
    "stalled": ("Stalled", "r"),
    "failed": ("Failed", "r"),
}
LEARNING = ("learning", "levelling off")


@dataclass
class Run:
    """One training, as its files tell it."""

    name: str
    folder: Path
    log: Log = field(default_factory=Log)
    journal: journals.Told = field(default_factory=journals.Told)  # empty if it keeps none
    progress: saved.Progress | None = None  # what it last saved to go on from, if it was read
    written: float = 0.0  # when its log last grew
    saved_at: float | None = None  # when its pilot was last saved
    alive: bool = False  # a program is writing it now
    began: float | None = None  # when that program began
    key: str = ""  # what the page asks for it by: its name, with its place if two share one
    sisters: list["Run"] = field(default_factory=list, repr=False, compare=False)  # see families()

    @property
    def settings(self) -> dict[str, Any]:
        return self.progress.settings if self.progress else {}

    @property
    def last(self) -> Step | None:
        return self.log.steps[-1] if self.log.steps else None

    @property
    def kind(self) -> str:
        last = self.last
        return "detector" if last and last.counts == "pictures" else "pilot"

    def spent(self, updates: float, elapsed_s: float) -> float | None:
        """The share of its budget that is used up by then, as ppo.Budget counts it. None if it
        saved no budget."""
        told, shares = self.settings, []
        if told.get("updates"):
            shares.append(updates / told["updates"])
        if told.get("minutes"):
            shares.append(elapsed_s / 60 / told["minutes"])
        return max(shares) if shares else None

    @property
    def trained(self) -> bool:
        """Whether it did all it was asked to. Only what it saved can say: its last line is
        printed a few updates before the end."""
        kept = self.progress
        if not kept or kept.updates is None:
            return False
        spent = self.spent(kept.updates, kept.elapsed_s or 0.0)
        return spent is not None and spent >= 1.0

    @property
    def update(self) -> int:
        """The update it has reached. For a training that is through, what it saved says so: its
        last line was printed a few updates earlier."""
        if self.trained and self.progress and self.progress.updates is not None:
            return self.progress.updates
        return self.last.update if self.last else 0

    @property
    def share(self) -> float | None:
        """How far through its training it is, from 0 to 1."""
        if self.trained:
            return 1.0
        last = self.last
        spent = self.spent(last.update, last.elapsed_s) if last else None
        return None if spent is None else min(spent, 1.0)

    def state(self, now: float) -> str:
        """One of STATES."""
        quiet = now - self.written
        if not self.alive:
            if self.log.broke:
                return "failed"
            if self.trained or (self.share is None and self.log.tests):
                return "finished"
            return "ended" if self.share is None else "stopped"
        if not self.log.steps:
            return "starting" if quiet < QUIET_STARTING_S else "stalled"
        if self.trained:
            return "testing" if quiet < QUIET_TESTING_S else "stalled"
        if quiet > QUIET_S:
            return "stalled"
        return "levelling off" if self.level() else "learning"

    def level(self) -> bool:
        """Whether it has stopped getting better. From scratch a crash costs more with every
        update through the middle of a training, which pulls the reward down while the pilot
        improves, so nothing is said of that stretch."""
        share = self.share
        if share is None or self.kind != "pilot":
            return levelling(self.log.steps)
        start, end = Crashes().grows
        costing_more = not self.settings.get("carry_on") and start <= share <= end
        return not costing_more and levelling(self.log.steps)

    def left_s(self) -> float | None:
        """Seconds of training still to go at the pace of its last lines."""
        steps = self.log.steps[-LEVEL_LINES:]
        if len(steps) < 2 or steps[-1].elapsed_s <= steps[0].elapsed_s:
            return None
        first, last = steps[0], steps[-1]
        pace = (last.update - first.update) / (last.elapsed_s - first.elapsed_s)
        told, left = self.settings, []
        if told.get("updates") and pace > 0:
            left.append((told["updates"] - last.update) / pace)
        if told.get("minutes"):
            left.append(told["minutes"] * 60 - last.elapsed_s)
        return max(min(left), 0.0) if left else None

    def tests(self) -> list[Tested]:
        """How its pilot did in the tests that end its training."""
        return [test for test in self.log.tests if not test.label and self.kind == "pilot"]


def watched(steps: list[Step]) -> tuple[str, float] | None:
    """The number that says how a training is doing, and which way is better: 1 or -1."""
    for name, way in (("reward", 1.0), ("loss", -1.0)):
        if steps and name in steps[-1].values:
            return name, way
    return None


def middle(steps: list[Step], name: str) -> float:
    """The middle one of a number over some lines, which a single odd line does not move."""
    return statistics.median(step.values.get(name, float("nan")) for step in steps)


def best(steps: list[Step], name: str, way: float) -> float:
    """The best that the middle of RECENT_LINES lines in a row has been."""
    spans = range(max(1, len(steps) - RECENT_LINES + 1))
    return way * max(way * middle(steps[i : i + RECENT_LINES], name) for i in spans)


def levelling(steps: list[Step]) -> bool:
    """Whether a training has stopped getting better: in its last LEVEL_LINES lines it did not
    beat, by more than one part in a hundred, the best it had done before."""
    told = watched(steps)
    if not told or len(steps) < 2 * LEVEL_LINES:
        return False
    name, way = told
    before, lately = best(steps[:-LEVEL_LINES], name, way), best(steps[-LEVEL_LINES:], name, way)
    return way * (lately - before) <= LEVEL * max(abs(before), 0.1)


def apart(folders: Sequence[Path]) -> list[str]:
    """What tells each of these folders from the others, in as few words as do: the end of its
    path that none of the others has, without the end that all of them have. So `a/runs` and
    `b/runs` are `a` and `b`, and `runs/first` and `runs/second` are `first` and `second`. The
    folders are whole paths, and no two are the same."""
    ends = [folder.parts[::-1] for folder in folders]
    shared = 0  # how many folders they all end with
    while all(len(end) > shared + 1 for end in ends) and len({end[shared] for end in ends}) == 1:
        shared += 1
    places = []
    for end in ends:
        upto = shared + 1
        while upto < len(end) and sum(other[shared:upto] == end[shared:upto] for other in ends) > 1:
            upto += 1
        places.append("/".join(reversed(end[shared:upto])))
    return places


class Runs:
    """The runs in some folders, read again whenever they are looked at."""

    def __init__(self, folders: list[Path]) -> None:
        self.folders = list(dict.fromkeys(folder.resolve() for folder in folders))  # each once
        self._readers: dict[Path, Reader[Log]] = {}
        self._journals: dict[Path, Reader[journals.Told]] = {}
        self._progress: dict[Path, tuple[int, saved.Progress | None]] = {}
        self.elsewhere: dict[str, list[Tested]] = {}  # tests in logs that are no training's

    def add(self, folder: Path) -> None:
        """Looks in this folder too from now on."""
        if folder.resolve() not in self.folders:
            self.folders.append(folder.resolve())

    def look(self, now: float, alive: Mapping[Path, float] | None = None) -> list[Run]:
        """Every run as it is now, each with its sisters: those being written first, by their
        names, and then the newest. `alive` are the logs and the pilot files that a program is
        writing, with when each program began."""
        writing = {path.resolve(): began for path, began in (alive or {}).items()}
        runs: list[Run] = []
        elsewhere: dict[str, list[Tested]] = {}
        for folder in self.folders:
            for path in sorted(folder.glob("*.log")):
                pilot = path.with_suffix(".pt")
                log = self._readers.setdefault(path, Reader(path, Log)).read()
                began = writing.get(path, writing.get(pilot))
                run = Run(path.stem, folder, log, alive=began is not None, began=began)
                if not log.steps and not run.alive:
                    if log.tests:
                        elsewhere[path.stem] = log.tests
                    continue
                run.written = _changed(path) or 0.0
                run.saved_at = _changed(pilot)
                run.journal = self._journal(pilot, run.saved_at)
                run.progress = self._saved(run, now)
                runs.append(run)
        named: dict[str, list[Run]] = {}
        for run in runs:
            named.setdefault(run.name, []).append(run)
        for name, same in named.items():
            places = apart([run.folder for run in same])
            for run, place in zip(same, places, strict=True):
                run.key = f"{name} ({place})" if len(same) > 1 else name
        self.elsewhere = elsewhere  # whole, for whoever reads it while the next look is under way
        # Those that run are heard from every few seconds, and would change places each time.
        heard = {id(run): 0.0 if run.alive else -run.written for run in runs}
        runs.sort(key=lambda run: (not run.alive, heard[id(run)], in_order(run.name)))
        families(runs)
        return runs

    def _journal(self, pilot: Path, saved_at: float | None) -> journals.Told:
        """What the journal beside a pilot says, if it is this training's own. One that is far
        behind the pilot says nothing of the training that saved it: an earlier training of the
        same name left it there."""
        kept = journals.beside(pilot)
        added = _changed(kept)
        if added is None or (saved_at is not None and saved_at - added > JOURNAL_BEHIND_S):
            return journals.Told()
        return self._journals.setdefault(kept, Reader(kept, journals.Told)).read()

    def _saved(self, run: Run, now: float) -> saved.Progress | None:
        """What its progress file says. While a training learns it rewrites that file every few
        seconds with the same settings, so it is read again only once the log has gone quiet."""
        path = run.folder / f"{run.name}.progress"
        try:
            changed = path.stat().st_mtime_ns
        except FileNotFoundError:
            return None
        at, kept = self._progress.get(path, (None, None))
        learning = run.alive and now - run.written < SETTLED_S
        if at is None or (changed != at and not (learning and kept)):
            kept = saved.progress(path)
            self._progress[path] = (changed, kept)
        return kept


def _changed(path: Path) -> float | None:
    try:
        return path.stat().st_mtime
    except FileNotFoundError:
        return None


def in_order(name: str) -> tuple[int | str, ...]:
    """A name as names are put in order: its numbers count as numbers, so that s2 is before s10."""
    parts = re.split(r"(\d+)", name.lower())
    return tuple(int(part) if i % 2 else part for i, part in enumerate(parts))


def parent(run: Run) -> str | None:
    """The name of the pilot it went on from."""
    start = run.settings.get("carry_on")
    return Path(start).stem if start else None


@lru_cache(maxsize=PAIRS)
def _unshared(one: saved.Progress, other: saved.Progress) -> tuple[str, ...]:
    return tuple(lessons.differing(one.settings, other.settings))


def unshared(one: Run, other: Run) -> tuple[str, ...]:
    """The settings that two trainings do not share. Every look asks it of every two of them, and
    what a training was told does not change, so it is worked out once."""
    if not one.progress or not other.progress:
        return ()
    first, second = sorted((one.progress, other.progress), key=id)  # one pair, either way round
    return _unshared(first, second)


def families(runs: Sequence[Run]) -> None:
    """Tells every run its sisters, in the order of `runs`: the trainings that are the same recipe
    with a setting or two varied, which are as long as it and were told the same but for those."""
    alike: dict[tuple[Any, ...], list[Run]] = {}
    for run in runs:
        told = run.settings
        if told and lessons.UNNAMED not in told:
            alike.setdefault((run.kind, told.get("updates"), told.get("minutes")), []).append(run)
    for family in alike.values():
        for one, other in combinations(family, 2):
            if 0 < len(unshared(one, other)) <= SISTERS_DIFFER_IN:
                one.sisters.append(other)
                other.sisters.append(one)


def tried(run: Run) -> list[str]:
    """The settings that set it apart from its sisters, in the order that settings are shown."""
    apart = {key for other in run.sisters for key in unshared(run, other)}
    return lessons.ordered(key for key in apart if key in run.settings)
