"""Every training in some folders of runs: how far each one is and what state it is in, worked
out from the files it writes. Nothing is written here, and nothing is asked of a training.

A run NAME is what `air65 train-circuit --out runs/NAME.pt ... >> runs/NAME.log` leaves in its
folder: NAME.log, NAME.pt and NAME.progress, and NAME.journal if its training keeps one. Those of
another machine are in a folder of its own in runs/machines, as fetched.py has it.
"""

import math
import re
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import Any

from air65.clusters.fetch import MACHINES, STATE
from air65.clusters.record import FAILED, FINISHED, RUNNING, WAITING
from air65.training import journal as journals
from air65.training.figures import Crashes
from air65.training.logs import Log, Reader, Step, Tested

from . import lessons, saved
from .fetched import CLOCKS_S, Fetched, Job, fetched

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
    "waiting": ("Waiting", "n"),
    "starting": ("Starting", "n"),
    "learning": ("Learning", "y"),
    "levelling off": ("Levelling off", "b"),
    "testing": ("Testing", "b"),
    "finished": ("Finished", "g"),
    "stopped": ("Stopped early", "w"),
    "ended": ("Ended", "w"),
    "stalled": ("Stalled", "r"),
    "failed": ("Failed", "r"),
    "out of touch": ("Out of touch", "w"),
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
    written: float = 0.0  # when its log last grew, or without one when it was sent
    saved_at: float | None = None  # when its pilot was last saved
    alive: bool = False  # a program is writing it now
    began: float | None = None  # when that program began
    far: Fetched | None = None  # the machine that it is on, if that is another than this one
    job: Job | None = None  # and what the queue there knew of it
    key: str = ""  # what the page asks for it by: its name, with its place if two share one
    copies: list[Path] = field(default_factory=list)  # the other folders that hold it too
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

    @property
    def queued(self) -> str | None:
        """What the queue of another machine last said of it, as in clusters/record.py."""
        return self.job.state if self.job else None

    @property
    def machine(self) -> str | None:
        """The name of the other machine that it is on, as far as a queue or a program there knows
        of it. Of a training that is long over and was only sent here, nobody needs that."""
        return self.far.name if self.far and self.job else None

    def seen(self, now: float) -> float:
        """The moment that its files speak of: now, or when they were fetched."""
        return self.far.at if self.far else now

    def quiet_s(self, now: float) -> float:
        """How long it has printed nothing, at most since its program began. What was sent may have
        been written a moment after the machine was asked."""
        return max(self.seen(now) - max(self.written, self.began or 0.0), 0.0)

    @property
    def behind_s(self) -> float:
        """How much longer it may seem silent than it is: what is fetched may be a fetch old."""
        return self.far.every_s or 0.0 if self.far else 0.0

    @property
    def warming_up(self) -> bool:
        """Whether its program has yet to print its first numbers, for the first time or since it
        went on after a stop."""
        last, resumed = self.last, self.log.resumed
        if last is None or (self.began is not None and self.written < self.began):
            return True
        return bool(resumed) and last.update <= resumed[-1] and not self.trained

    def state(self, now: float) -> str:
        """One of STATES."""
        if self.far and self.queued in (RUNNING, WAITING) and self.far.lost(now):
            return "out of touch"
        if self.queued == WAITING:
            return "waiting"
        if not self.alive:
            return self._over()
        quiet = self.quiet_s(now) - self.behind_s
        if self.warming_up:
            return "starting" if quiet < QUIET_STARTING_S else "stalled"
        if self.trained:
            return "testing" if quiet < QUIET_TESTING_S else "stalled"
        if quiet > QUIET_S:
            return "stalled"
        return "levelling off" if self.level() else "learning"

    def _over(self) -> str:
        """Its state now that no program is at it. What another machine's queue says of its
        program counts too: that one may have been ended before it could print why."""
        if self.log.broke or self.queued == FAILED:
            return "failed"
        if self.log.gave_up:
            return "stopped"
        if self.trained or self.queued == FINISHED or (self.share is None and self.log.tests):
            return "finished"
        return "ended" if self.share is None and not self.job else "stopped"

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

    def pace(self) -> float | None:
        """Updates in a second of training, over its last lines."""
        steps = self.log.steps[-LEVEL_LINES:]
        if len(steps) < 2 or steps[-1].elapsed_s <= steps[0].elapsed_s:
            return None
        first, last = steps[0], steps[-1]
        return (last.update - first.update) / (last.elapsed_s - first.elapsed_s)

    def left_s(self) -> float | None:
        """Seconds of training still to go at the pace of its last lines."""
        pace, last = self.pace(), self.last
        if pace is None or last is None:
            return None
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


def copied(one: Run, other: Run) -> bool:
    """Whether two runs of one name are one training that lies in two folders: the last line that
    both have is the same. It says how long the training took to get there and how it did, which no
    two trainings share. A copy is not written to, so two that are being written here are not one.

    One that is written here and one that is fetched can be: a training that was sent to a queue on
    this very computer. Until the first lines of that were fetched, they began at the same time."""
    both, one_is_fetched = one.alive and other.alive, bool(one.far) != bool(other.far)
    if both and not one_is_fetched:
        return False
    lines = min(len(one.log.steps), len(other.log.steps))
    if not lines:
        apart_s = abs(one.began - other.began) if one.began and other.began else math.inf
        return both and apart_s <= CLOCKS_S
    # As text, for a line in which a number ran away: a nan is not even equal to itself.
    return repr(one.log.steps[lines - 1]) == repr(other.log.steps[lines - 1])


def _tells(run: Run) -> tuple[float, ...]:
    """How much a run tells, to choose among its copies: the one that is being written comes first,
    and here rather than where it is fetched from, then the one that goes on the longest, then one
    with what the training saved beside it, then one of another machine, whose queue tells of it
    too, and then the one that is the oldest."""
    beside = (run.progress is not None, run.saved_at is not None, run.far is not None)
    here = run.alive and not run.far
    return (run.alive, here, len(run.log.steps), len(run.log.tests), *beside, -run.written)


def each_once(runs: Sequence[Run]) -> list[Run]:
    """Every training among some runs of one name, once, whichever of the folders hold it."""
    trainings: list[Run] = []
    for run in sorted(runs, key=_tells, reverse=True):
        for training in trainings:
            if copied(run, training):
                training.copies.append(run.folder)
                break
        else:
            trainings.append(run)
    return trainings


def _latest(places: Iterable[Sequence[Run]]) -> list[Run]:
    """The runs of other machines, each once. A training that was sent to one may be told of twice:
    by whoever fetches it, and by itself. Then the later word counts."""
    found: list[Run] = []
    sent: dict[tuple[str, str], Run] = {}
    for run in (run for some in places for run in some):
        if run.far and run.job and run.job.asked is not None:
            known = sent.get((run.far.name, run.name))
            if known is None or (known.far and run.far.at > known.far.at):
                sent[run.far.name, run.name] = run
        else:
            found.append(run)
    return [*found, *sent.values()]


class Runs:
    """The runs in some folders, read again whenever they are looked at. `copies` says that these
    are copies of what other computers write."""

    def __init__(self, folders: list[Path], copies: bool = False) -> None:
        self.copies = copies
        self.folders = list(dict.fromkeys(folder.resolve() for folder in folders))  # each once
        self._readers: dict[Path, Reader[Log]] = {}
        self._journals: dict[Path, Reader[journals.Told]] = {}
        # What each progress file said, when it was written then, and when its program had begun.
        self._progress: dict[Path, tuple[int, float | None, saved.Progress | None]] = {}
        self._fetched: dict[Path, tuple[int, Fetched | None]] = {}
        self.elsewhere: dict[str, list[Tested]] = {}  # tests in logs that are no training's
        self.machines: list[Fetched] = []  # the others whose trainings are fetched

    def add(self, folder: Path) -> None:
        """Looks in this folder too from now on."""
        if folder.resolve() not in self.folders:
            self.folders.append(folder.resolve())

    def look(self, now: float, alive: Mapping[Path, float] | None = None) -> list[Run]:
        """Every run as it is now, each with its sisters: those being written first, then those on
        a machine that is out of touch and those that wait their turn, each by their names, and
        then the newest. One that was copied into another folder is there once. `alive` are the
        logs and the pilot files that a program is writing, with when each program began."""
        writing = {path.resolve(): began for path, began in (alive or {}).items()}
        runs: list[Run] = []
        elsewhere: dict[str, list[Tested]] = {}
        machines = self._machines()
        for folder in self.folders:
            if any(far.folder == folder for far in machines):
                continue
            for path in sorted(folder.glob("*.log")):
                began = writing.get(path, writing.get(path.with_suffix(".pt")))
                run = Run(path.stem, folder, self._log(path), alive=began is not None, began=began)
                if run.log.steps or run.alive:
                    runs.append(self._read(run, now))
                elif run.log.tests:
                    elsewhere[run.name] = run.log.tests
        runs += [self._read(run, now) for run in _latest(map(self._there, machines))]
        named: dict[str, list[Run]] = {}
        for run in runs:
            named.setdefault(run.name, []).append(run)
        runs = []
        for name, found in named.items():
            same = each_once(found)
            places = apart([run.folder for run in same])
            for run, place in zip(same, places, strict=True):
                run.key = f"{name} ({place})" if len(same) > 1 else name
            runs += same
        # Both whole, for whoever reads them while the next look is under way.
        self.elsewhere, self.machines = elsewhere, machines
        runs.sort(key=lambda run: _place(run, now))
        families(runs)
        return runs

    def _machines(self) -> list[Fetched]:
        """The other machines whose trainings are fetched into these folders."""
        within = (MACHINES.name + "/*", MACHINES.name + "/*/*")  # the second of a single training
        places = [
            (folder, *(place for some in within for place in sorted(folder.glob(some))))
            for folder in self.folders
        ]
        found = []
        for folder in dict.fromkeys(place for some in places for place in some):
            try:
                changed = (folder / STATE).stat().st_mtime_ns
            except OSError:
                continue  # as for every folder of this machine's own runs
            at, far = self._fetched.get(folder, (None, None))
            if at != changed:
                far = fetched(folder)
                self._fetched[folder] = (changed, far)
            if far:
                found.append(far)
        return found

    def _there(self, far: Fetched) -> list[Run]:
        """The runs of another machine: every one that its queue knew, also before it has printed
        a line, and every other one that has a log here."""
        found = []
        for name in {path.stem for path in far.folder.glob("*.log")} | far.jobs.keys():
            job = far.jobs.get(name)
            began = job.began if job and job.state == RUNNING else None
            log = self._log(far.folder / f"{name}.log")
            run = Run(name, far.folder, log, began=began, far=far, job=job)
            run.alive = run.queued == RUNNING
            if log.steps or job:
                found.append(run)
        return found

    def _log(self, path: Path) -> Log:
        return self._readers.setdefault(path, Reader(path, Log)).read()

    def _read(self, run: Run, now: float) -> Run:
        """The run, with what its other files say of it."""
        pilot, job = run.folder / f"{run.name}.pt", run.job or Job("")
        run.written = _changed(run.folder / f"{run.name}.log", run.far) or job.asked or 0.0
        run.saved_at = job.saved or _changed(pilot, run.far)
        run.journal = self._journal(pilot, run)
        run.progress = self._saved(run, now)
        return run

    def _journal(self, pilot: Path, run: Run) -> journals.Told:
        """What the journal beside a pilot says, if it is this training's own. One that is far
        behind the pilot says nothing of the training that saved it: an earlier training of the
        same name left it there."""
        kept, saved_at = journals.beside(pilot), run.saved_at
        added = _changed(kept, run.far)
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
        at, began, kept = self._progress.get(path, (None, None, None))
        # Another program may be another training, under the name of an earlier one.
        learning = run.alive and run.quiet_s(now) < SETTLED_S and run.began == began
        if at is None or (changed != at and not (learning and kept)):
            kept = saved.progress(path)
            self._progress[path] = (changed, run.began, kept)
        return kept


def _changed(path: Path, far: Fetched | None = None) -> float | None:
    """When a file was last written to, by this computer's clock also if it is another machine's.
    None if there is no such file."""
    try:
        return path.stat().st_mtime + (far.ahead_s if far else 0.0)
    except FileNotFoundError:
        return None


def _place(run: Run, now: float) -> tuple[int, float, tuple[int | str, ...]]:
    """Where a run stands among the others: see Runs.look(). Those that run are heard from every
    few seconds, and would change places each time if that counted."""
    if run.alive:
        return int(bool(run.far and run.far.lost(now))), 0.0, in_order(run.name)
    if run.queued == WAITING:
        return 2, 0.0, in_order(run.name)
    return 3, -run.written, in_order(run.name)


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
