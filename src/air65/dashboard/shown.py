"""What the screens show of a training: its state in words, how far it is, its curves, its health,
where it came from and how its pilot did. Everything made here is plain lists, numbers and words,
ready to send."""

import math
import statistics
import time
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from air65.clusters.record import WAITING
from air65.tracks.layouts import OWN, about, names
from air65.training import journal as journals
from air65.training.figures import CLIP, FADES_FROM, KL_TARGET, Crashes
from air65.training.logs import Step

from . import gauges, lessons, pilots
from .airtime import flown, flying
from .fetched import Fetched
from .flights import Flights
from .runs import (
    LEARNING,
    QUIET_S,
    RECENT_LINES,
    STATES,
    Run,
    best,
    in_order,
    middle,
    parent,
    tried,
    unshared,
    watched,
)
from .words import MINUTE, NONE, clock, lasting, listed, many, percent, roughly, when

POINTS = 500  # in a curve on the screen
BESIDE_POINTS = 200  # in the curve of another run drawn behind it
SMALL = 24  # in the curve of a run in a list
TREND_LINES = 30  # five minutes of a pilot's lines, against which its last minute is held
TREND = 0.02  # a change smaller than this share is level
HOLDING = 0.1  # the share below its best at which a training has slipped
STEADY = 0.6  # the share of its usual speed below which a training has slowed
LURCH = 2 * KL_TARGET  # an update that moves the pilot's choices further makes ppo.py step down
SAVED_LATELY_S = 120.0
CARD_FULL = 0.95  # of its memory
EVENTS = 9  # in What happened
NEAREST = 12  # sisters at most that a run is shown with, one by one
TOGETHER_S = 120.0  # trainings that begin no longer than this after one another are a batch
FEW = 3  # trainings of a batch at most that are each an event of their own
GLANCE = (  # the settings worth a look on the first screen
    "carry_on",
    "circuits",
    "made_up",
    "drones",
    "by_camera",
    "conditions.video_frames",
    "conditions.stick_frames",
    "last_crash",
)


@dataclass(frozen=True)
class Measure:
    """One of the numbers a training prints."""

    name: str
    unit: str  # after the number
    better: str  # "higher", "lower", or nothing where neither is better
    digits: int | None  # after the point, as the training prints it; None for one like 1e-05
    says: str
    whole: bool = False  # drawn from nothing up, so that a small change looks as small as it is
    aim: float | None = None  # where the training tries to keep it


MEASURES = {
    "reward": Measure(
        "Reward",
        "points a second",
        "higher",
        2,
        "What a drone earns in a second of flying.",
    ),
    "gates": Measure(
        "Gates", "a second", "higher", 2, "Gates that a drone flies through in a second."
    ),
    "crashes": Measure(
        "Crashes", "a second", "lower", 3, "How often a drone crashes in a second of flying."
    ),
    "gave_up": Measure(
        "Gave up",
        "a second",
        "lower",
        3,
        "How often a drone is taken out for reaching no gate.",
    ),
    "spread": Measure(
        "Trying things out",
        "",
        "",
        2,
        "The chance it adds to its sticks, to find better ways.",
    ),
    "step": Measure(
        "Step size",
        "",
        "",
        None,
        "How far one update may move the pilot.",
    ),
    "loss": Measure(
        "Loss", "", "lower", 3, "How wrong the detector is about the pictures it is shown."
    ),
    # The ones below are of the learning itself. A training writes them into its journal.
    journals.CHANGE: Measure(
        "Change",
        "",
        "",
        3,
        f"How far an update moved the pilot's choices. It aims at {KL_TARGET:g}.",
        aim=KL_TARGET,
    ),
    journals.FORESEEN: Measure(
        "Foreseen",
        "",
        "higher",
        2,
        "How well the judge foresaw the points: 1 is fully, 0 not at all.",
    ),
    journals.HELD: Measure(
        "Held back",
        "",
        "",
        2,
        f"Share of choices that an update moved by more than {percent(CLIP)}.",
    ),
    journals.MISS: Measure(
        "Judge's error",
        "",
        "lower",
        3,
        "How far off the judge's guess was, squared.",
    ),
    journals.PULL: Measure(
        "Pull",
        "",
        "",
        2,
        "How hard a batch pulls on the pilot. It should not keep growing.",
    ),
}
SPEED_SAYS = "How fast the training runs."


def measure(key: str, counts: str) -> Measure:
    """What a number is called and means. One that is not known here keeps its own name."""
    if key == "speed":
        return Measure("Speed", f"{counts} a second", "higher", 1, SPEED_SAYS, whole=True)
    return MEASURES.get(key, Measure(key.replace("_", " ").capitalize(), "", "", 3, ""))


def number(value: float | None, digits: int | None) -> str:
    """A number as the training prints it, or a dash where there is none."""
    if value is None or math.isnan(value):
        return NONE
    return f"{value:.0e}" if digits is None else f"{value:.{digits}f}"


def thinned[T](items: list[T], most: int) -> list[T]:
    """At most about `most` of them, evenly picked, and always the last."""
    if len(items) <= most:
        return list(items)
    every = -(-len(items) // most)
    return items[(len(items) - 1) % every :: every]


def series(
    steps: list[Step], most: int = POINTS, kept: journals.Told | None = None
) -> dict[str, list[float]]:
    """The numbers of a training as curves: one list for each, all as long as "update". With its
    journal, the numbers of that too, each at the line it was written with."""
    picked = thinned(steps, most)
    curves: dict[str, list[float]] = {
        "update": [step.update for step in picked],
        "hours": [round(step.elapsed_s / 3600, 4) for step in picked],
        "speed": [step.speed for step in picked],
    }
    for name in picked[-1].values if picked else ():
        curves[name] = [step.values.get(name, float("nan")) for step in picked]
    if kept is None or not picked:
        return curves
    noted = [kept.steps.get(step.update, {}) for step in picked]  # of its journal, line by line
    for name in kept.now:
        if name not in curves:
            curves[name] = [numbers.get(name, float("nan")) for numbers in noted]
    return curves


def inner(run: Run) -> list[str]:
    """The numbers of the learning itself that its journal has and its lines have not, in the
    order it writes them."""
    printed = series(run.log.steps[-1:])
    return [name for name in run.journal.now if name not in printed]


def measures(run: Run) -> list[dict[str, Any]]:
    """What each of its curves is called and means: the ones it prints in their order, then
    those of its journal, marked as the inner ones."""
    last = run.last
    if not last:
        return []
    found: list[dict[str, Any]] = []
    noted = inner(run)
    for key in (*last.values, "speed", *noted):
        told = measure(key, last.counts)
        found.append({"key": key, "name": told.name, "unit": told.unit, "better": told.better})
        found[-1] |= {"digits": told.digits, "says": told.says, "whole": told.whole}
        found[-1] |= {"inner": key in noted, "aim": told.aim}
    return found


def trend(steps: list[Step], key: str) -> str:
    """Whether a number went "up" or "down" over the last minutes, or stayed "level"."""
    lately, before = steps[-RECENT_LINES:], steps[-TREND_LINES:-RECENT_LINES]
    if len(before) < RECENT_LINES:
        return "level"
    now, then = _middle(lately, key), _middle(before, key)
    if not abs(now - then) > TREND * max(abs(then), 1e-9):
        return "level"
    return "up" if now > then else "down"


def _middle(steps: list[Step], key: str) -> float:
    return middle(steps, key) if key != "speed" else sorted(s.speed for s in steps)[len(steps) // 2]


def cells(run: Run) -> list[dict[str, Any]]:
    """Its numbers of this moment, each with which way it is going and whether that is good."""
    last = run.last
    if not last:
        return []
    found: list[dict[str, Any]] = []
    for key in (*last.values, "speed"):
        told, way = measure(key, last.counts), trend(run.log.steps, key)
        value = last.speed if key == "speed" else last.values[key]
        good = (
            None
            if way == "level" or not told.better
            else (way == "up") == (told.better == "higher")
        )
        found.append({"key": key, "name": told.name, "value": number(value, told.digits)})
        found[-1] |= {"unit": told.unit, "trend": way, "good": good}
    return found


def _left_s(run: Run, state: str, now: float) -> float | None:
    """Seconds of training still to go while it learns, in whole minutes: those from the minute that
    it is to the one it ends in, so that how long and until when agree wherever they stand. One that
    was fetched from another machine has gone on since then. If it should be through by now, that is
    known once it is fetched again."""
    left = run.left_s() if state in LEARNING else None
    if left is not None and run.far:
        left -= now - run.seen(now)
        if left <= 0:
            return None
    if left is None:
        return None
    return max((now + left) // MINUTE - now // MINUTE, 1) * MINUTE


def _heard(run: Run, state: str, now: float) -> str:
    """When it was last heard from. One that has not begun yet was sent then."""
    if run.far and state == "out of touch":
        return when(run.far.came, now)
    return ("" if run.last or state != "waiting" else "sent ") + when(run.written, now)


def progress(run: Run, state: str, now: float) -> list[dict[str, str]]:
    """The rows under the bar of how far it is."""
    last = run.last
    if not last:
        return []
    rows = [("Training for", lasting(last.elapsed_s))]
    left = _left_s(run, state, now)
    if left is not None:
        day = "" if time.localtime(now + left)[:3] == time.localtime(now)[:3] else ", tomorrow"
        rows += [
            ("Time left", f"about {lasting(left)}"),
            ("Ends at about", clock(now + left) + day),
        ]
    elif not run.alive or state == "out of touch":
        rows.append(("Last heard from", _heard(run, state, now)))
    if told := flown(run, now):
        rows.append(("Flown so far", roughly(told.s)))
    rows.append(("Speed", f"{last.speed:g} {last.counts.replace('M ', 'million ')} a second"))
    return [{"name": name, "value": value} for name, value in rows]


def marks(run: Run) -> list[dict[str, Any]]:
    """Where in a training its rules change, as shares of it."""
    if run.kind != "pilot" or run.share is None:
        return []
    found = [{"share": FADES_FROM, "says": "Steps and trying out shrink from here"}]
    crash = run.settings.get("last_crash")
    if crash is not None and not run.settings.get("carry_on"):
        start, end = Crashes().grows
        found.append({"share": start, "says": "A crash costs more from here"})
        found.append({"share": end, "says": f"A crash costs the full {-crash:g} points"})
    return sorted(found, key=lambda mark: mark["share"])


def facts(run: Run) -> list[dict[str, Any]]:
    """The settings worth a glance, and after them the ones that set it apart from its sisters."""
    apart = tried(run)
    rows = []
    for key in dict.fromkeys((*GLANCE, *apart)):
        if key in run.settings:
            value = lessons.said(key, run.settings[key])[1]
            rows.append({"name": lessons.named(key), "value": value, "tried": key in apart})
    return rows


def settings(run: Run, before: Run | None = None) -> list[dict[str, Any]]:
    """Every setting, with the ones marked that set it apart from its sisters, and beside each what
    the run `before` it was told, where it went on from one that saved that."""
    apart, theirs = tried(run), before.settings if before else {}
    return [
        row | {"tried": row["key"] in apart, "before": lessons.words(theirs, row["key"])}
        for row in lessons.told(run.settings)
    ]


def _check(name: str, ok: bool, well: str, ill: str, value: str = "") -> dict[str, Any]:
    """`value` is the number it goes by, for where there is no room to say more."""
    return {"name": name, "ok": ok, "says": well if ok else ill, "value": value}


def _learning(kept: journals.Told) -> list[dict[str, Any]]:
    """What a journal says of a training's health, once it holds a minute of it: whether its
    updates stay small, and whether its judge knows what is coming."""
    lately = list(kept.steps.values())[-RECENT_LINES:]
    if len(lately) < RECENT_LINES:
        return []

    def middle_of(name: str) -> float | None:
        said = [numbers[name] for numbers in lately if math.isfinite(numbers.get(name, math.nan))]
        return statistics.median(said) if said else None

    found = []
    if (change := middle_of(journals.CHANGE)) is not None:
        moved = f"its choices moved {change:.3f}"
        well, ill = f"{moved}; up to {LURCH:g} is fine", f"{moved}; over {LURCH:g} is a lurch"
        found.append(_check("Updates are gentle", change <= LURCH, well, ill, f"{change:.3f}"))
    if (foreseen := middle_of(journals.FORESEEN)) is not None:
        well = f"it foresees {percent(foreseen)} of the swings in points to come"
        ill = "its guesses are no better than an average"
        seen = percent(max(foreseen, 0.0))
        found.append(_check("The judge foresees", foreseen > 0, well, ill, seen))
    return found


def checks(run: Run, now: float, card_full: float | None = None) -> list[dict[str, Any]]:
    """What can be told of a training's health from outside, each with whether it is well."""
    steps, last = run.log.steps, run.last
    if not last:
        return []
    quiet, every = run.quiet_s(now), 20 if run.kind == "detector" else 10
    ago = "before the last news" if run.far else "ago"
    well, ill = f"last line {lasting(quiet)} {ago}", f"nothing for {lasting(quiet)}"
    ill += f"; it prints every {every} s"
    writes = quiet - run.behind_s <= QUIET_S
    found = [_check("Still writing", writes, well, ill, f"{lasting(quiet)} ago")]
    latest = (run.journal.now | last.values).items()
    odd = [measure(key, "").name for key, value in latest if not abs(value) < 1e30]
    sound = "no number has run away"
    found.append(_check("Numbers are sound", not odd, sound, f"{listed(odd)} is not a number"))
    recent = steps[-RECENT_LINES:]
    if told := watched(steps):
        key, way = told
        top, lately, name = best(steps, key, way), middle(recent, key), MEASURES[key].name
        held = way * (lately - top) >= -HOLDING * max(abs(top), 0.1)
        well = f"{lately:.2f} now, {top:.2f} at its best"
        ill = f"{lately:.2f} now, but {top:.2f} at its best"
        found.append(_check(f"{name} holding", held, well, ill, f"{lately:.2f}"))
    found += _learning(run.journal)
    usual, lately = _middle(steps, "speed"), _middle(recent, "speed")
    pace, steady = f"{lately:g} {last.counts} a second", lately >= STEADY * usual
    ill = f"{pace}, usually {usual:g}"
    found.append(_check("Speed steady", steady, pace, ill, f"{lately:g} {last.counts[0]}"))
    if run.saved_at is not None:
        age = run.seen(now) - run.saved_at
        says = f"pilot file written {lasting(age)} {ago}"
        lately_saved = age - run.behind_s <= SAVED_LATELY_S
        found.append(_check("Saved lately", lately_saved, says, says, f"{lasting(age)} ago"))
    if card_full is not None:
        full, room = percent(card_full), card_full < CARD_FULL
        well = f"{full} of the card's memory in use"
        ill = f"{well}: little is left"
        found.append(_check("Card has room", room, well, ill, f"{full} full"))
    return found


def files(run: Run, now: float) -> list[dict[str, str]]:
    """What it has written, with what each file is for."""
    kinds = {  # in few words: the file's name, size and time stand beside them on one line
        ".pt": "The pilot" if run.kind == "pilot" else "The detector",
        ".progress": "To go on from after a stop",
        ".log": "What it printed",
        journals.ENDING: "Its journal of the learning",
        ".history": "Earlier copies of the pilot",
    }
    if not run.journal.starts and not run.journal.steps:
        del kinds[journals.ENDING]  # one that an earlier training of its name left is not its own
    found = []
    for ending, what in kinds.items():
        path, ahead = run.folder / (run.name + ending), run.far.ahead_s if run.far else 0.0
        if path.exists():
            size, written = path.stat().st_size, when(path.stat().st_mtime + ahead, now)
            shown = f"{size / 1e6:.1f} MB" if size >= 1e5 else f"{size / 1e3:.0f} kB"
            found.append({"name": path.name, "what": what, "size": shown, "written": written})
    return found


def place(run: Run, now: float) -> dict[str, Any] | None:
    """Where it is, for one that is on another machine: the card it has there, and what the queue
    there knew of it, with the command it was sent with."""
    far, job = run.far, run.job
    if not far or not job:
        return None
    rows = []
    if run.alive and (card := far.card(run.name)):
        rows.append(("Its card", f"{card.name}, {percent(card.busy)} busy, {card.heat_c:.0f} °C"))
        used = f"{card.used_mb / 1024:.1f} of {card.total_mb / 1024:.1f} GB in use"
        rows.append(("The card's memory", used))
    if run.alive and job.node:
        rows.append(("Runs on", job.node))
    if job.until is not None:
        rows.append(("May run until", f"{when(job.until, now)}, and then goes on later"))
    if job.began is not None:
        times = f"{many(job.tries, 'time')}, last " if job.tries > 1 else ""
        rows.append(("Started", times + when(job.began, now)))
    elif job.asked is not None:
        rows.append(("Sent", when(job.asked, now)))
    return {
        "name": far.name,
        "heard": _fetched(far, now),
        "rows": [{"name": name, "value": value} for name, value in rows],
        "command": job.command,
    }


def _fetched(far: Fetched, now: float) -> str:
    """When something was last fetched from another machine."""
    if far.lost(now):
        return f"no word since {when(far.came, now)}"
    ago = when(far.came, now) if far.every_s is None else f"{lasting(now - far.came)} ago"
    return f"fetched {ago}"


def machines(others: Sequence[Fetched], runs: Sequence[Run], now: float) -> list[dict[str, Any]]:
    """The other machines, each with how many of its trainings run and wait there and when it was
    last heard from."""
    found = []
    newest: dict[str, Fetched] = {}  # one machine may have its trainings in several folders
    for far in sorted(others, key=lambda far: far.came):
        newest[far.name] = far
    for far in (newest[name] for name in dict.fromkeys(far.name for far in others)):
        there = [run for run in runs if run.machine == far.name]
        waiting, running = (
            sum(run.queued == WAITING for run in there),
            sum(run.alive for run in there),
        )
        # One of a queue on this machine runs here, and is counted here.
        said = [f"{running} running"] if running or not waiting else []
        if waiting:
            said.append(f"{waiting} waiting")
        said.append(_fetched(far, now))
        found.append({"name": far.name, "value": ", ".join(said), "lost": far.lost(now)})
        found[-1]["heard"] = f"{lasting(max(now - far.came, 0.0))} ago"
    return found


def _code(start: journals.Start) -> str:
    """The version of the code that a training started with, in a few words."""
    if not start.code:
        return "not known"
    return f"commit {start.code}" + (", with changes" if start.changed else "")


def origin(run: Run, now: float) -> dict[str, Any] | None:
    """Where it came from, as its journal says: the version of its code, when it began and when
    it last went on after a stop, and the command it was last started with."""
    starts = run.journal.starts
    if not starts:
        return None
    first, last = starts[0], starts[-1]

    def at(start: journals.Start) -> str:
        return when(start.at, now) if start.at is not None else NONE

    rows = [("Its code", ", then ".join(dict.fromkeys(_code(start) for start in starts)))]
    if first.update == 0:
        rows.append(("Began", at(first)))
    else:
        rows.append(("Its journal begins", f"at update {first.update:,}, {at(first)}"))
    if len(starts) > 1:
        again = len(starts) - 1
        name = "Went on after a stop" if again == 1 else f"Went on {many(again, 'time')}, last"
        rows.append((name, f"from update {last.update:,}, {at(last)}"))
    for name, value in last.more.items():
        if isinstance(value, str | int | float):
            rows.append((name.replace("_", " ").capitalize(), str(value)))
    return {
        "rows": [{"name": name, "value": value} for name, value in rows],
        "command": last.said,
    }


def nearest(run: Run, sisters: list[Run]) -> list[Run]:
    """The ones of its sisters that it is shown with: those that were told most like it, where
    there are many."""
    return sorted(sisters, key=lambda other: len(unshared(run, other)))[:NEAREST]


# How the verdicts on a pilot against many others are counted up.
COUNTED = {
    "better": "better than",
    "worse": "worse than",
    "same": "as good as",
    "mixed": "better in one thing and worse in another than",
}


def _counted(run: Run, others: list[Run]) -> str:
    """How its pilot did against each of many, in a sentence."""
    verdicts = [held["verdict"] for other in others if (held := pilots.held_against(run, other))]
    counts = [(words, verdicts.count(key)) for key, words in COUNTED.items()]
    told = [f"{words} {count}" for words, count in counts if count]
    if unlike := len(others) - sum(count for _, count in counts):
        told.append(f"not comparable with {unlike}")
    return f"Of its {len(others)} sister runs that were tested it is {listed(told)}."


def result(run: Run, runs: list[Run], race: pilots.Pilot | None = None) -> dict[str, Any] | None:
    """How its pilot did in its tests, against the records, against what it went on from and
    against its sisters, each with what it was told differently. Where it has many, that is told
    of those most like it, and of all of them only how many it is better than. `race` is the
    pilot that is the standard one."""
    mine = pilots.by_circuit(run.tests())
    if not mine:
        return None
    before = next((other for other in runs if other.name == parent(run) and other.tests()), None)
    others = [(before, "what it went on from")] if before else []
    tested = [sister for sister in run.sisters if sister.tests() and sister is not before]
    for sister in nearest(run, tested):
        theirs = sister.settings
        differs = lessons.differing(run.settings, theirs)
        others.append((sister, listed(lessons.briefly(theirs, differs)) or "its sister"))
    against = []
    for other, what in others:
        theirs = pilots.by_circuit(other.tests())
        row = {"name": other.name, "key": other.key, "what": what, "tracks": pilots.cells(theirs)}
        against.append(row | {"judged": pilots.held_against(run, other)})
    standard = pilots.beside(run, race)
    tracks = [
        pilots.track(circuit)
        | pilots.cell(test)
        | {"details": test.details and asdict(test.details), "standard": standard.get(circuit)}
        for circuit, test in mine.items()
    ]
    counted = _counted(run, tested) if len(tested) > NEAREST else ""
    return {"tracks": tracks, "against": against, "counted": counted}


def _at(run: Run) -> str:
    target = run.settings.get("updates")
    if not run.last:
        return "no numbers yet"
    return f"update {run.update:,}" + (f" of {target:,}" if target else "")


def _tag(run: Run, state: str, now: float) -> str:
    """The few words under the big one on the banner."""
    target, on = run.settings.get("updates"), f", on {run.machine}" if run.machine else ""
    match state:
        case "testing":
            tests = len(run.settings.get("circuits", [])) + bool(run.settings.get("made_up"))
            test = f"Test {min(len(run.tests()) + 1, tests)} of {tests}" if tests else "Testing"
            return test + on
        case "finished":
            done = f"{target:,} updates" if target else _at(run).capitalize()
            return done + (", tested" if run.tests() else ", not tested") + on
        case "stalled":
            return f"Silent for {lasting(run.quiet_s(now))}{on}"
        case "out of touch" if run.far:
            return f"No word from {run.far.name} for {lasting(now - run.far.came)}"
        case _:
            return _at(run).capitalize() + on


WHY = {  # what a state means, where that is the same for every training
    "starting": "The first numbers come within a minute or two.",
    "testing": (
        "Its pilot flies 1,000 new drones, ten laps on each track. A test prints nothing until it "
        "is done."
    ),
    "stopped": "It ended early, with no error. Start it again with --resume to go on.",
    "ended": "Its files do not say whether it finished.",
}


def _there(run: Run, far: Fetched, now: float) -> str:
    """What is to be said of one on a machine that is out of touch."""
    did = "waited for its turn" if run.queued == WAITING else "was running"
    if far.itself:
        why = "It has sent nothing since."
        if far.chips:  # a computer of its own, that sends all that is on it
            why = f"{far.name} is off, or has no network."
        return f"It {did} on {far.name} when last heard from, {when(far.came, now)}. {why}"
    return (
        f"It {did} on {far.name} when last heard from, {when(far.came, now)}. The fetching here "
        f"has stopped, or {far.name} can't be reached. The training goes on without either."
    )


def _why(run: Run, state: str, now: float) -> str:
    """What its numbers don't say of its state, in a sentence or two. Often that is nothing."""
    says = _doing(run, state, now)
    if run.far and run.far.every_s is None and (run.alive or state == "waiting"):
        says += f" Last fetched {when(run.far.came, now)}."
    return says.strip()


def _doing(run: Run, state: str, now: float) -> str:
    there = run.job.why if run.job else ""
    match state:
        case "waiting" if run.far:
            why = f": {there}" if there else ""
            on = " It goes on from where it saved." if run.last else ""
            return f"It waits for its turn on {run.far.name}{why}.{on}"
        case "out of touch" if run.far:
            return _there(run, run.far, now)
        case "stopped" if run.log.gave_up:
            return f"It {run.log.gave_up}."
        case "stopped" if there:
            again = "" if "batch again" in there else " Its batch, sent again, goes on with it."
            return f"It ended before it was through: {there}.{again}"
        case "learning":
            return ""  # its numbers say it
        case "levelling off":
            return "It has not beaten its best of ten minutes ago."
        case "finished":
            return "" if run.tests() else "Its log has no tests."
        case "stalled":
            silent, every = lasting(run.quiet_s(now)), 20 if run.kind == "detector" else 10
            still = f"Its program is still there but has printed nothing for {silent}."
            return f"{still} It should print every {every} s."
        case "failed":
            return f"It ended with an error: {run.log.broke or there}"
        case _:
            return WHY[state]


def _line(run: Run, state: str, now: float) -> str:
    """One line on it for a list."""
    says = _briefly(run, state, now)
    if run.far and run.far.every_s is None and (run.alive or state == "waiting"):
        says += f", as of {when(run.far.came, now)}"
    return says


def _briefly(run: Run, state: str, now: float) -> str:
    tests, heard = list(pilots.by_circuit(run.tests()).values()), _heard(run, state, now)
    match state:
        case "learning" | "levelling off":
            left = _left_s(run, state, now)
            return _at(run).capitalize() + (
                f", about {lasting(left)} left" if left is not None else ""
            )
        case "waiting" if run.job and run.job.why:
            return f"Waiting, {_at(run)}: {run.job.why}"
        case "out of touch":
            return f"No word since {heard}, {_at(run)}"
        case "finished" if tests:
            finished = listed([str(test.finished) for test in tests])
            return f"Finished {heard}: {finished} of {tests[0].drones:,} flew clean"
        case "finished":
            return f"Finished {heard}, not tested"
        case "stopped" | "ended" | "failed":
            return f"{STATES[state][0]} {heard} at {_at(run)}"
        case "stalled":
            return f"Silent for {lasting(run.quiet_s(now))}, at {_at(run)}"
        case _:
            return f"{STATES[state][0]}, {_at(run)}"


def _tries(run: Run) -> list[str]:
    """What sets it apart from its sisters, each in a few words."""
    return [lessons.brief(key, run.settings[key]) for key in tried(run)]


def _chips(run: Run, now: float) -> list[dict[str, Any]] | None:
    """The numbers of the machine that it runs on, if that is another one: all of a computer that
    sends them, and of any other its card's. None where there are none."""
    far = run.far
    if not far or not run.alive or far.lost(now):
        return None
    if far.chips:
        return list(far.chips)
    return gauges.of_card(card, run.name, far.at) if (card := far.card(run.name)) else None


def _small(run: Run) -> list[float]:
    """How a run went from its first line to its last, in few enough numbers for a curve as small
    as a row of a list: its reward, or for one that has none its loss."""
    return [
        value
        for step in thinned(run.log.steps, SMALL)
        if math.isfinite(value := step.values.get("reward", step.values.get("loss", math.nan)))
    ]


def _group(run: Run) -> str:
    """What a run is for, in a word or two by which the page can sift them."""
    told = run.settings
    if run.kind != "pilot":
        return "Detector"
    if told.get("made_up"):
        return "Unseen tracks"
    if told.get("pace"):
        return "Slow"
    circuits = told.get("circuits") or []
    own = [name for name in circuits if name in names() and about(name)["maker"] == OWN]
    return "First flights" if own else "Racing"


def summary(run: Run, now: float) -> dict[str, Any]:
    """What the lists and the banner show of a run."""
    state, last, share = run.state(now), run.last, run.share
    left, airtime = _left_s(run, state, now), flown(run, now)
    word, look = STATES[state]
    tests = pilots.by_circuit(run.tests())
    return {
        "key": run.key,
        "name": run.name,
        "kind": run.kind,
        "state": state,
        "banner": word,
        "look": look,
        "tag": _tag(run, state, now),
        "why": _why(run, state, now),
        "line": _line(run, state, now),
        "alive": run.alive,
        "waits": run.queued == WAITING,
        "machine": run.machine,
        "chips": _chips(run, now),
        "update": run.update,
        "of": run.settings.get("updates"),
        "share": share,
        "left": lasting(left) if left is not None else None,
        "left_s": left,
        "heard": _heard(run, state, now),
        "heard_at": run.written,
        "flown": roughly(airtime.s) if airtime else None,
        "flown_s": airtime.s if airtime else None,
        "flying": flying(run, now),
        "now": (run.journal.now | last.values | {"speed": last.speed}) if last else {},
        "tries": _tries(run),
        "parent": parent(run),
        "group": _group(run),
        "learned": lessons.learned(run.settings),
        "hours": last.elapsed_s / 3600 if last else None,
        "curve": _small(run),
        "tests": [pilots.track(circuit) | pilots.cell(test) for circuit, test in tests.items()],
    }


def detail(
    run: Run,
    runs: list[Run],
    now: float,
    flights: Flights,
    card_full: float | None = None,
    race: pilots.Pilot | None = None,
) -> dict[str, Any]:
    """Everything the screens show of one run."""
    state, sisters = run.state(now), nearest(run, run.sisters)
    # What it went on from is held beside it too, whatever that was told.
    before = [other for other in runs if other.name == parent(run) and other.last]
    beside = [
        {
            "key": other.key,
            "name": other.name,
            "tries": _tries(other),
            "series": series(other.log.steps, BESIDE_POINTS, other.journal),
        }
        for other in [other for other in before[:1] if other not in sisters] + sisters
    ]
    return summary(run, now) | {
        "series": series(run.log.steps, POINTS, run.journal),
        "measures": measures(run),
        "beside": beside,
        "marks": marks(run),
        "progress": progress(run, state, now),
        "cells": cells(run),
        "facts": facts(run),
        "settings": settings(run, before[0] if before else None),
        "origin": origin(run, now),
        "place": place(run, now),
        "checks": checks(run, now, card_full) if state in (*LEARNING, "stalled") else [],
        "result": result(run, runs, race),
        "flights": flights.of(run),
        "files": files(run, now),
        "said": run.log.said[-8:],
        "error": run.log.error[-12:],
        "resumed": run.log.resumed,
    }


def compared(chosen: list[Run], now: float) -> dict[str, Any]:
    """Some runs side by side: their curves, the settings they do not share, and how the later
    ones did in their tests against the first."""
    told = [run.settings for run in chosen]
    apart = dict.fromkeys(key for other in told[1:] for key in lessons.differing(told[0], other))
    differs = []
    for key in apart:
        values = [lessons.words(mine, key) or NONE for mine in told]
        differs.append({"name": lessons.named(key), "values": values})
    return {
        "runs": [
            summary(run, now)
            | {"series": series(run.log.steps, POINTS, run.journal), "measures": measures(run)}
            for run in chosen
        ],
        "differs": differs,
        "judged": [pilots.held_against(run, chosen[0]) for run in chosen[1:]],
        "rule": pilots.RULE,
    }


def _on(run: Run) -> str:
    return f" on {run.machine}" if run.machine else ""


def _begun(runs: list[Run]) -> list[tuple[float, str, str]]:
    """The running trainings that began, each with what it tries. A batch of more than a few that
    began together on one machine is one event."""
    began = [(run.began, run) for run in runs if run.alive and run.began]
    batches: list[list[tuple[float, Run]]] = []
    for at, run in sorted(began, key=lambda one: (_on(one[1]), one[0])):
        then, before = batches[-1][-1] if batches else (0.0, run)
        if batches and _on(before) == _on(run) and at - then <= TOGETHER_S:
            batches[-1].append((at, run))
        else:
            batches.append([(at, run)])
    found = []
    for batch in batches:
        if len(batch) > FEW:
            first, second, *more = sorted((run.name for _, run in batch), key=in_order)
            names = f"{first}, {second} and {len(more)} more"
            says = f"{len(batch)} trainings {_started(run for _, run in batch)}: {names}"
            found.append((batch[-1][0], "y", says))
            continue
        for at, run in batch:
            apart = listed(_tries(run))
            says = f"{run.name} {_started([run])}" + (f": {apart}" if apart else "")
            found.append((at, "y", says))
    return found


def _started(together: Iterable[Run]) -> str:
    """That these began, on which machine, and whether it was for the first time."""
    first, *_ = runs = list(together)
    again = " again" if all(run.job and run.job.tries > 1 for run in runs) else ""
    return f"began{again}{_on(first)}"


def events(runs: list[Run], now: float) -> list[dict[str, Any]]:
    """What happened lately, the newest first: trainings that began and trainings that ended, each
    with the share of its tests' drones that flew clean, and machines that were last heard from."""
    found: list[tuple[float, str, str, float | None]] = [(*begun, None) for begun in _begun(runs)]
    machines = {run.far.name: run.far for run in runs if run.far}
    found += [
        (m.came, "n", f"Last word from {m.name}", None) for m in machines.values() if m.lost(now)
    ]
    for run in runs:
        state = run.state(now)
        if not run.alive and run.queued != WAITING:
            tests = list(pilots.by_circuit(run.tests()).values())  # tested twice, the last counts
            told, share = f" at {_at(run)}", None
            if state == "finished" and tests:
                share = sum(test.finished / test.drones for test in tests) / len(tests)
                flew = listed([str(test.finished) for test in tests])
                told = f": {flew} of {tests[0].drones:,} flew clean"
            look = {"finished": "g", "failed": "r"}.get(state, "n")
            says = f"{run.name} {STATES[state][0].lower()}{_on(run)}{told}"
            found.append((run.written, look, says, share))
    found.sort(key=lambda event: -event[0])
    return [
        {"at": when(at, now), "look": look, "says": says, "clean": share}
        for at, look, says, share in found[:EVENTS]
    ]
