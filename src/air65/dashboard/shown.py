"""What the screens show of a training: its state in words, how far it is, its curves, its health
and how its pilot did. Everything made here is plain lists, numbers and words, ready to send."""

import time
from dataclasses import dataclass
from typing import Any

from air65.physics.sim import STICK_HZ
from air65.tracks.circuit import about, names
from air65.training.ppo import FADES_FROM, FRAMES, Crashes

from . import lessons, pilots
from .flights import Flights
from .logs import Step
from .runs import (
    LEARNING,
    QUIET_S,
    RECENT_LINES,
    STATES,
    Run,
    best,
    middle,
    parent,
    sisters,
    tried,
    watched,
)
from .words import NONE, big, clock, lasting, listed, percent, roughly, when

POINTS = 500  # in a curve on the screen
BESIDE_POINTS = 200  # in the curve of another run drawn behind it
TREND_LINES = 30  # five minutes of a pilot's lines, against which its last minute is held
TREND = 0.02  # a change smaller than this share is level
HOLDING = 0.1  # the share below its best at which a training has slipped
STEADY = 0.6  # the share of its usual speed below which a training has slowed
SAVED_LATELY_S = 120.0
CARD_FULL = 0.95  # of its memory
EVENTS = 9  # in What happened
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


MEASURES = {
    "reward": Measure(
        "Reward",
        "points a second",
        "higher",
        2,
        "What a drone earns in each second of flying: a point for every metre along the line and "
        "half a point for a gate, less what a crash, spinning and jerky sticks cost.",
    ),
    "gates": Measure(
        "Gates", "a second", "higher", 2, "How many gates a drone flies through in each second."
    ),
    "crashes": Measure(
        "Crashes", "a second", "lower", 3, "How often a drone crashes, for each second it flies."
    ),
    "gave_up": Measure(
        "Gave up",
        "a second",
        "lower",
        3,
        "How often a drone is taken out because it reached no gate for a while.",
    ),
    "spread": Measure(
        "Trying things out",
        "",
        "",
        2,
        "How much chance it adds to its sticks, to find better ways. It shrinks as the pilot "
        "grows sure of itself.",
    ),
    "step": Measure(
        "Step size",
        "",
        "",
        None,
        "How far one update may move the pilot. It shrinks to nothing by the end, so that the "
        "pilot settles.",
    ),
    "loss": Measure(
        "Loss", "", "lower", 3, "How wrong the detector is about the pictures it is shown."
    ),
}
SPEED_SAYS = "How fast the training runs. A drop means that something else is using the machine."


def measure(key: str, counts: str) -> Measure:
    """What a number is called and means. One that is not known here keeps its own name."""
    if key == "speed":
        return Measure("Speed", f"{counts} a second", "higher", 1, SPEED_SAYS, whole=True)
    return MEASURES.get(key, Measure(key.replace("_", " ").capitalize(), "", "", 3, ""))


def number(value: float | None, digits: int | None) -> str:
    """A number as the training prints it, or a dash where there is none."""
    if value is None or value != value:
        return NONE
    return f"{value:.0e}" if digits is None else f"{value:.{digits}f}"


def thinned(items: list, most: int) -> list:
    """At most about `most` of them, evenly picked, and always the last."""
    if len(items) <= most:
        return list(items)
    every = -(-len(items) // most)
    return items[(len(items) - 1) % every :: every]


def series(steps: list[Step], most: int = POINTS) -> dict[str, list[float]]:
    """The numbers of a training as curves: one list for each, all as long as "update"."""
    picked = thinned(steps, most)
    curves: dict[str, list[float]] = {
        "update": [step.update for step in picked],
        "hours": [round(step.elapsed_s / 3600, 4) for step in picked],
        "speed": [step.speed for step in picked],
    }
    for name in picked[-1].values if picked else ():
        curves[name] = [step.values.get(name, float("nan")) for step in picked]
    return curves


def measures(run: Run) -> list[dict[str, Any]]:
    """What each of its curves is called and means, in the order it prints them."""
    last = run.last
    if not last:
        return []
    found = []
    for key in (*last.values, "speed"):
        told = measure(key, last.counts)
        found.append({"key": key, "name": told.name, "unit": told.unit, "better": told.better})
        found[-1] |= {"digits": told.digits, "says": told.says, "whole": told.whole}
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
    found = []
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


def gates_a_lap(run: Run) -> float | None:
    """How many gates a lap of its tracks has, if it flies only tracks whose gates are known."""
    circuits = run.settings.get("circuits") or []
    if run.settings.get("made_up") or not circuits or any(c not in names() for c in circuits):
        return None
    return sum(about(circuit)["gates"] for circuit in circuits) / len(circuits)


def plain(run: Run) -> str:
    """Its numbers of the last minute as a sentence about one drone."""
    steps = run.log.steps[-RECENT_LINES:]
    if not steps or run.kind != "pilot" or "gates" not in steps[-1].values:
        return ""
    gates, crashes = middle(steps, "gates"), middle(steps, "crashes")
    a_lap = gates_a_lap(run)
    if not gates > 0:
        told = "A drone does not reach a gate yet"
    elif a_lap:
        told = f"A drone flies a lap about every {a_lap / gates:.1f} s"
    else:
        told = f"A drone flies through a gate about every {1 / gates:.2f} s"
    if crashes > 0:
        return f"{told}, and crashes about once in {lasting(1 / crashes)} of flying."
    return told + (", and none crashed in the last minute." if crashes == 0 else ".")


def experience(run: Run) -> dict[str, Any] | None:
    """How much its drones have flown, all of them together."""
    drones, last = run.settings.get("drones"), run.last
    if run.kind != "pilot" or not drones or not last:
        return None
    frames = run.update * FRAMES * drones
    return {
        "frames": frames,
        "says": f"{roughly(frames / STICK_HZ)} of flying",
        "counted": big(frames),
    }


def progress(run: Run, state: str, now: float) -> list[dict[str, str]]:
    """The rows under the bar of how far it is."""
    last = run.last
    if not last:
        return []
    rows = [("Training for", lasting(last.elapsed_s))]
    left = run.left_s() if state in LEARNING else None
    if left is not None:
        day = "" if time.localtime(now + left)[:3] == time.localtime(now)[:3] else ", tomorrow"
        rows += [
            ("Time left", f"about {lasting(left)}"),
            ("Ends at about", clock(now + left) + day),
        ]
    elif not run.alive:
        rows.append(("Last heard from", when(run.written, now)))
    if flown := experience(run):
        rows.append(("Flown so far", f"{flown['says']}, {flown['counted']} frames"))
    rows.append(("Speed", f"{last.speed:g} {last.counts.replace('M ', 'million ')} a second"))
    if state in LEARNING and run.kind == "pilot":
        rows.append(("After that", "tested with 1,000 new drones"))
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


def facts(run: Run, runs: list[Run]) -> list[dict[str, Any]]:
    """The settings worth a glance, and after them the ones that set it apart from its sisters."""
    apart = tried(run, runs)
    rows = []
    for key in dict.fromkeys((*GLANCE, *apart)):
        if key in run.settings:
            name, value = lessons.said(key, run.settings[key])
            rows.append({"name": name, "value": value, "tried": key in apart})
    return rows


def settings(run: Run, runs: list[Run]) -> list[dict[str, Any]]:
    """Every setting, with the ones marked that set it apart from its sisters."""
    apart = tried(run, runs)
    return [row | {"tried": row["key"] in apart} for row in lessons.told(run.settings)]


def _check(name: str, ok: bool, well: str, ill: str) -> dict[str, Any]:
    return {"name": name, "ok": ok, "says": well if ok else ill}


def checks(run: Run, now: float, card_full: float | None = None) -> list[dict[str, Any]]:
    """What can be told of a training's health from outside, each with whether it is well."""
    steps, last = run.log.steps, run.last
    if not last:
        return []
    quiet, every = now - run.written, 20 if run.kind == "detector" else 10
    ago, silent = f"last line {lasting(quiet)} ago", f"nothing for {lasting(quiet)}"
    found = [_check("Still writing", quiet <= QUIET_S, ago, f"{silent}; it prints every {every} s")]
    odd = [measure(key, "").name for key, value in last.values.items() if not abs(value) < 1e30]
    sound = "no number has run away"
    found.append(_check("Numbers are sound", not odd, sound, f"{listed(odd)} is not a number"))
    recent = steps[-RECENT_LINES:]
    if told := watched(steps):
        key, way = told
        top, lately, name = best(steps, key, way), middle(recent, key), MEASURES[key].name
        held = way * (lately - top) >= -HOLDING * max(abs(top), 0.1)
        well = f"{lately:.2f} now, {top:.2f} at its best"
        found.append(
            _check(f"{name} holding", held, well, f"{lately:.2f} now, but {top:.2f} at its best")
        )
    usual, lately = _middle(steps, "speed"), _middle(recent, "speed")
    pace = f"{lately:g} {last.counts} a second"
    found.append(
        _check("Speed steady", lately >= STEADY * usual, pace, f"{pace}, usually {usual:g}")
    )
    if run.saved_at is not None:
        age = f"pilot file written {lasting(now - run.saved_at)} ago"
        found.append(_check("Saved lately", now - run.saved_at <= SAVED_LATELY_S, age, age))
    if card_full is not None:
        room = f"{percent(card_full)} of the card's memory in use"
        found.append(
            _check("Card has room", card_full < CARD_FULL, room, f"{room}: little is left")
        )
    return found


def files(run: Run, now: float) -> list[dict[str, str]]:
    """What it has written, with what each file is for."""
    kinds = {  # in few words: the file's name, size and time stand beside them on one line
        ".pt": "The pilot" if run.kind == "pilot" else "The detector",
        ".progress": "To go on from after a stop",
        ".log": "What it printed",
        ".history": "Earlier copies of the pilot",
    }
    found = []
    for ending, what in kinds.items():
        path = run.folder / (run.name + ending)
        if path.exists():
            size, written = path.stat().st_size, when(path.stat().st_mtime, now)
            shown = f"{size / 1e6:.1f} MB" if size >= 1e5 else f"{size / 1e3:.0f} kB"
            found.append({"name": path.name, "what": what, "size": shown, "written": written})
    return found


def result(run: Run, runs: list[Run]) -> dict[str, Any] | None:
    """How its pilot did in its tests, against the records, against what it went on from and
    against its sisters, each with what it was told differently."""
    mine = pilots.by_circuit(run.tests())
    if not mine:
        return None
    before = next((other for other in runs if other.name == parent(run) and other.tests()), None)
    others = [(before, "what it went on from")] if before else []
    for sister in sisters(run, runs):
        if sister.tests() and sister is not before:
            theirs = sister.settings
            differs = [key for key in lessons.differing(run.settings, theirs) if key in theirs]
            apart = [lessons.brief(key, theirs[key]) for key in differs]
            others.append((sister, listed(apart) or "its sister"))
    against = []
    for other, what in others:
        theirs = pilots.by_circuit(other.tests())
        row = {"name": other.name, "key": other.key, "what": what, "tracks": pilots.cells(theirs)}
        against.append(row | {"judged": pilots.judged(mine, theirs)})
    tracks = [pilots.track(circuit) | pilots.cell(test) for circuit, test in mine.items()]
    return {"tracks": tracks, "against": against}


def _at(run: Run) -> str:
    target = run.settings.get("updates")
    if not run.last:
        return "no numbers yet"
    return f"update {run.update:,}" + (f" of {target:,}" if target else "")


def _tag(run: Run, state: str, now: float) -> str:
    """The few words under the big one on the banner."""
    target = run.settings.get("updates")
    match state:
        case "starting":
            return "No numbers yet"
        case "testing":
            tests = len(run.settings.get("circuits", [])) + bool(run.settings.get("made_up"))
            return f"Test {min(len(run.tests()) + 1, tests)} of {tests}" if tests else "Testing"
        case "finished":
            done = f"{target:,} updates" if target else _at(run).capitalize()
            return done + (", tested" if run.tests() else ", not tested")
        case "stalled":
            return f"Silent for {lasting(now - run.written)}"
        case _:
            return _at(run).capitalize()


WHY = {  # what a state means, where that is the same for every training
    "starting": "It is building its simulator. The first numbers come within a minute or two.",
    "testing": (
        "Its training is over. Its pilot now flies 1,000 drones it never trained with, ten laps "
        "on each track. A test prints nothing until it is done."
    ),
    "stopped": (
        "It ended before it was through, with no error in its log. Started again with --resume, "
        "it goes on from where it saved."
    ),
    "ended": (
        "It is no longer running. Its files do not say how long it was meant to train, so "
        "whether it finished cannot be told."
    ),
}


def _why(run: Run, state: str, now: float) -> str:
    """A sentence or two on what it is doing, for someone who does not know the program."""
    drones = run.settings.get("drones")
    match state:
        case "learning" | "levelling off" if run.kind == "pilot":
            fleet = f"{drones:,} simulated drones" if drones else "Simulated drones"
            every = f"After every {FRAMES / STICK_HZ:g} s of flying"
            says = f"{fleet} fly at once. {every} the pilot is nudged towards what earned more."
            level = " It has not beaten its best of ten minutes ago."
            return says + (level if state == "levelling off" else "")
        case "learning" | "levelling off":
            return "It is shown pictures and corrected after each batch of them."
        case "finished":
            return "It did all it was asked to." + ("" if run.tests() else " Its log has no tests.")
        case "stalled":
            silent, every = lasting(now - run.written), 20 if run.kind == "detector" else 10
            still = f"Its program is still there but has printed nothing for {silent}."
            return f"{still} While it learns it prints every {every} s."
        case "failed":
            return f"It ended with an error: {run.log.broke}"
        case _:
            return WHY[state]


def _line(run: Run, state: str, now: float) -> str:
    """One line on it for a list."""
    tests, heard = run.tests(), when(run.written, now)
    match state:
        case "learning" | "levelling off":
            left = run.left_s()
            return _at(run).capitalize() + (
                f", about {lasting(left)} left" if left is not None else ""
            )
        case "finished" if tests:
            finished = listed([str(test.finished) for test in tests])
            return f"Finished {heard}: {finished} of {tests[0].drones:,} flew clean"
        case "finished":
            return f"Finished {heard}, not tested"
        case "stopped" | "ended" | "failed":
            return f"{STATES[state][0]} {heard} at {_at(run)}"
        case "stalled":
            return f"Silent for {lasting(now - run.written)}, at {_at(run)}"
        case _:
            return f"{STATES[state][0]}, {_at(run)}"


def _tries(run: Run, runs: list[Run]) -> list[str]:
    """What sets it apart from its sisters, each in a few words."""
    return [lessons.brief(key, run.settings[key]) for key in tried(run, runs)]


def summary(run: Run, runs: list[Run], now: float) -> dict[str, Any]:
    """What the lists and the banner show of a run."""
    state, last, share = run.state(now), run.last, run.share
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
        "update": run.update,
        "of": run.settings.get("updates"),
        "share": share,
        "heard": when(run.written, now),
        "now": (last.values | {"speed": last.speed}) if last else {},
        "tries": _tries(run, runs),
        "parent": parent(run),
        "tests": [pilots.track(circuit) | pilots.cell(test) for circuit, test in tests.items()],
    }


def detail(
    run: Run, runs: list[Run], now: float, flights: Flights, card_full: float | None = None
) -> dict[str, Any]:
    """Everything the screens show of one run."""
    state = run.state(now)
    beside = [
        {
            "key": other.key,
            "name": other.name,
            "tries": _tries(other, runs),
            "series": series(other.log.steps, BESIDE_POINTS),
        }
        for other in sisters(run, runs)
    ]
    return summary(run, runs, now) | {
        "series": series(run.log.steps),
        "measures": measures(run),
        "beside": beside,
        "marks": marks(run),
        "progress": progress(run, state, now),
        "cells": cells(run),
        "plain": plain(run),
        "facts": facts(run, runs),
        "settings": settings(run, runs),
        "checks": checks(run, now, card_full) if state in (*LEARNING, "stalled") else [],
        "result": result(run, runs),
        "replays": flights.replays(run),
        "flights": flights.of(run),
        "files": files(run, now),
        "said": run.log.said[-8:],
        "error": run.log.error[-12:],
        "resumed": run.log.resumed,
    }


def compared(chosen: list[Run], runs: list[Run], now: float) -> dict[str, Any]:
    """Some runs side by side: their curves, the settings they do not share, and how the later
    ones did in their tests against the first."""
    told = [run.settings for run in chosen]
    apart = dict.fromkeys(key for other in told[1:] for key in lessons.differing(told[0], other))
    differs = []
    for key in apart:
        values = [lessons.said(key, mine[key])[1] if key in mine else NONE for mine in told]
        differs.append({"name": lessons.said(key, None)[0], "values": values})
    tests = [pilots.by_circuit(run.tests()) for run in chosen]
    return {
        "runs": [
            summary(run, runs, now) | {"series": series(run.log.steps), "measures": measures(run)}
            for run in chosen
        ],
        "differs": differs,
        "judged": [pilots.judged(mine, tests[0]) for mine in tests[1:]],
        "rule": pilots.RULE,
    }


def events(runs: list[Run], now: float) -> list[dict[str, str]]:
    """What happened lately, the newest first: trainings that began and trainings that ended."""
    found = []
    for run in runs:
        state = run.state(now)
        if run.alive and run.began:
            apart = listed([lessons.brief(key, run.settings[key]) for key in tried(run, runs)])
            found.append((run.began, "y", f"{run.name} began" + (f": {apart}" if apart else "")))
        if not run.alive:
            tests = run.tests()
            flew = listed([f"{test.finished} of {test.drones:,}" for test in tests])
            told = f": {flew} flew clean" if state == "finished" and tests else f" at {_at(run)}"
            look = {"finished": "g", "failed": "r"}.get(state, "n")
            found.append((run.written, look, f"{run.name} {STATES[state][0].lower()}{told}"))
    found.sort(key=lambda event: -event[0])
    return [{"at": when(at, now), "look": look, "says": says} for at, look, says in found[:EVENTS]]
