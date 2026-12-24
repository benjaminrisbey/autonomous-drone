"""The pilots that were tested, side by side.

A test flies drones that the pilot never trained with for ten laps. What counts is how many of
them get round cleanly, and how long three laps in a row take, which is what a track's records are
measured in. Two pilots compare only if they were tested in the same conditions.
"""

import json
import math
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from air65.tracks.circuit import about, names

from . import lessons
from .flights import Flights
from .logs import Tested, tested
from .runs import Run, parent, tried
from .saved import fingerprint
from .words import percent, when

CHANCE = 2.0  # standard errors: a difference in finishers smaller than this may be chance
SLOWER = 0.02  # three laps may take this share longer and still count as as fast
RACE_WINDOW = "latest/pipes.json"  # in a folder of runs: what the race window flies
# The settings that a test's result depends on, apart from the pilot.
TESTED_WITH = ("by_camera", "conditions.video_frames", "conditions.stick_frames", "tune")
# Each verdict: its word, its colour as in runs.STATES, and the word that leads on to the name
# of the pilot it was held against.
VERDICTS = {
    "better": ("Better", "g", "than"),
    "worse": ("Worse", "r", "than"),
    "mixed": ("Mixed", "y", "against"),
    "same": ("No real difference", "n", "from"),
}
RULE = (
    f"Better means that more finish, or that three laps take over {percent(SLOWER)} less time, "
    "on some track, and that nothing is worse. More finishers only count where chance alone "
    "would rarely give as many."
)


@dataclass(frozen=True)
class Pilot:
    """A pilot with the tests it flew."""

    name: str
    tests: dict[str, Tested]  # by the name of the circuit
    conditions: dict[str, Any] = field(default_factory=dict)  # those of TESTED_WITH it saved
    run: Run | None = None  # the training that made it, if its log is known
    written: float | None = None  # when it was tested

    @property
    def how(self) -> str:
        """The conditions of its tests in words."""
        told = ", ".join(lessons.brief(key, value) for key, value in self.conditions.items())
        return told[:1].upper() + told[1:] if told else "Conditions not saved"

    def comparable(self, other: "Pilot") -> bool:
        """Whether the two were tested alike, as far as both say."""
        mine, theirs = self.conditions, other.conditions
        shared = [key for key in mine if key in theirs]
        return bool(shared) and all(_same(mine[key], theirs[key]) for key in shared)


def _same(one: Any, other: Any) -> bool:
    """Whether two settings are the same, one of which may have been read from JSON and the
    other from repr()."""
    return json.dumps(one) == json.dumps(other)


def conditions(settings: dict[str, Any]) -> dict[str, Any]:
    return {key: settings[key] for key in TESTED_WITH if key in settings}


def by_circuit(tests: list[Tested]) -> dict[str, Tested]:
    """The last test on each circuit."""
    return {test.circuit: test for test in tests}


def race_window(folders: list[Path], runs: list[Run]) -> Pilot | None:
    """The pilot that the race window flies, from the newest file written beside one. Its run is
    the training whose saved pilot is the same file, if there is one."""
    found = []
    for folder in folders:
        try:
            told = json.loads((folder / RACE_WINDOW).read_text(encoding="utf-8"))
            written = datetime.fromisoformat(told["written"]).timestamp()
            lines = [f"{circuit}: {text}" for circuit, text in told["tested"].items()]
            settings = {key: told[key] for key in ("by_camera",) if key in told}
            settings |= {f"conditions.{key}": value for key, value in told["conditions"].items()}
            tests = by_circuit([test for line in lines if (test := tested(line))])
            found.append((Pilot(told["name"], tests, conditions(settings), written=written), told))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue  # no such file there, or not one of these
    if not found:
        return None
    pilot, told = max(found, key=lambda one: one[0].written or 0.0)
    same = told.get("policy_sha256")
    makers = (run for run in runs if same and fingerprint(run.folder / f"{run.name}.pt") == same)
    return replace(pilot, run=next(makers, None))


def _racing(pilot: Pilot, race: Pilot | None) -> bool:
    """Whether a pilot is the one in the race window, under whatever name it flies there."""
    if race is None:
        return False
    return race.name == pilot.name or (race.run is not None and race.run is pilot.run)


def tested_pilots(runs: list[Run]) -> list[Pilot]:
    """The pilot of every training that ended with tests, the newest first."""
    found = [
        Pilot(run.name, by_circuit(run.tests()), conditions(run.settings), run, run.written)
        for run in runs
        if run.tests()
    ]
    return sorted(found, key=lambda pilot: -(pilot.written or 0.0))


def other_tests(runs: list[Run], elsewhere: dict[str, list[Tested]]) -> list[dict[str, Any]]:
    """The tests that did not end a training: each log's, under what the log calls them."""
    logs = {run.name: run.log.tests for run in runs} | elsewhere
    rows = []
    for log, tests in sorted(logs.items()):
        labels = dict.fromkeys(test.label for test in tests if test.label or log in elsewhere)
        for label in labels:
            flown = by_circuit([test for test in tests if test.label == label])
            rows.append({"name": label or log, "log": log, "tracks": cells(flown)})
    return rows


def records(circuit: str) -> list[dict[str, Any]]:
    """The times to beat on a circuit for three laps in a row, the fastest first."""
    if circuit not in names():
        return []
    known = about(circuit)["records"].items()
    return [{"who": who, "s": float(s)} for who, s in sorted(known, key=lambda item: item[1])]


def track(circuit: str) -> dict[str, Any]:
    """What the screens say of a circuit."""
    known = about(circuit) if circuit in names() else {}
    return {
        "circuit": circuit,
        "title": lessons.track(circuit),
        "full": known.get("title", lessons.track(circuit)),
        "gates": known.get("gates"),
        "records": records(circuit),
    }


def cell(test: Tested) -> dict[str, Any]:
    """One test as the screens show it, with the records it beats."""
    beaten = [record["who"] for record in records(test.circuit) if test.run_s < record["s"]]
    return {
        "finished": test.finished,
        "drones": test.drones,
        "share": test.finished / test.drones if test.drones else 0.0,
        "laps": test.laps,
        "laps_timed": test.laps_timed,
        "run_s": test.run_s,
        "best_run_s": test.best_run_s,
        "best_lap_s": test.best_lap_s,
        "fastest_mps": test.fastest_mps,
        "beats": beaten,
    }


def cells(tests: dict[str, Tested]) -> dict[str, dict[str, Any]]:
    return {circuit: cell(test) for circuit, test in tests.items()}


def judged(mine: dict[str, Tested], theirs: dict[str, Tested]) -> dict[str, Any] | None:
    """Whether one pilot's tests are better than another's, on the circuits both flew. More
    finishers count only where chance alone would rarely give as many, and a time counts as
    slower or faster from SLOWER on. None if they share no circuit."""
    tracks = []
    for circuit in (circuit for circuit in mine if circuit in theirs):
        a, b = mine[circuit], theirs[circuit]
        share_a, share_b = a.finished / a.drones, b.finished / b.drones
        spread = share_a * (1 - share_a) / a.drones + share_b * (1 - share_b) / b.drones
        more, chance = share_a - share_b, CHANCE * math.sqrt(spread)
        faster, least = b.run_s - a.run_s, SLOWER * b.run_s
        tracks.append(
            {
                "circuit": circuit,
                "title": lessons.track(circuit),
                "more": more,
                "chance": chance,
                "finish": _sign(more, chance),
                "faster_s": faster,
                "speed": _sign(faster, least),
                "says": f"{_finishers(more, chance)} and {_pace(faster, least)}",
            }
        )
    if not tracks:
        return None
    signs = [mark for row in tracks for mark in (row["finish"], row["speed"])]
    better, worse = max(signs) > 0, min(signs) < 0
    key = "mixed" if better and worse else "better" if better else "worse" if worse else "same"
    word, look, than = VERDICTS[key]
    return {"verdict": key, "word": word, "look": look, "than": than, "tracks": tracks}


def _sign(difference: float, least: float) -> int:
    """1 or -1 if a difference is more than `least` either way, and 0 if it is not, or if a
    number is missing."""
    if difference > least:
        return 1
    return -1 if difference < -least else 0


def _finishers(more: float, chance: float) -> str:
    if not round(100 * more):
        return "as many finish"
    apart = f"{abs(100 * more):.0f} in 100 {'more' if more > 0 else 'fewer'} finish"
    return apart if _sign(more, chance) else f"{apart} (may be chance)"


def _pace(faster_s: float, least: float) -> str:
    if faster_s != faster_s:  # one of them has no finisher, and so no time
        return "no time to compare"
    if not _sign(faster_s, least):
        return "as fast"
    return f"{abs(faster_s):.2f} s {'faster' if faster_s > 0 else 'slower'} over three laps"


def row(
    pilot: Pilot, runs: list[Run], now: float, race: Pilot | None, flights: Flights
) -> dict[str, Any]:
    """One pilot's line of the table. With the race window's pilot given, it says whether this
    one is that pilot, and how it did against it if the two were tested alike."""
    run, racing = pilot.run, _racing(pilot, race)
    against = race if race and not racing and pilot.comparable(race) else None
    return {
        "name": pilot.name,
        "replays": flights.replays(run) if run else [],
        "key": run.key if run else None,
        "when": when(pilot.written, now) if pilot.written else None,
        "parent": parent(run) if run else None,
        "tries": [lessons.brief(key, run.settings[key]) for key in tried(run, runs)] if run else [],
        "racing": racing,
        "tracks": cells(pilot.tests),
        "against": judged(pilot.tests, against.tests) if against else None,
    }


def told_of(race: Pilot) -> dict[str, Any]:
    """What is said of the race window's pilot wherever it is named: how it was tested, and
    which training made it, if one did."""
    return {"name": race.name, "how": race.how, "made_by": race.run.name if race.run else None}


def table(
    runs: list[Run],
    elsewhere: dict[str, list[Tested]],
    race: Pilot | None,
    now: float,
    flights: Flights,
) -> dict[str, Any]:
    """Everything the Pilots screen shows: the pilots grouped by how they were tested, the group
    of the race window's pilot first, then the groups by their newest test."""
    groups: dict[str, list[Pilot]] = {}
    for pilot in tested_pilots(runs):
        groups.setdefault(pilot.how, []).append(pilot)

    def place(told: str) -> tuple[bool, float]:
        first = groups[told][0]
        return (not (race and first.comparable(race)), -(first.written or 0.0))

    flown = [pilot for told in groups for pilot in groups[told]]
    circuits = dict.fromkeys(circuit for pilot in flown for circuit in pilot.tests)
    return {
        "tracks": [track(circuit) for circuit in circuits],
        "race": race and row(race, runs, now, None, flights) | told_of(race),
        "groups": [
            {"how": told, "rows": [row(pilot, runs, now, race, flights) for pilot in groups[told]]}
            for told in sorted(groups, key=place)
        ],
        "others": other_tests(runs, elsewhere),
        "rule": RULE,
    }
