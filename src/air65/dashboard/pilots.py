"""The pilots that were tested, side by side.

A test flies drones that the pilot never trained with for ten laps. What counts is how many of
them get round cleanly, and how long three laps in a row take, which is what a track's records are
measured in: each drone's best three count, and of those the middle drone's. Two pilots compare only
if they were tested in the same conditions, and a training tests its pilot in the conditions it
trained it in.
"""

import json
import math
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from air65.tracks.layouts import about, names
from air65.training.logs import Tested, tested

from . import lessons
from .flights import Flights
from .runs import Run, parent, tried
from .saved import fingerprint
from .words import percent, when

CHANCE = 2.0  # standard errors: a difference in finishers smaller than this may be chance
SLOWER = 0.02  # three laps may take this share longer and still count as as fast
RACE_WINDOW = "latest/pipes.json"  # in a folder of runs: what the race window flies
# The settings that a test is given besides the pilot: two pilots were tested alike if these
# were the same. These are said of every pilot,
SAID_OF_ALL = ("by_camera", "conditions.video_frames", "conditions.stick_frames", "tune")
# and these only of one that differs in them from a pilot that the ones above do not tell it
# from.
SAID_IF_APART = (
    "conditions.video_jitter",
    "conditions.gate_off_m",
    "conditions.gate_turned_deg",
    "conditions.camera_deg",
    "conditions.camera_off_deg",
    "conditions.measured_to",
    "conditions.joint_off_m",
    "conditions.weak_motor",
    "conditions.freezes",
)
TESTED_WITH = (*SAID_OF_ALL, *SAID_IF_APART)
# Of these, the ones that count only for a pilot that flies by its camera. One that is told
# where it is has no use for its camera, nor for the filter that needs to know its delay.
ONLY_BY_CAMERA = (
    "conditions.camera_deg",
    "conditions.camera_off_deg",
    "conditions.measured_to",
    "conditions.joint_off_m",
    "conditions.freezes",
)
# Each verdict: its word, its colour as in runs.STATES, and the word that leads on to the name
# of the pilot it was held against. The last two stand where there can be no verdict.
VERDICTS = {
    "better": ("Better", "g", "than"),
    "worse": ("Worse", "r", "than"),
    "mixed": ("Mixed", "y", "against"),
    "same": ("No real difference", "n", "from"),
    "unlike": ("Tested differently", "n", "from"),
    "unknown": ("Cannot be told", "n", "against"),
}
# What is said of a pilot under "unknown": this of one whose training saved none of TESTED_WITH,
UNSAVED = "its training did not save how it was tested"
# and if both saved some, this of each.
NONE_SHARED = "its training saved none of the conditions that the other's did"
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
    conditions: dict[str, Any] = field(default_factory=dict)  # those of TESTED_WITH it is known by
    run: Run | None = None  # the training that made it, if its log is known
    written: float | None = None  # when it was tested

    @property
    def how(self) -> str:
        """The conditions of its tests that are said of every pilot, in words."""
        mine = self.conditions
        told = ", ".join(lessons.brief(key, mine[key]) for key in SAID_OF_ALL if key in mine)
        return told[:1].upper() + told[1:] if told else "Conditions not saved"

    def comparable(self, other: "Pilot") -> bool:
        """Whether the two were tested alike, as far as both say."""
        mine, theirs = self.conditions, other.conditions
        return any(key in theirs for key in mine) and not unlike(mine, theirs)


def _same(one: Any, other: Any) -> bool:
    """Whether two settings are the same, one of which may have been read from JSON and the
    other from repr(): a tuple is the same as its list, and 35 the same as 35.0."""
    return lessons.same(one, other) or json.loads(json.dumps(one)) == json.loads(json.dumps(other))


def unlike(mine: dict[str, Any], theirs: dict[str, Any]) -> list[str]:
    """The conditions that both say, and say differently."""
    return [key for key in mine if key in theirs and not _same(mine[key], theirs[key])]


def conditions(settings: dict[str, Any]) -> dict[str, Any]:
    """The conditions of a pilot's tests, from what its training saved: its settings of
    TESTED_WITH, and for one of them that it does not say, what every training did before it
    could be told otherwise. Those of ONLY_BY_CAMERA are none of the conditions of a pilot that
    is told where it is. Nothing if it saved none of them."""
    if not any(key in settings for key in TESTED_WITH):
        return {}
    unknown = object()
    unused = () if settings.get("by_camera") else ONLY_BY_CAMERA
    told = {key: lessons.had(settings, key, unknown) for key in TESTED_WITH if key not in unused}
    return {key: value for key, value in told.items() if value is not unknown}


def hows(pilots: list[Pilot]) -> list[str]:
    """How each pilot was tested, in words that tell apart those that were not tested alike:
    what is said of every pilot, and after it each other condition in which it differs from a
    pilot that what is said of every pilot does not tell it from."""
    said = []
    for pilot in pilots:
        mine, apart = pilot.conditions, set()
        for other in pilots:
            differs = unlike(mine, other.conditions)
            if not any(key in SAID_OF_ALL for key in differs):
                apart.update(differs)
        more = [lessons.brief(key, mine[key]) for key in SAID_IF_APART if key in apart]
        said.append(", ".join([pilot.how, *more]))
    return said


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
    run = next(makers, None)
    # Whoever wrote that file may have said less of the tests there than the training's log does.
    return replace(pilot, run=run, tests=(by_circuit(run.tests()) if run else {}) | pilot.tests)


def _racing(pilot: Pilot, race: Pilot | None) -> bool:
    """Whether a pilot is the one in the race window, under whatever name it flies there."""
    if race is None:
        return False
    return race.name == pilot.name or (race.run is not None and race.run is pilot.run)


def beside(run: Run, race: Pilot | None) -> dict[str, dict[str, Any]]:
    """The tests of the race window's pilot by circuit, for those of a training's to be held
    against, each with that pilot's name. Nothing if they were not tested alike, or if the
    training made that pilot."""
    mine = Pilot(run.name, {}, conditions(run.settings), run)
    if race is None or _racing(mine, race) or not mine.comparable(race):
        return {}
    return {circuit: {"name": race.name} | told for circuit, told in cells(race.tests).items()}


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
    """The best human's time on a circuit for three laps in a row, if anybody races there."""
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
    tracks: list[dict[str, Any]] = []
    signs: list[int] = []  # of every track: whether more finish, and whether they are faster
    for circuit in (circuit for circuit in mine if circuit in theirs):
        a, b = mine[circuit], theirs[circuit]
        share_a, share_b = a.finished / a.drones, b.finished / b.drones
        spread = share_a * (1 - share_a) / a.drones + share_b * (1 - share_b) / b.drones
        more, chance = share_a - share_b, CHANCE * math.sqrt(spread)
        faster, least = b.run_s - a.run_s, SLOWER * b.run_s
        finish, speed = _sign(more, chance), _sign(faster, least)
        signs += [finish, speed]
        tracks.append(
            {
                "circuit": circuit,
                "title": lessons.track(circuit),
                "more": more,
                "chance": chance,
                "finish": finish,
                "faster_s": faster,
                "speed": speed,
                "says": f"{_finishers(more, chance)} and {_pace(faster, least)}",
            }
        )
    if not tracks:
        return None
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
    if math.isnan(faster_s):  # one of them has no finisher, and so no time
        return "no time to compare"
    if not _sign(faster_s, least):
        return "as fast"
    return f"{abs(faster_s):.2f} s {'faster' if faster_s > 0 else 'slower'} over three laps"


def held_against(run: Run, other: Run) -> dict[str, Any] | None:
    """How one training's pilot did in its tests against another's. There is no verdict if the
    two were not tested alike: the one tested in harder conditions is not the worse for it. Nor
    is there one if their trainings saved no condition in common, so that it cannot be told
    whether they were. In place of what each track says, it then says why, in a line for each
    pilot it has something to say of. None if they share no circuit."""
    verdict = judged(by_circuit(run.tests()), by_circuit(other.tests()))
    if verdict is None:
        return None
    both = [(one.name, conditions(one.settings)) for one in (run, other)]
    (_, mine), (_, theirs) = both
    if apart := unlike(mine, theirs):
        kind = "unlike"
        why = [(name, ", ".join(lessons.briefly(told, apart))) for name, told in both]
    elif not any(key in run.settings and key in other.settings for key in TESTED_WITH):
        kind = "unknown"
        silent = [(name, UNSAVED) for name, told in both if not told]
        why = silent or [(name, NONE_SHARED) for name, _ in both]
    else:
        return verdict
    word, look, than = VERDICTS[kind]
    lines = [{"title": name, "says": says} for name, says in why]
    return {"verdict": kind, "word": word, "look": look, "than": than, "tracks": [], "why": lines}


def row(pilot: Pilot, now: float, race: Pilot | None, flights: Flights) -> dict[str, Any]:
    """One pilot's line of the table. With the race window's pilot given, it says whether this
    one is that pilot, and how it did against it if the two were tested alike. Which pilot it
    went on from stands beside its name, so that is not said again with what it tries."""
    run, racing = pilot.run, _racing(pilot, race)
    against = race if race and not racing and pilot.comparable(race) else None
    start = parent(run) if run else None
    tries = [key for key in tried(run) if key != "carry_on" or not start] if run else []
    return {
        "name": pilot.name,
        "replays": flights.replays(run) if run else [],
        "key": run.key if run else None,
        "when": when(pilot.written, now) if pilot.written else None,
        "parent": start,
        "machine": run.machine if run else None,
        "tries": [lessons.brief(key, run.settings[key]) for key in tries] if run else [],
        "racing": racing,
        "tracks": cells(pilot.tests),
        "against": judged(pilot.tests, against.tests) if against else None,
    }


def told_of(race: Pilot, how: str | None = None) -> dict[str, Any]:
    """What is said of the race window's pilot wherever it is named: how it was tested, in the
    words of hows() where there are tested pilots to tell it from, and which training made it,
    if one did."""
    made_by = race.run.name if race.run else None
    return {"name": race.name, "how": how or race.how, "made_by": made_by}


def table(
    runs: list[Run],
    elsewhere: dict[str, list[Tested]],
    race: Pilot | None,
    now: float,
    flights: Flights,
) -> dict[str, Any]:
    """Everything the Pilots screen shows: the pilots grouped by how they were tested, the group
    of the race window's pilot first, then the groups by their newest test."""
    tested = tested_pilots(runs)
    said = hows([*tested, race] if race else tested)
    groups: dict[str, list[Pilot]] = {}
    for pilot, how in zip(tested, said, strict=False):  # the last of `said` may be the race's
        groups.setdefault(how, []).append(pilot)

    def place(told: str) -> tuple[bool, float]:
        first = groups[told][0]
        return (not (race and first.comparable(race)), -(first.written or 0.0))

    flown = [pilot for told in groups for pilot in groups[told]]
    circuits = dict.fromkeys(circuit for pilot in flown for circuit in pilot.tests)
    return {
        "tracks": [track(circuit) for circuit in circuits],
        "race": race and row(race, now, None, flights) | told_of(race, said[-1]),
        "groups": [
            {"how": told, "rows": [row(pilot, now, race, flights) for pilot in groups[told]]}
            for told in sorted(groups, key=place)
        ],
        "others": other_tests(runs, elsewhere),
        "rule": RULE,
    }
