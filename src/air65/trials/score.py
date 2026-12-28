"""How well a flight round pipes went: passed or failed, why, and a score from 0 to 100 with the
parts that make it up. It is worked out from what logged_run.py or best_run.py tells of a flight, so
another way to count changes the score of every old flight too.

A flight that did all its laps and landed has 50 points, and up to 50 more for how it did that. One
that failed has less than 50, by how much of the flight it got through. What a log doesn't tell
gets no points and isn't guessed: the score then says of how many points it is.
"""

import math
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

PASSED, LAPS_DONE = 50, 45  # points: for a whole flight, and for all laps but no good landing
CLEAR_M = 0.08  # of air to the nearest pipe at its closest: as good as can be
SURE_M = 0.2  # a drone that is further off than this doesn't know where it is
LOST_S = 1.0  # without video, or without knowing where it is: no points for that are left
QUICK = 0.5, 1.5  # times as quick as the best human: no points, and all of them
NEAR_M, FAR_M = 0.05, 0.5  # from the landing spot: all points, and no landing at all
STRAIGHT_DEG, ASKEW_DEG = 5.0, 90.0
FLYING_M = 0.1  # above the floor: lower than this it stands, starts or lands
WELL = ("landed", "finished", "end of recording")  # endings after which nothing had gone wrong


@dataclass(frozen=True)
class Part:
    """One of the things that count."""

    name: str
    measured: str
    points: float | None  # None if the log doesn't tell
    most: int


@dataclass(frozen=True)
class Verdict:
    """What is said of a flight."""

    passed: bool | None  # None if it can't be told
    reason: str  # why it failed, or why it has no score
    parts: tuple[Part, ...] = ()
    # What a list can be sorted and sifted by besides: see _figures().
    figures: dict[str, float] = field(default_factory=dict)

    @property
    def most(self) -> int:
        """How many points it could have, with what is known of it. 0 if it has no score."""
        return sum(part.most for part in self.parts if part.points is not None)

    @property
    def points(self) -> int:
        return round(sum(part.points or 0.0 for part in self.parts))

    @property
    def partly(self) -> bool:
        return any(part.points is None for part in self.parts)

    def summary(self) -> dict[str, Any]:
        """What a list of flights says of it."""
        names = ("passed", "reason", "points", "most", "partly")
        return {name: getattr(self, name) for name in names} | self.figures

    def told(self) -> dict[str, Any]:
        parts = [vars(part) for part in self.parts]
        return self.summary() | {"parts": parts, "figures": self.figures}


def _share(value: float, none: float, all_: float) -> float:
    """0 at `none`, 1 at `all_`, and in a straight line between them."""
    return min(max((value - none) / (all_ - none), 0.0), 1.0)


def _smooth(told: dict[str, Any]) -> list[Part]:
    rows, dt = told["rows"], told["dt"]
    begin, end = (round(told["crossings"][i] / dt) for i in (0, -1))
    if told.get("slow"):  # The last lap ends where the landing begins, with no gate there.
        laps = rows["phase"][begin]
        end = max(i for i, phase in enumerate(rows["phase"]) if phase == laps)
    closest = max(min(rows["air"][begin : end + 1]), 0.0)
    out = [
        Part("Air to pipes", f"{100 * closest:.0f} cm at its closest", 15, 15),
        Part("Video", "not in this log", None, 5),
        Part("Position", "not in this log", None, 5),
    ]
    out[0] = Part(out[0].name, out[0].measured, 15 * _share(closest, 0.0, CLEAR_M), 15)
    if (blind := told.get("blind_s")) is not None:
        words = f"lost for {blind:.1f} s" if blind else "never lost"
        out[1] = Part(out[1].name, words, 5 * _share(blind, LOST_S, 0.0), 5)
    off = None
    if "was" in rows:
        off = np.linalg.norm(np.subtract(rows["believed"], rows["was"]), axis=1)
    elif "doubt" in rows:
        off = np.array(rows["doubt"])
    if off is not None:
        lost = float((off[begin : end + 1] > SURE_M).sum() * dt)
        words = f"lost for {lost:.1f} s" if lost else "all the time"
        out[2] = Part(out[2].name, words, 5 * _share(lost, LOST_S, 0.0), 5)
    return out


def _speed(told: dict[str, Any]) -> Part:
    human = min(
        (s for who, s in told["track"]["records"].items() if "human" in who.lower()), default=None
    )
    best = told["best_s"]
    if not best or not human:
        return Part("Speed", "no three laps in a row" if human else "no human time", None, 15)
    words = f"three laps in {best:.2f} s, the best human {human:.2f} s"
    return Part("Speed", words, 15 * _share(human / best, *QUICK), 15)


def _from_spot(told: dict[str, Any]) -> float | None:
    """How far from its spot it came down, in metres. None if the log doesn't say where that was."""
    if not (home := told.get("home")):
        return None
    place = told["rows"]["position"][-1]
    return math.hypot(place[0] - home["at"][0], place[1] - home["at"][1])


def _landing(told: dict[str, Any]) -> Part:
    if told["kind"] == "run":
        return Part("Landing", "none was flown", None, 10)
    if (far := _from_spot(told)) is None:
        return Part("Landing", "its log doesn't say where it was to land", None, 10)
    facing, (w, x, y, z) = told["home"]["facing"], told["rows"]["attitude"][-1]
    nose = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    turned = abs(math.degrees(math.remainder(nose - math.atan2(facing[1], facing[0]), math.tau)))
    points = 6 * _share(far, FAR_M, NEAR_M) + 4 * _share(turned, ASKEW_DEG, STRAIGHT_DEG)
    return Part("Landing", f"{100 * far:.0f} cm from its spot, turned by {turned:.0f}°", points, 10)


def _figures(told: dict[str, Any]) -> dict[str, float]:
    """How near it came to a pipe in the air, m, how fast it was, m/s, and its battery's least."""
    rows = told["rows"]
    height = -np.array(rows["position"])[:, 2]
    up = height > FLYING_M
    if not up.any():
        return {}
    speed = np.linalg.norm(np.array(rows["velocity"]), axis=1)
    out = {"closest_m": max(float(np.array(rows["air"])[up].min()), 0.0)}
    out |= {"top_mps": float(speed[up].max()), "least_volts": float(min(rows["volts"]))}
    return {name: round(value, 3) for name, value in out.items()}


def judge(told: dict[str, Any]) -> Verdict:
    """Of a flight as best_run.py, logged_run.py or blackbox_run.py tells it."""
    if told["kind"] == "blackbox":
        return Verdict(None, "a blackbox file doesn't tell of a track")
    return replace(_judged(told), figures=_figures(told))


def _judged(told: dict[str, Any]) -> Verdict:
    if told["kind"] == "run":  # only clean ones are kept
        return Verdict(True, "", (_whole(), *_smooth(told), _speed(told), _landing(told)))
    ending, planned = told["ending"], told["planned"]
    well = ending["what"] in WELL
    if not planned:
        return Verdict(well, "no laps were planned" if well else _why(told))
    # A race ends at the first gate. Slow laps end with a landing, before that gate comes again.
    due = planned * len(told["track"]["middle"]) + (not told.get("slow"))
    if told["passed"] >= due:
        # One that hits something after its laps still ends on the floor and says that it landed.
        strayed = (far := _from_spot(told)) is not None and far > FAR_M
        if well and not strayed:
            return Verdict(True, "", (_whole(), *_smooth(told), _speed(told), _landing(told)))
        how = f"came down {100 * far:.0f} cm from its spot" if well and far else _ended(ending)
        words = f"laps done, landing failed: {how}"
        return Verdict(False, words, (Part("Got through", "all laps", LAPS_DONE, 49),))
    gates = told["passed"]
    part = Part("Got through", f"{gates} of {due} gates", LAPS_DONE * gates / due, 49)
    return Verdict(False, _why(told), (part,))


def _whole() -> Part:
    return Part("Whole flight", "every lap, and nothing hit", PASSED, PASSED)


def _ended(ending: dict[str, Any]) -> str:
    if ending["what"] == "crash":
        return f"hit {ending['into']}"
    return ending["what"] or "the log stops"


def _why(told: dict[str, Any]) -> str:
    """How it ended, and where."""
    words = _ended(told["ending"])
    if words in WELL:
        words = "ended too early"
    if not told["planned"]:
        return words
    gate, lap = int(told["rows"]["gate"][-1]) + 1, max(len(told["crossings"]), 1)
    return f"{words}, gate {gate}, lap {lap}"
