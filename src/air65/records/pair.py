"""Two logged flights round the same gates, put on one clock so that they can be compared.

The clock starts when both pass their first gate. Where a drone was is what it believed: a real one
knows no better.
"""

import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np

from .flightlog import Flight, Record, read

SAME_M = 0.3  # gates of two flights that are nearer than this are the same ones
ENDS_BADLY = ("crash", "lost", "gave up", "the program failed", "out of time")
NAMES = {"real": "Real", "stand-in": "Practice", "simulated": "Simulated"}


class Side:
    """One flight, as numbers over time. Times are s on the common clock."""

    def __init__(self, flight: Flight) -> None:
        self.flight = flight
        self.frames, self.pictures = frames, pictures = flight.frames, flight.pictures
        if not frames:
            raise ValueError(f"{flight.path} ends before the flight begins")
        self.zero = 0.0  # on its own clock, when the common one starts
        self._times = np.array([f["t"] for f in frames])
        self._arrived = np.array([p["t"] for p in pictures])
        self.place, self.velocity, self.attitude, self.sticks = (
            np.array([f[name] for f in frames])
            for name in ("position", "velocity", "attitude", "sticks")
        )
        self.speed = np.linalg.norm(self.velocity, axis=1)
        self.passes = self._passes()
        self.events = [(e["t"], e) for e in flight.events]

    def _passes(self) -> dict[int, tuple[float, int]]:
        """For each gate it flew through, counted from 1: when, and which gate of the lap it was."""
        out, passed, due = {}, 0, 0
        lap = max(frame["next_gate"] for frame in self.frames) + 1
        for frame in self.frames:
            for number in range(passed + 1, frame["passed"] + 1):
                out[number] = (frame["t"], (due + number - passed - 1) % lap)
            passed, due = max(passed, frame["passed"]), frame["next_gate"]
        return out

    @property
    def gates(self) -> list[list[float]]:
        """The last map it had: x, y, z and heading of each gate."""
        maps = self.flight.maps
        return [g for g in maps[-1]["gates"] if g] if maps else []

    @property
    def name(self) -> str:
        source = self.flight.start["source"]
        return NAMES.get(source, source.capitalize())

    @property
    def written(self) -> datetime:
        return datetime.fromisoformat(self.flight.start["written"])

    @property
    def times(self) -> np.ndarray:
        return self._times - self.zero

    @property
    def end(self) -> float:
        return float(self._times[-1] - self.zero)

    @property
    def ends_badly(self) -> bool:
        return any(e["what"].startswith(ENDS_BADLY) for _, e in self.events[-2:])

    def frame(self, t: float) -> int:
        """The last one up to this time."""
        i = int(np.searchsorted(self._times, t + self.zero + 1e-9, side="right")) - 1
        return min(max(i, 0), len(self._times) - 1)

    def at(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Position and attitude, in between two frames if need be."""
        i = self.frame(t)
        j = min(i + 1, len(self._times) - 1)
        gap = self._times[j] - self._times[i]
        share = min(max((t + self.zero - self._times[i]) / gap, 0.0), 1.0) if gap else 0.0
        here, there = self.attitude[i], self.attitude[j]
        turned = here + share * ((there if here @ there > 0 else -there) - here)
        place = self.place[i] + share * (self.place[j] - self.place[i])
        return place, turned / np.linalg.norm(turned)

    def picture(self, t: float) -> Record | None:
        """The last one that had arrived by then."""
        seen = int(np.searchsorted(self._arrived, t + self.zero + 1e-9, side="right"))
        return self.pictures[seen - 1] if seen else None

    def happened(self, since: float, until: float) -> Record | None:
        """The last thing worth telling in this time."""
        told = [
            e
            for t, e in self.events
            if since < t - self.zero <= until and e["what"] not in ("gate", "end of recording")
        ]
        return told[-1] if told else None

    def without_video(self) -> list[tuple[float, float]]:
        """From when to when no pictures came."""
        out, since = [], None
        for t, event in self.events:
            if event["what"] == "video lost":
                since = t - self.zero
            elif event["what"] == "video back" and since is not None:
                out.append((since, t - self.zero))
                since = None
        return out if since is None else [*out, (since, self.end)]


class Pair:
    """One flight, or two on one clock."""

    def __init__(self, flights: list[Flight]) -> None:
        self.sides = [Side(flight) for flight in flights]
        both = set.intersection(*(set(side.passes) for side in self.sides))
        for side in self.sides:
            side.zero = side.passes[min(both)][0] if both else side.frames[0]["t"]
        self.passed = sorted(both)  # the gates that all of them flew through
        names = [side.name for side in self.sides]
        alike = len(names) != len(set(names))
        self.names = [f"{name} {i}" if alike else name for i, name in enumerate(names, 1)]

    @property
    def begin(self) -> float:
        return min(float(side.times[0]) for side in self.sides)

    @property
    def end(self) -> float:
        return max(side.end for side in self.sides)

    @property
    def same_gates(self) -> bool:
        return all(alike(self.sides[0].gates, side.gates) for side in self.sides[1:])

    def lost(self) -> list[tuple[float, int, float]]:
        """For each gate after the first: when the first flight passed it, which gate of the lap it
        was, and how much longer the first flight took to get there from the gate before."""
        if len(self.sides) < 2:
            return []
        mine, other = (side.passes for side in self.sides)
        out = []
        for number in self.passed:
            if number - 1 in mine and number - 1 in other:
                took, needed = (p[number][0] - p[number - 1][0] for p in (mine, other))
                out.append((mine[number][0] - self.sides[0].zero, mine[number][1], took - needed))
        return out

    def apart_m(self) -> float:
        """How far the first drone typically is from the other's route, whenever that was there."""
        if len(self.sides) < 2:
            return math.nan
        mine, other = (side.place[side.times >= 0.0][::2] for side in self.sides)
        if not len(mine) or not len(other):
            return math.nan
        nearest = [np.linalg.norm(other - place, axis=1).min() for place in mine]
        return float(np.median(nearest))


def alike(gates: list[list[float]], others: list[list[float]]) -> bool:
    """Whether these are the same gates, in whatever order."""

    def among(some: list[list[float]], all_: list[list[float]]) -> bool:
        return all(any(math.dist(a[:3], b[:3]) < SAME_M for b in all_) for a in some)

    return among(gates, others) and among(others, gates)


def newest(folder: Path) -> list[Path]:
    """The newest log in a folder or below it, and the newest one of another kind that flew round
    the same gates, if there is any. A real flight goes before a simulated one."""
    paths = sorted(folder.rglob("*.jsonl"), key=lambda path: path.name, reverse=True)
    kinds = {path: _source(path) for path in paths}
    # Sorting keeps those of one kind in order.
    flights = (Side(f) for p in sorted(paths, key=lambda p: kinds[p] != "real") if (f := _flown(p)))
    if not (first := next(flights, None)):
        raise FileNotFoundError(f"there are no flight logs in {folder}")
    kind = first.flight.start["source"]
    for path in paths:
        other = _flown(path) if kinds[path] not in (kind, "") else None
        if other and alike(first.gates, Side(other).gates):
            return [first.flight.path, path]
    return [first.flight.path]


def _source(path: Path) -> str:
    """Where it came from, from its first line alone; nothing if it is some other file."""
    with path.open(encoding="utf-8") as file:
        try:
            return json.loads(file.readline()).get("source", "")
        except (ValueError, AttributeError):
            return ""


def _flown(path: Path) -> Flight | None:
    try:
        flight = read(path)
    except (ValueError, KeyError):
        return None
    return flight if flight.frames else None
