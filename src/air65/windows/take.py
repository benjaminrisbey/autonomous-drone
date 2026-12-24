"""A flight as playback.py plays it, whatever it comes from: a kept best run, a flight log of ours
or a blackbox file of Betaflight. Nothing here draws."""

import json
import math
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from air65.trials import logged_run
from air65.trials.best_run import SEEN
from air65.trials.playable import RUN, Made, Playable, best_runs, boxes, flights

PLACE = "place.pt"  # beside a kept run: the room it was flown in
AXES = ("Roll", "Pitch", "Yaw")
KINDS = {"run": "Simulated", "log": "Flight log", "blackbox": "Blackbox"}


@dataclass(frozen=True)
class Flyer:
    """One of the drones that are shown."""

    name: str
    place: np.ndarray  # (k, 3): north, east, down
    attitude: np.ndarray  # (k, 4), without jumps from q to -q

    @classmethod
    def of(cls, name: str, place: list[Any], attitude: list[Any]) -> "Flyer":
        q = np.array(attitude, dtype=float)
        q[1:] *= np.cumprod(np.where((q[1:] * q[:-1]).sum(1) < 0, -1.0, 1.0))[:, None]
        return cls(name, np.array(place, dtype=float), q)

    def at(self, row: float) -> tuple[np.ndarray, np.ndarray]:
        """Where it is, and its attitude, at a row that needn't be a whole one."""
        last = len(self.place) - 1
        row = min(max(row, 0.0), float(last))
        i = min(int(row), max(last - 1, 0))
        j, share = min(i + 1, last), row - i
        q = (1 - share) * self.attitude[i] + share * self.attitude[j]
        return (1 - share) * self.place[i] + share * self.place[j], q / np.linalg.norm(q)


@dataclass(frozen=True)
class Laps:
    """How the laps stand at some moment. The times are in seconds, None before there is one."""

    lap: int  # that it is in, from 1; 0 before the first, and one more than there are at the end
    now: float | None
    last: float | None
    best: float | None
    three: float | None  # the best three in a row
    over: bool


@dataclass(frozen=True)
class Picture:
    """What the network got last."""

    number: int
    marks: np.ndarray  # (m, 3): x, y and FOUND, MISSED or MISTAKEN
    age_s: float
    fitted: int | None  # how many joints of a logged flight fit the track

    def count(self, kind: int) -> int:
        return int((self.marks[:, 2] == kind).sum())


@dataclass(frozen=True)
class Take:
    """A flight to play."""

    kind: str  # of KINDS
    title: str
    below: str
    dt: float
    flyers: list[Flyer]  # the drone itself, and for a blackbox the simulated one beside it
    speed: np.ndarray  # (k,), m/s
    rows: dict[str, np.ndarray]  # what else is known, by best_run.py's names
    track: dict[str, Any] | None  # as in best_run.track_of()
    events: list[tuple[float, str]]
    crossings: list[float]
    laps: list[float]
    apart: list[dict[str, Any]]  # drone and simulator, for each of AXES
    weight: float | None  # as many times as heavy as the simulator's drone, if that is known
    room: Path | None  # the file with the room it was flown in
    more: dict[str, Any] = field(default_factory=dict)  # all else that is told of it
    seen: Path | None = None  # the file with the pictures that the network got

    @property
    def seconds(self) -> float:
        return (len(self.speed) - 1) * self.dt

    @property
    def cells(self) -> int:
        return int(self.rows["cells"][0])

    def row(self, t: float) -> int:
        return min(max(round(t / self.dt), 0), len(self.speed) - 1)

    def lap(self, t: float) -> int:
        """How many laps have been begun by then."""
        return int(np.searchsorted(self.crossings, t + 1e-9))

    @property
    def ends_with_a_lap(self) -> bool:
        """A flight that was logged may end within a lap. A kept run never does."""
        return self.kind == "run"

    def standing(self, t: float) -> Laps:
        lap = self.lap(t)
        done = self.laps[: max(lap - 1, 0)]
        threes = [sum(done[i : i + 3]) for i in range(len(done) - 2)]
        over = self.ends_with_a_lap and lap > len(self.laps)
        last = done[-1] if done else None
        now = None if not lap else last if over else t - self.crossings[lap - 1]
        return Laps(lap, now, last, min(done, default=None), min(threes, default=None), over)

    @cached_property
    def passes(self) -> list[tuple[int, float]]:
        """Which gate was flown through, and when."""
        gate = self.rows["gate"].astype(int)
        rows = np.flatnonzero(np.diff(gate)).tolist()
        return [(int(gate[i]), (i + 1) * self.dt) for i in rows]

    def passed(self, t: float) -> list[float | None]:
        """When each gate was flown through, in seconds of this lap, or None."""
        out: list[float | None] = [None] * len(self.track["middle"] if self.track else [])
        laps = self.standing(t)
        if laps.lap:
            began = self.crossings[len(self.laps) - 1 if laps.over else laps.lap - 1]
            t = min(t, self.crossings[len(self.laps)]) if laps.over else t
            for gate, at in self.passes:
                if began + 2 * self.dt < at <= t and (gate or not laps.over):
                    out[gate] = at - began
        return out

    def picture(self, t: float) -> Picture | None:
        row = self.row(t)
        number = int(self.rows["picture"][row]) if "picture" in self.rows else -1
        if number < 0:
            return None
        told = self.more["pictures"][number]
        marks = np.array(told["marks"], dtype=float).reshape(-1, 3)
        return Picture(number, marks, (row - told["at"]) * self.dt, told.get("fitted"))

    def astray(self, row: int) -> np.ndarray | None:
        """How far what it believes is from the truth: north, east, down. None if nobody knows."""
        if "was" not in self.rows:
            return None
        return self.rows["believed"][row] - self.rows["was"][row]

    @cached_property
    def fastest(self) -> float:
        """While it raced, or in the whole of a logged flight."""
        end = self.crossings[len(self.laps)] if self.ends_with_a_lap else self.seconds
        return max(float(self.speed[: self.row(end) + 1].max()), 0.5)

    @cached_property
    def closest(self) -> float:
        """The least air there was to a pipe, m."""
        if self.ends_with_a_lap:
            begin, end = self.row(self.crossings[0]), self.row(self.crossings[len(self.laps)])
        else:
            begin, end = 0, len(self.speed) - 1
        return max(float(self.rows["air"][begin : end + 1].min()), 0.0)

    def outline(self, gate: int, each: int = 24) -> np.ndarray:
        """The edge of a gate's opening, in places (k, 3) all along it and back to the first."""
        if not self.track:
            return np.zeros((0, 3))
        middle, across, up = (
            np.array(self.track[name][gate]) for name in ("middle", "across", "upright")
        )
        sides = ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))
        corners = np.array([middle + a * across + b * up for a, b in sides])
        share = np.arange(4 * each + 1) / each
        return np.column_stack([np.interp(share, range(5), corners[:, i]) for i in range(3)])

    def spots(self) -> np.ndarray:
        """What should all be in the picture when the whole flight is looked at."""
        places = self.flyers[0].place
        if self.track and self.track["joints"]:
            places = np.concatenate((places, np.array(self.track["joints"])))
        return places


def taken(told: dict[str, Any], room: Path | None = None, seen: Path | None = None) -> Take:
    """From what is told of a flight by best_run.py, logged_run.py or blackbox_run.py."""
    kind, rows = told["kind"], told["rows"]
    name = "Simulated drone" if kind == "run" or told.get("source") == "Simulated" else "Drone"
    flyers = [Flyer.of(name, rows["position"], rows["attitude"])]
    if "sim_position" in rows:
        flyers.append(Flyer.of("Simulator", rows["sim_position"], rows["sim_attitude"]))
    known = {
        name: np.array(values, dtype=float)
        for name, values in rows.items()
        if values is not None and name not in ("position", "attitude", "velocity", "phase")
    }
    known["cells"] = np.array([told.get("cells", 1)])
    if kind == "blackbox":
        title, below = told["file"], f"Flight {told['number']}, {told['firmware']}"
    elif kind == "run":
        title, below = told["track"]["title"], f"{told['pilot']}, the best of {told['drones']}"
    else:
        title, below = told["track"]["title"], f"{told['pilot']}, {told['source'].lower()}"
    events = [(float(t), str(what)) for t, what in told.get("events", [])]
    if ended := told.get("ended"):
        events.append(((len(rows["position"]) - 1) * told["dt"], ended))
    return Take(
        kind,
        title,
        below,
        told["dt"],
        flyers,
        np.linalg.norm(np.array(rows["velocity"], dtype=float), axis=1),
        known,
        told.get("track"),
        events,
        told.get("crossings", []),
        told.get("laps", []),
        told.get("apart", []),
        told.get("weight"),
        room,
        {name: value for name, value in told.items() if name != "rows"}
        | {"phase": rows.get("phase")},
        seen,
    )


def tilt(attitude: np.ndarray) -> tuple[float, float]:
    """Roll to the right and pitch up, in degrees."""
    w, x, y, z = attitude.tolist()
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(min(max(2 * (w * y - z * x), -1.0), 1.0))
    return math.degrees(roll), math.degrees(pitch)


class Shelf:
    """Every flight that can be played."""

    def __init__(self, folders: list[Path], kept: Path) -> None:
        self.folders, self.made = folders, Made(kept)

    def all(self) -> list[Playable]:
        logs = [*self.folders, self.made.opened]
        return best_runs(self.folders) + flights(logs) + boxes(logs)

    def newest(self) -> Playable | None:
        """The one that was written last."""
        return max(self.all(), key=lambda run: run.listed["written"], default=None)

    def open(self, path: Path) -> Playable:
        """A file from anywhere, or the folder of a kept run. ValueError if it can't be played."""
        if path.is_dir():
            whole = path.resolve()
            found = [run for run in best_runs([whole.parents[1]]) if run.path == whole]
            if not found:
                raise ValueError(f"{path} holds no {RUN}")
            return found[0]
        key = self.made.open(path.name, path.read_bytes())
        return next(run for run in self.all() if run.key == key)

    def take(self, run: Playable) -> Take:
        """May take a while for a blackbox file: its sticks are flown in the simulator."""
        if run.kind == "blackbox":
            return taken(json.loads(self.made.told(run)))
        if run.kind == "log":
            return taken(logged_run.told(run.path))
        told = json.loads((run.path / RUN).read_text(encoding="utf-8")) | {"kind": "run"}
        room, seen = (run.path / name for name in (PLACE, SEEN))
        return taken(told, room if room.is_file() else None, seen if seen.is_file() else None)


def listed(run: Playable) -> tuple[str, str, str]:
    """What a list says of it: what it is, more about it, and when it was."""
    told, when = run.listed, run.told()["written"]
    if run.kind == "blackbox":
        return told["file"], f"flight {told['number']}, {told['firmware']}", when
    best = told["best_s"]
    laps = f"best three {best:.2f} s" if best else f"{told['laps']} laps"
    return f"{told['track']}, {told['pilot']}", laps, when


def looking_back(place: np.ndarray, row: int, rows: int) -> np.ndarray:
    """From where the drone came, as a flat direction of length 1: over the last `rows` rows, or
    the last time before that it was really moving."""
    here = place[row, :2]
    began = max(row - rows, 0)
    while True:
        way = place[began, :2] - here
        far = math.hypot(*way)
        if far > 0.08:
            return way / far
        if began == 0:
            return np.array([-1.0, 0.0])
        began = max(began - rows, 0)
