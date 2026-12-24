"""A flight as playback.py plays it, whatever it comes from: a kept best run, a flight log of ours
or a blackbox file of Betaflight. Nothing here draws."""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from air65.dashboard.best_runs import RUN, Made, Playable, best_runs, boxes, flights
from air65.trials import logged_run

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
class Take:
    """A flight to play."""

    kind: str  # of KINDS
    title: str
    below: str
    dt: float
    flyers: list[Flyer]  # the drone itself, and for a blackbox the simulated one beside it
    speed: np.ndarray  # (k,), m/s
    rows: dict[str, np.ndarray]  # what else is known of each row, by the names of the page's
    track: dict[str, Any] | None  # as in best_run.track_of()
    events: list[tuple[float, str]]
    crossings: list[float]
    laps: list[float]
    apart: list[dict[str, Any]]  # drone and simulator, for each of AXES
    weight: float | None  # as many times as heavy as the simulator's drone, if that is known
    room: Path | None  # the file with the room it was flown in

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

    def spots(self) -> np.ndarray:
        """What should all be in the picture when the whole flight is looked at."""
        places = self.flyers[0].place
        if self.track and self.track["joints"]:
            places = np.concatenate((places, np.array(self.track["joints"])))
        return places


def taken(told: dict[str, Any], room: Path | None = None) -> Take:
    """From what the page is told of a flight."""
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
    )


class Shelf:
    """Every flight that can be played, as on the dashboard's page of the flights."""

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
            found = [run for run in best_runs([path.resolve().parents[1]]) if run.path == path]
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
        room = run.path / PLACE
        return taken(told, room if room.is_file() else None)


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
