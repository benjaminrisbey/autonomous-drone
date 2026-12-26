"""A logged flight as numbers over time. Where the drone was is what it believed: a real one knows
no better."""

from datetime import datetime

import numpy as np

from .flightlog import Flight

ENDS_BADLY = ("crash", "lost", "gave up", "the program failed", "out of time")
NAMES = {"real": "Real", "stand-in": "Practice", "simulated": "Simulated"}


class Side:
    """One flight, as numbers over time. Times are s on its own clock."""

    def __init__(self, flight: Flight) -> None:
        self.flight = flight
        self.frames, self.pictures = frames, _ = flight.frames, flight.pictures
        if not frames:
            raise ValueError(f"{flight.path} ends before the flight begins")
        self._times = np.array([f["t"] for f in frames])
        self._place = np.array([f["position"] for f in frames])
        self._attitude = np.array([f["attitude"] for f in frames])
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
    def name(self) -> str:
        source = self.flight.start["source"]
        return NAMES.get(source, source.capitalize())

    @property
    def written(self) -> datetime:
        return datetime.fromisoformat(self.flight.start["written"])

    @property
    def end(self) -> float:
        return float(self._times[-1])

    @property
    def ends_badly(self) -> bool:
        return any(e["what"].startswith(ENDS_BADLY) for _, e in self.events[-2:])

    def frame(self, t: float) -> int:
        """The last one up to this time."""
        i = int(np.searchsorted(self._times, t + 1e-9, side="right")) - 1
        return min(max(i, 0), len(self._times) - 1)

    def at(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Position and attitude, in between two frames if need be."""
        i = self.frame(t)
        j = min(i + 1, len(self._times) - 1)
        gap = self._times[j] - self._times[i]
        share = min(max((t - self._times[i]) / gap, 0.0), 1.0) if gap else 0.0
        here, there = self._attitude[i], self._attitude[j]
        turned = here + share * ((there if here @ there > 0 else -there) - here)
        place = self._place[i] + share * (self._place[j] - self._place[i])
        return place, turned / np.linalg.norm(turned)

    def without_video(self) -> list[tuple[float, float]]:
        """From when to when no pictures came."""
        out, since = [], None
        for t, event in self.events:
            if event["what"] == "video lost":
                since = t
            elif event["what"] == "video back" and since is not None:
                out.append((since, t))
                since = None
        return out if since is None else [*out, (since, self.end)]
