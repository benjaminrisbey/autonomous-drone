"""The bird's-eye view of the playback window: where places of a flight are in it. Nothing is drawn
here. It begins from above and aside, with everything in it, and can be turned, moved and zoomed."""

import math

import numpy as np

TURN, LIFT = math.radians(196), math.radians(24)
FAR_M = 6.5  # at least
LOWEST, HIGHEST = math.radians(4), math.radians(89)
ZOOMS = 0.4, 25.0


class Above:
    """Fits a flight, its shadow and its track into this much room."""

    def __init__(self, flown: np.ndarray, track: np.ndarray, wide: float, high: float) -> None:
        """`flown` (k, 3) and `track` (p, 3) are places in the simulator's axes."""
        shadow = flown * (1, 1, 0)
        every = np.concatenate((flown, shadow, track))
        core = _up(track if len(track) else every)
        low, top = core.min(0), core.max(0)
        self._middle = np.array([*(low + top)[:2] / 2, 0.5])
        self._far = max(FAR_M, 1.6 * float(np.linalg.norm(np.ptp(_up(every), axis=0))))
        self._scale, self._shift = 1.0, np.zeros(2)
        self._look(TURN, LIFT)
        spots = self.at(every)
        low, top = spots.min(0), spots.max(0)
        self._scale = float(((wide, high) / np.maximum(top - low, 1e-6)).min())
        self._shift = np.array([wide, high]) / 2 - self._scale * (low + top) / 2
        self._first = self._scale, self._shift

    def _look(self, turn: float, lift: float) -> None:
        self._turn, self._lift = turn, lift
        flat = math.cos(lift)
        self._ahead = -np.array([math.cos(turn) * flat, math.sin(turn) * flat, math.sin(lift)])
        right = np.array([self._ahead[1], -self._ahead[0], 0.0])
        self._right = right / np.linalg.norm(right)
        self._over = np.cross(self._right, self._ahead)
        self._eye = self._middle - self._far * self._ahead

    def turn(self, across: float, down: float) -> None:
        """Round the middle of the track, by these angles."""
        self._look(self._turn + across, min(max(self._lift + down, LOWEST), HIGHEST))

    def move(self, across: float, down: float) -> None:
        self._shift = np.add(self._shift, (across, down))

    def zoom(self, times: float, spot: tuple[float, float]) -> None:
        """What is at this spot stays there."""
        first = self._first[0]
        scale = min(max(self._scale * times, ZOOMS[0] * first), ZOOMS[1] * first)
        self._shift = np.add(spot, scale / self._scale * (self._shift - spot))
        self._scale = scale

    def back(self) -> None:
        """To how it began."""
        self._look(TURN, LIFT)
        self._scale, self._shift = self._first

    def at(self, places: np.ndarray) -> np.ndarray:
        """Where places (k, 3) are, (k, 2), from the left upper corner."""
        way = _up(places) - self._eye
        ahead = np.maximum(way @ self._ahead, 0.05)
        # Seen from above, east is to the right of north, so its picture is turned round.
        spots = np.column_stack((-(way @ self._right), -(way @ self._over))) / ahead[:, None]
        return self._scale * spots + self._shift


def _up(places: np.ndarray) -> np.ndarray:
    return places * (1.0, 1.0, -1.0)


def beside(
    spots: list[tuple[float, float]], sizes: list[float], top: float = 12.0
) -> list[tuple[float, float]]:
    """Moves names that would cover the ones before them a little up and to the right."""
    out: list[tuple[float, float]] = []
    for spot, wide in zip(spots, sizes, strict=True):
        x, y = spot
        while any(
            abs(x - a) < (wide + other) / 2 + 2 and abs(y - b) < 24
            for (a, b), other in zip(out, sizes, strict=False)
        ):
            x, y = x + 2, y - 3
        out.append((x, max(y, top)))
    return out
