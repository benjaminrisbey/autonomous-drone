"""The bird's-eye view of the playback window: where places of a flight are in it. Nothing is drawn
here. It looks from above and aside, and always the same way."""

import math

import numpy as np

TURN, LIFT = math.radians(196), math.radians(24)
FAR_M = 6.5  # at least


class Above:
    """Fits a flight, its shadow and its track into this much room."""

    def __init__(self, flown: np.ndarray, track: np.ndarray, wide: float, high: float) -> None:
        """`flown` (k, 3) and `track` (p, 3) are places in the simulator's axes."""
        shadow = flown * (1, 1, 0)
        every = np.concatenate((flown, shadow, track))
        core = _up(track if len(track) else every)
        low, top = core.min(0), core.max(0)
        middle = np.array([*(low + top)[:2] / 2, 0.5])
        flat = math.cos(LIFT)
        self._ahead = -np.array([math.cos(TURN) * flat, math.sin(TURN) * flat, math.sin(LIFT)])
        right = np.array([self._ahead[1], -self._ahead[0], 0.0])
        self._right = right / np.linalg.norm(right)
        self._over = np.cross(self._right, self._ahead)
        far = max(FAR_M, 1.6 * float(np.linalg.norm(np.ptp(_up(every), axis=0))))
        self._eye = middle - far * self._ahead
        self._scale, self._shift = 1.0, np.zeros(2)
        spots = self.at(every)
        low, top = spots.min(0), spots.max(0)
        self._scale = float(((wide, high) / np.maximum(top - low, 1e-6)).min())
        self._shift = np.array([wide, high]) / 2 - self._scale * (low + top) / 2

    def at(self, places: np.ndarray) -> np.ndarray:
        """Where places (k, 3) are, (k, 2), from the left upper corner."""
        way = _up(places) - self._eye
        ahead = np.maximum(way @ self._ahead, 0.05)
        # Seen from above, east is to the right of north, so its picture is turned round.
        spots = np.column_stack((-(way @ self._right), -(way @ self._over))) / ahead[:, None]
        return self._scale * spots + self._shift


def _up(places: np.ndarray) -> np.ndarray:
    return places * (1.0, 1.0, -1.0)


def beside(spots: list[tuple[float, float]], sizes: list[float]) -> list[tuple[float, float]]:
    """Moves names that would cover the ones before them a little up and to the right."""
    out: list[tuple[float, float]] = []
    for spot, wide in zip(spots, sizes, strict=True):
        x, y = spot
        while any(
            abs(x - a) < (wide + other) / 2 + 2 and abs(y - b) < 24
            for (a, b), other in zip(out, sizes, strict=False)
        ):
            x, y = x + 2, y - 3
        out.append((x, max(y, 12.0)))
    return out
