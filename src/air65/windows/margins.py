"""How much is to spare on the way to each gate: how close to a pipe the drones come, and how well
they know their place. live.py shows it."""

import math

import numpy as np

from .crowd import AIR, OFF, RaceMoment
from .tally import DUE, PASSED

EVERY = 5  # moments, from one look at how far off everybody is to the next
BIN_M, FARTHEST_M = 0.0025, 1.0  # further counts as this far
# Closer to a pipe than the first, or further off its own place than the second, a drone's route is
# marked, and the more, the nearer it gets to touching it or the longer the way to being lost.
CLOSE_M, ASTRAY_M, LOST_M = 0.06, 0.05, 0.05


def nearest_on_pipes(place: np.ndarray, pipes: np.ndarray) -> np.ndarray:
    """The nearest place to this one on the middle lines of pipes (p, 2, 3)."""
    begin, way = pipes[:, 0], pipes[:, 1] - pipes[:, 0]
    share = (((place - begin) * way).sum(-1) / (way * way).sum(-1)).clip(0.0, 1.0)
    spots = begin + share[:, None] * way
    return spots[np.linalg.norm(spots - place, axis=-1).argmin()]


def troubles(moment: RaceMoment) -> np.ndarray:
    """How close to a pipe and how lost everybody is, for Swarm.pass_moment()."""
    air, off = moment.state[:, AIR], np.linalg.norm(moment.state[:, OFF], axis=-1)
    both = np.column_stack(((CLOSE_M - air) / CLOSE_M, (off - ASTRAY_M) / LOST_M))
    return np.nan_to_num(both).clip(0.0, 1.0)


class Spread:
    """Many lengths for each gate, kept as counts."""

    def __init__(self, gates: int) -> None:
        self.counts = np.zeros((gates, round(FARTHEST_M / BIN_M)), dtype=np.int64)

    def add(self, gates: np.ndarray, metres: np.ndarray) -> None:
        bins = (metres / BIN_M).astype(np.int64).clip(0, self.counts.shape[1] - 1)
        np.add.at(self.counts, (gates, bins), 1)

    def at(self, share: float) -> np.ndarray:
        """What this share of them is shorter than, at each gate; nan where there are none."""
        until, total = self.counts.cumsum(1), self.counts.sum(1)
        place = (until > share * total[:, None]).argmax(1)
        return np.where(total > 0, (place + 0.5) * BIN_M, math.nan)


class Margins:
    """Call add() with every moment, in order. Gates count from 0."""

    def __init__(self, drones: int, gates: int) -> None:
        self.gates = gates
        self.closest = Spread(gates)  # the least air on each way to a gate, m
        self.off = Spread(gates)  # how far from its place a drone takes itself to be, m
        self._least = np.full(drones, math.inf)  # on the way to the gate that is due
        self._moments = 0
        self._was: RaceMoment | None = None

    def add(self, moment: RaceMoment) -> None:
        was, self._was = self._was, moment
        due, flying = moment.race[:, DUE].astype(np.int64), ~moment.down
        if self._moments % EVERY == 0:
            off = np.linalg.norm(moment.state[:, OFF], axis=-1)
            # Who has passed no gate yet was only just thrown into the air.
            settled = flying & (moment.race[:, PASSED] > 0) & ~np.isnan(off)
            self.off.add(due[settled], off[settled])
        self._moments += 1
        if was is None:
            return
        new, _, _ = moment.news(was)
        self._least[new] = math.inf
        passed = ~new & (moment.race[:, DUE] != was.race[:, DUE])
        known = passed & np.isfinite(self._least) & (was.race[:, PASSED] > 0)
        gate = was.race[known, DUE].astype(np.int64)
        self.closest.add(gate, self._least[known].clip(0.0))
        self._least[passed] = math.inf
        air = moment.state[:, AIR]
        self._least = np.where(flying & (air < self._least), air, self._least)
