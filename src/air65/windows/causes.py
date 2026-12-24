"""Why drones crash, as far as the simulator can tell: whether they knew where they were."""

import math

import numpy as np

from .crowd import AIR_BELIEVED, CHARGE, OFF, RaceMoment
from .tally import PASSED

LOST, A_LITTLE_OFF, TOO_CLOSE, MISSED = range(4)
CAUSES = ("Lost its place", "A few cm off", "Flew too close", "Missed a gate")
LOST_M = 0.1  # who is this far from where it takes itself to be has lost its place
LOOK_BACK_S = 0.5  # and has crashed for that reason if it was so this short a time before
SPARE_M = 0.01  # who takes itself to have this much air has not seen the crash coming
SETTLED = 2  # gates. Everybody is thrown into the air, and crashes before that say nothing
FLAT = 0.11  # the race ends a flight at 0.1, a moment later


class Causes:
    """Call add() with every moment, in order. It counts what was wrong at each crash."""

    def __init__(self, drones: int, moment_s: float) -> None:
        self.counts = np.zeros(len(CAUSES), dtype=np.int64)
        self._off = np.zeros((round(LOOK_BACK_S / moment_s), drones))  # the latest moments, m
        self._next = 0
        self._was: RaceMoment | None = None

    def add(self, moment: RaceMoment) -> None:
        was, self._was = self._was, moment
        if was is None:
            return
        new, crashed, ended = moment.news(was)
        self._off[:, new] = 0.0  # that was another flight
        self._off[self._next] = np.linalg.norm(moment.state[:, OFF], axis=-1)
        self._next = (self._next + 1) % len(self._off)

        fell = np.nonzero(crashed & (moment.race[:, PASSED] >= SETTLED))[0]
        off, believed = self._off[:, fell].max(0), moment.state[fell, AIR_BELIEVED]
        close = np.where(believed >= SPARE_M, A_LITTLE_OFF, TOO_CLOSE)
        cause = np.where(off >= LOST_M, LOST, close)[~np.isnan(off)]
        self.counts += np.bincount(cause, minlength=len(CAUSES))
        settled = ended & (was.race[:, PASSED] >= SETTLED)
        self.counts[MISSED] += (settled & (was.state[:, CHARGE] > FLAT)).sum()

    @property
    def known(self) -> int:
        """How many crashes it can say something about."""
        return int(self.counts.sum())

    @property
    def shares(self) -> np.ndarray:
        """Of those, the share of each of CAUSES; nan before the first."""
        return self.counts / self.known if self.known else np.full(len(CAUSES), math.nan)
