"""Counts what happens on a track while many drones fly it: who gets round, how fast, and which
gates cost crashes and time. live.py shows it."""

import math
from collections import deque

import numpy as np

from air65.tracks.circuit_race import LAPS_TIMED

from .crowd import RaceMoment

ENOUGH = 20  # tries, before a share of them means anything
RUN_BIN_S, LONGEST_RUN_S = 0.01, 120.0
SPLIT_BIN_S, LONGEST_SPLIT_S = 0.001, 5.0
REMEMBERED = 20_000  # crashes whose place is kept
RECENT = 5000  # moments whose quickest run is kept

DUE, PASSED, LAST_PASS = range(3)  # the columns of RaceMoment.race
NUMBER, DRONE, GATE, PLACE = 0, 1, 2, slice(3, 6)  # the columns of Tally.crashes


class Bins:
    """Many times, kept as counts, so that a million of them take no more room than ten."""

    def __init__(self, rows: int, width_s: float, longest_s: float) -> None:
        self.width = width_s
        self.counts = np.zeros((rows, round(longest_s / width_s)), dtype=np.int64)

    def add(self, rows: np.ndarray, times: np.ndarray) -> None:
        bins = np.floor(times / self.width).astype(np.int64)
        np.add.at(self.counts, (rows, bins.clip(0, self.counts.shape[1] - 1)), 1)

    def typical(self) -> np.ndarray:
        """The median of each row, s; nan where there is nothing yet."""
        total = self.counts.sum(1)
        middle = (self.counts.cumsum(1) >= (total[:, None] + 1) // 2).argmax(1)
        return np.where(total > 0, (middle + 0.5) * self.width, math.nan)


class Tally:
    """Call add() with every moment, in order. Gates count from 0. A run is LAPS_TIMED laps in a
    row, timed from gate 0 to gate 0."""

    def __init__(self, drones: int, gates: int) -> None:
        self.drones, self.gates = drones, gates
        self.passes, self.crashed = (np.zeros(gates, dtype=np.int64) for _ in range(2))
        self.crashes = np.full((REMEMBERED, 6), math.nan)  # the oldest are overwritten
        self.quickest_s, self.quickest_drone, self.quickest_at = math.inf, -1, -1
        self.quickest_lap_s = math.nan  # the last one of that run
        self.quickest_splits = np.full(gates, math.nan)  # s from the gate before, on average
        # The quickest run that ended in each moment: when, which drone, and how long it took.
        self.recent: deque[tuple[int, int, float]] = deque(maxlen=RECENT)
        self._runs = Bins(1, RUN_BIN_S, LONGEST_RUN_S)
        self._splits = Bins(gates, SPLIT_BIN_S, LONGEST_SPLIT_S)

        # By how many gates were still to go: how often that was tried, and how often it went wrong.
        self._tries, self._failed = np.zeros((2, self.longest + 1), dtype=np.int64)
        self._was: RaceMoment | None = None
        self._to_go = np.zeros(drones, dtype=np.int64)
        self._laps = np.zeros(drones, dtype=np.int64)
        self._lap_starts = np.full((drones, LAPS_TIMED + 1), math.nan)  # latest first
        self._mine = np.full((drones, LAPS_TIMED, gates), math.nan)  # each drone's latest splits

    @property
    def longest(self) -> int:
        """Gates to pass for a run, for somebody who is only just past gate 0 at the start."""
        return (LAPS_TIMED + 1) * self.gates

    def add(self, moment: RaceMoment, number: int) -> None:
        """`number` counts the moments, so that a crash can be found again."""
        was, race = self._was, moment.race
        due = race[:, DUE].astype(np.int64)
        if was is None:
            self._start(np.arange(self.drones), due)
        else:
            new, crashed, lost = moment.news(was)
            self._fail(np.nonzero(lost)[0])
            passed = np.nonzero(~new & (race[:, PASSED] > was.race[:, PASSED]))[0]
            gate, when = (due[passed] - 1) % self.gates, race[passed, LAST_PASS]
            self._pass(was, passed, gate, when, number)
            self._start(np.nonzero(new)[0], due[new])
            self._crash(np.nonzero(crashed)[0], due[crashed], moment.poses[crashed, 0, :3], number)
        self._was = moment

    def _start(self, drones: np.ndarray, due: np.ndarray) -> None:
        self._to_go[drones] = LAPS_TIMED * self.gates + (-due) % self.gates + 1
        self._lap_starts[drones] = self._mine[drones] = math.nan

    def _pass(
        self, was: RaceMoment, drones: np.ndarray, gate: np.ndarray, when: np.ndarray, number: int
    ) -> None:
        """These drones have passed these gates since the moment before, which was `was`."""
        self.passes += np.bincount(gate, minlength=self.gates)
        to_go = self._to_go[drones]
        np.add.at(self._tries, to_go[to_go > 0], 1)
        self._to_go[drones] = np.maximum(to_go - 1, 0)

        split = when - was.race[drones, LAST_PASS]
        flying = was.race[drones, PASSED] > 0  # else it is the way from its start
        self._splits.add(gate[flying], split[flying])
        lap = self._laps[drones] % LAPS_TIMED
        self._mine[drones, lap, gate] = np.where(flying, split, math.nan)

        round_, when = drones[gate == 0], when[gate == 0]
        self._laps[round_] += 1
        starts = np.concatenate((when[:, None], self._lap_starts[round_, :-1]), 1)
        self._lap_starts[round_] = starts
        runs = starts[:, 0] - starts[:, -1]
        done = ~np.isnan(runs)
        self._runs.add(np.zeros(done.sum(), dtype=np.int64), runs[done])
        if not done.any():
            return
        best = np.nanargmin(runs)
        self.recent.append((number, int(round_[best]), float(runs[best])))
        if runs[best] < self.quickest_s:
            self.quickest_s, self.quickest_drone = float(runs[best]), int(round_[best])
            self.quickest_at = number
            self.quickest_lap_s = float(starts[best, 0] - starts[best, 1])
            self.quickest_splits = self._mine[round_[best]].mean(0)

    def _crash(self, drones: np.ndarray, due: np.ndarray, places: np.ndarray, number: int) -> None:
        self._fail(drones)
        at = (self.crashed.sum() + np.arange(len(drones))) % REMEMBERED
        self.crashes[at] = np.column_stack((np.full(len(drones), number), drones, due, places))
        self.crashed += np.bincount(due, minlength=self.gates)

    def _fail(self, drones: np.ndarray) -> None:
        to_go = self._to_go[drones]
        for counts in (self._tries, self._failed):
            np.add.at(counts, to_go[to_go > 0], 1)
        self._to_go[drones] = 0

    # What can be read from it.

    @property
    def finish(self) -> float | None:
        """The share of flights that get all the way through a run, from just before gate 0. None if
        too few have got that far to say.

        Counting flights would not do: crashes come early in a flight and finishes late, so at first
        only crashes would be counted. Instead it multiplies the shares that get past each gate.
        """
        needed = slice(1, LAPS_TIMED * self.gates + 2)
        tries, failed = self._tries[needed], self._failed[needed]
        known = tries >= ENOUGH
        share = float(np.prod(1.0 - failed[known] / tries[known]))
        return share if known.all() or (known.any() and share < 0.005) else None

    @property
    def attempts(self) -> tuple[int, int, int]:
        """Of the runs that were begun: how many were finished, how many are still being flown, and
        how many went wrong. Everybody begins one in each flight, so there are more runs than drones
        once the first have crashed."""
        gates = LAPS_TIMED * self.gates + 1  # from just before gate 0
        flying = (self._to_go > 0) & (self._to_go <= gates)
        wrong = self._failed[1 : gates + 1].sum()
        return int(self._tries[1] - self._failed[1]), int(flying.sum()), int(wrong)

    @property
    def runs(self) -> int:
        return int(self._runs.counts.sum())

    @property
    def typical_s(self) -> float:
        """The time of a typical run; nan before the first."""
        return float(self._runs.typical()[0])

    def quicker_than(self, time_s: float) -> float:
        """The share of runs that took less than this."""
        return self._runs.counts[0, : round(time_s / RUN_BIN_S)].sum() / max(self.runs, 1)

    def run_times(self, low_s: float, high_s: float, bars: int) -> np.ndarray:
        """How many runs took how long, in this many equal steps from one time to the other."""
        edges = np.linspace(low_s, high_s, bars + 1) / RUN_BIN_S
        until = np.concatenate(([0], self._runs.counts[0].cumsum()))
        return np.diff(until[edges.round().astype(np.int64).clip(0, len(until) - 1)])

    @property
    def typical_splits(self) -> np.ndarray:
        """The usual time from the gate before to each gate, s."""
        return self._splits.typical()

    @property
    def lost_s(self) -> np.ndarray:
        """How much later than in the quickest run a drone usually is, by the way to each gate."""
        return self.typical_splits - self.quickest_splits

    def crashes_since(self, number: int) -> np.ndarray:
        """The rows of `crashes` from this moment on."""
        return self.crashes[self.crashes[:, NUMBER] >= number]

    def crash_places(self) -> np.ndarray:
        """The usual place (gates, 3) of the crashes before each gate, nan where there are none."""
        places = np.full((self.gates, 3), math.nan)
        for gate in range(self.gates):
            mine = self.crashes[self.crashes[:, GATE] == gate, PLACE]
            if len(mine):
                places[gate] = np.median(mine, axis=0)
        return places
