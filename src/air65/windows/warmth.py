"""What the heat in the thermal look of the race window can stand for, and where on the track there
is much of it."""

import math
from dataclasses import dataclass

import numpy as np

from .crowd import AIR, FASTEST_MPS, OFF, RaceMoment
from .tally import DUE, PASSED

PIECES = 24  # of the way to each gate
STEPS = 50  # of heat, when it is counted
RARE = 0.25  # of the visits that a usual piece gets: with fewer, it goes by the pieces next to it
EVERY = 5  # moments, from one look at where on the lap everybody is to the next
PIPE_PIECES = 64
TOUCHED_M = 0.02  # a crash with no more air than this was one with a pipe
CLOSE_M = 0.03  # passes this close count a third as much as those that touch
HIT_WIDE_M, PASS_WIDE_M = 0.045, 0.04  # how far each warms its pipe


@dataclass(frozen=True)
class Kind:
    """One thing the heat can stand for. It goes from no heat at `cold` to the most at `hot`."""

    name: str
    unit: str = ""
    cold: float = 0.0
    hot: float = 1.0
    ticks: tuple[float, ...] = ()  # to write beside the scale
    about: str = ""  # what is measured, where the name doesn't say it
    usual: float = 0.5  # which drone stands for a place on the lap: 0.5 is the middle one

    def heat(self, values: np.ndarray) -> np.ndarray:
        """From 0 to 1, and 0 where a value is not known."""
        share = (values - self.cold) / (self.hot - self.cold)
        return np.nan_to_num(share).clip(0.0, 1.0)


SPEED = Kind("Speed", "m/s", 0.0, 8.0, (0, 2, 4, 6, 8))
CRASHES = Kind("Crashes")
CLOSE = Kind("Close calls", "cm", 30.0, 0.0, (30, 20, 10, 0), "to the nearest pipe", 0.95)
ASTRAY = Kind(
    "Getting lost", "cm", 0.0, 10.0, (0, 2, 4, 6, 8, 10), "from where it thinks it is", 0.95
)
KINDS = (SPEED, CRASHES, CLOSE, ASTRAY)
FLYING = 0.12  # how warm a drone that flies is while the heat stands for crashes


def heats(moment: RaceMoment) -> np.ndarray:
    """How warm everybody is, (n, 4): a column for each of KINDS."""
    speed = moment.poses[:, 0, 3] % 1.0 * FASTEST_MPS
    off = np.linalg.norm(moment.state[:, OFF], axis=-1)
    return np.column_stack(
        (
            SPEED.heat(speed),
            np.where(moment.down, 1.0, FLYING),
            CLOSE.heat(100 * moment.state[:, AIR]),
            ASTRAY.heat(100 * off),
        )
    )


def known(moment: RaceMoment) -> list[Kind]:
    """Which of KINDS can be shown of these drones."""
    there = ~np.isnan(moment.state).all(0)
    kinds = {SPEED: True, CRASHES: True, CLOSE: there[AIR], ASTRAY: there[OFF].all()}
    return [kind for kind, can in kinds.items() if can]


class Lap:
    """The way round, in PIECES to each gate, and what drones are like on each of them."""

    def __init__(self, legs: np.ndarray) -> None:
        """`legs` is roughly how they fly to each gate: (gates, points, 3)."""
        lengths = np.linalg.norm(np.diff(legs, axis=1), axis=-1)
        along = np.concatenate((np.zeros((len(legs), 1)), lengths.cumsum(1)), 1)
        goals = np.linspace(0.0, 1.0, PIECES + 1) * along[:, -1:]
        ends = np.stack(
            [
                np.column_stack([np.interp(goal, at, leg[:, i]) for i in range(3)])
                for goal, at, leg in zip(goals, along, legs, strict=True)
            ]
        )
        self.middles = ((ends[:, :-1] + ends[:, 1:]) / 2).astype(np.float32)
        # A lap goes from gate 0 to gate 0, so the leg up to that one comes last.
        until = np.roll(along[:, -1], -1).cumsum()
        self.gate_at = np.roll(until / until[-1], 1)  # the share of a lap that is flown by then
        share = (np.arange(PIECES) + 0.5) / PIECES
        self.at = self.gate_at[:, None] - along[:, -1:] / until[-1] * (1 - share)
        self.counts = np.zeros((len(KINDS), len(legs) * PIECES, STEPS), dtype=np.int64)
        self.crashed = np.zeros(len(legs) * PIECES, dtype=np.int64)

    def piece(self, places: np.ndarray, due: np.ndarray) -> np.ndarray:
        """On which piece somebody is who is here (k, 3) and due at this gate."""
        off = self.middles[due] - places[:, None]
        return due * PIECES + np.einsum("kpi,kpi->kp", off, off).argmin(1)

    def add(self, places: np.ndarray, due: np.ndarray, warm: np.ndarray) -> None:
        """`warm` is (k, 4), as heats() gives it."""
        piece, steps = self.piece(places, due), np.floor(warm * STEPS).astype(np.int64)
        _, pieces, _ = self.counts.shape
        for i, step in enumerate(steps.T.clip(0, STEPS - 1)):
            many = np.bincount(piece * STEPS + step, minlength=pieces * STEPS)
            self.counts[i] += many.reshape(pieces, STEPS)

    def crash(self, places: np.ndarray, due: np.ndarray) -> None:
        self.crashed += np.bincount(self.piece(places, due), minlength=len(self.crashed))

    def along(self, kind: Kind, places: int) -> np.ndarray:
        """How warm it is from 0 to 1 at so many places, evenly spaced from gate 0 to gate 0."""
        at, warm = np.roll(self.at, -1, 0).ravel(), np.roll(self.usual(kind), -PIECES)
        return np.interp((np.arange(places) + 0.5) / places, at, warm, period=1.0)

    def usual(self, kind: Kind) -> np.ndarray:
        """How warm each piece is, from 0 to 1: first those up to gate 0, then up to gate 1."""
        counts = self.counts[KINDS.index(kind)] if kind is not CRASHES else self.crashed[:, None]
        shares = enumerate((1 / 12, 3 / 12, 4 / 12, 3 / 12, 1 / 12), -2)
        until = np.sum([share * np.roll(counts, i, 0) for i, share in shares], 0).cumsum(1)
        total = until[:, -1]
        if kind is CRASHES:
            return total / max(float(total.max()), 1e-9)
        usual = (until >= kind.usual * total[:, None]).argmax(1) / (STEPS - 1)
        # Where the usual way cuts a corner, only who is off that way comes past.
        often = np.nonzero(total > RARE * np.median(total))[0]
        if not len(often):
            return np.zeros(len(total))
        return np.interp(np.arange(len(total)), often, usual[often], period=len(total))


class PipeWarmth:
    """How warm each piece of each pipe is, from what has happened next to it."""

    def __init__(self, pipes: np.ndarray, wide_m: float) -> None:
        """Pipes are (p, 2, 3): their ends. Each thing that happens warms the pipe this far."""
        self.start, self.way = pipes[:, 0], pipes[:, 1] - pipes[:, 0]
        self.length = np.linalg.norm(self.way, axis=-1)
        self.pieces = np.zeros((len(pipes), PIPE_PIECES))
        middles = (np.arange(PIPE_PIECES) + 0.5) / PIPE_PIECES
        apart = (middles[:, None] - middles) * self.length[:, None, None]
        self.spread = np.exp(-0.5 * (apart / wide_m) ** 2)

    def add(self, places: np.ndarray, weights: np.ndarray) -> None:
        """Each of these places (k, 3) warms the nearest pipe."""
        if not len(self.pieces) or not len(places):
            return
        off = places[:, None] - self.start
        share = ((off * self.way).sum(-1) / self.length**2).clip(0.0, 1.0)
        pipe = np.linalg.norm(off - share[..., None] * self.way, axis=-1).argmin(1)
        there = share[np.arange(len(places)), pipe] * PIPE_PIECES
        piece = there.astype(np.int64).clip(0, PIPE_PIECES - 1)
        np.add.at(self.pieces, (pipe, piece), weights)

    def warmth(self) -> np.ndarray:
        """(p, PIPE_PIECES), 1 at the warmest place."""
        spread = np.einsum("pij,pj->pi", self.spread, self.pieces)
        return (spread / max(float(spread.max(initial=0.0)), 1e-9)) ** 0.75


class Warmth:
    """Call add() with every moment, in order."""

    def __init__(self, drones: int, legs: np.ndarray, pipes: np.ndarray) -> None:
        self.lap = Lap(legs)
        self.hits, self.passes = PipeWarmth(pipes, HIT_WIDE_M), PipeWarmth(pipes, PASS_WIDE_M)
        self.now = np.zeros((drones, len(KINDS)))  # as heats() gives it
        self._moments = 0
        self._was: RaceMoment | None = None
        # The least air on the way to the gate that is due, m, and where that was.
        self._least = np.full(drones, math.inf)
        self._there = np.zeros((drones, 3), dtype=np.float32)

    def add(self, moment: RaceMoment) -> None:
        was, self._was = self._was, moment
        self.now = heats(moment)
        places, due = moment.poses[:, 0, :3], moment.race[:, DUE].astype(np.int64)
        flying, air = ~moment.down, moment.state[:, AIR]
        if self._moments % EVERY == 0:
            usual = flying & (moment.race[:, PASSED] > 0)  # who has only just started is slower
            self.lap.add(places[usual], due[usual], self.now[usual])
        self._moments += 1
        if was is None:
            return
        new, crashed, _ = moment.news(was)
        self.lap.crash(places[crashed], due[crashed])
        touched = crashed & (air < TOUCHED_M)
        self.hits.add(places[touched], np.ones(touched.sum()))

        self._least[new] = math.inf
        passed = ~new & (moment.race[:, DUE] != was.race[:, DUE]) & np.isfinite(self._least)
        self.passes.add(self._there[passed], np.exp(-self._least[passed].clip(0.0) / CLOSE_M))
        self._least[passed] = math.inf
        closer = flying & (air < self._least)
        self._least[closer], self._there[closer] = air[closer], places[closer]
