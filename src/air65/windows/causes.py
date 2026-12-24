"""Why drones crash, as far as the simulator can tell: whether they knew where they were."""

import math
from dataclasses import dataclass

import numpy as np

from .crowd import AIR, AIR_BELIEVED, CHARGE, FASTEST_MPS, OFF, USED, RaceMoment
from .film import Film
from .tally import DUE, PASSED

LOST, A_LITTLE_OFF, TOO_CLOSE, MISSED = range(4)
CAUSES = ("Lost its place", "A few cm off", "Flew too close", "Missed a gate")
LOST_M = 0.1  # who is this far from where it takes itself to be has lost its place
LOOK_BACK_S = 0.5  # and has crashed for that reason if it was so this short a time before
SPARE_M = 0.01  # who takes itself to have this much air has not seen the crash coming
SETTLED = 2  # gates. Everybody is thrown into the air, and crashes before that say nothing
FLAT = 0.11  # the race ends a flight at 0.1, a moment later

TOUCHED_M = 0.02  # with no more air than this it was a pipe that it hit
FLOOR_M = 0.1  # and with more, but no higher than this, the floor
BLIND_S = 0.15  # without a joint. Anything shorter happens all the time
SOON_S = 0.2  # after that, a drone that gets lost did so because of it
ALIKE_M = 0.12  # how near to one pipe length off counts as that


def cause(most_off: np.ndarray, believed: np.ndarray) -> np.ndarray:
    """Which of CAUSES it was for drones that crashed: `most_off` is how far off their place they
    were at the worst in the last LOOK_BACK_S, `believed` how much air they took themselves to have
    at the end, both in metres."""
    close = np.where(believed >= SPARE_M, A_LITTLE_OFF, TOO_CLOSE)
    return np.where(most_off >= LOST_M, LOST, close)


class Causes:
    """Call add() with every moment, in order. It counts what was wrong at each crash."""

    def __init__(self, drones: int, gates: int, moment_s: float) -> None:
        self.counts = np.zeros((gates, len(CAUSES)), dtype=np.int64)  # by the gate that was next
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
        off = self._off[:, fell].max(0)
        fell, off = fell[~np.isnan(off)], off[~np.isnan(off)]
        self._count(moment, fell, cause(off, moment.state[fell, AIR_BELIEVED]))
        settled = ended & (was.race[:, PASSED] >= SETTLED) & (was.state[:, CHARGE] > FLAT)
        missed = np.nonzero(settled & ~np.isnan(was.state[:, AIR]))[0]
        self._count(was, missed, np.full(len(missed), MISSED))

    def _count(self, moment: RaceMoment, drones: np.ndarray, why: np.ndarray) -> None:
        np.add.at(self.counts, (moment.race[drones, DUE].astype(np.int64), why), 1)

    def of(self, gate: int | None) -> np.ndarray:
        """How often it was each of CAUSES, on the way to this gate or to any."""
        return self.counts.sum(0) if gate is None else self.counts[gate]


@dataclass(frozen=True)
class Crash:
    """One crash, looked at closely. Lengths are in metres."""

    number: int  # of its moment
    drone: int
    gate: int  # that was next
    why: int  # of CAUSES
    hit: str  # what it flew into
    hit_mps: float
    spare: float  # the air that it took itself to have at the end
    begins: int  # the moment that the lists below begin at. They go up to the crash
    off: np.ndarray  # how far from its place it took itself to be
    used: np.ndarray  # joints that it steered by; nan if it doesn't fly by camera
    a_pipe_off: bool  # at the end it was as far off as from one joint to the next
    moment_s: float

    @classmethod
    def look(
        cls,
        film: Film[RaceMoment],
        number: int,
        drone: int,
        pipes: np.ndarray,
        moment_s: float,
        before_s: float,
    ) -> "Crash | None":
        """At the crash of this drone at this moment, and at what led up to it. `pipes` are
        (p, 2, 3). None if nobody knows where it took itself to be."""
        flights = film[number].flights[drone]
        begins = number
        while begins > max(number - round(before_s / moment_s), film.first):
            if film[begins - 1].flights[drone] != flights:
                break
            begins -= 1
        states = np.array([film[i].state[drone] for i in range(begins, number + 1)])
        off, last = np.linalg.norm(states[:, OFF], axis=-1), states[-1]
        if np.isnan(off).any():
            return None
        most = off[-round(LOOK_BACK_S / moment_s) :].max()
        ways = pipes[:, 1] - pipes[:, 0]
        apart = np.linalg.norm(np.concatenate((ways, -ways)) - last[OFF], axis=-1)
        height = -film[number].poses[drone, 0, 2]
        above = "the floor" if height < FLOOR_M else "the wall"
        # The moment before, because a crashed drone lies still.
        speed = film[max(number - 1, begins)].poses[drone, 0, 3] % 1.0 * FASTEST_MPS
        return cls(
            number,
            drone,
            int(film[number].race[drone, DUE]),
            int(cause(most, last[AIR_BELIEVED])),
            "a pipe" if last[AIR] < TOUCHED_M else above,
            float(speed),
            float(last[AIR_BELIEVED]),
            begins,
            off,
            states[:, USED],
            bool(apart.min(initial=math.inf) < ALIKE_M),
            moment_s,
        )

    @property
    def blind(self) -> tuple[int, int] | None:
        """From where to where in the lists it had no joint to steer by, at the longest."""
        edges = np.diff(np.concatenate(([0], self.used == 0, [0])).astype(np.int64))
        begins, ends = np.nonzero(edges > 0)[0], np.nonzero(edges < 0)[0]
        if not len(begins) or (ends - begins).max() * self.moment_s < BLIND_S:
            return None
        longest = int((ends - begins).argmax())
        return int(begins[longest]), int(ends[longest])

    @property
    def story(self) -> str:
        """What happened, in a sentence or two."""
        end = f"It hit {self.hit}."
        off_cm = f"{100 * self.off[-1]:.0f} cm"
        if self.why == TOO_CLOSE:
            return f"It knew where it was to {off_cm}, and flew too close. {end}"
        if self.why == A_LITTLE_OFF:
            spare = f" and thought it had {100 * self.spare:.0f} cm to spare"
            return f"It was {off_cm} off its place{spare if self.hit == 'a pipe' else ''}. {end}"
        lost = int((self.off >= LOST_M).argmax())
        blind, words = self.blind, "It lost its place."
        if blind and blind[0] <= lost <= blind[1] + round(SOON_S / self.moment_s):
            blind_s = (blind[1] - blind[0]) * self.moment_s
            words = f"It saw no joint for {blind_s:.1f} s and lost its place."
        if self.a_pipe_off:
            words += " Then it was one pipe length off, as if it took the joints for others."
        return f"{words} {end}"
