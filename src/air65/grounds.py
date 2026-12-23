"""The tracks that can be watched in the window of live.py, and the drones that fly on them."""

from dataclasses import dataclass

import numpy as np

from .circuit import about, built, together
from .course import Room, random_tracks
from .crowd import ANY_PIPE_PILOT, PIPE_PILOT, Crowd, Flock, Moment, PipeCrowd
from .evaluate import UNSEEN  # training never uses these seeds
from .glow import gate_lines, pipe_lines
from .history import Copy
from .random_circuits import random_built

# What can be flown on, by the keys 1 to 4. Of the last two there are many.
CHOICES = {"track1": "Track 1", "track2": "Track 2", "random": "Random pipes", "gates": "Gates"}
REAL_TRACKS = ("track1", "track2")
MADE_UP, GATE_TRACKS = 20, 50
BATCH = 5  # moments flown at a time


@dataclass(frozen=True)
class Place:
    """A track, and everybody already flying on it."""

    choice: str  # of CHOICES
    number: int  # which of those
    flock: Flock
    moments: list[Moment]
    lines: np.ndarray  # what stands there, for Lines
    spots: np.ndarray  # (k, 3), all of which should be in the picture
    labels: dict[tuple[float, float, float], list[int]]  # which gates, by where to write it
    pilot: str  # the file it was loaded from

    @property
    def title(self) -> str:
        if self.choice in REAL_TRACKS:
            return CHOICES[self.choice]
        return f"{'Gates' if self.choice == 'gates' else 'Random track'} {self.number + 1}"

    @property
    def about(self) -> dict:
        real = self.choice in REAL_TRACKS
        return about(self.choice) if real else {"title": "Made-up pipes", "records": {}}


class Grounds:
    """Every track there is. What flies on them is only made once somebody wants to see it."""

    def __init__(self, drones: int, seed: int):
        self.drones, self.seed = drones, seed
        self.gates: Crowd | None = None
        self.pipes: PipeCrowd | None = None

    def go(self, choice: str, number: int, copy: Copy) -> Place:
        """Takes a while the first time. `copy` is the policy to fly among gates like."""
        return self._gates(number, copy) if choice == "gates" else self._pipes(choice, number)

    def _gates(self, number: int, copy: Copy) -> Place:
        if not self.gates:
            tracks = random_tracks(Room(), GATE_TRACKS, self.seed, "cuda", oval_share=0.0)
            self.gates = Crowd(self.drones, tracks, self.seed)
        crowd = self.gates
        crowd.fly_like(copy)
        crowd.go_to(number)
        gates, room = crowd.gates(), crowd.room
        above = room.gate_board_m / 2 + 0.22
        return Place(
            "gates",
            number,
            crowd,
            crowd.fly(BATCH),
            gate_lines(gates, room.gate_opening_m, room.gate_board_m),
            np.array([middle for middle, _ in gates]),
            {(n, e, d - above): [i] for i, ((n, e, d), _) in enumerate(gates)},
            "",
        )

    def _pipes(self, choice: str, number: int) -> Place:
        if not self.pipes:
            circuits = together(
                built(list(REAL_TRACKS)) + random_built(MADE_UP, UNSEEN + self.seed)
            )
            pilots = [PIPE_PILOT] * len(REAL_TRACKS) + [ANY_PIPE_PILOT] * MADE_UP
            self.pipes = PipeCrowd(self.drones, circuits, pilots, self.seed)
        crowd = self.pipes
        real = choice in REAL_TRACKS
        crowd.go_to(REAL_TRACKS.index(choice) if real else len(REAL_TRACKS) + number)
        labels: dict[tuple[float, float, float], list[int]] = {}
        for i, middle in enumerate(crowd.gates()):  # some are flown through twice
            labels.setdefault(tuple(round(v, 3) for v in middle), []).append(i)
        pipes, joints = crowd.pipes(), crowd.joints()
        return Place(
            choice,
            number,
            crowd,
            crowd.fly(BATCH),
            pipe_lines(pipes, joints),
            joints,
            labels,
            (PIPE_PILOT if real else ANY_PIPE_PILOT).name,
        )
