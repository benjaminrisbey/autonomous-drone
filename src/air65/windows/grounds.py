"""The tracks that can be watched in the window of live.py, and the drones that fly on them."""

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from air65.tracks.circuit import about, load, together
from air65.tracks.course import Room, random_tracks
from air65.tracks.random_circuits import random_built
from air65.training.history import Copy
from air65.trials.evaluate import UNSEEN  # training never uses these seeds
from air65.trials.pipe_pilots import ANY_PIPE_PILOT, NEWEST, PIPE_PILOT, PipePilot

from .crowd import Crowd, PipeCrowd, RaceMoment
from .glow import gate_lines, pipe_lines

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
    flock: Crowd | PipeCrowd
    moments: list[RaceMoment]
    lines: np.ndarray  # what stands there, for Lines
    spots: np.ndarray  # (k, 3), all of which should be in the picture
    labels: dict[tuple[float, float, float], list[int]]  # which gates, by where to write it
    pilot: str  # its name

    @property
    def title(self) -> str:
        if self.choice in REAL_TRACKS:
            return CHOICES[self.choice]
        return f"{'Gates' if self.choice == 'gates' else 'Random track'} {self.number + 1}"

    @property
    def about(self) -> dict[str, Any]:
        real = self.choice in REAL_TRACKS
        return about(self.choice) if real else {"title": "Made-up pipes", "records": {}}


class Grounds:
    """Every track there is. What flies on them is only made once somebody wants to see it."""

    def __init__(self, drones: int, seed: int, newest: Path = NEWEST) -> None:
        self.drones, self.seed, self.newest = drones, seed, newest
        self.gates: Crowd | None = None
        self.real: tuple[PipeCrowd, str] | None = None  # and the name of the pilot
        self.made_up: tuple[PipeCrowd, str] | None = None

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
        if choice in REAL_TRACKS:
            self.real = self.real or self._on_real_tracks()
            crowd, pilot = self.real
            crowd.go_to(REAL_TRACKS.index(choice))
        else:
            self.made_up = self.made_up or self._on_made_up_tracks()
            crowd, pilot = self.made_up
            crowd.go_to(number)
        labels: dict[tuple[float, float, float], list[int]] = {}
        for i, middle in enumerate(crowd.gates()):  # some are flown through twice
            north, east, down = (round(v, 3) for v in middle)
            labels.setdefault((north, east, down), []).append(i)
        pipes, joints = crowd.pipes(), crowd.joints()
        return Place(
            choice,
            number,
            crowd,
            crowd.fly(BATCH),
            pipe_lines(pipes, joints),
            joints,
            labels,
            pilot,
        )

    def _on_real_tracks(self) -> tuple[PipeCrowd, str]:
        try:
            pilot = PipePilot.newest(REAL_TRACKS, self.newest)
        except (OSError, ValueError) as error:
            pilot = PipePilot.saved(PIPE_PILOT)
            print(f"No newer pilot than {pilot.name}: {error}", file=sys.stderr)
        return PipeCrowd(self.drones, load(list(REAL_TRACKS)), pilot, self.seed), pilot.name

    def _on_made_up_tracks(self) -> tuple[PipeCrowd, str]:
        pilot = PipePilot.saved(ANY_PIPE_PILOT)
        circuits = together(random_built(MADE_UP, UNSEEN + self.seed))
        return PipeCrowd(self.drones, circuits, pilot, self.seed), pilot.name
