"""The tracks that can be watched in the window of live.py, and the drones that fly on them."""

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from air65.tracks.circuit import load, together
from air65.tracks.course import Room, random_tracks
from air65.tracks.layouts import about
from air65.tracks.random_circuits import random_built
from air65.training.history import Copy
from air65.trials.evaluate import UNSEEN  # training never uses these seeds
from air65.trials.pipe_pilots import (
    ANY_PIPE_PILOT,
    NEWEST,
    NEWEST_STARTER,
    PIPE_PILOT,
    PipePilot,
)

from .aboard import Painter, Picture
from .crowd import MOMENT, Crowd, PipeCrowd, RaceMoment
from .glow import gate_lines, pipe_lines

# What can be flown on, by the keys 1 to 7. Of the random pipes and the gates there are many.
CHOICES = {
    "track1": "Track 1",
    "track2": "Track 2",
    "random": "Random",
    "gates": "Gates",
    "orbit": "Orbit",
    "box": "Box",
    "clover": "Clover",
}
REAL_TRACKS = ("track1", "track2")
STARTERS = ("orbit", "box", "clover")  # a real drone's first laps, but not with a racing pilot
MADE_UP, GATE_TRACKS = 20, 50
BATCH = 5  # moments flown at a time
# Drones, if nobody says how many. By camera among pipes, more of them don't fly in real time.
ON_PIPES, ON_GATES = 1000, 4000
NO_PIPES = np.zeros((0, 2, 3))


@dataclass(frozen=True)
class Place:
    """A track, and how everybody is already flying on it."""

    choice: str  # of CHOICES
    number: int  # which of those
    drones: int
    moment_s: float  # from one moment to the next
    room: Room
    gates: int
    pipes: np.ndarray  # both ends of each: (pipes, 2, 3)
    moments: list[RaceMoment]
    lines: np.ndarray  # what stands there, for Lines
    spots: np.ndarray  # (k, 3), all of which should be in the picture
    labels: dict[tuple[float, float, float], list[int]]  # which gates, by where to write it
    pilot: str  # its name
    practised: bool  # whether that pilot has practised here

    @property
    def learns(self) -> bool:
        """Whether those who fly here are at some stage of a training."""
        return self.choice == "gates"

    @property
    def title(self) -> str:
        if self.choice in (*REAL_TRACKS, *STARTERS):
            return CHOICES[self.choice]
        return f"{'Gates' if self.learns else 'Random track'} {self.number + 1}"

    @property
    def about(self) -> dict[str, Any]:
        named = self.choice in (*REAL_TRACKS, *STARTERS)
        return about(self.choice) if named else {"title": "Made-up pipes", "records": {}}


@dataclass(frozen=True)
class PipeFliers:
    """Drones that share a pilot and a list of tracks."""

    crowd: PipeCrowd
    pilot: str  # its name
    practised: bool  # whether it has practised on those tracks


class Grounds:
    """Every track there is, and the one that is flown on now. What flies on them is only made once
    somebody wants to see it."""

    def __init__(
        self,
        drones: int | None,
        seed: int,
        newest: Path = NEWEST,
        starter: Path = NEWEST_STARTER,
    ) -> None:
        self.on_pipes, self.on_gates = drones or ON_PIPES, drones or ON_GATES
        self.seed, self.newest, self.starter = seed, newest, starter
        self.gates: Crowd | None = None
        self.crowds: dict[tuple[str, ...], PipeFliers] = {}  # by the tracks that they fly on
        self.flock: Crowd | PipeCrowd | None = None  # that flies now
        self.painter = Painter()

    def go(self, choice: str, number: int, copy: Copy) -> Place:
        """Takes a while the first time. `copy` is the policy to fly among gates like."""
        return self._gates(number, copy) if choice == "gates" else self._pipes(choice, number)

    def fly(self) -> list[RaceMoment]:
        """The next BATCH of moments."""
        return self._here().fly(BATCH)

    def fly_like(self, copy: Copy) -> None:
        """Among gates, lets this stage of the training take over."""
        if self.gates:
            self.gates.fly_like(copy)

    def look(self, drone: int, flying: np.ndarray) -> tuple[Picture, float]:
        """What this drone's camera sees from where it flies like this, as in Film.flying(), and how
        long it took to draw, s."""
        began = time.perf_counter()
        return self.painter.draw(self._here(), drone, flying), time.perf_counter() - began

    def _here(self) -> Crowd | PipeCrowd:
        if not self.flock:
            raise RuntimeError("go to a track first")
        return self.flock

    def _gates(self, number: int, copy: Copy) -> Place:
        if not self.gates:
            tracks = random_tracks(Room(), GATE_TRACKS, self.seed, "cuda", oval_share=0.0)
            self.gates = Crowd(self.on_gates, tracks, self.seed)
        crowd = self.flock = self.gates
        crowd.fly_like(copy)
        crowd.go_to(number)
        gates, room = crowd.gates(), crowd.room
        above = room.gate_board_m / 2 + 0.22
        return Place(
            "gates",
            number,
            len(crowd),
            MOMENT * crowd.stick_dt,
            room,
            len(gates),
            NO_PIPES,
            crowd.fly(BATCH),
            gate_lines(gates, room.gate_opening_m, room.gate_board_m),
            np.array([middle for middle, _ in gates]),
            {(n, e, d - above): [i] for i, ((n, e, d), _) in enumerate(gates)},
            "",
            practised=True,
        )

    def _pipes(self, choice: str, number: int) -> Place:
        together_with = next((some for some in (REAL_TRACKS, STARTERS) if choice in some), ())
        if together_with not in self.crowds:
            self.crowds[together_with] = self.fliers(together_with)
        fliers = self.crowds[together_with]
        crowd = self.flock = fliers.crowd
        crowd.go_to(together_with.index(choice) if together_with else number)
        labels: dict[tuple[float, float, float], list[int]] = {}
        gates = crowd.gates()
        for i, middle in enumerate(gates):  # some are flown through twice
            north, east, down = (round(v, 3) for v in middle)
            labels.setdefault((north, east, down), []).append(i)
        pipes, joints = crowd.pipes(), crowd.joints()
        return Place(
            choice,
            number,
            len(crowd),
            MOMENT * crowd.stick_dt,
            crowd.room,
            len(gates),
            pipes,
            crowd.fly(BATCH),
            pipe_lines(pipes, joints),
            joints,
            labels,
            fliers.pilot,
            fliers.practised,
        )

    def fliers(self, tracks: tuple[str, ...]) -> PipeFliers:
        """Those who fly on these tracks, or on made-up ones if there are none."""
        practised = True
        if tracks:
            circuits = load(list(tracks))
            folder, else_flies = (
                (self.newest, PIPE_PILOT)
                if tracks == REAL_TRACKS
                else (self.starter, ANY_PIPE_PILOT)
            )
            try:
                pilot = PipePilot.newest(tracks, folder)
            except (OSError, ValueError) as error:
                pilot, practised = PipePilot.saved(else_flies), tracks == REAL_TRACKS
                print(f"No newer pilot than {pilot.name}: {error}", file=sys.stderr)
        else:
            circuits = together(random_built(MADE_UP, UNSEEN + self.seed))
            pilot, practised = PipePilot.saved(ANY_PIPE_PILOT), False
        return PipeFliers(
            PipeCrowd(self.on_pipes, circuits, pilot, self.seed), pilot.name, practised
        )
