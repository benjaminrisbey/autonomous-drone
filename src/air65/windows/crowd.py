"""Many drones on one track, for live.py to draw: on gates, flown by a policy at any stage of its
training, or on circuits of pipes, flown by a finished pilot."""

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, fields
from typing import override

import numpy as np
import torch
from torch import Tensor

from air65.navigation.joint_sight import JointSight
from air65.physics.fast import FastSim
from air65.physics.params import AIR65
from air65.pilots.circuit_link import PLACE_WANDERS_M, CircuitLink
from air65.pilots.policy import Policy
from air65.pilots.real import REAL, GateLink, LearnedPilot, assorted, fleet
from air65.tracks.circuit import Circuits
from air65.tracks.circuit_race import CircuitRace, Starts
from air65.tracks.course import FAR_BELOW_M, Room, Tracks
from air65.tracks.race import PRACTICE_FLOOR_STARTS, PRACTICE_PATIENCE_S, Race
from air65.training.history import Copy
from air65.trials.pipe_pilots import PipePilot
from air65.vision.detector import SURE

DOWN_S = 1.0  # how long a crashed drone lies there before it starts again

MOMENT = 2  # radio frames from one Moment to the next: 20 ms
# The columns of RaceMoment.state.
OFF, AIR, AIR_BELIEVED, USED, AGE, SEEN, CHARGE = slice(0, 3), 3, 4, 5, 6, slice(7, 9), 9
BITS = 24  # whole numbers with this many are exact in a float
FASTEST_MPS = 32.0  # that fits in Moment.poses


@dataclass(frozen=True)
class Moment:
    """Where everyone is, on the CPU and ready to be drawn.

    The poses are (n, 3, 4): position and flight, attitude, velocity and time since a crash. The
    flight's whole part says which of the drone's flights it is, so that no line is drawn from a
    crash to the next start. Its fraction is the speed, as a share of FASTEST_MPS.
    """

    poses: np.ndarray

    @property
    def flights(self) -> np.ndarray:
        return np.floor(self.poses[:, 0, 3])

    @property
    def down(self) -> np.ndarray:
        """Who has crashed and lies there."""
        return self.poses[:, 2, 3] > 0

    def towards(self, later: "Moment", share: float) -> np.ndarray:
        """The poses this share of the way to a later moment."""
        poses = self.poses.copy()
        same = self.flights == later.flights
        for row, numbers in ((0, 3), (1, 4)):  # position, attitude
            here, there = poses[same, row, :numbers], later.poses[same, row, :numbers]
            poses[same, row, :numbers] = here + share * (there - here)
        return poses


@dataclass(frozen=True)
class RaceMoment(Moment):
    """A moment that also says how the race stands, for tally.py.

    The race is (n, 3): the gate each drone is due at, how many it has passed since its start, and
    how many seconds after its start it passed the last one.

    The state is (n, 10), nan where something is not known: how far from its place a drone takes
    itself to be (north, east, down), how much air there is between it and the nearest pipe, and
    how much it takes to be there, all in metres. Then, of one that flies by camera, what it made of
    its last picture: how many joints it steered by, how old that picture is, in seconds, and which
    joints it recognised, for recognised(). The last is how full its battery is.
    """

    race: np.ndarray
    state: np.ndarray

    def recognised(self, drone: int) -> np.ndarray | None:
        """The numbers of the joints that it recognised in its last picture. None if it doesn't fly
        by camera."""
        words = self.state[drone, SEEN]
        if np.isnan(words).any():
            return None
        bits = words.astype(np.int64)[:, None] >> np.arange(BITS) & 1
        return np.nonzero(bits.ravel())[0]

    def news(self, was: "RaceMoment") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Three masks of what has happened since the moment before, which was `was`: who is on a
        new flight, who has crashed, and whose flight ended without a crash."""
        new = self.flights != was.flights
        return new, self.down & (~was.down | new), new & ~was.down


class Flock[R: (Race, CircuitRace)](ABC):
    """All drones share one track, but never touch each other. Subclasses say what stands on it."""

    room: Room

    def __init__(self, race: R, pilot: LearnedPilot[R]) -> None:
        self.race, self.pilot, self.track = race, pilot, 0
        sim, drones = race.sim, race.sim.n
        self.flight = torch.zeros(drones, device=sim.device)
        self.down_s = torch.zeros(drones, device=sim.device)
        self.begin()

    def __len__(self) -> int:
        return self.race.sim.n

    @property
    def stick_dt(self) -> float:
        return self.race.sim.stick_dt

    def go_to(self, track: int) -> None:
        """Everyone starts again on this track."""
        self.track = track
        self._put_up(track)
        self.begin()

    @abstractmethod
    def _put_up(self, track: int) -> None:
        """Stands this track up, in place of the one that was there."""

    def begin(self) -> None:
        self._restart(torch.ones_like(self.down_s, dtype=torch.bool))

    def _restart(self, mask: Tensor) -> None:
        self.race.restart(mask)
        self.pilot.forget(mask)
        self.flight = self.flight + mask
        self.down_s = self.down_s.masked_fill(mask, 0.0)

    def _now(self) -> Tensor:
        """What a Moment is made of, in one row for each drone."""
        race, sim = self.race, self.race.sim
        speed = (sim.velocity.norm(dim=-1) / FASTEST_MPS).clamp(max=0.99)
        flight = self.flight % 1024 + speed
        parts = (sim.position, flight[:, None], sim.attitude, sim.velocity, self.down_s[:, None])
        counts = torch.stack((race.next_gate, race.gates_passed, race.last_pass), -1)
        return torch.cat((*parts, counts, self._state(), sim.charge[:, None]), -1)

    def _state(self) -> Tensor:
        """All columns of RaceMoment.state but the last."""
        return self.race.sim.position.new_full((len(self), CHARGE), math.nan)

    @torch.no_grad()
    def fly(self, moments: int) -> list[RaceMoment]:
        """Flies on, and returns every moment on the way. Crashed drones lie still for a while,
        then start again."""
        rows = []
        for _ in range(moments):
            for _ in range(MOMENT):
                self._step()
            rows.append(self._now())
        # All at once, because every trip from the GPU takes a while.
        return [
            RaceMoment(row[:, :12].reshape(-1, 3, 4), row[:, 12:15], row[:, 15:])
            for row in torch.stack(rows).cpu().numpy()
        ]

    def _step(self) -> None:
        out = self.race.step(self.pilot.sticks())
        self.down_s = self.down_s + self.stick_dt * out.crashed
        self._restart(out.gave_up | (self.down_s > DOWN_S))


class Crowd(Flock[Race]):
    """Drones among gates. They know nothing until they are told which policy to fly like."""

    def __init__(self, drones: int, tracks: Tracks, seed: int = 0) -> None:
        self.tracks, self.room = tracks, tracks.room
        sim = FastSim(assorted(AIR65, drones, seed), drones)
        one = tracks.pick(torch.zeros(1, dtype=torch.long, device=sim.device))
        race = Race(
            sim,
            one,
            patience_s=PRACTICE_PATIENCE_S,
            floor_starts=PRACTICE_FLOOR_STARTS,
            seed=seed,
        )
        self.policy = Policy()
        super().__init__(race, LearnedPilot(race, self.policy, REAL, seed, link=GateLink))

    def fly_like(self, copy: Copy) -> None:
        """Lets this stage of the training take over, in full flight."""
        copy.load_into(self.policy)

    @override
    def _put_up(self, track: int) -> None:
        new = self.tracks.pick(torch.tensor([track], device=self.race.sim.device))
        # In place, because the race's compiled steps hold on to these tensors.
        for name in ("middles", "headings", "count"):
            getattr(self.race.tracks, name).copy_(getattr(new, name))

    def gates(self) -> list[tuple[list[float], float]]:
        """The middle and heading of each gate on this track."""
        used = int(self.tracks.count[self.track])
        middles, headings = self.tracks.middles, self.tracks.headings
        return list(
            zip(
                middles[self.track, :used].tolist(),
                headings[self.track, :used].tolist(),
                strict=True,
            )
        )


class PipeCrowd(Flock[CircuitRace]):
    """Drones on circuits of pipes."""

    def __init__(self, drones: int, circuits: Circuits, pilot: PipePilot, seed: int = 0) -> None:
        sim = FastSim(fleet(pilot.drone, drones, pilot.conditions, seed), drones)
        self.circuits, self.room = circuits.to(sim.device), circuits.room()
        starts = Starts(standing=PRACTICE_FLOOR_STARTS)
        race = CircuitRace(sim, self.circuits, starts=starts, seed=seed)
        self._show(race, 0)
        flies = LearnedPilot(race, pilot.policy, pilot.conditions, seed, link=pilot.link)
        # Of each drone's last picture: how many frames old it is, how many joints it steered by,
        # and which it recognised.
        self.age, self.used = torch.zeros(2, drones, device=sim.device)
        self.seen = torch.zeros(drones, 2, device=sim.device)
        super().__init__(race, flies)

    def _show(self, race: CircuitRace, track: int) -> None:
        # In place, because the race's compiled steps hold on to these tensors, and a pilot that
        # flies by camera sees them.
        for field in fields(Circuits):
            everyone = getattr(race.mine, field.name)
            everyone.copy_(getattr(self.circuits, field.name)[track].expand_as(everyone))

    @override
    def _put_up(self, track: int) -> None:
        self._show(self.race, track)

    def pipes(self) -> np.ndarray:
        """Both ends of each pipe on this track: (pipes, 2, 3)."""
        pipes = self.circuits.pipes[self.track]
        return pipes[pipes[:, 0, 2] < FAR_BELOW_M / 2].cpu().numpy()

    def joints(self) -> np.ndarray:
        joints = self.circuits.joints[self.track]
        return joints[joints[:, 2] < FAR_BELOW_M / 2].cpu().numpy()

    def gates(self) -> list[list[float]]:
        """The middle of each gate, in the order they are flown. Some come up more than once."""
        used = int(self.circuits.gates[self.track])
        return self.circuits.middle[self.track, :used].tolist()

    @override
    def _state(self) -> Tensor:
        off, position, link = self._off(), self.race.sim.position, self.pilot.link
        # By camera they aren't told exactly where the pipes stand, but find out on the way.
        pipes = link.standing() if isinstance(link, JointSight) else None
        air = self.race.air(position), self.race.air(position + off, pipes)
        return torch.cat((off, torch.stack(air, -1), self._pictures()), -1)

    def _off(self) -> Tensor:
        """How far from its place each drone takes itself to be, or is told that it is."""
        link = self.pilot.link
        if isinstance(link, JointSight):
            off = link.filter.position - link.truth[0]
        elif isinstance(link, CircuitLink):
            off = link.off + PLACE_WANDERS_M * link.wander[:, :3]
        else:
            return torch.full_like(self.race.sim.position, math.nan)
        # Who was put back a moment ago has not looked yet.
        return torch.where((self.race.time > 0)[:, None], off, 0.0)

    @override
    def _restart(self, mask: Tensor) -> None:
        super()._restart(mask)
        # Nothing has been seen on this flight yet.
        self.age, self.used = self.age.masked_fill(mask, 0.0), self.used.masked_fill(mask, 0.0)
        self.seen = self.seen.masked_fill(mask[:, None], 0.0)

    @override
    def _step(self) -> None:
        super()._step()
        self.age = self.age + 1
        link = self.pilot.link
        if not isinstance(link, JointSight) or link.found is None:
            return
        found, taken = link.found
        taken = taken & (self.race.time > 0)  # who has just started again saw it before that
        # The stand-in for the detector answers in the order of the joints, and then makes some up.
        joints = link.joints.shape[1]
        recognised = found.sure[:, :joints] > SURE
        bits = 2.0 ** torch.arange(joints, device=recognised.device).remainder(BITS)
        words = torch.nn.functional.pad(recognised * bits, (0, 2 * BITS - joints))
        self.seen = torch.where(taken[:, None], words.unflatten(1, (2, BITS)).sum(-1), self.seen)
        self.used = torch.where(taken, link.filter.used, self.used)  # for the others it says 0
        # The picture was taken that long before the pilot saw it, and a frame has passed since.
        self.age = torch.where(taken, link.link.video_delay + 2.0, self.age)

    def _pictures(self) -> Tensor:
        """The columns USED, AGE and SEEN of RaceMoment.state."""
        if not isinstance(self.pilot.link, JointSight):
            return self.age.new_full((len(self), 4), math.nan)
        return torch.cat((torch.stack((self.used, self.age * self.stick_dt), -1), self.seen), -1)
