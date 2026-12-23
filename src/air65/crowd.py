"""Many drones on one track, for live.py to draw: on gates, flown by a policy at any stage of its
training, or on circuits of pipes, flown by the finished pipe pilot."""

from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .circuit import Circuits
from .circuit_race import CIRCUIT_LOOK, CircuitLink, CircuitRace, Starts
from .course import FAR_BELOW_M, Room, Tracks
from .fast import FastSim
from .history import Copy
from .params import AIR65
from .paths import SAVED
from .policy import Policy
from .race import PRACTICE_FLOOR_STARTS, PRACTICE_PATIENCE_S, Race
from .real import REAL, LearnedPilot, assorted

DOWN_S = 1.0  # how long a crashed drone lies there before it starts again
PIPE_PILOT = SAVED / "pipes.pt"  # practised on the two real tracks
ANY_PIPE_PILOT = SAVED / "any-pipes.pt"  # and this one on made-up tracks as well

MOMENT = 2  # radio frames from one Moment to the next: 20 ms
FASTEST_MPS = 32.0  # that fits in Moment.poses


@dataclass(frozen=True)
class Moment:
    """Where everyone is, on the CPU and ready to be drawn.

    The poses are (n, 3, 4): position and flight, attitude, velocity and time since a crash. The
    flight's whole part says which of the drone's flights it is, so that no line is drawn from a
    crash to the next start. Its fraction is the speed, as a share of FASTEST_MPS.

    The race is (n, 3), for tally.py: the gate each drone is due at, how many it has passed since
    its start, and how many seconds after its start it passed the last one.
    """

    poses: np.ndarray
    race: np.ndarray | None = None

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


class Flock:
    """All drones share one track, but never touch each other. Subclasses say what stands on it."""

    room: Room

    def __init__(self, race: Race | CircuitRace, pilot: LearnedPilot):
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

    def _put_up(self, track: int) -> None:
        raise NotImplementedError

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
        return torch.cat((*parts, counts), -1)

    @torch.no_grad()
    def fly(self, moments: int) -> list[Moment]:
        """Flies on, and returns every moment on the way. Crashed drones lie still for a while,
        then start again."""
        rows = []
        for _ in range(moments):
            for _ in range(MOMENT):
                self._step()
            rows.append(self._now())
        # All at once, because every trip from the GPU takes a while.
        return [
            Moment(row[:, :12].reshape(-1, 3, 4), row[:, 12:])
            for row in torch.stack(rows).cpu().numpy()
        ]

    def _step(self) -> None:
        out = self.race.step(self.pilot.sticks())
        self.down_s = self.down_s + self.stick_dt * out.crashed
        self._restart(out.gave_up | (self.down_s > DOWN_S))


class Crowd(Flock):
    """Drones among gates. They know nothing until they are told which policy to fly like."""

    def __init__(self, drones: int, tracks: Tracks, seed: int = 0):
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
        super().__init__(race, LearnedPilot(race, self.policy, REAL, seed))

    def fly_like(self, copy: Copy) -> None:
        """Lets this stage of the training take over, in full flight."""
        copy.load_into(self.policy)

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


class PipeCrowd(Flock):
    """Drones on circuits of pipes. `pilots` has the saved policy for each circuit."""

    def __init__(self, drones: int, circuits: Circuits, pilots: list[Path], seed: int = 0):
        sim = FastSim(assorted(AIR65, drones, seed), drones)
        self.circuits, self.room = circuits.to(sim.device), circuits.room()
        starts = Starts(standing=PRACTICE_FLOOR_STARTS)
        race = CircuitRace(sim, self.circuits, starts=starts, seed=seed)
        policies = [Policy.load(path, CIRCUIT_LOOK) for path in pilots]
        if len({bool(policy.looks_ahead) for policy in policies}) > 1:
            raise ValueError("either all of the pilots have to look ahead, or none")
        self.acts = [policy.act.state_dict() for policy in policies]
        self.policy = Policy.load(pilots[0], CIRCUIT_LOOK)
        self._show(race, 0)
        super().__init__(race, LearnedPilot(race, self.policy, REAL, seed, CircuitLink))

    def _show(self, race: CircuitRace, track: int) -> None:
        # In place, because the race's compiled steps hold on to these tensors.
        for field in fields(Circuits):
            everyone = getattr(race.mine, field.name)
            everyone.copy_(getattr(self.circuits, field.name)[track].expand_as(everyone))

    def _put_up(self, track: int) -> None:
        self._show(self.race, track)
        self.policy.act.load_state_dict(self.acts[track])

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
