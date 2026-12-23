"""Many drones on one track, flown by a policy at any stage of its training, for live.py to draw."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from .course import Tracks
from .fast import FastSim
from .history import Copy
from .params import AIR65
from .policy import Policy
from .race import Race
from .real import REAL, LearnedPilot, assorted

DOWN_S = 1.0  # how long a crashed drone lies there before it starts again
PATIENCE_S = 4.0  # without a gate, as in training
FLOOR_STARTS = 0.5
RECENT_S = 4.0  # what the crowd's numbers are an average over

MOMENT = 2  # radio frames from one Moment to the next: 20 ms
FASTEST_MPS = 32.0  # that fits in Moment.poses


@dataclass(frozen=True)
class Moment:
    """Where everyone is, on the CPU and ready to be drawn.

    The poses are (n, 3, 4): position and flight, attitude, velocity and time since a crash. The
    flight's whole part says which of the drone's flights it is, so that no line is drawn from a
    crash to the next start. Its fraction is the speed, as a share of FASTEST_MPS.
    """

    poses: np.ndarray
    gates_per_s: float  # by each drone, lately
    crashes_per_s: float

    def towards(self, later: "Moment", share: float) -> np.ndarray:
        """The poses this share of the way to a later moment."""
        poses = self.poses.copy()
        same = np.floor(poses[:, 0, 3]) == np.floor(later.poses[:, 0, 3])
        for row, numbers in ((0, 3), (1, 4)):  # position, attitude
            here, there = poses[same, row, :numbers], later.poses[same, row, :numbers]
            poses[same, row, :numbers] = here + share * (there - here)
        return poses


class Crowd:
    """All drones share one track, but never touch each other."""

    def __init__(self, drones: int, tracks: Tracks, seed: int = 0):
        self.tracks, self.track = tracks, 0
        sim = FastSim(assorted(AIR65, drones, seed), drones)
        one = tracks.pick(torch.zeros(1, dtype=torch.long, device=sim.device))
        self.race = Race(sim, one, patience_s=PATIENCE_S, floor_starts=FLOOR_STARTS, seed=seed)
        self.policy = Policy()
        self.pilot = LearnedPilot(self.race, self.policy, REAL, seed)
        self.flight = torch.zeros(drones, device=sim.device)
        self.down_s = torch.zeros(drones, device=sim.device)
        self.lately = torch.zeros(round(RECENT_S / sim.stick_dt), 2, device=sim.device)
        self.frame = 0  # since the last begin()
        self.begin()

    def __len__(self) -> int:
        return self.race.sim.n

    @property
    def stick_dt(self) -> float:
        return self.race.sim.stick_dt

    def fly_like(self, copy: Copy) -> None:
        """Lets this stage of the training take over, in full flight."""
        copy.load_into(self.policy)
        self.lately.zero_()
        self.frame = 0

    def change_track(self, step: int = 1) -> None:
        self.track = (self.track + step) % len(self.tracks)
        new = self.tracks.pick(torch.tensor([self.track], device=self.race.sim.device))
        # In place, because the race's compiled steps hold on to these tensors.
        for name in ("middles", "headings", "count"):
            getattr(self.race.tracks, name).copy_(getattr(new, name))
        self.begin()

    def begin(self) -> None:
        self._restart(torch.ones_like(self.down_s, dtype=torch.bool))
        self.lately.zero_()
        self.frame = 0

    def _restart(self, mask: Tensor) -> None:
        self.race.restart(mask)
        self.pilot.forget(mask)
        self.flight = self.flight + mask
        self.down_s = self.down_s.masked_fill(mask, 0.0)

    def _now(self) -> Tensor:
        """What a Moment is made of, in one row."""
        sim = self.race.sim
        speed = (sim.velocity.norm(dim=-1) / FASTEST_MPS).clamp(max=0.99)
        flight = self.flight % 1024 + speed
        parts = (sim.position, flight[:, None], sim.attitude, sim.velocity, self.down_s[:, None])
        time_s = min(self.frame, len(self.lately)) * self.stick_dt
        return torch.cat((torch.cat(parts, -1).flatten(), self.lately.sum(0) / (sim.n * time_s)))

    @torch.no_grad()
    def fly(self, moments: int) -> list[Moment]:
        """Flies on, and returns every moment on the way. Crashed drones lie still for a while,
        then start again."""
        rows, n = [], len(self)
        for _ in range(moments):
            for _ in range(MOMENT):
                self._step()
            rows.append(self._now())
        # All at once, because every trip from the GPU takes a while.
        return [
            Moment(row[:-2].reshape(n, 3, 4), float(row[-2]), float(row[-1]))
            for row in torch.stack(rows).cpu().numpy()
        ]

    def _step(self) -> None:
        out = self.race.step(self.pilot.sticks())
        new = out.crashed & (self.down_s == 0.0)
        self.lately[self.frame % len(self.lately)] = torch.stack((out.passed.sum(), new.sum()))
        self.down_s = self.down_s + self.stick_dt * out.crashed
        self.frame += 1
        self._restart(out.gave_up | (self.down_s > DOWN_S))
