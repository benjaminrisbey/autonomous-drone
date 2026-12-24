"""The rules: gates passed in order, laps timed, crashes, and starting again on another track.

Every drone has its track to itself. They may fly in the same place but never touch each other.
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from air65.physics import quat
from air65.physics.fast import FastSim
from air65.physics.sim import Sim

from .course import MAX_GATES, Tracks, meet_gates

PATIENCE_S = 8.0  # without a gate, before a drone gives up
# While a policy learns, or is watched learning, less time is wasted on lost drones. And as a good
# one hardly ever crashes, it would hardly ever practise taking off: half of the flights start that
# way.
PRACTICE_PATIENCE_S, PRACTICE_FLOOR_STARTS = 4.0, 0.5


@dataclass(frozen=True)
class Outcome:
    """What the last radio frame did to each drone, as booleans (n,)."""

    passed: Tensor  # went through the gate it was due at
    crashed: Tensor  # hit a gate, the floor, a wall or the ceiling
    gave_up: Tensor  # no gate for patience_s, or the battery is nearly empty

    @property
    def done(self) -> Tensor:
        return self.crashed | self.gave_up


class Race:
    """Call step(sticks) once per radio frame instead of sim.step, then restart(outcome.done).

    `tracks` are the tracks to choose from. `mine` has the one each drone is on now.
    """

    def __init__(
        self,
        sim: Sim,
        tracks: Tracks,
        radius_m: float = 0.05,  # 65 mm between opposite motors, and 31 mm propellers
        patience_s: float = PATIENCE_S,
        floor_starts: float = 0.2,  # share of restarts from the floor; the rest are in the air
        start_speed_mps: float = 4.0,  # the most an air start begins with
        seed: int = 0,
    ) -> None:
        self.sim, self.tracks, self.room = sim, tracks, tracks.room
        self.radius, self.patience = radius_m, patience_s
        self.floor_starts, self.start_speed = floor_starts, start_speed_mps
        self.random = torch.Generator(device=sim.device).manual_seed(seed)

        n, device, like = sim.n, sim.device, sim.position
        self.walls = torch.tensor([self.room.length_m / 2, self.room.width_m / 2]).to(like)
        self.mine = tracks.pick(torch.zeros(n, dtype=torch.long, device=device))
        self.next_gate = torch.zeros(n, dtype=torch.long, device=device)
        self.gates_passed = torch.zeros(n, dtype=torch.long, device=device)
        self.time = torch.zeros_like(like[:, 0])  # s since this drone's last restart
        self.last_pass = torch.zeros_like(self.time)
        self.pass_times = torch.full((n, MAX_GATES), math.nan).to(like)
        self.lap_time = torch.full_like(self.time, math.nan)  # s, latest full lap; nan before one

        if isinstance(sim, FastSim):
            self._judge, self._restart = torch.compile(self._judge), torch.compile(self._restart)

    @property
    def laps(self) -> Tensor:
        """Laps finished since the restart, counted from the first gate passed."""
        return (self.gates_passed - 1).clamp(min=0) // self.mine.count

    def step(self, sticks: Tensor) -> Outcome:
        before = self.sim.position.clone()
        self.sim.step(sticks)
        return self.judge(before)

    @torch.no_grad()
    def judge(self, before: Tensor) -> Outcome:
        """Applies the rules to the move from `before` to where the drones are now."""
        return Outcome(*self._judge(before))

    def _judge(self, before: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        sim, mine, after = self.sim, self.mine, self.sim.position
        through, touched, share = meet_gates(
            before, after, mine.middles, mine.ahead, self.room, self.radius
        )
        outside = (after[:, :2].abs() > self.walls - self.radius).any(-1)
        outside = outside | (after[:, 2] < self.radius - self.room.ceiling_m)
        crashed = sim.crashed | touched.any(-1) | outside
        sim.crashed = crashed  # the simulator holds it still from here on

        due = self.next_gate[:, None]
        passed = through.gather(1, due)[:, 0] & ~crashed
        when = self.time + share.gather(1, due)[:, 0] * sim.stick_dt
        lap = when - self.pass_times.gather(1, due)[:, 0]  # nan the first time at a gate
        self.lap_time = torch.where(passed & ~lap.isnan(), lap, self.lap_time)
        here = torch.zeros_like(through).scatter(1, due, passed[:, None])
        self.pass_times = torch.where(here, when[:, None], self.pass_times)
        self.last_pass = torch.where(passed, when, self.last_pass)
        self.gates_passed = self.gates_passed + passed
        self.next_gate = (self.next_gate + passed) % mine.count
        self.time = self.time + sim.stick_dt

        bored = (self.time - self.last_pass > self.patience) | (sim.charge < 0.1)
        return passed, crashed.clone(), bored & ~crashed

    def begin(self, mask: Tensor, track: Tensor, phase: Tensor) -> None:
        """Puts the drones in `mask` on these tracks, counting afresh from this place on the line.
        Moving the drones there is up to the caller; the next two do both."""
        new, mine = self.tracks.pick(track), self.mine
        mine.middles = torch.where(mask[:, None, None], new.middles, mine.middles)
        mine.headings = torch.where(mask[:, None], new.headings, mine.headings)
        mine.count = torch.where(mask, new.count, mine.count)
        self.next_gate = torch.where(mask, new.gate_after(phase), self.next_gate)
        self.gates_passed = self.gates_passed.masked_fill(mask, 0)
        self.time = self.time.masked_fill(mask, 0.0)
        self.last_pass = self.last_pass.masked_fill(mask, 0.0)
        self.pass_times = self.pass_times.masked_fill(mask[:, None], math.nan)
        self.lap_time = self.lap_time.masked_fill(mask, math.nan)

    def start_on_floor(self, mask: Tensor, track: Tensor, phase: Tensor) -> None:
        """Puts the drones in `mask` on the floor at this place on these tracks, battery full."""
        position, attitude = self.tracks.pick(track).on_floor(phase)
        self.sim.reset(mask, position=position, attitude=attitude)
        self.begin(mask, track, phase)

    @torch.no_grad()
    def restart(self, mask: Tensor) -> None:
        """Puts each drone in `mask` on a random track, somewhere on the line between two gates,
        facing along it: some standing on the floor, the rest already flying."""
        sim = self.sim
        chance = torch.rand(sim.n, 12, generator=self.random, device=sim.device, dtype=sim.dtype)
        self._restart(mask, chance)

    def _restart(self, mask: Tensor, chance: Tensor) -> None:
        sim = self.sim
        # Single numbers from 0 to 1, then two vectors from -1 to 1.
        which, leg, place, floor, speed, yaw = chance[:, :6].unbind(-1)
        shift, drift = 2 * chance[:, 6:9] - 1, 2 * chance[:, 9:12] - 1

        track = (which * len(self.tracks)).long().clamp(max=len(self.tracks) - 1)
        new = self.tracks.pick(track)
        # Not right behind a gate, nor right in front of the next.
        phase = torch.floor(leg * new.count).clamp(max=MAX_GATES - 1) + 0.25 + 0.45 * place
        position, first, _ = new.line(phase)
        along = first / first.norm(dim=-1, keepdim=True)
        on_floor = floor < self.floor_starts

        position = position + 0.2 * shift
        height = torch.where(on_floor, 0.0, position[:, 2])
        position = torch.cat((position[:, :2], height[:, None]), -1)
        velocity = along * (self.start_speed * speed)[:, None] + 0.3 * drift
        velocity = torch.where(on_floor[:, None], 0.0, velocity)

        heading = torch.atan2(along[:, 1], along[:, 0]) + 0.3 * (2 * yaw - 1)
        attitude = quat.from_heading(heading)
        # Any charge will do for the battery; reuse a number rather than draw another.
        charge = 0.3 + 0.7 * ((which * 997.0) % 1.0)
        sim.reset(mask, position=position, velocity=velocity, attitude=attitude, charge=charge)
        self.begin(mask, track, phase)
