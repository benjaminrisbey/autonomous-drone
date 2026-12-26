"""Racing round circuits of pipes: gates in order, lap times and crashes."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from air65.physics.fast import FastSim
from air65.physics.sim import Sim

from .circuit import JOINT_RADIUS_M, PIPE_RADIUS_M, Circuits, nearest_on

LAPS_TIMED = 3  # in a row, as in RaceGOW


def apart(a0: Tensor, a1: Tensor, b0: Tensor, b1: Tensor) -> Tensor:
    """The shortest distance between the straight lines a0 to a1 and b0 to b1, all (..., 3)."""
    a, b, r = a1 - a0, b1 - b0, a0 - b0
    aa, bb = a.square().sum(-1).clamp(min=1e-12), b.square().sum(-1).clamp(min=1e-12)
    ab, ar, br = (a * b).sum(-1), (a * r).sum(-1), (b * r).sum(-1)
    square = aa * bb - ab * ab
    # Any place does for parallel lines: the two clamps after it find the right one.
    s = torch.where(square > 1e-9 * aa * bb, (ab * br - ar * bb) / square.clamp(min=1e-12), 0.0)
    t = ((ab * s.clamp(0.0, 1.0) + br) / bb).clamp(0.0, 1.0)
    s = ((ab * t - ar) / aa).clamp(0.0, 1.0)
    return (r + a * s[..., None] - b * t[..., None]).norm(dim=-1)


@dataclass(frozen=True)
class Outcome:
    """What the last radio frame did to each drone, as booleans (n,)."""

    passed: Tensor  # went through the gate it was due at
    crashed: Tensor  # hit a pipe, a joint, the floor, a wall or the ceiling
    gave_up: Tensor  # no gate for too long, or the battery is nearly empty

    @property
    def done(self) -> Tensor:
        return self.crashed | self.gave_up


@dataclass(frozen=True)
class Starts:
    """How drones are put back: a share of them standing, the rest flying along the guide."""

    standing: float = 0.1
    fastest_mps: float = 8.0
    # Those that stand do so up to this far from the spot of the circuit, and turned by up to this
    # much either way, as a hand puts them down. Where a pipe is in the way, they stand on the spot.
    off_m: float = 0.0
    off_deg: float = 0.0


PATIENCE_S = 3.0  # the longest it may take to the next gate, and to its first one in any case
FREE_AIR_M = 0.03  # between a drone that is put down and the nearest pipe


class CircuitRace:
    """Call step(sticks) once per radio frame instead of sim.step, then restart(outcome.done).

    Every drone has its circuit to itself. A lap is timed from gate 0 to gate 0.
    """

    def __init__(
        self,
        sim: Sim,
        circuits: Circuits,
        radius_m: float = 0.05,  # 65 mm between opposite motors, and 31 mm propellers
        patience_s: float = PATIENCE_S,
        starts: Starts | None = None,
        seed: int = 0,
    ) -> None:
        self.sim, self.circuits, self.radius = sim, circuits, radius_m
        self.room = circuits.room()
        self.patience, self.starts = patience_s, starts or Starts()
        self.random = torch.Generator(device=sim.device).manual_seed(seed)
        n, device, like = sim.n, sim.device, sim.position[:, 0]
        self.which = torch.arange(n, device=device) % len(circuits)
        self.mine = circuits.pick(self.which)
        self.next_gate = torch.zeros(n, dtype=torch.long, device=device)
        self.gates_passed = torch.zeros_like(self.next_gate)
        self.to_go = torch.zeros_like(like)  # m along the guide to the next gate
        self.time = torch.zeros_like(like)  # s since this drone's last restart
        self.last_pass = torch.zeros_like(like)
        self.laps = torch.zeros_like(self.next_gate)  # full ones
        # When it last crossed gate 0, latest first; nan before that.
        self.starts_of_laps = torch.full((n, LAPS_TIMED + 1), math.nan).to(like)
        if isinstance(sim, FastSim):
            self._judge, self._restart = torch.compile(self._judge), torch.compile(self._restart)

    @property
    def lap_time(self) -> Tensor:
        """The latest full lap, s; nan before one."""
        return self.starts_of_laps[:, 0] - self.starts_of_laps[:, 1]

    @property
    def run_time(self) -> Tensor:
        """The latest LAPS_TIMED full laps in a row, s; nan before that many."""
        return self.starts_of_laps[:, 0] - self.starts_of_laps[:, -1]

    def air(self, position: Tensor, mine: Circuits | None = None) -> Tensor:
        """How much air there would be between each drone and the nearest pipe or joint if it were
        at this position, m, and if its circuit stood like `mine`. Where there is none, it has
        crashed."""
        mine, here = self.mine if mine is None else mine, position[:, None]
        near, _ = nearest_on(here, mine.pipes[:, :, 0], mine.pipes[:, :, 1])
        pipe = (near - here).norm(dim=-1).amin(-1) - PIPE_RADIUS_M
        joint = (mine.joints - here).norm(dim=-1).amin(-1) - JOINT_RADIUS_M
        return torch.minimum(pipe, joint) - self.radius

    def step(self, sticks: Tensor) -> Outcome:
        """Flies one radio frame and applies the rules to it."""
        before = self.sim.position.clone()
        self.sim.step(sticks)
        return self.judge(before)

    @torch.no_grad()
    def judge(self, before: Tensor) -> Outcome:
        """Applies the rules to the move from `before` to where the drones are now."""
        return Outcome(*self._judge(before))

    def _judge(self, before: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        sim, mine, after = self.sim, self.mine, self.sim.position
        crossed, share = mine.through(self.next_gate, before, after)

        pipes = mine.pipes
        gap = apart(before[:, None], after[:, None], pipes[:, :, 0], pipes[:, :, 1])
        hit = (gap < self.radius + PIPE_RADIUS_M).any(-1)
        near, _ = nearest_on(mine.joints, before[:, None], after[:, None])
        hit = hit | ((near - mine.joints).norm(dim=-1) < self.radius + JOINT_RADIUS_M).any(-1)
        outside = (after[:, :2] < mine.low[:, :2] + self.radius).any(-1)
        outside = outside | (after[:, :2] > mine.high[:, :2] - self.radius).any(-1)
        outside = outside | (after[:, 2] < mine.low[:, 2] + self.radius)
        crashed = sim.crashed | hit | outside
        sim.crashed = crashed  # the simulator holds it still from here on

        passed = crossed & ~crashed
        when = self.time + share * sim.stick_dt
        new_lap = passed & (self.next_gate == 0)
        later = torch.cat((when[:, None], self.starts_of_laps[:, :-1]), 1)
        self.laps = self.laps + (new_lap & ~self.starts_of_laps[:, 0].isnan())
        self.starts_of_laps = torch.where(new_lap[:, None], later, self.starts_of_laps)
        self.last_pass = torch.where(passed, when, self.last_pass)
        self.gates_passed = self.gates_passed + passed
        self.next_gate = (self.next_gate + passed) % mine.gates
        self.to_go = self.mine.left(after, self.next_gate)
        self.time = self.time + sim.stick_dt
        # It may have been put down some way from its first gate.
        patience = torch.where(
            self.gates_passed == 0, max(PATIENCE_S, self.patience), self.patience
        )
        bored = (self.time - self.last_pass > patience) | (sim.charge < 0.1)
        return passed, crashed.clone(), bored & ~crashed

    @torch.no_grad()
    def restart(self, mask: Tensor) -> None:
        """Puts each drone in `mask` back on its circuit: standing on the floor before gate 0, or
        somewhere on the guide, already flying along it."""
        sim = self.sim
        many = 14 if self.starts.off_m or self.starts.off_deg else 11
        chance = torch.rand(sim.n, many, generator=self.random, device=sim.device, dtype=sim.dtype)
        self._restart(mask, chance)

    def _restart(self, mask: Tensor, chance: Tensor) -> None:
        position, velocity, attitude, charge, gate = self._place(chance)
        self.sim.reset(mask, position=position, velocity=velocity, attitude=attitude, charge=charge)
        self.next_gate = torch.where(mask, gate, self.next_gate)
        self.gates_passed = self.gates_passed.masked_fill(mask, 0)
        self.laps = self.laps.masked_fill(mask, 0)
        self.time = self.time.masked_fill(mask, 0.0)
        self.last_pass = self.last_pass.masked_fill(mask, 0.0)
        self.starts_of_laps = self.starts_of_laps.masked_fill(mask[:, None], math.nan)
        self.to_go = torch.where(mask, self.mine.left(position, gate), self.to_go)

    def _put_down(self, chance: Tensor) -> tuple[Tensor, Tensor]:
        """Where a hand puts each drone down near the spot of its circuit, anywhere within off_m
        alike, and which way it faces there."""
        mine, (away, way, turned) = self.mine, chance.unbind(-1)
        away, way = self.starts.off_m * away.sqrt(), 2 * math.pi * way
        off = torch.stack((away * way.cos(), away * way.sin(), torch.zeros_like(away)), -1)
        edge = mine.low.new_tensor([1.0, 1.0, 0.0]) * (self.radius + FREE_AIR_M)
        spot = (mine.start + off).clamp(mine.low + edge, mine.high - edge)
        free = self.air(spot) > FREE_AIR_M
        spot = torch.where(free[:, None], spot, mine.start)
        return spot, mine.facing + math.radians(self.starts.off_deg) * (2 * turned - 1)

    def _place(self, chance: Tensor) -> tuple[Tensor, ...]:
        mine = self.mine
        where, stands, speed, yaw, charge = chance[:, :5].unbind(-1)
        shift, drift = 2 * chance[:, 5:8] - 1, 2 * chance[:, 8:11] - 1
        standing = stands < self.starts.standing
        along = torch.where(standing, 0.0, where * mine.lap_m)
        ends = mine.on_guide(torch.stack((along, along + 0.05), 1))
        way = ends[:, 1] - ends[:, 0]
        way = way / way.norm(dim=-1, keepdim=True)
        flying = ~standing[:, None]
        spot, facing = mine.start, mine.facing
        if chance.shape[1] > 11:
            spot, facing = self._put_down(chance[:, 11:])
        position = torch.where(flying, ends[:, 0] + 0.04 * shift, spot)
        velocity = way * (self.starts.fastest_mps * speed)[:, None] + 0.3 * drift
        velocity = torch.where(flying, velocity, 0.0)
        heading = torch.where(standing, facing, torch.atan2(way[:, 1], way[:, 0]))
        half = (heading + 0.3 * (2 * yaw - 1)) / 2
        zero = torch.zeros_like(half)
        attitude = torch.stack((torch.cos(half), zero, zero, torch.sin(half)), -1)
        slot = torch.arange(mine.gate_at.shape[1], device=along.device)
        behind = (mine.gate_at < along[:, None]) & (slot < mine.gates[:, None])
        gate = behind.sum(-1) % mine.gates
        return position, velocity, attitude, 0.3 + 0.7 * charge, gate
