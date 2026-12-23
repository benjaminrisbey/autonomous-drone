"""Racing round circuits of pipes: gates in order, laps timed, crashes, and what a policy is told."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from . import quat
from .circuit import JOINT_RADIUS_M, PIPE_RADIUS_M, Circuits
from .fast import FastSim
from .race import Outcome
from .real import Conditions, Link
from .sim import Sim

LAPS_TIMED = 3  # in a row, as in RaceGOW

# What the policy is told.
GATES_TOLD = 3
PIPES_TOLD = 6  # the nearest ones
GUIDE_TOLD_M = (0.3, 0.7, 1.2, 2.0)  # places this far on along the guide
MOTION = 11
CIRCUIT_LOOK = MOTION + 12 * GATES_TOLD + 3 * PIPES_TOLD + 3 * len(GUIDE_TOLD_M)

# How wrong it is told it is. The pipes are joined together, so an error shifts them all alike.
PLACE_OFF_M, PLACE_WANDERS_M = 0.02, 0.02  # for a whole flight, and coming and going
SPEED_WANDERS_MPS = 0.15
WANDERS_S = 0.3  # how quickly those come and go


def nearest_on(point: Tensor, start: Tensor, end: Tensor) -> tuple[Tensor, Tensor]:
    """The nearest place to `point` on the straight line from `start` to `end`, and how far along
    the line it is, from 0 to 1. All (..., 3)."""
    line = end - start
    share = ((point - start) * line).sum(-1) / line.square().sum(-1).clamp(min=1e-12)
    share = share.clamp(0.0, 1.0)
    return start + line * share[..., None], share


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
class Starts:
    """How drones are put back: a share of them standing, the rest flying along the guide."""

    standing: float = 0.1
    fastest_mps: float = 6.0


class CircuitRace:
    """Call step(sticks) once per radio frame instead of sim.step, then restart(outcome.done).

    Every drone has its circuit to itself. A lap is timed from gate 0 to gate 0.
    """

    def __init__(
        self,
        sim: Sim,
        circuits: Circuits,
        radius_m: float = 0.05,  # 65 mm between opposite motors, and 31 mm propellers
        patience_s: float = 3.0,  # the longest it may take to the next gate
        starts: Starts | None = None,
        seed: int = 0,
    ):
        self.sim, self.circuits, self.radius = sim, circuits, radius_m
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

    def left(self, position: Tensor, gate: Tensor) -> Tensor:
        """Metres to go along the guide to this gate, from the nearest place on its last leg."""
        leg = _row(self.mine.legs, gate)
        pieces = leg.shape[1] - 1
        near, share = nearest_on(position[:, None], leg[:, :-1], leg[:, 1:])
        distance = (near - position[:, None]).square().sum(-1)
        piece = distance.argmin(-1, keepdim=True)
        done = (piece + share.gather(1, piece))[:, 0] / pieces
        return (1 - done) * _row(self.mine.leg_m, gate)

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
        middle, front = _row(mine.middle, self.next_gate), _row(mine.front, self.next_gate)
        was = ((before - middle) * front).sum(-1)
        now = ((after - middle) * front).sum(-1)
        crossed = (was < 0) & (now >= 0)
        share = torch.where(crossed, was / torch.where(crossed, was - now, 1.0), 0.0)
        there = before + (after - before) * share[:, None] - middle
        for side in (mine.across, mine.upright):
            half = _row(side, self.next_gate)
            crossed = crossed & ((there * half).sum(-1).abs() <= half.square().sum(-1))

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
        self.to_go = self.left(after, self.next_gate)
        self.time = self.time + sim.stick_dt
        bored = (self.time - self.last_pass > self.patience) | (sim.charge < 0.1)
        return passed, crashed.clone(), bored & ~crashed

    @torch.no_grad()
    def restart(self, mask: Tensor) -> None:
        """Puts each drone in `mask` back on its circuit: standing on the floor before gate 0, or
        somewhere on the guide, already flying along it."""
        sim = self.sim
        chance = torch.rand(sim.n, 11, generator=self.random, device=sim.device, dtype=sim.dtype)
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
        self.to_go = torch.where(mask, self.left(position, gate), self.to_go)

    def _place(self, chance: Tensor) -> tuple[Tensor, ...]:
        mine = self.mine
        where, stands, speed, yaw, charge = chance[:, :5].unbind(-1)
        shift, drift = 2 * chance[:, 5:8] - 1, 2 * chance[:, 8:] - 1
        standing = stands < self.starts.standing
        along = torch.where(standing, 0.0, where * mine.lap_m)
        ends = mine.on_guide(torch.stack((along, along + 0.05), 1))
        way = ends[:, 1] - ends[:, 0]
        way = way / way.norm(dim=-1, keepdim=True)
        flying = ~standing[:, None]
        floor = torch.cat((ends[:, 0, :2], torch.zeros_like(way[:, :1])), -1)
        position = torch.where(flying, ends[:, 0] + 0.04 * shift, floor)
        velocity = way * (self.starts.fastest_mps * speed)[:, None] + 0.3 * drift
        velocity = torch.where(flying, velocity, 0.0)
        half = (torch.atan2(way[:, 1], way[:, 0]) + 0.3 * (2 * yaw - 1)) / 2
        zero = torch.zeros_like(half)
        attitude = torch.stack((torch.cos(half), zero, zero, torch.sin(half)), -1)
        slot = torch.arange(mine.gate_at.shape[1], device=along.device)
        behind = (mine.gate_at < along[:, None]) & (slot < mine.gates[:, None])
        gate = behind.sum(-1) % mine.gates
        return position, velocity, attitude, 0.3 + 0.7 * charge, gate


def _row(values: Tensor, index: Tensor) -> Tensor:
    """values[i, index[i]] for each drone i."""
    shape = (-1, 1, *values.shape[2:])
    return values.gather(1, index.view(-1, *[1] * (values.dim() - 1)).expand(shape))[:, 0]


def circuit_look(race: CircuitRace, position: Tensor, velocity: Tensor) -> Tensor:
    """(n, CIRCUIT_LOOK), each scaled to be roughly between -1 and 1, from the drone's own point of
    view, given where it is told it is and how fast it is told it moves."""
    sim, mine, q = race.sim, race.mine, race.sim.attitude

    def seen(vectors: Tensor) -> Tensor:  # (n, k, 3) in world axes
        turned = quat.rotate_inverse(q[:, None].expand(-1, vectors.shape[1], -1), vectors)
        return turned.flatten(1)

    up = torch.zeros_like(position)
    up[:, 2] = -1.0
    parts = [
        quat.rotate_inverse(q, velocity) / 8.0,
        quat.rotate_inverse(q, up),
        sim.rate / 15.0,
        -position[:, 2:],
        (sim.voltage[:, None] - 3.8) * 2.0,
    ]
    for i in range(GATES_TOLD):
        gate = (race.next_gate + i) % mine.gates
        middle = _row(mine.middle, gate) - position
        parts.append(
            seen(
                torch.stack(
                    (
                        middle / 2.0,
                        _row(mine.front, gate),
                        _row(mine.across, gate),
                        _row(mine.upright, gate),
                    ),
                    1,
                )
            )
        )
    near, _ = nearest_on(position[:, None], mine.pipes[:, :, 0], mine.pipes[:, :, 1])
    off = near - position[:, None]
    closest = off.square().sum(-1).topk(PIPES_TOLD, largest=False).indices
    parts.append(seen(off.gather(1, closest[..., None].expand(-1, -1, 3))))
    at = _row(mine.gate_at, race.next_gate) - race.left(position, race.next_gate)
    ahead = mine.on_guide(at[:, None] + torch.tensor(GUIDE_TOLD_M).to(at))
    parts.append(seen(ahead - position[:, None]) / 2.0)
    return torch.cat(parts, -1)


class CircuitLink(Link):
    """Late pictures and sticks, and a place and speed that are a little wrong."""

    look_size = CIRCUIT_LOOK
    race: CircuitRace

    def __init__(self, race: CircuitRace, history: int, conditions: Conditions, seed: int = 0):
        n, like = race.sim.n, race.sim.position
        self.off, self.wander = torch.zeros_like(like), torch.zeros(n, 6).to(like)
        self.exact = conditions.gate_off_m == 0.0
        super().__init__(race, history, conditions, seed)

    def _draw_errors(self, mask: Tensor) -> None:
        new = PLACE_OFF_M * self._normal(3) * (not self.exact)
        self.off = torch.where(mask[:, None], new, self.off)
        self.wander = self.wander.masked_fill(mask[:, None], 0.0)

    def _normal(self, size: int) -> Tensor:
        like = self.race.sim.position
        return torch.randn(len(like), size, generator=self.random, device=like.device)

    def see(self) -> Tensor:
        """What the policy is told now: an old picture, and the actions it has sent lately."""
        if not self.exact:
            keep = math.exp(-self.race.sim.stick_dt / WANDERS_S)
            self.wander = keep * self.wander + math.sqrt(1 - keep**2) * self._normal(6)
        return super().see()

    def _look(self) -> Tensor:
        sim = self.race.sim
        place = sim.position + self.off + PLACE_WANDERS_M * self.wander[:, :3]
        return circuit_look(self.race, place, sim.velocity + SPEED_WANDERS_MPS * self.wander[:, 3:])
