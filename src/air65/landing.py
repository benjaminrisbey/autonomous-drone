"""Slowing down after the last gate and landing, by what the filter believes. Nothing here is learned.

The drone brakes along the track's line, stops between two gates, sinks slowly until it must be standing on the
floor, and stops its motors.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from . import quat
from .course import Tracks
from .estimator import Filter
from .pilot import steer
from .policy import to_action

BRAKE_MPS2 = 14.0
SINK_MPS = 0.35
PAST_M = 0.12  # how far below the floor it aims before it stops the motors, as it may be too high
STOPS = (0.4, 0.5, 0.6, 0.7)  # how far from one gate to the next it may come down
GAINS = (12.0, 6.0, 12.0)  # softer than the scripted pilot's, because what it sees is old
LEGS, STEPS = 3, 40  # how far along the line it looks for a place to stop

# What counts as a landing rather than a crash, just before it touches the floor.
SOFT_MPS, SIDEWAYS_MPS, UPRIGHT_DEG = 1.2, 0.6, 25.0


@dataclass
class _Soon:
    """Where the drone will be when the sticks sent now reach it."""

    position: Tensor
    velocity: Tensor
    attitude: Tensor


def soon(f: Filter, late_s: float) -> _Soon:
    turned = quat.integrate(f.attitude, f.rate, late_s)
    return _Soon(f.position + f.velocity * late_s, f.velocity, turned)


class Lander:
    def __init__(self, n: int, like: Tensor):
        self.down = torch.zeros(n, dtype=torch.bool, device=like.device)  # is landing, or has
        self.off = self.down.clone()  # has stopped its motors
        self.phase, self.stop, self.brake, self.left, self.height = (
            torch.zeros(n).to(like) for _ in range(5)
        )

        if like.is_cuda:
            self.action = torch.compile(self.action)

    def forget(self, mask: Tensor) -> None:
        self.down, self.off = self.down & ~mask, self.off & ~mask

    def begin(self, new: Tensor, f: Filter, gates: Tracks, last_gate: Tensor) -> None:
        """Starts the drones in `new` landing. They have just flown through `last_gate`."""
        steps = torch.arange(LEGS * STEPS + 1).to(f.position) / STEPS
        phase = last_gate[:, None] + steps
        line, first, _ = gates.line(phase)
        near = (line[:, :STEPS] - f.position[:, None]).norm(dim=-1).argmin(1)
        long = torch.cat((torch.zeros_like(line[:, :1, 0]), line.diff(dim=1).norm(dim=-1)), 1)
        long = long.cumsum(1)
        long = long - long.gather(1, near[:, None])  # metres along the line from here
        here = first.gather(1, near[:, None, None].expand(-1, 1, 3))[:, 0]
        speed = (f.velocity * here).sum(-1) / here.norm(dim=-1)
        speed = speed.clamp(min=0.5)
        # The first place to stop that it needn't brake too hard for.
        stops = [round((leg + at) * STEPS) for leg in range(LEGS) for at in STOPS]
        stops = torch.tensor(stops, device=steps.device)
        room = long[:, stops]
        fits = room > (speed**2 / (2 * BRAKE_MPS2))[:, None]
        fits[:, -1] = True
        which = fits.int().argmax(1)
        left = room.gather(1, which[:, None])[:, 0].clamp(min=0.05)

        def put(old: Tensor, value: Tensor) -> Tensor:
            return torch.where(new, value.to(old), old)

        self.phase = put(self.phase, last_gate + near / STEPS)
        self.stop = put(self.stop, last_gate + stops[which] / STEPS)
        self.left = put(self.left, left)
        self.brake = put(self.brake, speed**2 / (2 * left))
        self.height = put(self.height, torch.full_like(speed, torch.nan))
        self.down = self.down | new

    def action(self, f: Filter, gates: Tracks, late_s: float) -> Tensor:
        """What to send now, given that what the filter believes is `late_s` older than the moment
        the sticks take effect. Call once per radio frame."""
        dt = f.model.stick_dt
        pace = (2 * self.brake * self.left.clamp(min=0.0)).sqrt()
        stopped = (self.left < 0.03) | (self.phase >= self.stop)
        pace = torch.where(stopped, 0.0, pace)
        position, first, second = gates.line(self.phase)
        length = first.norm(dim=-1)
        turn = pace / length
        self.phase = torch.minimum(self.phase + turn * dt, self.stop)
        self.left = self.left - pace * dt
        along = first / length[:, None]
        bend = second - (second * along).sum(-1, keepdim=True) * along
        accel = bend * (turn**2)[:, None] - along * (self.brake * ~stopped)[:, None]
        yaw_rate = turn * (first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]) / length**2

        sinking = torch.where(self.height.isnan(), position[:, 2], self.height + SINK_MPS * dt)
        self.height = torch.where(stopped, sinking, torch.nan)
        velocity = first * turn[:, None]
        position = torch.where(
            stopped[:, None], torch.cat((position[:, :2], self.height[:, None]), -1), position
        )
        falls = velocity.new_tensor([0.0, 0.0, SINK_MPS])
        velocity = torch.where(stopped[:, None], falls, velocity)

        level = torch.cat((along[:, :2], torch.zeros_like(along[:, 2:])), -1)
        sticks = steer(f.model, soon(f, late_s), position, velocity, accel, level, yaw_rate, GAINS)
        self.off = self.off | (self.down & stopped & (self.height > PAST_M))
        cut = torch.zeros_like(sticks)
        return to_action(torch.where(self.off[:, None], cut, sticks))


def gentle(position: Tensor, velocity: Tensor, attitude: Tensor) -> Tensor:
    """Whether touching the floor like this is a landing."""
    up = torch.zeros_like(position)
    up[:, 2] = -1.0
    tilt = torch.rad2deg(torch.acos(-quat.rotate(attitude, up)[:, 2].clamp(-1, 1)))
    soft = (velocity[:, 2] < SOFT_MPS) & (velocity[:, :2].norm(dim=-1) < SIDEWAYS_MPS)
    return soft & (tilt < UPRIGHT_DEG) & (position[:, 2] > -0.05)
