"""A scripted pilot: chases a point that moves round the track. Nothing here is learned.

It reads the simulator's exact state, which no real drone has. It is here to look at the simulator
with and to test the tracks, and as a yardstick for the first trained policy.
"""

from typing import Protocol

import torch
from torch import Tensor

from air65.physics import quat
from air65.physics.params import GRAVITY
from air65.physics.sim import Sim
from air65.tracks.course import Tracks, follow

POSITION_GAIN = 16.0  # m/s^2 per m off the point
VELOCITY_GAIN = 7.0  # m/s^2 per m/s
TILT_GAIN = 14.0  # rad/s per rad
YAW_GAIN = 5.0
TAKEOFF_S = 1.5
SPEED_UP_MPS2 = 2.0


class Pose(Protocol):
    """Where a drone is and how it moves: a simulator, a filter, or a guess at either."""

    @property
    def position(self) -> Tensor: ...
    @property
    def velocity(self) -> Tensor: ...
    @property
    def attitude(self) -> Tensor: ...


class ScriptedPilot:
    def __init__(
        self, sim: Sim, tracks: Tracks, start_phase: Tensor, speed_mps: float = 3.5
    ) -> None:
        """`tracks` has one track for each drone, and `start_phase` where on it to take off."""
        self.sim, self.tracks, self.speed = sim, tracks, speed_mps
        self.start = start_phase.to(sim.position)
        self.phase = self.start.clone()
        self.pace = torch.zeros_like(self.phase)  # the point's speed now, m/s
        self.time = torch.zeros_like(self.phase)

    def restart(self, mask: Tensor) -> None:
        """Puts the drones in `mask` on the floor under the line, facing along it."""
        self.phase = torch.where(mask, self.start, self.phase)
        self.pace = torch.where(mask, torch.zeros_like(self.pace), self.pace)
        self.time = torch.where(mask, torch.zeros_like(self.time), self.time)
        position, attitude = self.tracks.on_floor(self.start)
        self.sim.reset(mask, position=position, attitude=attitude)

    def sticks(self) -> Tensor:
        """The sticks for the next radio frame. Call once per frame."""
        sim, dt = self.sim, self.sim.stick_dt
        self.time = self.time + dt
        climbing = (self.time / TAKEOFF_S).clamp(max=1.0)
        step = (self.speed - self.pace).clamp(-SPEED_UP_MPS2 * dt, SPEED_UP_MPS2 * dt)
        self.pace = torch.where(climbing >= 1.0, self.pace + step, self.pace)

        position, first, second = self.tracks.line(self.phase)
        motion = follow(first, second, self.pace)
        self.phase = self.phase + motion.turn * dt
        # Rise smoothly from the floor.
        rise = climbing * climbing * (3 - 2 * climbing)
        position = torch.cat((position[:, :2], position[:, 2:] * rise[:, None]), -1)
        return steer(
            sim, sim, position, motion.velocity, motion.accel, motion.along, motion.yaw_rate
        )


def steer(
    model: Sim,
    now: Pose,
    position: Tensor,
    velocity: Tensor,
    accel: Tensor,
    along: Tensor,
    yaw_rate: Tensor,
    gains: tuple[float, float, float] = (POSITION_GAIN, VELOCITY_GAIN, TILT_GAIN),
) -> Tensor:
    """The sticks that keep a drone with a point that is at `position` and moves with `velocity` and
    `accel`, facing `along`. `now` has the drone's position, velocity and attitude, and `model` its
    weight, motors and battery."""
    wanted = accel + gains[0] * (position - now.position) + gains[1] * (velocity - now.velocity)
    wanted = wanted - torch.tensor([0.0, 0.0, GRAVITY]).to(wanted)
    # Never push down: a drone can only pull along its own up.
    wanted = torch.cat((wanted[:, :2], wanted[:, 2:].clamp(max=-2.0)), -1)

    pull = quat.rotate_inverse(now.attitude, wanted)
    down = -pull / pull.norm(dim=-1, keepdim=True)  # where body z should point
    ahead = quat.rotate_inverse(now.attitude, along)
    yaw_error = torch.atan2(ahead[:, 1], ahead[:, 0])
    rates = torch.stack(
        (-gains[2] * down[:, 1], gains[2] * down[:, 0], YAW_GAIN * yaw_error + yaw_rate), -1
    )
    return torch.cat((_stick_for(model, rates), _throttle_for(model, -pull[:, 2])[:, None]), -1)


def _stick_for(sim: Sim, rates_rps: Tensor) -> Tensor:
    """The sticks that ask for these body rates: the rates curve backwards (without expo)."""
    c = sim.controller
    rate = torch.rad2deg(rates_rps) * c.demand_sign
    above = c.max_rate - c.center
    size = ((c.center**2 + 4 * above * rate.abs()).sqrt() - c.center) / (2 * above)
    return (size * rate.sign()).clamp(-1.0, 1.0)


def _throttle_for(sim: Sim, pull_mps2: Tensor) -> Tensor:
    """The throttle that pulls this hard in still air, at the battery's voltage now."""
    p = sim.quad
    share = (p.mass_kg * pull_mps2 / 4 / p.max_thrust_n).clamp(0.0, 1.0)
    rotor = share.sqrt()
    if sim.battery is not None:
        rotor = rotor * sim.battery.reference_v / sim.voltage
    return (rotor ** (1 / p.command_exponent)).clamp(0.0, 1.0)
