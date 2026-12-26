"""The sticks that keep a drone with a point that moves. Nothing here is learned."""

from typing import Protocol

import torch
from torch import Tensor

from air65.physics import quat
from air65.physics.params import GRAVITY
from air65.physics.sim import Sim

YAW_GAIN = 5.0


class Pose(Protocol):
    """Where a drone is and how it moves: a simulator, a filter, or a guess at either."""

    @property
    def position(self) -> Tensor: ...
    @property
    def velocity(self) -> Tensor: ...
    @property
    def attitude(self) -> Tensor: ...


def steer(
    model: Sim,
    now: Pose,
    position: Tensor,
    velocity: Tensor,
    accel: Tensor,
    along: Tensor,
    yaw_rate: Tensor,
    gains: tuple[float, float, float],
) -> Tensor:
    """The sticks that keep a drone with a point that is at `position` and moves with `velocity` and
    `accel`, facing `along`. `now` has the drone's position, velocity and attitude, and `model` its
    weight, motors and battery. `gains` are the m/s^2 for each m off that point, those for each m/s,
    and the rad/s for each rad that it is tilted wrong."""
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
