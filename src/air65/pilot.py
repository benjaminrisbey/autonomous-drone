"""A scripted pilot: chases a point that moves round the track. Nothing here is learned.

It reads the simulator's exact state, which no real drone has. It is here to look at the simulator
with and to test the tracks, and as a yardstick for the first trained policy.
"""

import torch
from torch import Tensor

from . import quat
from .course import Tracks
from .params import GRAVITY
from .sim import Sim

POSITION_GAIN = 16.0  # m/s^2 per m off the point
VELOCITY_GAIN = 7.0  # m/s^2 per m/s
TILT_GAIN = 14.0  # rad/s per rad
YAW_GAIN = 5.0
TAKEOFF_S = 1.5
SPEED_UP_MPS2 = 2.0


class ScriptedPilot:
    def __init__(self, sim: Sim, tracks: Tracks, start_phase: Tensor, speed_mps: float = 3.5):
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
        position, first, _ = self.tracks.line(self.start)
        position = torch.cat((position[:, :2], torch.zeros_like(position[:, 2:])), -1)
        half = torch.atan2(first[:, 1], first[:, 0]) / 2
        zero = torch.zeros_like(half)
        attitude = torch.stack((torch.cos(half), zero, zero, torch.sin(half)), -1)
        self.sim.reset(mask, position=position, attitude=attitude)

    def sticks(self) -> Tensor:
        """The sticks for the next radio frame. Call once per frame."""
        sim, dt = self.sim, self.sim.stick_dt
        self.time = self.time + dt
        climbing = (self.time / TAKEOFF_S).clamp(max=1.0)
        step = (self.speed - self.pace).clamp(-SPEED_UP_MPS2 * dt, SPEED_UP_MPS2 * dt)
        self.pace = torch.where(climbing >= 1.0, self.pace + step, self.pace)

        position, first, second = self.tracks.line(self.phase)
        length = first.norm(dim=-1)
        turn = self.pace / length  # phase per second
        self.phase = self.phase + turn * dt
        # Rise smoothly from the floor.
        rise = climbing * climbing * (3 - 2 * climbing)
        position = torch.cat((position[:, :2], position[:, 2:] * rise[:, None]), -1)
        velocity = first * turn[:, None]
        # Steady pace: the only acceleration is the turn, square to the line.
        along = first / length[:, None]
        bend = second - (second * along).sum(-1, keepdim=True) * along
        accel = bend * (turn**2)[:, None]

        wanted = (
            accel
            + POSITION_GAIN * (position - sim.position)
            + VELOCITY_GAIN * (velocity - sim.velocity)
        )
        wanted = wanted - torch.tensor([0.0, 0.0, GRAVITY]).to(wanted)
        # Never push down: a drone can only pull along its own up.
        wanted = torch.cat((wanted[:, :2], wanted[:, 2:].clamp(max=-2.0)), -1)

        pull = quat.rotate_inverse(sim.attitude, wanted)
        down = -pull / pull.norm(dim=-1, keepdim=True)  # where body z should point
        ahead = quat.rotate_inverse(sim.attitude, along)
        yaw_error = torch.atan2(ahead[:, 1], ahead[:, 0])
        yaw_rate = turn * (first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]) / length**2
        rates = torch.stack(
            (
                -TILT_GAIN * down[:, 1],
                TILT_GAIN * down[:, 0],
                YAW_GAIN * yaw_error + yaw_rate,
            ),
            -1,
        )
        return torch.cat((self._stick_for(rates), self._throttle_for(-pull[:, 2])[:, None]), -1)

    def _stick_for(self, rates_rps: Tensor) -> Tensor:
        """The sticks that ask for these body rates: the rates curve backwards (without expo)."""
        c = self.sim.controller
        rate = torch.rad2deg(rates_rps) * c.demand_sign
        above = c.max_rate - c.center
        size = ((c.center**2 + 4 * above * rate.abs()).sqrt() - c.center) / (2 * above)
        return (size * rate.sign()).clamp(-1.0, 1.0)

    def _throttle_for(self, pull_mps2: Tensor) -> Tensor:
        """The throttle that pulls this hard in still air, at the battery's voltage now."""
        sim, p = self.sim, self.sim.quad
        share = (p.mass_kg * pull_mps2 / 4 / p.max_thrust_n).clamp(0.0, 1.0)
        rotor = share.sqrt()
        if sim.battery is not None:
            rotor = rotor * sim.battery.reference_v / sim.voltage
        return (rotor ** (1 / p.command_exponent)).clamp(0.0, 1.0)
