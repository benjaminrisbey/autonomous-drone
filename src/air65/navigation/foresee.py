"""Where a drone will be once the sticks already on their way to it have done their work.

What the filter believes is from before the last few sticks took effect. With the real video and
radio that is a tenth of a second, in which a drone can tip right over, so a pilot that steers by
where the drone was swings about more and more. This plays those sticks through a simple model.
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from air65.physics import quat
from air65.pilots.policy import to_sticks

from .estimator import RATE_LAG_S, Filter


@dataclass
class Foreseen:
    position: Tensor
    velocity: Tensor
    attitude: Tensor


@torch.no_grad()
def foresee(f: Filter, sent: Tensor, expected: float) -> Foreseen:
    """`sent` (n, k, 4) are the actions sent lately, newest first, and `expected` how many frames
    each takes to come into force, both as Filter.predict() has them."""
    m, dt = f.model, f.model.stick_dt
    p, control = m.quad, m.controller
    left = (expected + f.delay).clamp(0, sent.shape[1] - 1.001)[:, None]  # frames until then
    turn, spin_up = 1 - math.exp(-dt / RATE_LAG_S), 1 - torch.exp(-dt / p.motor_tau_s)[:, None]
    full = 4 * p.max_thrust_n / m.quad.mass_kg
    voltage = m.voltage / m.battery.reference_v if m.battery is not None else torch.ones_like(full)

    position, velocity, attitude, rate = m.position, m.velocity, m.attitude, m.rate
    rotor = m.rotor.mean(-1, keepdim=True)
    held = m.on_ground[:, None]
    for i in reversed(range(int(left.max().ceil()))):
        # The oldest first. What is left of a frame counts for that much.
        part = (left - i).clamp(0.0, 1.0)
        sticks = to_sticks(sent[:, i])
        wanted = torch.deg2rad(control.rates_for(sticks[:, :3] * control.demand_sign))
        spin = (sticks[:, 3].clamp(0.0, 1.0) ** p.command_exponent * voltage)[:, None]
        rate = rate + (wanted - rate) * turn * part
        rotor = rotor + (spin - rotor) * spin_up * part
        attitude = quat.integrate(attitude, rate * part, dt)
        up = torch.zeros_like(position)
        up[:, 2] = -(full * rotor[:, 0].clamp(min=0.0) ** 2)
        push = quat.rotate(attitude, up) + m.gravity
        held = held & (push[:, 2:] >= 0)
        velocity = torch.where(held, velocity, velocity + push * dt * part)
        position = position + velocity * dt * part
    return Foreseen(position, velocity, attitude)
