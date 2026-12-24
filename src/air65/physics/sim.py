"""n simulated drones: motors, battery, body and flight controller, stepped together.

The physics is a port of drone-project's sim/core (quad.cpp and motor.cpp; MIT), with a battery
and a curved throttle added. Set battery=None and command_exponent=1 and it is the same model.

One difference: here the ground is a crash, not a bounce. A drone may stand on it before take-off;
after that, touching it sets `crashed` and the drone stays where it hit until it is reset.
"""

import math
import sys
from collections.abc import Callable, Sequence

import torch
from torch import Tensor

from . import quat
from .controller import FORWARD, RIGHT, RateController, spin
from .params import AIR_DENSITY, GRAVITY, BatteryParams, Drone, Value, to_tensors

STICK_HZ = 100.0  # new sticks a second, over the radio
VORTEX_RING_SINK_MPS = 3.0

# Resting voltage of one LiHV cell against the charge left. A typical shape, not a measurement.
_CELL_CHARGE = (0.0, 0.1, 0.5, 1.0)
_CELL_VOLTS = (3.30, 3.60, 3.85, 4.35)


STATE = (
    "position",
    "velocity",
    "attitude",
    "rate",
    "rotor",
    "commands",
    "charge",
    "voltage",
    "current",
    "on_ground",
    "crashed",
)


def cell_voltage(charge: Tensor) -> Tensor:
    """Resting voltage for the share of the charge left, 0 to 1."""
    volts = torch.full_like(charge, _CELL_VOLTS[0])
    segments = zip(_CELL_CHARGE, _CELL_CHARGE[1:], _CELL_VOLTS, _CELL_VOLTS[1:], strict=False)
    for c0, c1, v0, v1 in segments:
        volts = volts + (v1 - v0) * ((charge - c0) / (c1 - c0)).clamp(0.0, 1.0)
    return volts


class Sim:
    """Call step(sticks) once per radio frame; the physics runs `substeps` times inside it."""

    def __init__(
        self,
        drone: Drone[Value],
        n: int = 1,
        stick_hz: float = STICK_HZ,
        substeps: int = 10,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.n, self.substeps = n, substeps
        self.device, self.dtype = torch.device(device), dtype
        self.stick_dt = 1.0 / stick_hz
        self.dt = self.stick_dt / substeps
        self.quad = p = to_tensors(drone.quad, n, self.device, dtype)
        self.battery = (
            to_tensors(drone.battery, n, self.device, dtype) if drone.battery is not None else None
        )
        self.controller = RateController(
            drone.controller, n, self.dt, self.stick_dt, self.device, dtype
        )

        def vec(values: Sequence[float]) -> Tensor:
            return torch.tensor(values, device=self.device, dtype=dtype)

        self._forward, self._right, self._spin = (
            vec(FORWARD),
            vec(RIGHT),
            vec(spin(drone.controller)),
        )
        self.gravity = vec((0.0, 0.0, GRAVITY))
        self._inertia = torch.stack((p.inertia_x, p.inertia_y, p.inertia_z), -1)
        self._drag_area = torch.stack((p.drag_area_x, p.drag_area_y, p.drag_area_z), -1)
        self._usual_drag = self._drag_area.clone(), p.rotor_drag_ns_per_m.clone()
        self._weight = p.mass_kg * GRAVITY
        self._most_thrust = p.max_thrust_n[:, None].expand(n, 4).clone()  # of each motor
        if drone.motors is not None:
            shares = [torch.as_tensor(m).to(self._most_thrust) for m in drone.motors]
            self._most_thrust *= torch.stack([share.expand(n) for share in shares], -1)
        self._offset = (p.arm_length_m / math.sqrt(2.0))[:, None]
        self._motor_gain = -torch.expm1(-self.dt / p.motor_tau_s)[:, None]
        self._reaction = p.rotor_inertia_kgm2 * p.full_rotor_speed_rpm * 2.0 * math.pi / 60.0

        def zeros(*shape: int) -> Tensor:
            return torch.zeros(n, *shape, device=self.device, dtype=dtype)

        self.position = zeros(3)  # m, world, down is +
        self.velocity = zeros(3)  # m/s, world
        self.attitude = zeros(4)  # body to world
        self.rate = zeros(3)  # rad/s, body
        self.rotor = zeros(4)  # speed as a share of full
        self.commands = zeros(4)
        self.charge = zeros()  # share of the battery left
        self.voltage = zeros()
        self.current = zeros()  # A
        self.on_ground = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.crashed = torch.zeros(n, dtype=torch.bool, device=self.device)
        self._compiled: Callable[[], None] | None = None  # _substep, once compile() has been
        self.reset()

    def reset(
        self,
        mask: Tensor | None = None,
        position: Tensor | None = None,
        velocity: Tensor | None = None,
        attitude: Tensor | None = None,
        charge: Tensor | float = 1.0,
    ) -> None:
        """Puts the drones in `mask` (default: all) back, motors stopped. Default: on the ground."""
        if mask is None:
            mask = torch.ones(self.n, dtype=torch.bool, device=self.device)
        m = mask[:, None]
        level = torch.zeros_like(self.attitude)
        level[:, 0] = 1.0

        def pick(new: Tensor | None, old: Tensor, default: Tensor) -> Tensor:
            value = default if new is None else new.to(old).expand_as(old)
            return torch.where(m, value, old)

        zero = torch.zeros_like(self.position)
        self.position = pick(position, self.position, zero)
        self.velocity = pick(velocity, self.velocity, zero)
        self.attitude = pick(attitude, self.attitude, level)
        self.rate = torch.where(m, zero, self.rate)
        self.rotor = torch.where(m, torch.zeros_like(self.rotor), self.rotor)
        self.commands = torch.where(m, torch.zeros_like(self.commands), self.commands)
        self.crashed = self.crashed & ~mask
        self.on_ground = torch.where(mask, self.position[:, 2] >= 0.0, self.on_ground)
        full = torch.as_tensor(charge, device=self.device, dtype=self.dtype).expand(self.n)
        self.charge = torch.where(mask, full, self.charge)
        self.current = torch.where(mask, torch.zeros_like(self.current), self.current)
        self.voltage = torch.where(mask, cell_voltage(self.charge), self.voltage)
        self.controller.reset(mask)

    def set_mass(self, mass_kg: Tensor) -> None:
        """Gives each drone another mass (n,). Written in place, as FastSim needs."""
        self.quad.mass_kg.copy_(mass_kg)
        self._weight.copy_(mass_kg * GRAVITY)

    def set_drag(self, share: Tensor) -> None:
        """Gives each drone this many times (n,) the drag it was made with. Written in place too."""
        area, rotor = self._usual_drag
        self._drag_area.copy_(area * share[:, None])
        self.quad.rotor_drag_ns_per_m.copy_(rotor * share)

    def drag(self, v_body: Tensor, load: Tensor) -> Tensor:
        """The force (n, 3) of the air on drones that move at `v_body` (n, 3), and on their props
        when these lift `load` (n,) times the drone's weight. In newtons, body axes."""
        speed = v_body.norm(dim=-1, keepdim=True)
        force = -0.5 * AIR_DENSITY * speed * self._drag_area * v_body
        sideways = self.quad.rotor_drag_ns_per_m * torch.sqrt(load)
        x, y, _ = v_body.unbind(-1)
        return force - torch.stack((sideways * x, sideways * y, torch.zeros_like(x)), -1)

    def step(self, sticks: Tensor) -> None:
        """Flies every drone for one radio frame with `sticks` (n, 4)."""
        self.controller.take_sticks(sticks)
        substep = self._compiled or self._substep
        for _ in range(self.substeps):
            substep()

    def _substep(self) -> None:
        self.step_physics(self.controller.step(torch.rad2deg(self.rate)))

    @torch.no_grad()
    def compile(self) -> bool:
        """Makes step() about nine times quicker for a few drones on the processor, by having a C++
        compiler join one physics step's sums. That takes up to ten seconds. Without a compiler it
        stays as it was, and this returns False."""
        homes: list[tuple[object, str]] = [(self, name) for name in STATE]
        homes += [(self.controller, name) for name in self.controller.STATE]
        before = [getattr(owner, name).clone() for owner, name in homes]
        compiled = torch.compile(self._substep)
        try:
            for _ in range(3):
                compiled()
            self._compiled = compiled
        except RuntimeError as error:  # what all of torch's own for this are
            print(
                f"The simulator stays slow: {type(error).__name__} in compiling it.",
                file=sys.stderr,
            )
        for (owner, name), value in zip(homes, before, strict=True):
            setattr(owner, name, value)
        return self._compiled is not None

    def step_physics(self, commands: Tensor) -> None:
        """Moves the drones on by dt with these motor commands, 0 to 1 each."""
        p, dt = self.quad, self.dt
        self.commands = commands

        # Motors. A low battery turns them slower for the same command.
        target = commands.clamp(0.0, 1.0) ** p.command_exponent[:, None]
        if self.battery is not None:
            target = target * (self.voltage / self.battery.reference_v)[:, None]
        rotor = self.rotor + (target - self.rotor) * self._motor_gain
        reaction = -(self._spin * (rotor - self.rotor)).sum(-1) * self._reaction / dt

        v_body = quat.rotate_inverse(self.attitude, self.velocity)
        inflow = (-v_body[:, 2:]).clamp(min=-VORTEX_RING_SINK_MPS)
        lost = inflow / p.prop_zero_thrust_speed_mps[:, None]
        thrust = (self._most_thrust * rotor * (rotor - lost)).clamp(min=0.0)
        total = thrust.sum(-1)

        torque = torch.stack(
            (
                (-self._offset * self._right * thrust).sum(-1),
                (self._offset * self._forward * thrust).sum(-1),
                reaction - (self._spin * thrust).sum(-1) * p.yaw_torque_per_thrust_m,
            ),
            -1,
        )

        # Body-frame force: thrust along -z, air drag, and the props' sideways drag.
        none = torch.zeros_like(total)
        lift = torch.stack((none, none, total), -1)
        force = self.drag(v_body, total / self._weight) - lift
        accel = quat.rotate(self.attitude, force) / p.mass_kg[:, None] + self.gravity
        velocity = self.velocity + accel * dt
        position = self.position + velocity * dt

        momentum = self._inertia * self.rate
        rate = self.rate + (torque - quat.cross(self.rate, momentum)) / self._inertia * dt
        attitude = quat.integrate(self.attitude, rate, dt)

        # Standing drones stay put until they can lift themselves. A flying one that reaches the
        # ground has crashed.
        waiting = self.on_ground & (total < self._weight)
        self.crashed = self.crashed | (~self.on_ground & (position[:, 2] >= 0.0))
        self.on_ground = waiting
        # Leaving the ground, it can't sink back through it in the same step.
        height = torch.where(self.crashed, position[:, 2], position[:, 2].clamp(max=-1e-6))
        position = torch.cat((position[:, :2], height[:, None]), -1)

        held = (waiting | self.crashed)[:, None]
        self.position = torch.where(held, self.position, position)
        self.velocity = torch.where(held, torch.zeros_like(velocity), velocity)
        self.rate = torch.where(held, torch.zeros_like(rate), rate)
        self.attitude = torch.where(held, self.attitude, attitude)
        self.rotor = rotor
        if self.battery is not None:
            self._drain(self.battery)

    def _drain(self, b: BatteryParams[Tensor]) -> None:
        # A propeller's power goes as its speed cubed.
        power = b.reference_v * b.motor_full_current_a * (self.rotor.clamp(min=0.0) ** 3).sum(-1)
        self.current = power / self.voltage.clamp(min=2.5) + b.idle_current_a
        used = self.current * self.dt / (b.capacity_mah * 3.6)
        self.charge = (self.charge - used).clamp(min=0.0)
        resting = cell_voltage(self.charge)
        self.voltage = (resting - self.current * b.resistance_ohm).clamp(min=2.5)
