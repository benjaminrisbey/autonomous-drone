"""What makes real life harder than the simulator.

Late pictures, late sticks, pipes that are not quite where they were measured, and drones that are
not quite alike.

The delays add up to 30 to 70 ms. tAInyPilot's whole loop takes 36 to 70 ms. The other ranges are
guesses, made wide on purpose, until there is a drone to measure.
"""

from dataclasses import dataclass, replace
from typing import Protocol

import torch
from torch import Tensor

from air65.physics.params import BatteryParams, Drone, QuadParams, Value
from air65.tracks.circuit_race import CircuitRace
from air65.vision.camera import TILT_DEG

from .policy import Policy, Wants


@dataclass(frozen=True)
class Conditions:
    """Delays are in radio frames of 10 ms: the fewest and the most a drone may get."""

    video_frames: tuple[int, int] = (2, 4)  # until what the camera saw can be acted on
    video_jitter: float = 0.5  # how often it takes one frame more
    stick_frames: tuple[int, int] = (1, 2)  # from the decision until the drone obeys
    # How far out the places of free-standing gates once were. Among pipes only zero has a meaning:
    # a CircuitLink then tells the exact truth. Saved trainings name both, so they stay.
    gate_off_m: float = 0.03
    gate_turned_deg: float = 3.0
    camera_deg: float = TILT_DEG  # how far up the camera looks
    camera_off_deg: float = 0.5  # and how far from that it may really look, either way
    # How far out a drone's own delay may have been measured, from the sticks to the video, in
    # frames either way. None: nobody measured it, and the filter takes it to be the middling one.
    measured_to: float | None = None
    joint_off_m: float = 0.01  # typical error in where the plan has each pipe joint, each way
    # What the simulator is kinder about than a real drone, unless told otherwise:
    weak_motor: float = 0.0  # up to this share of its thrust is missing from one motor
    freezes: float = 0.0  # how often a second the video stands still, by camera


REAL = Conditions()
EXACT = Conditions((0, 0), 0.0, (0, 0), 0.0, 0.0)


# How far from the estimate each number may be, as a share of it.
SPREAD = {
    "mass_kg": 0.08,
    "inertia_x": 0.2,
    "inertia_y": 0.2,
    "inertia_z": 0.2,
    "max_thrust_n": 0.15,  # tAInyPilot found two Air65s with different motor output
    "yaw_torque_per_thrust_m": 0.2,
    "drag_area_x": 0.4,
    "drag_area_y": 0.4,
    "drag_area_z": 0.4,
    "rotor_drag_ns_per_m": 0.4,
    "motor_tau_s": 0.3,
    "command_exponent": 0.05,
}
BATTERY_SPREAD = {"capacity_mah": 0.15, "resistance_ohm": 0.4, "motor_full_current_a": 0.15}


def assorted(drone: Drone[Value], n: int, seed: int) -> Drone[Value]:
    """n drones that each differ from `drone` in every number of SPREAD, evenly over its range."""
    random = torch.Generator().manual_seed(seed)

    def vary[P: (QuadParams[Value], BatteryParams[Value])](
        params: P, spread: dict[str, float]
    ) -> P:
        return replace(
            params,
            **{
                name: getattr(params, name) * (1 + part * (2 * torch.rand(n, generator=random) - 1))
                for name, part in spread.items()
            },
        )

    battery = vary(drone.battery, BATTERY_SPREAD) if drone.battery else None
    return replace(drone, quad=vary(drone.quad, SPREAD), battery=battery)


def fleet(drone: Drone[Value], n: int, conditions: Conditions, seed: int) -> Drone[Value]:
    """The n drones that fly in these conditions: all like `drone` if those are exact, and
    assorted if not. One motor of each may be weaker than its others."""
    if conditions == EXACT:
        return drone
    drones = assorted(drone, n, seed)
    if not conditions.weak_motor:
        return drones
    random = torch.Generator().manual_seed(seed + 1)
    which = torch.randint(4, (n,), generator=random)
    left = 1 - conditions.weak_motor * torch.rand(n, generator=random)
    a, b, c, d = (torch.where(which == motor, left, 1.0) for motor in range(4))
    return replace(drones, motors=(a, b, c, d))


class GoBetween(Protocol):
    """What stands between a policy and the drones: a CircuitLink, or a Sight that flies by camera.

    Each radio frame, see() says what the policy is told, and send() takes its action and returns
    the sticks that reach the drones now.
    """

    @property
    def actions(self) -> Tensor:
        """The last actions, newest first."""
        ...

    def see(self) -> Tensor: ...

    def send(self, action: Tensor) -> Tensor: ...

    def forget(self, mask: Tensor) -> None:
        """Call for drones that have been put back."""
        ...


class MakesLink(Protocol):
    """Makes what stands between a policy and the drones of a race: a CircuitLink or a JointSight, as it
    is or with some of its settings filled in by functools.partial."""

    def __call__(
        self, race: CircuitRace, wants: Wants, conditions: Conditions, seed: int
    ) -> GoBetween: ...


class LearnedPilot:
    """Flies a race with a trained policy, without the random tries it learned with. `link` is
    what stands between the two, and is made for this policy."""

    def __init__(
        self,
        race: CircuitRace,
        policy: Policy,
        conditions: Conditions = EXACT,
        seed: int = 0,
        *,
        link: MakesLink,
    ) -> None:
        self.policy = policy.to(race.sim.device, race.sim.dtype)
        self.link = link(race, policy.wants, conditions, seed)

    def forget(self, mask: Tensor) -> None:
        """Call for drones that have been put back."""
        self.link.forget(mask)

    @torch.no_grad()
    def sticks(self) -> Tensor:
        return self.link.send(self.policy.act(self.link.see()))
