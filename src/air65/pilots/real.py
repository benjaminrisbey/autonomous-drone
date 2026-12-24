"""What makes real life harder than the simulator.

Late pictures, late sticks, gates that are not quite where they were measured, and drones that
are not quite alike.

The delays add up to 30 to 70 ms. tAInyPilot's whole loop takes 36 to 70 ms. The other ranges are
guesses, made wide on purpose, until there is a drone to measure.
"""

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import ClassVar, Protocol, override

import torch
from torch import Tensor

from air65.physics.params import BatteryParams, Drone, QuadParams, Value
from air65.tracks.circuit_race import CircuitRace
from air65.tracks.course import Tracks
from air65.tracks.race import Race
from air65.vision.camera import TILT_DEG

from .policy import LOOK, Policy, Wants, look, policy_input, to_sticks


@dataclass(frozen=True)
class Conditions:
    """Delays are in radio frames of 10 ms: the fewest and the most a drone may get."""

    video_frames: tuple[int, int] = (2, 4)  # until what the camera saw can be acted on
    video_jitter: float = 0.5  # how often it takes one frame more
    stick_frames: tuple[int, int] = (1, 2)  # from the decision until the drone obeys
    gate_off_m: float = 0.03  # typical error in each measured gate position, each way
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
    """What stands between a policy and the drones: a Link, or a Sight that flies by camera.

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


class MakesLink[R](Protocol):
    """Makes what stands between a policy and the drones of a race of kind R: a kind of Link or of
    Sight, as it is or with some of its settings filled in by functools.partial."""

    def __call__(self, race: R, wants: Wants, conditions: Conditions, seed: int) -> GoBetween: ...


class Link[R: (Race, CircuitRace)](ABC):
    """Everything between the policy and the drones: old pictures one way, late sticks the other.

    Each radio frame, call see() for what the policy is told, then send() its action and fly the
    sticks that come back.

    What is told, and how wrong that is, depends on the kind of race. A subclass says both, with
    look_size, _look(), _start_errors() and _draw_errors().

    A policy that looks ahead makes up for the delays before it is told anything. Nothing here
    works that out, so for such a policy there are none. Nor does anything here work out what a
    drone is like, so a policy that wants to know that can't fly on a link.
    """

    look_size: ClassVar[int]

    def __init__(
        self,
        race: R,
        wants: Wants,
        conditions: Conditions,
        seed: int = 0,
    ) -> None:
        if wants.knows_itself:
            raise ValueError("this policy wants to know its own drone, so it only flies by camera")
        if wants.looks_ahead:
            conditions = replace(conditions, video_frames=(0, 0), stick_frames=(0, 0))
        self.race, self.history, self.conditions = race, wants.history, conditions
        n, sim = race.sim.n, race.sim
        self.random = torch.Generator(device=sim.device).manual_seed(seed)
        kept = max(self.history, conditions.stick_frames[1] + 1)
        self.actions = sim.position.new_zeros(n, kept, 4)  # newest first
        self.looks = sim.position.new_zeros(n, conditions.video_frames[1] + 2, self.look_size)
        self.video_delay = torch.zeros(n, dtype=torch.long, device=sim.device)
        self.stick_delay = torch.zeros(n, dtype=torch.long, device=sim.device)
        self.fresh = torch.ones(n, dtype=torch.bool, device=sim.device)
        self._update = torch.compile(self._refresh) if sim.device.type == "cuda" else self._refresh
        self._start_errors()
        self.forget(self.fresh)

    @torch.no_grad()
    def forget(self, mask: Tensor) -> None:
        """Call for drones that have been put back: they get new delays and gate errors."""
        c, sim = self.conditions, self.race.sim
        n, device = sim.n, sim.device

        def delay(few_many: tuple[int, int], old: Tensor) -> Tensor:
            few, many = few_many
            new = torch.randint(few, many + 1, (n,), generator=self.random, device=device)
            return torch.where(mask, new, old)

        self.video_delay = delay(c.video_frames, self.video_delay)
        self.stick_delay = delay(c.stick_frames, self.stick_delay)
        self._draw_errors(mask)
        self.actions = self.actions.masked_fill(mask[:, None, None], 0.0)
        self.fresh = self.fresh | mask

    @abstractmethod
    def _start_errors(self) -> None:
        """Sets up the errors in what the drones are told, all zero."""

    @abstractmethod
    def _draw_errors(self, mask: Tensor) -> None:
        """Gives the drones in `mask` new errors in what they are told."""

    @abstractmethod
    def _look(self) -> Tensor:
        """What a picture taken now would tell the policy, errors and all."""

    @torch.no_grad()
    def see(self) -> Tensor:
        """What the policy is told now: an old picture, and the actions it has sent lately."""
        late = torch.rand(self.race.sim.n, generator=self.random, device=self.race.sim.device)
        return self._update(late)

    def _refresh(self, late: Tensor) -> Tensor:
        new = self._look()[:, None]
        older = torch.where(self.fresh[:, None, None], new, self.looks[:, :-1])
        self.looks = torch.cat((new, older), 1)
        self.fresh = torch.zeros_like(self.fresh)
        age = self.video_delay + (late < self.conditions.video_jitter)
        seen = self.looks.gather(1, age[:, None, None].expand(-1, 1, self.look_size))[:, 0]
        return policy_input(seen, self.actions[:, : self.history])

    @torch.no_grad()
    def send(self, action: Tensor) -> Tensor:
        """Takes the policy's action and returns the sticks that reach the drones now."""
        self.actions = torch.cat((action.clamp(-2.0, 2.0)[:, None], self.actions[:, :-1]), 1)
        late = self.stick_delay[:, None, None].expand(-1, 1, 4)
        return to_sticks(self.actions.gather(1, late)[:, 0])


class GateLink(Link[Race]):
    """Late pictures and sticks, and gates that are not quite where they were measured: what is
    told is look(), with an error in where each gate is."""

    look_size = LOOK

    @override
    def _start_errors(self) -> None:
        mine = self.race.mine
        self.gate_off = torch.zeros_like(mine.middles)
        self.gate_turned = torch.zeros_like(mine.headings)

    @override
    def _draw_errors(self, mask: Tensor) -> None:
        c, mine = self.conditions, self.race.mine
        wrong = torch.randn(
            *mine.headings.shape,
            4,
            generator=self.random,
            device=mine.headings.device,
            dtype=mine.headings.dtype,
        )
        off, turned = c.gate_off_m * wrong[..., :3], math.radians(c.gate_turned_deg) * wrong[..., 3]
        self.gate_off = torch.where(mask[:, None, None], off, self.gate_off)
        self.gate_turned = torch.where(mask[:, None], turned, self.gate_turned)

    @override
    def _look(self) -> Tensor:
        mine = self.race.mine
        told = Tracks(
            self.race.room,
            mine.middles + self.gate_off,
            mine.headings + self.gate_turned,
            mine.count,
        )
        return look(self.race, told)


class LearnedPilot[R: (Race, CircuitRace)]:
    """Flies a race with a trained policy, without the random tries it learned with. `link` is
    what stands between the two, and is made for this policy."""

    def __init__(
        self,
        race: R,
        policy: Policy,
        conditions: Conditions = EXACT,
        seed: int = 0,
        *,
        link: MakesLink[R],
    ) -> None:
        self.policy = policy.to(race.sim.device, race.sim.dtype)
        self.link = link(race, policy.wants, conditions, seed)

    def forget(self, mask: Tensor) -> None:
        """Call for drones that have been put back."""
        self.link.forget(mask)

    @torch.no_grad()
    def sticks(self) -> Tensor:
        return self.link.send(self.policy.act(self.link.see()))
