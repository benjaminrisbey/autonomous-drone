"""Racing round pipes by camera, in the simulator: the drone finds the coloured joints in its video,
and works out where it is from a plan of the track and the sticks it sent."""

import math
from typing import override

import torch
from torch import Tensor

from air65.physics import quat
from air65.physics.params import AIR65, Drone, Value
from air65.pilots.circuit_link import CircuitLink
from air65.pilots.policy import Wants
from air65.pilots.real import REAL, Conditions
from air65.tracks.circuit import Circuits
from air65.tracks.circuit_race import CircuitRace
from air65.vision.camera import Lens

from .eyes import Draw, JointEyes, filmed
from .sight import Sight

VOLTAGE_ERROR_V = 0.02  # typical error of the battery reading
FROZEN_S = (0.05, 0.25)  # how long video stands still: a flight without any for 0.3 s is stopped


class JointSight(Sight):
    """Its eyes take the pictures, and its link makes them old and the sticks late, as a real
    drone's are. It tells the policy only what can be worked out from the joints it sees, the plan
    of the track and the sticks it sent."""

    def __init__(
        self,
        race: CircuitRace,
        wants: Wants,
        conditions: Conditions = REAL,
        seed: int = 0,
        draw: Draw = Draw.NONE,
        on_truth: bool = False,  # let the policy fly on the truth and the filter only watch
        look_first: bool = False,
        drone: Drone[Value] = AIR65,
    ) -> None:
        if on_truth and wants.knows_itself:
            raise ValueError("what is told of the truth says nothing about the drone itself")
        # The link is only asked for the last actions: this sight makes up for the delays itself, so
        # the link keeps them.
        self.link = CircuitLink(race, Wants(wants.history), conditions, seed)
        self.eyes = self._new_eyes(race, seed, draw, conditions)
        self.on_truth, self.conditions = on_truth, conditions
        self.tick = 0
        self.frozen = race.sim.position.new_zeros(race.sim.n)  # frames until its video goes on
        video, sticks = conditions.video_frames, conditions.stick_frames
        wait = video[1] / 2 + video[0] / 2 + 1
        super().__init__(
            race,
            wants,
            Lens(tilt_deg=conditions.camera_deg),
            wait,
            wait + sum(sticks) / 2,
            video[1] + 1 + sticks[1],
            look_first=look_first,
            drone=drone,
            joint_off_m=conditions.joint_off_m,
        )
        self._misplace(torch.ones_like(race.sim.crashed))

    @override
    def map(self) -> Circuits:
        """The plan it is told, which has the pipes and gates as far off as their joints."""
        return self.told

    def _new_eyes(
        self, race: CircuitRace, seed: int, draw: Draw, conditions: Conditions
    ) -> JointEyes:
        """What takes the pictures. A sight that films has eyes that keep them."""
        return JointEyes(race, seed, draw, conditions)

    @property
    @override
    def actions(self) -> Tensor:
        return self.link.actions

    @override
    def _pass_on(self, action: Tensor) -> Tensor:
        return self.link.send(action)

    @override
    @torch.no_grad()
    def forget(self, mask: Tensor) -> None:
        """Call for drones that have been put back. They also get new errors in where the plan has
        each joint."""
        self.link.forget(mask)
        super().forget(mask)
        self._misplace(mask)

    def _misplace(self, mask: Tensor) -> None:
        joints = self.race.mine.joints
        off = torch.randn(joints.shape, generator=self.eyes.random, device=joints.device)
        self.joints = torch.where(
            mask[:, None, None], joints + self.conditions.joint_off_m * off, self.joints
        )
        self.told = self.race.mine.standing(self.joints)

    def _begin(self) -> None:
        sim, some, random = self.race.sim, self.fresh, self.eyes.random

        def wrong(size: float) -> Tensor:
            like = sim.position
            return size * torch.randn(like.shape, generator=random, device=like.device)

        flying = (~sim.on_ground)[:, None]
        flat = torch.tensor([1.0, 1.0, 0.0], device=sim.device)
        turn = math.radians(3) * wrong(1.0) * torch.where(flying, 1.0, 1 - flat)
        self._began = (
            sim.position + wrong(0.05) * torch.where(flying, 1.0, flat),
            sim.velocity + wrong(0.05) * flying,
            quat.integrate(sim.attitude, turn, 1.0),
            sim.charge.clone(),
        )
        self.filter.reset(some, *self._began)
        if (measured_to := self.conditions.measured_to) is not None:
            off = 2 * torch.rand(sim.n, generator=random, device=sim.device) - 1
            own = self.link.video_delay + 1 + self.link.stick_delay + measured_to * off
            self.filter.delay = torch.where(some, own - self.expected, self.filter.delay)
        self.sent = self.sent.masked_fill(some[:, None, None], 0.0)
        self.age = self.age.masked_fill(some, 0.0)
        self.frozen = self.frozen.masked_fill(some, 0.0)
        self.next_gate = torch.where(some, self.race.next_gate, self.next_gate)
        self.passed = self.passed.masked_fill(some, 0)

    def freeze(self) -> Tensor:
        """Whose video stands still in this frame, so that nothing new is in it."""
        dt, (short, long) = self.race.sim.stick_dt, FROZEN_S
        chance = torch.rand(
            2, len(self.frozen), generator=self.eyes.random, device=self.frozen.device
        )
        begins = (self.frozen <= 0) & (chance[0] < self.conditions.freezes * dt)
        lasts = (short + (long - short) * chance[1]) / dt
        self.frozen = torch.where(begins, lasts, self.frozen - 1)
        return self.frozen > 0

    @override
    @torch.no_grad()
    def see(self) -> Tensor:
        if self.fresh.any():
            self._begin()
        delay = self.link.video_delay + 1
        truth = self._truth = self.eyes.then(delay, self.fresh)
        self.fresh = torch.zeros_like(self.fresh)
        f = self.filter

        before = f.position.clone()
        f.predict(self.sent, self.expected, moving=self.age > self.wait)
        self.age = self.age + 1

        taken = filmed(self.tick - delay)
        if self.conditions.freezes:
            taken = taken & ~self.freeze()
        self.tick += 1
        self.found = None
        if taken.any():
            self.found = self.eyes.picture(truth, taken), taken
            self._take_in(self.found[0], taken)
        self._search_on()
        self._count(before)

        noise = torch.randn(self.race.sim.n, generator=self.eyes.random, device=before.device)
        f.read_voltage(self.race.sim.voltage + VOLTAGE_ERROR_V * noise)
        if self.on_truth:
            return self.link.see()
        return self._told()
