"""Racing round pipes by camera: the drone finds the coloured joints in its video, and works out
where it is from a plan of the track and the sticks it sent.

As in eyes.py, a stand-in makes the same mistakes as the detector, for when drawing every picture
would take too long.
"""

from abc import ABC
from typing import override

import torch
from torch import Tensor

from air65.paths import SAVED
from air65.pilots.circuit_link import CircuitLink, circuit_look
from air65.pilots.policy import Wants, policy_input
from air65.pilots.real import REAL, Conditions
from air65.tracks.circuit import Circuits
from air65.tracks.circuit_race import CircuitRace
from air65.vision.camera import View
from air65.vision.detector import Found
from air65.vision.pipework import Pipework, find_joints, of_circuits

from .ahead import Ahead
from .estimator import Filter
from .eyes import READOUT_S, Draw, Eyes, between
from .sight import Sight, Simulated

DETECTOR = SAVED / "joints.pt"

# The detector that was trained in real rooms too, by how large a joint looks in pixels: the share
# found and the typical error in pixels. detector_figures.py measured them on 1,920 pictures from
# racing drones with a fairly good link, with pipes drawn into photos of 28 real rooms that it had
# never seen. In made-up rooms it finds 1 to 4 in 100 more, errs a little less, and invents 0.44.
SIZES = (2.8, 3.6, 5.4, 9.6, 16.5)
FOUND = (0.69, 0.79, 0.86, 0.89, 0.82)
OFF = (0.45, 0.47, 0.57, 0.76, 1.10)
WILD = 0.07  # share of errors that are five times as large
INVENTED = 0.47  # answers in each picture that belong to nothing

JOINT_OFF_M = REAL.joint_off_m  # how far each joint is taken to be from where the plan has it


class JointEyes(Eyes[CircuitRace]):
    """Finds joints in 60 pictures a second."""

    detector_path = DETECTOR

    @override
    def _prepare(self) -> None:
        self.work = of_circuits(self.race.mine, self.random)
        self._stand_in = torch.compile(self._stand_in)

    @override
    def _gates(self) -> Pipework:
        return self.work

    @override
    def _guess(self, view: View) -> Found:
        (n, j), random = self.work.joints.shape[:2], self.random
        chance = torch.rand(n, j + 3, 2, generator=random, device=random.device)
        normal = torch.randn(n, j, 2, generator=random, device=random.device)
        return self._stand_in(view, chance, normal)

    def _stand_in(self, view: View, chance: Tensor, normal: Tensor) -> Found:
        j = self.work.joints.shape[1]
        c = find_joints(self.scene, self.work, view, self.lens)
        found = c.seen[..., 0] & (chance[:, :j, 0] < between(c.size, SIZES, FOUND))
        wild = 1 + 4 * (chance[:, :j, 1:] < WILD)
        spot = c.spot[:, :, 0] + between(c.size, SIZES, OFF)[..., None] * wild * normal
        spot = torch.cat((spot, chance[:, j : j + 2] * self.edges), 1)
        made_up = chance[:, j + 2] < INVENTED / 2
        return Found(spot, spot, torch.cat((found, made_up), 1).float())


class OfJoints(Sight[CircuitRace, Circuits], ABC):
    """The half of a sight that knows pipes: it looks for their coloured joints, and its map is the
    plan of the circuit."""

    invented = INVENTED

    @override
    def _set_up(self) -> None:
        if self.explorer:
            raise ValueError("only gates can be found, not pipes")
        mine, sim = self.race.mine, self.race.sim
        how = sim.n, sim.device, None, self.lens, READOUT_S, self.typical()
        joints = mine.joints.shape[1]
        self.filter = self.filter_type(*how, map_m=self._joints_off(), points=joints)
        self.joints = mine.joints.clone()  # where it is told they are
        self._look, self._cross = torch.compile(circuit_look), torch.compile(Circuits.through)

    def _joints_off(self) -> float:
        """The typical error in where the plan has each joint, in metres."""
        return JOINT_OFF_M

    @override
    def map(self) -> Circuits:
        return self.race.mine

    @override
    def _take_in(self, found: Found, gates: Circuits, taken: Tensor) -> None:
        if self.look_first:
            self._place(found, self.joints, taken)
        self.filter.correct_by_points(found, self.joints, taken)

    def standing(self) -> Circuits:
        """The circuit as it really stands, as well as the filter has worked that out by now."""
        return self.race.mine.standing(self.joints + self.filter.astray)

    @override
    def _through(self, before: Tensor, after: Tensor, gates: Circuits, gate: Tensor) -> Tensor:
        return self._cross(self.standing(), gate, before, after)[0]

    @override
    def gates_in(self, gates: Circuits) -> Tensor:
        return gates.gates

    @override
    def _seen(self, belief: Filter | Ahead, next_gate: Tensor, gates: Circuits) -> Tensor:
        standing = self.standing()
        seen = self._look(standing, belief, next_gate, belief.position, belief.velocity)
        return policy_input(seen, self.actions[:, : self.wants.history])


class JointSight(Simulated[CircuitRace, Circuits, CircuitLink, JointEyes], OfJoints):
    """Races round pipes by camera, in the simulator: it tells the policy only what can be worked
    out from the joints it sees, the plan of the track and the sticks it sent."""

    @override
    def _new_link(
        self, race: CircuitRace, wants: Wants, conditions: Conditions, seed: int
    ) -> CircuitLink:
        return CircuitLink(race, wants, conditions, seed)

    @override
    def _new_eyes(
        self, race: CircuitRace, seed: int, draw: Draw, conditions: Conditions
    ) -> JointEyes:
        return JointEyes(race, seed, draw, conditions)

    @override
    def _joints_off(self) -> float:
        return self.conditions.joint_off_m

    @override
    def map(self) -> Circuits:
        """The plan it is told, which has the pipes and gates as far off as their joints."""
        return self.told

    @override
    def _set_up(self) -> None:
        super()._set_up()
        self._misplace(torch.ones_like(self.race.sim.crashed))

    @override
    def forget(self, mask: Tensor) -> None:
        """They also get new errors in where the plan has each joint."""
        super().forget(mask)
        self._misplace(mask)

    def _misplace(self, mask: Tensor) -> None:
        joints = self.race.mine.joints
        off = torch.randn(joints.shape, generator=self.eyes.random, device=joints.device)
        self.joints = torch.where(
            mask[:, None, None], joints + self._joints_off() * off, self.joints
        )
        self.told = self.race.mine.standing(self.joints)
