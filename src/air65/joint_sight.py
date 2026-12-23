"""Racing round pipes by camera: the drone finds the coloured joints in its video, and works out where
it is from a plan of the track and the sticks it sent.

    python -m air65.joint_sight policies/pipes.pt --circuit track1            1,000 drones
    python -m air65.joint_sight policies/pipes.pt --circuit track1 --draw     64, with real pictures

As in seeing.py, a stand-in makes the same mistakes as the detector, for when drawing every picture
would take too long.
"""

import argparse
from pathlib import Path

import torch
from torch import Tensor

from .camera import Lens, View
from .circuit import Circuits, names
from .circuit_race import CIRCUIT_LOOK, CircuitLink, CircuitRace, circuit_look
from .detector import Found
from .estimator import Filter
from .pipework import Pipework, find_joints, of_circuits
from .policy import policy_input
from .seeing import READOUT_S, Eyes, Sight, between
from .train_circuit import test

DETECTOR = Path(__file__).parents[2] / "policies" / "joints.pt"

# The trained detector, measured on pictures from racing drones with a fairly good link: by how large
# a joint looks in pixels, the share found and the typical error in pixels.
SIZES = (0.8, 1.2, 1.7, 2.4, 3.5, 5.5, 10.0, 25.0)
FOUND = (0.10, 0.30, 0.55, 0.75, 0.85, 0.90, 0.90, 0.85)
OFF = (1.0, 0.8, 0.6, 0.5, 0.5, 0.5, 0.7, 1.5)
WILD = 0.08  # share of errors that are five times as large
INVENTED = 0.2  # answers in each picture that belong to nothing

JOINT_OFF_M = 0.01  # how far each joint is from where the plan has it
SLACK_M = 0.2  # it may think it flew past a gate by this much when it went through


class JointEyes(Eyes):
    """Finds joints in 60 pictures a second."""

    detector_path = DETECTOR
    race: CircuitRace

    def _prepare(self) -> None:
        self.work = of_circuits(self.race.mine, self.random)
        self._stand_in = torch.compile(self._stand_in)

    def _gates(self) -> Pipework:
        return self.work

    def _guess(self, view: View) -> Found:
        n, j = self.work.joints.shape[:2]
        like = {"generator": self.random, "device": self.random.device}
        chance = torch.rand(n, j + 3, 2, **like)
        normal = torch.randn(n, j, 2, **like)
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


class JointSight(Sight):
    """Tells the policy only what can be worked out from the joints it sees, the plan of the track
    and the sticks it sent."""

    link_type, eyes_type = CircuitLink, JointEyes
    look_size = CIRCUIT_LOOK
    race: CircuitRace

    def _set_up(self) -> None:
        mine, sim = self.race.mine, self.race.sim
        self.filter = Filter(sim.n, sim.device, None, Lens(), READOUT_S, map_m=JOINT_OFF_M)
        self.joints = mine.joints.clone()
        self._look, self._cross = torch.compile(circuit_look), torch.compile(Circuits.through)

    def forget(self, mask: Tensor) -> None:
        super().forget(mask)
        joints = self.race.mine.joints
        off = torch.randn(joints.shape, generator=self.eyes.random, device=joints.device)
        self.joints = torch.where(mask[:, None, None], joints + JOINT_OFF_M * off, self.joints)

    def map(self) -> Circuits:
        return self.race.mine

    def _take_in(self, found: Found, gates: Circuits, taken: Tensor) -> None:
        self.filter.correct_by_points(found, self.joints, taken)

    def _through(self, before: Tensor, after: Tensor, gates: Circuits, gate: Tensor) -> Tensor:
        return self._cross(gates, gate, before, after, SLACK_M)[0]

    def _count_of(self, gates: Circuits) -> Tensor:
        return gates.gates

    def _told(self, gates: Circuits) -> Tensor:
        f = self.filter
        seen = self._look(gates, f, self.next_gate, f.position, f.velocity)
        return policy_input(seen, self.actions[:, : self.history])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("policy", type=Path)
    parser.add_argument("--circuits", nargs="+", choices=names(), default=names())
    parser.add_argument("--draw", action="store_true", help="draw every picture, for 64 drones")
    parser.add_argument("--laps", type=int, default=10)
    args = parser.parse_args()
    for circuit in args.circuits:
        n = 64 if args.draw else 1000
        print(test(args.policy, circuit, n, args.laps, sight=JointSight, draw=args.draw))


if __name__ == "__main__":
    main()
