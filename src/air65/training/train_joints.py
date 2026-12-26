"""Teaches a detector to find the coloured joints of pipes, on made-up pictures:

    air65 train-joints --minutes 15

It goes on after an interruption with --resume, and only tests with --test, as train_detector does.
With --rooms runs/rooms half of the pictures are taken in real rooms: `air65 rooms` fetches them.
"""

from pathlib import Path
from typing import override

import torch
from torch import Tensor

from air65.paths import SAVED
from air65.physics.fast import quickest
from air65.physics.params import AIR65
from air65.pilots.circuit_link import CIRCUIT_LOOK, CircuitLink
from air65.pilots.policy import Policy
from air65.pilots.real import REAL, LearnedPilot, assorted
from air65.tracks.circuit import load
from air65.tracks.circuit_race import CircuitRace, Starts
from air65.tracks.layouts import races
from air65.vision.camera import Lens, View
from air65.vision.pipework import Pipework, find_joints, of_circuits, random_pipework
from air65.vision.real_rooms import RealScene
from air65.vision.render import Corners, Scene

from .train_detector import Pictures, run

PILOT = SAVED / "pipes.pt"
RACING = Starts(standing=0.05, fastest_mps=8.0)


class JointPictures(Pictures[CircuitRace, Pipework]):
    """Of pipes, for the detector that finds their joints. The first half are seen from drones
    racing round known circuits, and the rest from anywhere round random pipes."""

    known_as = "JointPictures"
    standing: Pipework  # the known circuits with paint on: _race() makes it

    @property
    def racing(self) -> int:
        return self.b // 2

    @override
    def _race(self, flying: int, seed: int) -> tuple[CircuitRace, LearnedPilot[CircuitRace]]:
        circuits = load(races())
        sim = quickest(assorted(AIR65, flying, seed), flying, self.device)
        race = CircuitRace(sim, circuits.to(self.device), starts=RACING, seed=seed)
        self.standing = of_circuits(race.mine, self.random)
        policy = Policy.load(PILOT, CIRCUIT_LOOK)
        return race, LearnedPilot(race, policy, REAL, seed, link=CircuitLink)

    @override
    def _gates(self, pick: Tensor) -> Pipework:
        known, other = self.standing.pick(pick), random_pipework(self.b, self.random)
        racing = torch.arange(self.b, device=self.device) < self.racing

        def either(name: str) -> Tensor:
            a, b = getattr(known, name), getattr(other, name)
            if a.dim() > 2:  # as many pipes or joints in both, by repeating the last
                most = max(a.shape[1], b.shape[1])
                a, b = (
                    torch.cat((x, x[:, -1:].expand(-1, most - x.shape[1], *x.shape[2:])), 1)
                    for x in (a, b)
                )
            return torch.where(racing.view(-1, *[1] * (a.dim() - 1)), a, b)

        return Pipework(*(either(name) for name in Pipework.__dataclass_fields__))

    @override
    def _goal(self, gates: Pipework) -> Tensor:
        row = torch.arange(self.b, device=self.device)
        return gates.joints[row, torch.floor(self._rand() * gates.joints.shape[1]).long()]

    @override
    def _find(self, scene: Scene | RealScene, gates: Pipework, view: View, lens: Lens) -> Corners:
        return find_joints(scene, gates, view, lens)


def main() -> None:
    run(__doc__, JointPictures, Path("runs/joints.pt"))


if __name__ == "__main__":
    main()
