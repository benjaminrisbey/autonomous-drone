"""Teaches a detector to find the coloured joints of pipes, on made-up pictures:

    python -m air65.train_joints --minutes 15

It goes on after an interruption with --resume, and only tests with --test, as train_detector does.
"""

from pathlib import Path

import torch
from torch import Tensor

from .camera import Lens, View
from .circuit import CEILING_M, load, names
from .circuit_race import CIRCUIT_LOOK, CircuitLink, CircuitRace, Starts
from .course import Room
from .fast import FastSim
from .params import AIR65
from .pipework import Pipework, find_joints, of_circuits, random_pipework
from .policy import Policy
from .real import REAL, LearnedPilot, assorted
from .render import Corners, Scene
from .train_detector import Pictures, run

PILOT = Path(__file__).parents[2] / "policies" / "pipes.pt"
RACING = Starts(standing=0.05, fastest_mps=8.0)


class JointPictures(Pictures):
    """Half are seen from drones racing round known circuits, and the rest from anywhere round
    random pipes."""

    def _race(self, flying: int, seed: int) -> tuple[CircuitRace, LearnedPilot]:
        circuits = load(names())
        reach = torch.maximum(circuits.high, -circuits.low).amax(0)
        self.room = Room(2 * reach[0].item(), 2 * reach[1].item(), CEILING_M)
        sim = FastSim(assorted(AIR65, flying, seed), flying)
        race = CircuitRace(sim, circuits.to("cuda"), starts=RACING, seed=seed)
        self.standing = of_circuits(race.mine, self.random)
        return race, LearnedPilot(race, Policy.load(PILOT, CIRCUIT_LOOK), REAL, seed, CircuitLink)

    def _gates(self, pick: Tensor) -> Pipework:
        known, other = self.standing.pick(pick), random_pipework(self.b, self.random)
        racing = torch.arange(self.b, device="cuda") < self.b // 2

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

    def _goal(self, gates: Pipework) -> Tensor:
        row = torch.arange(self.b, device="cuda")
        return gates.joints[row, torch.floor(self._rand() * gates.joints.shape[1]).long()]

    def _find(self, scene: Scene, gates: Pipework, view: View, lens: Lens) -> Corners:
        return find_joints(scene, gates, view, lens)


if __name__ == "__main__":
    run(__doc__, JointPictures, Path("runs/joints.pt"))
