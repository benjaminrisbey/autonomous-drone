"""What a policy is told on a circuit of pipes, and how late and how wrong that is."""

import math
from typing import override

import torch
from torch import Tensor

from air65.physics import quat
from air65.tracks.circuit import Circuits, at_gate, nearest_on
from air65.tracks.circuit_race import CircuitRace

from .policy import MOTION, Body
from .real import Link

# What the policy is told.
GATES_TOLD = 3
PIPES_TOLD = 6  # the nearest ones
GUIDE_TOLD_M = (0.3, 0.7, 1.2, 2.0)  # places this far on along the guide
CIRCUIT_LOOK = MOTION + 12 * GATES_TOLD + 3 * PIPES_TOLD + 3 * len(GUIDE_TOLD_M)

# How wrong it is told it is. The pipes are joined together, so an error shifts them all alike.
PLACE_OFF_M, PLACE_WANDERS_M = 0.02, 0.02  # for a whole flight, and coming and going
SPEED_WANDERS_MPS = 0.15
WANDERS_S = 0.3  # how quickly those come and go


def circuit_look(
    mine: Circuits, sim: Body, next_gate: Tensor, position: Tensor, velocity: Tensor
) -> Tensor:
    """(n, CIRCUIT_LOOK), each scaled to be roughly between -1 and 1, from the drone's own point of
    view, given where it is told it is and how fast it is told it moves. `sim` says the rest: a
    simulator, or a filter's idea of it."""
    q = sim.attitude

    def seen(vectors: Tensor) -> Tensor:  # (n, k, 3) in world axes
        turned = quat.rotate_inverse(q[:, None].expand(-1, vectors.shape[1], -1), vectors)
        return turned.flatten(1)

    up = torch.zeros_like(position)
    up[:, 2] = -1.0
    parts = [
        quat.rotate_inverse(q, velocity) / 8.0,
        quat.rotate_inverse(q, up),
        sim.rate / 15.0,
        -position[:, 2:],
        (sim.voltage[:, None] - 3.8) * 2.0,
    ]
    for i in range(GATES_TOLD):
        gate = (next_gate + i) % mine.gates
        middle = at_gate(mine.middle, gate) - position
        parts.append(
            seen(
                torch.stack(
                    (
                        middle / 2.0,
                        at_gate(mine.front, gate),
                        at_gate(mine.across, gate),
                        at_gate(mine.upright, gate),
                    ),
                    1,
                )
            )
        )
    near, _ = nearest_on(position[:, None], mine.pipes[:, :, 0], mine.pipes[:, :, 1])
    off = near - position[:, None]
    closest = off.square().sum(-1).topk(PIPES_TOLD, largest=False).indices
    parts.append(seen(off.gather(1, closest[..., None].expand(-1, -1, 3))))
    at = at_gate(mine.gate_at, next_gate) - mine.left(position, next_gate)
    ahead = mine.on_guide(at[:, None] + torch.tensor(GUIDE_TOLD_M).to(at))
    parts.append(seen(ahead - position[:, None]) / 2.0)
    return torch.cat(parts, -1)


class CircuitLink(Link):
    """Late pictures and sticks, and a place and speed that are a little wrong."""

    look_size = CIRCUIT_LOOK
    race: CircuitRace

    @override
    def _start_errors(self) -> None:
        like = self.race.sim.position
        self.off, self.wander = torch.zeros_like(like), torch.zeros(len(like), 6).to(like)
        self.exact = self.conditions.gate_off_m == 0.0

    @override
    def _draw_errors(self, mask: Tensor) -> None:
        new = PLACE_OFF_M * self._normal(3) * (not self.exact)
        self.off = torch.where(mask[:, None], new, self.off)
        self.wander = self.wander.masked_fill(mask[:, None], 0.0)

    def _normal(self, size: int) -> Tensor:
        like = self.race.sim.position
        return torch.randn(len(like), size, generator=self.random, device=like.device)

    @override
    def see(self) -> Tensor:
        """What the policy is told now: an old picture, and the actions it has sent lately."""
        if not self.exact:
            keep = math.exp(-self.race.sim.stick_dt / WANDERS_S)
            self.wander = keep * self.wander + math.sqrt(1 - keep**2) * self._normal(6)
        return super().see()

    @override
    def _look(self) -> Tensor:
        sim = self.race.sim
        place = sim.position + self.off + PLACE_WANDERS_M * self.wander[:, :3]
        speed = sim.velocity + SPEED_WANDERS_MPS * self.wander[:, 3:]
        return circuit_look(self.race.mine, sim, self.race.next_gate, place, speed)
