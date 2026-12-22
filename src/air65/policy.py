"""The learned pilot: what it is told each radio frame, the network, and its sticks.

It is told everything exactly, as no real drone could be; noise and delay come later. But it is only
told what a drone that has found its gates could work out: how it is moving and tilted, its height,
and where the next gates are from its own point of view. It is never told where in the room it is.
"""

from itertools import pairwise
from pathlib import Path

import torch
from torch import Tensor, nn

from . import quat
from .race import Race

GATES_SEEN = 3
OBSERVATIONS = 15 + 6 * GATES_SEEN
HOVER_THROTTLE = 0.33


def observe(race: Race, last_action: Tensor) -> Tensor:
    """(n, OBSERVATIONS), each scaled to be roughly between -1 and 1."""
    sim, mine = race.sim, race.mine
    q = sim.attitude
    up = torch.zeros_like(sim.position)
    up[:, 2] = -1.0
    parts = [
        quat.rotate_inverse(q, sim.velocity) / 5.0,
        quat.rotate_inverse(q, up),
        sim.rate / 10.0,
        -sim.position[:, 2:],
        (sim.voltage[:, None] - 3.8) * 2.0,
        last_action,
    ]
    ahead = torch.cat((mine.ahead, torch.zeros_like(mine.middles[..., :1])), -1)
    for i in range(GATES_SEEN):
        gate = ((race.next_gate + i) % mine.count)[:, None, None].expand(-1, 1, 3)
        middle, through = mine.middles.gather(1, gate)[:, 0], ahead.gather(1, gate)[:, 0]
        parts.append(quat.rotate_inverse(q, middle - sim.position) / 5.0)
        parts.append(quat.rotate_inverse(q, through))
    return torch.cat(parts, -1)


def to_sticks(action: Tensor) -> Tensor:
    """The network's numbers as sticks. All zeros is roughly a hover."""
    turn = action[:, :3].clamp(-1.0, 1.0)
    throttle = (HOVER_THROTTLE + 0.4 * action[:, 3:].clamp(-1.0, 2.0)).clamp(0.0, 1.0)
    return torch.cat((turn, throttle), -1)


def _layers(out: int, last_gain: float) -> nn.Sequential:
    sizes = (OBSERVATIONS, 256, 256, 128)
    layers: list[nn.Module] = []
    for a, b in pairwise(sizes):
        layers += [nn.Linear(a, b), nn.ELU()]
        nn.init.orthogonal_(layers[-2].weight, 2**0.5)
    layers.append(nn.Linear(sizes[-1], out))
    nn.init.orthogonal_(layers[-1].weight, last_gain)
    for layer in layers[::2]:
        nn.init.zeros_(layer.bias)
    return nn.Sequential(*layers)


class Policy(nn.Module):
    """`act` picks the action; `judge`, needed only in training, guesses the reward to come."""

    def __init__(self):
        super().__init__()
        self.act = _layers(4, 0.01)
        self.judge = _layers(1, 1.0)
        self.log_std = nn.Parameter(torch.full((4,), -0.7))


class LearnedPilot:
    """Flies a race with a trained policy, without the random tries it learned with."""

    def __init__(self, race: Race, policy: Policy):
        self.race, self.policy = race, policy.to(race.sim.device)
        self.last = torch.zeros(race.sim.n, 4, device=race.sim.device, dtype=race.sim.dtype)

    @classmethod
    def load(cls, race: Race, path: Path) -> "LearnedPilot":
        policy = Policy()
        policy.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return cls(race, policy.to(race.sim.dtype))

    def forget(self, mask: Tensor) -> None:
        """Call for drones that have been put back."""
        self.last = self.last.masked_fill(mask[:, None], 0.0)

    @torch.no_grad()
    def sticks(self) -> Tensor:
        self.last = self.policy.act(observe(self.race, self.last)).clamp(-2.0, 2.0)
        return to_sticks(self.last)
