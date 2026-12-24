"""The learned pilot's network: what goes in, and how its answers become sticks.

It is only told what a drone that has found its gates could work out: how it is moving and tilted,
its height, its battery, and where the next gates are from its own point of view. It is never told
where in the room it is. It also gets the last few actions it sent, because with a delay those are
already on their way when it decides. real.py makes what it is told old and slightly wrong.
"""

from itertools import pairwise
from pathlib import Path
from typing import BinaryIO, Protocol

import torch
from torch import Tensor, nn

from air65.physics import quat
from air65.tracks.course import Tracks

GATES_SEEN = 3
MOTION = 11  # numbers about the drone itself, before those about the gates
LOOK = MOTION + 6 * GATES_SEEN
HISTORY = 8  # actions: 80 ms, a little longer than the longest delay
HOVER_THROTTLE = 0.33


class Body(Protocol):
    """A drone's own state, as the simulator knows it or as the filter believes it."""

    @property
    def position(self) -> Tensor: ...
    @property
    def velocity(self) -> Tensor: ...
    @property
    def attitude(self) -> Tensor: ...
    @property
    def rate(self) -> Tensor: ...
    @property
    def voltage(self) -> Tensor: ...


class Racing(Protocol):
    """What look() needs of a race, or of what a drone believes about one."""

    @property
    def sim(self) -> Body: ...
    @property
    def next_gate(self) -> Tensor: ...


def look(race: Racing, gates: Tracks) -> Tensor:
    """(n, LOOK), each scaled to be roughly between -1 and 1. `gates` are where the policy is told
    they are: race.mine for the truth."""
    sim = race.sim
    q = sim.attitude
    up = torch.zeros_like(sim.position)
    up[:, 2] = -1.0
    parts = [
        quat.rotate_inverse(q, sim.velocity) / 5.0,
        quat.rotate_inverse(q, up),
        sim.rate / 10.0,
        -sim.position[:, 2:],
        (sim.voltage[:, None] - 3.8) * 2.0,
    ]
    ahead = torch.cat((gates.ahead, torch.zeros_like(gates.middles[..., :1])), -1)
    for i in range(GATES_SEEN):
        gate = ((race.next_gate + i) % gates.count)[:, None, None].expand(-1, 1, 3)
        middle, through = gates.middles.gather(1, gate)[:, 0], ahead.gather(1, gate)[:, 0]
        parts.append(quat.rotate_inverse(q, middle - sim.position) / 5.0)
        parts.append(quat.rotate_inverse(q, through))
    return torch.cat(parts, -1)


def policy_input(seen: Tensor, actions: Tensor) -> Tensor:
    """A look and the last actions (n, history, 4), newest first, as the network wants them."""
    return torch.cat((seen[:, :MOTION], actions.flatten(1), seen[:, MOTION:]), -1)


def to_sticks(action: Tensor) -> Tensor:
    """The network's numbers as sticks. All zeros is roughly a hover."""
    turn = action[:, :3].clamp(-1.0, 1.0)
    throttle = (HOVER_THROTTLE + 0.4 * action[:, 3:].clamp(-1.0, 2.0)).clamp(0.0, 1.0)
    return torch.cat((turn, throttle), -1)


def to_action(sticks: Tensor) -> Tensor:
    """to_sticks() backwards."""
    return torch.cat((sticks[:, :3], (sticks[:, 3:] - HOVER_THROTTLE) / 0.4), -1)


def _layers(into: int, out: int, last_gain: float) -> nn.Sequential:
    sizes = (into, 256, 256, 128)
    linear: list[nn.Linear] = []
    for a, b in pairwise(sizes):
        linear.append(nn.Linear(a, b))
        nn.init.orthogonal_(linear[-1].weight, 2**0.5)
    linear.append(nn.Linear(sizes[-1], out))
    nn.init.orthogonal_(linear[-1].weight, last_gain)
    for layer in linear:
        nn.init.zeros_(layer.bias)
    layers: list[nn.Module] = []
    for layer in linear[:-1]:
        layers += [layer, nn.ELU()]
    return nn.Sequential(*layers, linear[-1])


class Policy(nn.Module):
    """`act` picks the action. `judge` guesses the reward to come; only training needs it, so it may
    also be shown a second look, the true one as it is now.

    `looks_ahead` is saved with it: whether it wants to be told where the drone will be when its
    action takes effect, and not where it was when the last picture was taken."""

    looks_ahead: Tensor  # one boolean, kept with the weights

    def __init__(
        self, history: int = HISTORY, judge_sees_truth: bool = True, look: int = LOOK
    ) -> None:
        super().__init__()
        self.history = history
        self.inputs = look + 4 * history
        self.act = _layers(self.inputs, 4, 0.01)
        self.judge = _layers(self.inputs + look * judge_sees_truth, 1, 1.0)
        self.log_std = nn.Parameter(torch.full((4,), -0.7))
        self.register_buffer("looks_ahead", torch.tensor(False))

    @classmethod
    def load(cls, path: Path | BinaryIO, look: int = LOOK) -> "Policy":
        """Reads a saved policy that is told `look` numbers, working out the rest from the file."""
        saved = torch.load(path, map_location="cpu", weights_only=True)
        saved.setdefault("looks_ahead", torch.tensor(False))  # older files don't say
        inputs, judged = saved["act.0.weight"].shape[1], saved["judge.0.weight"].shape[1]
        policy = cls((inputs - look) // 4, judged > inputs, look)
        policy.load_state_dict(saved)
        return policy

    def remembering(self, history: int) -> "Policy":
        """A copy that is told more of its last actions, for longer delays. It flies the same at
        first, because the new inputs count for nothing until it learns to use them."""
        if history < self.history:
            raise ValueError(f"it already remembers {self.history} actions, more than {history}")
        weights, oldest = self.state_dict(), MOTION + 4 * self.history
        judge_sees_truth = weights["judge.0.weight"].shape[1] > self.inputs
        longer = Policy(history, judge_sees_truth, self.inputs - 4 * self.history)
        for name in ("act.0.weight", "judge.0.weight"):
            old = weights[name]
            blank = old.new_zeros(len(old), 4 * (history - self.history))
            weights[name] = torch.cat((old[:, :oldest], blank, old[:, oldest:]), 1)
        longer.load_state_dict(weights)
        return longer
