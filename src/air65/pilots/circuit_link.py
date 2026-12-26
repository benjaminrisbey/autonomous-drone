"""What a policy is told on a circuit of pipes, and how late and how wrong that is."""

import math
from dataclasses import replace

import torch
from torch import Tensor

from air65.physics import quat
from air65.tracks.circuit import Circuits, at_gate, nearest_on
from air65.tracks.circuit_race import CircuitRace

from .inputs import CIRCUIT_LOOK, GATES_TOLD, GUIDE_TOLD_M, PIPES_TOLD
from .policy import Body, Wants, policy_input, to_sticks
from .real import Conditions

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


class CircuitLink:
    """Everything between a policy and the drones: old pictures one way, late sticks the other, and
    a place and speed that are a little wrong.

    Each radio frame, call see() for what the policy is told, then send() its action and fly the
    sticks that come back.

    A policy that looks ahead makes up for the delays before it is told anything. Nothing here
    works that out, so for such a policy there are none. Nor does anything here work out what a
    drone is like, so a policy that wants to know that can't fly on a link.
    """

    def __init__(
        self, race: CircuitRace, wants: Wants, conditions: Conditions, seed: int = 0
    ) -> None:
        if wants.knows_itself:
            raise ValueError("this policy wants to know its own drone, so it only flies by camera")
        if wants.looks_ahead:
            conditions = replace(
                conditions, video_frames=(0, 0), video_jitter=0.0, stick_frames=(0, 0)
            )
        self.race, self.history, self.conditions = race, wants.history, conditions
        n, sim = race.sim.n, race.sim
        self.random = torch.Generator(device=sim.device).manual_seed(seed)
        kept = max(self.history, conditions.stick_frames[1] + 1)
        self.actions = sim.position.new_zeros(n, kept, 4)  # newest first
        self.looks = sim.position.new_zeros(n, conditions.video_frames[1] + 2, CIRCUIT_LOOK)
        self.video_delay = torch.zeros(n, dtype=torch.long, device=sim.device)
        self.stick_delay = torch.zeros(n, dtype=torch.long, device=sim.device)
        self.fresh = torch.ones(n, dtype=torch.bool, device=sim.device)
        self._update = torch.compile(self._refresh) if sim.device.type == "cuda" else self._refresh
        self.off = torch.zeros_like(sim.position)
        self.wander = torch.zeros(n, 6).to(sim.position)
        self.exact = conditions.gate_off_m == 0.0
        self.forget(self.fresh)

    @torch.no_grad()
    def forget(self, mask: Tensor) -> None:
        """Call for drones that have been put back: they get new delays and errors."""
        c, sim = self.conditions, self.race.sim
        n, device = sim.n, sim.device

        def delay(few_many: tuple[int, int], old: Tensor) -> Tensor:
            few, many = few_many
            new = torch.randint(few, many + 1, (n,), generator=self.random, device=device)
            return torch.where(mask, new, old)

        self.video_delay = delay(c.video_frames, self.video_delay)
        self.stick_delay = delay(c.stick_frames, self.stick_delay)
        off = PLACE_OFF_M * self._normal(3) * (not self.exact)
        self.off = torch.where(mask[:, None], off, self.off)
        self.wander = self.wander.masked_fill(mask[:, None], 0.0)
        self.actions = self.actions.masked_fill(mask[:, None, None], 0.0)
        self.fresh = self.fresh | mask

    def _normal(self, size: int) -> Tensor:
        like = self.race.sim.position
        return torch.randn(len(like), size, generator=self.random, device=like.device)

    @torch.no_grad()
    def see(self) -> Tensor:
        """What the policy is told now: an old picture, and the actions it has sent lately."""
        if not self.exact:
            keep = math.exp(-self.race.sim.stick_dt / WANDERS_S)
            self.wander = keep * self.wander + math.sqrt(1 - keep**2) * self._normal(6)
        late = torch.rand(self.race.sim.n, generator=self.random, device=self.race.sim.device)
        return self._update(late)

    def _refresh(self, late: Tensor) -> Tensor:
        new = self._look()[:, None]
        older = torch.where(self.fresh[:, None, None], new, self.looks[:, :-1])
        self.looks = torch.cat((new, older), 1)
        self.fresh = torch.zeros_like(self.fresh)
        age = self.video_delay + (late < self.conditions.video_jitter)
        seen = self.looks.gather(1, age[:, None, None].expand(-1, 1, CIRCUIT_LOOK))[:, 0]
        return policy_input(seen, self.actions[:, : self.history])

    def _look(self) -> Tensor:
        """What a picture taken now would tell the policy, errors and all."""
        sim = self.race.sim
        place = sim.position + self.off + PLACE_WANDERS_M * self.wander[:, :3]
        speed = sim.velocity + SPEED_WANDERS_MPS * self.wander[:, 3:]
        return circuit_look(self.race.mine, sim, self.race.next_gate, place, speed)

    @torch.no_grad()
    def send(self, action: Tensor) -> Tensor:
        """Takes the policy's action and returns the sticks that reach the drones now."""
        self.actions = torch.cat((action.clamp(-2.0, 2.0)[:, None], self.actions[:, :-1]), 1)
        late = self.stick_delay[:, None, None].expand(-1, 1, 4)
        return to_sticks(self.actions.gather(1, late)[:, 0])
