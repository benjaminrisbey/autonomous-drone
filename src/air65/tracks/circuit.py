"""Circuits: race tracks built from plastic pipes, with coloured joints where the pipes meet.

A gate here is a flat, rectangular patch of air that has to be crossed one way. Pipes bound some of
its sides, and the others are open. The same patch can come up more than once in a lap, and gates
can lie flat, to be dived through.

circuits.json has the layouts of real race tracks (racegow.com), measured in lengths of one 24-inch
pipe, with z up. The positions come from GeddyV's track previews at racegow.geddyv.lt. Each has a
rough line to fly, the guide, which says which way round everything goes. Where a preview lets
people choose between two gates, over a post or beside it, the layout has the one that the
preview's own line goes through.

It also has three of our own to start with, which nobody races and which have no records: a box of
12 pipes to fly through, an orbit round that box, whose gates are only air, and a clover, which goes
through the box from each of its four sides.

A flight starts and ends on one spot on the floor. A layout can say where: "start" has the spot
"at", and the way the nose is "facing" there. Without it, that is under the first point of the
guide, facing along it. "slow_from_m" says how far along the guide a race best ends after its last
lap, to fly slowly back to the start from there; without it, that is at gate 0. "leave_at_m" says
how far along it has slowed down and leaves the guide, straight for the start; without it, it flies
round the guide to there.
"""

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
from functools import cache
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional

from .course import FAR_BELOW_M, Room

type Layout = dict[str, Any]  # one circuit, as circuits.json has it
type Nested = Sequence[float] | Sequence[Nested]  # numbers in a list, or lists of those

LAYOUTS = Path(__file__).with_name("circuits.json")
PIPE_M = 0.6096  # from joint to joint
PIPE_RADIUS_M = 0.0107  # half-inch PVC pipe
JOINT_RADIUS_M = 0.017
AT_JOINT_M = 0.05  # what is this near a joint is held by it
MARGIN_M = 1.5  # free air round the pipes, up to the walls
CEILING_M = 2.6
GUIDE_POINTS = 512  # in a lap
LEG_POINTS = 48  # on the stretch of guide up to each gate

# Which way a gate's width, height and front point, by the axis it faces along.
_AXES = {
    "x": ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
    "y": ((1, 0, 0), (0, 0, 1), (0, 1, 0)),
    "z": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
}


def nearest_on(point: Tensor, start: Tensor, end: Tensor) -> tuple[Tensor, Tensor]:
    """The nearest place to `point` on the straight line from `start` to `end`, and how far along
    the line it is, from 0 to 1. All (..., 3)."""
    line = end - start
    share = ((point - start) * line).sum(-1) / line.square().sum(-1).clamp(min=1e-12)
    share = share.clamp(0.0, 1.0)
    return start + line * share[..., None], share


def at_gate(values: Tensor, gate: Tensor) -> Tensor:
    """values[i, gate[i]] for each drone i."""
    shape = (-1, 1, *values.shape[2:])
    return values.gather(1, gate.view(-1, *[1] * (values.dim() - 1)).expand(shape))[:, 0]


@dataclass(frozen=True)
class Circuits:
    """c circuits, in world axes (north, east, down) and metres.

    They have up to g gates, p pipes and j joints. Shorter lists of gates repeat the last one, and
    `gates` says how many a lap has. Spare pipes and joints are far below the floor, so that a
    circuit is the same to a drone whichever others it is loaded with.
    """

    gates: Tensor  # (c,)
    middle: Tensor  # (c, g, 3)
    front: Tensor  # (c, g, 3), the way to fly through, length 1
    across: Tensor  # (c, g, 3), from the middle to the edge at one side
    upright: Tensor  # (c, g, 3), and to the edge at the top
    pipes: Tensor  # (c, p, 2, 3), both ends
    joints: Tensor  # (c, j, 3)
    holds: Tensor  # (c, p, 2), which joint each end of a pipe moves with
    around: Tensor  # (c, g, j), the share that each joint has in where the middle of a gate is
    guide: Tensor  # (c, GUIDE_POINTS, 3), evenly spaced round a lap, starting before gate 0
    lap_m: Tensor  # (c,), the length of the guide
    gate_at: Tensor  # (c, g), how far along the guide each gate is, m
    legs: Tensor  # (c, g, LEG_POINTS, 3), the guide from the gate before up to each gate
    leg_m: Tensor  # (c, g), the length of that
    start: Tensor  # (c, 3), the spot on the floor where a flight starts and ends
    facing: Tensor  # (c,), the heading there, rad
    slow_from: Tensor  # (c,), how far along the guide a race may best end, m
    leave_at: Tensor  # (c,), and where it then leaves it, straight for the start; inf: nowhere
    low: Tensor  # (c, 3), one corner of the room
    high: Tensor  # (c, 3), the opposite one

    def __len__(self) -> int:
        return len(self.gates)

    def pick(self, index: Tensor) -> "Circuits":
        return Circuits(*(getattr(self, f.name)[index] for f in fields(self)))

    def to(self, device: str | torch.device) -> "Circuits":
        return Circuits(*(getattr(self, f.name).to(device) for f in fields(self)))

    def room(self) -> Room:
        """One that all of them fit in."""
        reach = torch.maximum(self.high, -self.low).amax(0)
        return Room(2 * reach[0].item(), 2 * reach[1].item(), CEILING_M)

    def on_guide(self, along_m: Tensor) -> Tensor:
        """Where the guide is this far into a lap: (c, k) metres to (c, k, 3)."""
        place = along_m / self.lap_m[:, None] * GUIDE_POINTS
        whole = torch.floor(place)
        first = whole.long() % GUIDE_POINTS

        def at(index: Tensor) -> Tensor:
            return self.guide.gather(1, index[..., None].expand(-1, -1, 3))

        start, end = at(first), at((first + 1) % GUIDE_POINTS)
        return start + (end - start) * (place - whole)[..., None]

    def standing(self, joints: Tensor) -> "Circuits":
        """The same circuits as they really stand, with their joints (c, j, 3) here. The ends of
        the pipes and the middles of the gates move with the joints there."""
        if joints.shape != self.joints.shape:
            raise ValueError(f"{joints.shape[-2]} joints don't belong to this circuit")
        moved = joints - self.joints
        ends = self.holds.flatten(1)[..., None].expand(-1, -1, 3)
        return replace(
            self,
            joints=joints,
            pipes=self.pipes + moved.gather(1, ends).view_as(self.pipes),
            middle=self.middle + self.around @ moved,
        )

    # For these, circuit i is the one that drone i flies.

    def past(self, along: Tensor, passed: Tensor, position: Tensor) -> Tensor:
        """Whether a drone that has passed this many gates of a lap is `along` metres into it."""
        slot = torch.arange(self.gate_at.shape[1], device=along.device)
        before = ((self.gate_at <= along[:, None]) & (slot < self.gates[:, None])).sum(-1)
        gate = before % self.gates
        there = at_gate(self.gate_at, gate) + self.lap_m * (before == self.gates)
        near = self.left(position, gate) <= there - along
        return (passed > before) | ((passed == before) & near)

    def left(self, position: Tensor, gate: Tensor) -> Tensor:
        """Metres to go along the guide to this gate, from the nearest place on its last leg."""
        leg = at_gate(self.legs, gate)
        pieces = leg.shape[1] - 1
        near, share = nearest_on(position[:, None], leg[:, :-1], leg[:, 1:])
        distance = (near - position[:, None]).square().sum(-1)
        piece = distance.argmin(-1, keepdim=True)
        done = (piece + share.gather(1, piece))[:, 0] / pieces
        return (1 - done) * at_gate(self.leg_m, gate)

    def through(self, gate: Tensor, before: Tensor, after: Tensor) -> tuple[Tensor, Tensor]:
        """Whether a move goes through this gate the right way, and what share of the move comes
        before that."""
        middle, front = at_gate(self.middle, gate), at_gate(self.front, gate)
        was = ((before - middle) * front).sum(-1)
        now = ((after - middle) * front).sum(-1)
        crossed = (was < 0) & (now >= 0)
        share = torch.where(crossed, was / torch.where(crossed, was - now, 1.0), 0.0)
        there = before + (after - before) * share[:, None] - middle
        for side in (self.across, self.upright):
            half = at_gate(side, gate)
            crossed = crossed & ((there * half).sum(-1).abs() <= half.square().sum(-1))
        return crossed, share


@cache
def _layouts() -> dict[str, Layout]:
    return json.loads(LAYOUTS.read_text(encoding="utf-8"))


def names() -> list[str]:
    return list(_layouts())


def races() -> list[str]:
    """The names of the real race tracks, without the ones to start with."""
    return [name for name, layout in _layouts().items() if layout["records"]]


def about(name: str) -> dict[str, Any]:
    """Its title, how many gates a lap has, and its records: the best times known for three laps
    in a row, s, by who flew them."""
    layout = _layouts()[name]
    return {
        "title": layout["title"],
        "gates": len(layout["gates"]),
        "records": layout["records"],
    }


def drawn() -> dict[str, Layout]:
    """What a drawing of each circuit needs, by its title: the pipes and the guide, as the layout
    has them, in pipe lengths with z up."""
    return {
        layout["title"]: {"pipes": layout["pipes"], "guide": layout["guide"]}
        for layout in _layouts().values()
    }


def load(chosen: list[str]) -> Circuits:
    """The circuits with these names, as float32 on the CPU."""
    return together(built(chosen))


def built(chosen: list[str]) -> list[dict[str, Tensor]]:
    return [build(name, _layouts()[name]) for name in chosen]


def world(points: Nested) -> Tensor:
    """From a layout's pipe lengths with z up to metres with z down, without mirroring it."""
    return torch.tensor(points, dtype=torch.float64) * PIPE_M * torch.tensor([1.0, -1.0, -1.0])


def smooth_loop(points: Tensor, samples: int = 200) -> Tensor:
    """A closed curve through the points: a centripetal Catmull-Rom spline, `samples` for each."""
    before, start, end, after = (points.roll(shift, 0) for shift in (1, 0, -1, -2))

    def gap(a: Tensor, b: Tensor) -> Tensor:
        return (b - a).norm(dim=-1, keepdim=True).sqrt()

    d0, d1, d2 = gap(before, start), gap(start, end), gap(end, after)
    leave = ((start - before) / d0 - (end - before) / (d0 + d1) + (end - start) / d1) * d1
    arrive = ((end - start) / d1 - (after - start) / (d1 + d2) + (after - end) / d2) * d1
    u = (torch.arange(samples, dtype=points.dtype) / samples)[:, None, None]
    c2 = 3 * (end - start) - 2 * leave - arrive
    c3 = 2 * (start - end) + leave + arrive
    return (start + u * (leave + u * (c2 + u * c3))).transpose(0, 1).flatten(0, 1)


def resample(line: Tensor, count: int) -> tuple[Tensor, Tensor]:
    """`count` points evenly spaced along an open line (k, 3), ends included, and its length."""
    along = torch.cat((torch.zeros(1).to(line), (line[1:] - line[:-1]).norm(dim=-1).cumsum(0)))
    want = torch.linspace(0, 1, count).to(line) * along[-1]
    i = torch.searchsorted(along, want).clamp(1, len(line) - 1)
    share = ((want - along[i - 1]) / (along[i] - along[i - 1]).clamp(min=1e-12)).clamp(0, 1)
    return line[i - 1] + (line[i] - line[i - 1]) * share[:, None], along[-1]


def crossings(line: Tensor, middle: Tensor, axes: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Where a line (k, 3) goes through a rectangle, whose axes are half its width, half its height
    and its front: the index before each crossing, the share of the way to the next, and 1 or -1 for
    which way through."""
    off = line - middle
    ahead = off @ axes[2]
    i = ((ahead[:-1] < 0) != (ahead[1:] < 0)).nonzero()[:, 0]
    share = ahead[i] / (ahead[i] - ahead[i + 1])
    there = off[i] + (off[i + 1] - off[i]) * share[:, None]
    inside = ((there @ axes[:2].T).abs() <= axes[:2].square().sum(-1)).all(-1)
    return i[inside], share[inside], torch.where(ahead[i] < 0, 1.0, -1.0)[inside]


def _held(pipes: Tensor, joints: Tensor) -> Tensor:
    """Which of the joints (j, 3) each end of the pipes (p, 2, 3) moves with: the one that is there,
    and at a loose end the one at the other end."""
    apart, nearest = torch.cdist(pipes, joints[None]).min(-1)
    held = apart < AT_JOINT_M
    if not held.any(-1).all():
        raise ValueError("a pipe has no joint at either end")
    return torch.where(held, nearest, nearest.flip(1))


def _around(middle: Tensor, axes: Tensor, joints: Tensor) -> Tensor:
    """The share (g, j) that each joint has in where the middle (g, 3) of a gate is. Those round it
    are in its plane and on one of its sides, and share alike. A gate of nothing but air goes along
    with all there are."""
    size = axes.norm(dim=-1, keepdim=True)
    off = torch.einsum("gjx,gax->gja", joints - middle[:, None], axes / size).abs()
    outside = (off[..., :2] - size[:, None, :2, 0]).amax(-1).abs()
    around = ((off[..., 2] < AT_JOINT_M) & (outside < AT_JOINT_M)).to(off)
    around = torch.where(around.any(-1, keepdim=True), around, 1.0)
    return around / around.sum(-1, keepdim=True)


def _start(layout: Layout, guide: Tensor) -> tuple[Tensor, Tensor]:
    """The spot on the floor and the heading that a flight starts and ends with. Whoever flies past
    the pipes, not through them, would see none of them if it faced along the guide."""
    if told := layout.get("start"):
        at, way = world([*told["at"], 0.0]), world([*told["facing"], 0.0])
    else:
        at, way = guide[0] * guide.new_tensor([1.0, 1.0, 0.0]), guide[1] - guide[0]
    return at, torch.atan2(way[1], way[0])


def build(name: str, layout: Layout) -> dict[str, Tensor]:
    pipes, joints = world(layout["pipes"]), world(layout["joints"])
    middle = world([gate["middle"] for gate in layout["gates"]])
    axes = world([_AXES[gate["faces"]] for gate in layout["gates"]]) / PIPE_M
    size = torch.tensor([gate["size"] for gate in layout["gates"]], dtype=torch.float64)
    axes[:, :2] *= size[..., None] * PIPE_M / 2

    # The guide goes through the gates in order, which says where along it each one is.
    lap = smooth_loop(world(layout["guide"]))
    line = torch.cat((lap, lap[:1]))
    along = torch.cat((torch.zeros(1), (line[1:] - line[:-1]).norm(dim=-1).cumsum(0)))
    reached, gate_at, ways = -1, [], []
    for number, (centre, gate_axes) in enumerate(zip(middle, axes, strict=True)):
        index, share, way = crossings(line, centre, gate_axes)
        later = (index > reached).nonzero()[:, 0]
        if not len(later):
            raise ValueError(f"the guide of {name} misses gate {number}")
        first = later[0]
        reached = int(index[first])
        gate_at.append(along[reached] + share[first] * (along[reached + 1] - along[reached]))
        ways.append(way[first])
    at, front = torch.stack(gate_at), axes[:, 2] * torch.stack(ways)[:, None]

    twice = torch.cat((line, lap[1:], lap[:1]))
    twice_along = torch.cat((along, along[1:] + along[-1]))
    legs, leg_m = [], []
    for i in range(len(at)):
        start, end = at[i - 1], at[i]
        if end <= start:
            end = end + along[-1]
        on_leg = twice[(twice_along > start) & (twice_along < end)]
        leg, length = resample(on_leg, LEG_POINTS)
        legs.append(leg)
        leg_m.append(length)
    room = torch.cat((pipes.flatten(0, 1), lap))
    low, high = room.amin(0) - MARGIN_M, room.amax(0) + MARGIN_M
    low[2], high[2] = -CEILING_M, 0.0
    guide = resample(line, GUIDE_POINTS + 1)[0][:-1]
    start, facing = _start(layout, guide)
    return {
        "gates": torch.tensor(len(middle)),
        "middle": middle,
        "front": front,
        "across": axes[:, 0],
        "upright": axes[:, 1],
        "pipes": pipes,
        "joints": joints,
        "holds": _held(pipes, joints),
        "around": _around(middle, axes, joints),
        "guide": guide,
        "lap_m": along[-1],
        "gate_at": at,
        "legs": torch.stack(legs),
        "leg_m": torch.stack(leg_m),
        "start": start,
        "facing": facing,
        "slow_from": torch.tensor(layout.get("slow_from_m", float(at[0]))),
        "leave_at": torch.tensor(layout.get("leave_at_m", math.inf)),
        "low": low,
        "high": high,
    }


def together(built: list[dict[str, Tensor]]) -> Circuits:
    """Puts circuits of different sizes in the same tensors, with spares at the end of the lists."""

    most_joints = max(len(one["joints"]) for one in built)

    def stack(name: str) -> Tensor:
        parts = [one[name] for one in built]
        if name == "gates":
            return torch.stack(parts)
        if name in ("start", "facing", "slow_from", "leave_at"):
            return torch.stack(parts).float()
        if name == "around":
            parts = [functional.pad(part, (0, most_joints - part.shape[1])) for part in parts]
        if parts[0].dim() and name not in ("guide", "low", "high"):
            most = max(len(part) for part in parts)
            below = FAR_BELOW_M if name in ("pipes", "joints") else 0.0
            down = torch.tensor([0.0, 0.0, below]).to(parts[0]) if below else 0
            spares = [(p[-1:] + down).expand(most - len(p), *p.shape[1:]) for p in parts]
            parts = [torch.cat(both) for both in zip(parts, spares, strict=True)]
        together = torch.stack(parts)
        return together if name == "holds" else together.float()

    return Circuits(**{f.name: stack(f.name) for f in fields(Circuits)})
