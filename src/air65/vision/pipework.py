"""Pipes and their coloured joints, as the camera sees them.

The joints are what the drone steers by. A pipe is hardly wider than a pixel from across the room,
and looks the same all along, but a joint is one spot in a colour that few rooms have.
"""

import math
from dataclasses import dataclass, fields
from typing import Self

import torch
from torch import Tensor

from air65.tracks.circuit import JOINT_RADIUS_M, PIPE_M, PIPE_RADIUS_M, Circuits

from .camera import Lens, View
from .real_rooms import RealScene
from .render import FAR, Corners, Scene, nearest

MAGENTA = (0.85, 0.02, 0.42)  # of white light, how much it sends back
FAIR_PX = 1.5  # a joint that looks smaller than this isn't asked for, nor held against the detector
NEAREST_M = 0.02
GROUP = 6  # pipes or joints drawn at once
LATTICE = (4, 4, 3)  # places where random pipes can meet
MOST_PIPES, MOST_JOINTS = 20, 24


@dataclass(frozen=True)
class Pipework:
    """What stands in b rooms. The Renderer takes this in place of gates."""

    pipes: Tensor  # (b, p, 2, 3), both ends
    joints: Tensor  # (b, j, 3), where some may be the same
    plastic: Tensor  # (b, 3), the pipes' colour
    paint: Tensor  # (b, 3), the joints' colour
    sleeve_m: Tensor  # (b,), how far along the pipes a joint reaches

    def pick(self, index: Tensor) -> Self:
        return type(self)(*(getattr(self, f.name)[index] for f in fields(self)))

    def nearest(self, start: Tensor, way: Tensor) -> Tensor:
        """The first thing that meet() says, but all at once: quicker for a few rays, and too large
        for whole pictures."""
        start, way = start[:, :, None], way[:, :, None]
        pipe = _on_pipe(self.pipes[:, None], start, way)[0].amin(-1)
        joint = _round(start - self.joints[:, None], way, JOINT_RADIUS_M)[0].amin(-1)
        return torch.minimum(pipe, joint)

    def meet(self, start: Tensor, way: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """How far rays (b, k, 3) get before they meet a pipe or joint, in lengths of `way`, its
        normal there and its colour."""
        met = (
            torch.full_like(way[..., 0], FAR),
            torch.zeros_like(way),
            torch.zeros_like(way[..., 0], dtype=torch.bool),
        )
        # A few at a time: a single program for all of them would take minutes to compile.
        for pipes in _in_groups(self.pipes):
            met = _meet_pipes(met, pipes, self.sleeve_m, start, way)
        for joints in _in_groups(self.joints):
            met = _meet_joints(met, joints, start, way)
        best, normal, painted = met
        colour = torch.where(painted[..., None], self.paint[:, None], self.plastic[:, None])
        return best, normal, colour


def _on_pipe(pipe: Tensor, start: Tensor, way: Tensor) -> tuple[Tensor, ...]:
    """When rays first meet pipes (..., 2, 3), FAR if never, where that is from the pipe's middle
    line, how far along the pipe, and the pipe's length."""
    end = pipe[..., 0, :]
    line = pipe[..., 1, :] - end
    length = line.norm(dim=-1, keepdim=True)
    line = line / length
    off = start - end
    along, speed = ((v * line).sum(-1, keepdim=True) for v in (off, way))
    t, spot = _round(off - along * line, way - speed * line, PIPE_RADIUS_M)
    place, length = along[..., 0] + speed[..., 0] * t, length[..., 0]
    return torch.where((place > 0) & (place < length), t, FAR), spot, place, length


# How far each ray gets, the normal there, and whether that is a joint.
Met = tuple[Tensor, Tensor, Tensor]


def _in_groups(things: Tensor) -> tuple[Tensor, ...]:
    """(b, k, ...) in parts of GROUP, repeating the last to fill them up."""
    spare = -things.shape[1] % GROUP
    last = things[:, -1:].expand(-1, spare, *things.shape[2:])
    return torch.cat((things, last), 1).split(GROUP, 1)


@torch.compile
def _meet_pipes(met: Met, pipes: Tensor, sleeve_m: Tensor, start: Tensor, way: Tensor) -> Met:
    for pipe in pipes.unbind(1):
        met = _meet_pipe(met, pipe, sleeve_m, start, way)
    return met


@torch.compile
def _meet_joints(met: Met, joints: Tensor, start: Tensor, way: Tensor) -> Met:
    for joint in joints.unbind(1):
        met = _meet_joint(met, joint, start, way)
    return met


def _meet_pipe(met: Met, pipe: Tensor, sleeve_m: Tensor, start: Tensor, way: Tensor) -> Met:
    best, normal, painted = met
    t, spot, place, length = _on_pipe(pipe[:, None], start, way)
    sleeve = sleeve_m[:, None]
    hit = t < best
    return (
        torch.where(hit, t, best),
        torch.where(hit[..., None], spot / PIPE_RADIUS_M, normal),
        torch.where(hit, (place < sleeve) | (place > length - sleeve), painted),
    )


def _meet_joint(met: Met, joint: Tensor, start: Tensor, way: Tensor) -> Met:
    best, normal, painted = met
    t, spot = _round(start - joint[:, None], way, JOINT_RADIUS_M)
    hit = t < best
    return (
        torch.where(hit, t, best),
        torch.where(hit[..., None], spot / JOINT_RADIUS_M, normal),
        painted | hit,
    )


def _round(off: Tensor, way: Tensor, radius: float) -> tuple[Tensor, Tensor]:
    """When something at `off` from the middle, moving by `way`, first gets this near to it (FAR if
    never), and where it is then."""
    square = way.square().sum(-1).clamp(min=1e-12)
    # From its nearest point, not from where it starts: far less is lost to rounding.
    middle = -(off * way).sum(-1) / square
    side = off + way * middle[..., None]
    deep = radius**2 - side.square().sum(-1)
    t = middle - torch.sqrt(deep.clamp(min=0.0) / square)
    t = torch.where((deep > 0) & (t > NEAREST_M), t, FAR)
    return t, off + way * t[..., None]


def painted(pipes: Tensor, joints: Tensor, random: torch.Generator) -> Pipework:
    """Pipes in white or grey, and joints in some shade of magenta."""
    b, device = len(pipes), random.device

    def rand(*shape: int, low: float = 0.0, high: float = 1.0) -> Tensor:
        return low + (high - low) * torch.rand(b, *shape, generator=random, device=device)

    magenta = torch.tensor(MAGENTA, device=device)
    return Pipework(
        pipes,
        joints,
        plastic=rand(1, low=0.45, high=0.95) * rand(3, low=0.93, high=1.0),
        paint=(magenta * rand(1, low=0.6, high=1.1) + rand(3, low=-0.02, high=0.08)).clamp(0, 1),
        sleeve_m=rand(low=0.015, high=0.05),
    )


def of_circuits(circuits: Circuits, random: torch.Generator) -> Pipework:
    return painted(circuits.pipes, circuits.joints, random)


def random_pipework(b: int, random: torch.Generator) -> Pipework:
    """Pipes put together anyhow, though always at right angles and from floor to head height."""
    device = random.device
    grid = torch.cartesian_prod(*(torch.arange(k, device=device) for k in LATTICE))
    first, second = [], []
    number = torch.arange(len(grid), device=device).view(LATTICE)
    for axis in range(3):
        count = LATTICE[axis] - 1
        first.append(number.narrow(axis, 0, count).flatten())
        second.append(number.narrow(axis, 1, count).flatten())
    pairs = torch.stack((torch.cat(first), torch.cat(second)), -1)  # every place for a pipe

    chosen = torch.rand(b, len(pairs), generator=random, device=device).topk(MOST_PIPES).indices
    count = torch.randint(5, MOST_PIPES + 1, (b, 1), generator=random, device=device)
    order = torch.arange(MOST_PIPES, device=device)
    chosen = torch.where(order < count, chosen, chosen[:, :1])
    ends = pairs[chosen]  # (b, p, 2)
    used = torch.zeros(b, len(grid), device=device).scatter_(1, ends.flatten(1), 1.0)
    order = torch.rand(used.shape, generator=random, device=device)
    nodes = (used + 0.5 * order).topk(MOST_JOINTS).indices
    nodes = torch.where(used.gather(1, nodes) > 0, nodes, nodes[:, :1])

    turn = 2 * math.pi * torch.rand(b, 1, generator=random, device=device)
    c, s = torch.cos(turn), torch.sin(turn)
    x = (grid[:, 0] - (LATTICE[0] - 1) / 2) * PIPE_M
    y = (grid[:, 1] - (LATTICE[1] - 1) / 2) * PIPE_M
    z = (-grid[:, 2] * PIPE_M).expand(b, -1)
    places = torch.stack((c * x - s * y, s * x + c * y, z), -1)  # (b, nodes, 3)
    row = torch.arange(b, device=device)
    return painted(places[row[:, None, None], ends], places[row[:, None], nodes], random)


@torch.no_grad()
def find_joints(
    scene: Scene | RealScene | None, pipework: Pipework, view: View, lens: Lens
) -> Corners:
    """Where the joints are in the pictures: like gates that have one corner each, in the middle."""
    joints = pipework.joints
    spot, inside, time = view.find(joints, lens)
    start = view.position[:, None] + view.velocity[:, None] * time[..., None]
    way = joints - start
    distance = way.norm(dim=-1)
    free = nearest(scene, pipework, start, way) * distance > distance - 1.5 * JOINT_RADIUS_M
    same = (joints[:, :, None] == joints[:, None]).all(-1)
    again = same.tril(-1).any(-1)  # already listed
    size = 2 * JOINT_RADIUS_M / distance.clamp(min=0.05) * lens.pixels_per_rad(joints)
    return Corners(
        spot[:, :, None],
        (inside & free & ~again)[..., None],
        spot,
        size,
        distance,
        size >= FAIR_PX,
    )
