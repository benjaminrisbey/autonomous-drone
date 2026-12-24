"""Tracks: gates in a room, flown in order and round again, and a smooth line through them.

A gate is a square board with a square hole, standing upright. Its legs are not modelled.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import NamedTuple, Self

import torch
from torch import Tensor

from air65.physics import quat

MAX_GATES = 6
FAR_BELOW_M = 1000.0  # where the unused gates of a short track are kept, out of everyone's way

# What makes a random track fair to fly.
GATES_APART_M = 1.6
TIGHTEST_TURN_M = 0.6
LINE_TO_WALL_M = 0.5
LINE_TO_OTHER_GATES_M = 0.85  # from their middles; a board's corner is 0.42 m from its middle
CHECKS_PER_TRACK = 288


def curve(p0: Tensor, d0: Tensor, p1: Tensor, d1: Tensor, u: Tensor) -> tuple[Tensor, ...]:
    """A cubic curve that leaves p0 in direction d0 and reaches p1 in direction d1: where it is at
    u, from 0 to 1, and its first and second derivatives."""
    # 1.1 makes the line through four gates on a circle nearly a circle.
    reach = 1.1 * (p1 - p0).norm(dim=-1, keepdim=True)
    t0, t1 = d0 * reach, d1 * reach
    c2 = 3 * (p1 - p0) - 2 * t0 - t1
    c3 = 2 * (p0 - p1) + t0 + t1
    u = u[..., None]
    return (
        p0 + u * (t0 + u * (c2 + u * c3)),
        t0 + u * (2 * c2 + 3 * u * c3),
        2 * c2 + 6 * u * c3,
    )


class Motion(NamedTuple):
    """How a point moves that goes along a curve at a steady pace."""

    turn: Tensor  # (n,), how fast the curve's own parameter goes, per second
    along: Tensor  # (n, 3), unit
    velocity: Tensor  # (n, 3)
    accel: Tensor  # (n, 3), square to the curve
    yaw_rate: Tensor  # (n,), if it faces along the curve


def follow(first: Tensor, second: Tensor, pace: Tensor) -> Motion:
    """The motion at `pace` m/s (n,) where a curve has these derivatives (n, 3)."""
    length = first.norm(dim=-1).clamp(min=1e-3)
    turn = pace / length
    along = first / length[:, None]
    bend = second - (second * along).sum(-1, keepdim=True) * along
    yaw_rate = turn * (first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]) / length**2
    return Motion(turn, along, first * turn[:, None], bend * (turn**2)[:, None], yaw_rate)


@dataclass(frozen=True)
class Room:
    """The room and its gates. x (north) runs along its length, and the origin is its middle.

    The sizes are placeholders until there is a real room to race in. Then measure that room and put
    its sizes here."""

    length_m: float = 10.0
    width_m: float = 7.0
    ceiling_m: float = 2.5
    clearance_m: float = 1.5  # between the walls and the ellipse the gates stand in
    gate_opening_m: float = 0.40
    gate_board_m: float = 0.60

    def with_gates(self, opening_m: float) -> "Room":
        """The same room with gates of this opening, and boards as wide around it as before."""
        border = self.gate_board_m - self.gate_opening_m
        return replace(self, gate_opening_m=opening_m, gate_board_m=opening_m + border)

    def __post_init__(self) -> None:
        if not 0 < self.gate_opening_m < self.gate_board_m:
            raise ValueError("a gate needs an opening, and a board around it")
        if min(self.length_m, self.width_m) <= 2 * self.clearance_m:
            raise ValueError("the room is too narrow for that clearance")
        if self.ceiling_m < 1.6:
            raise ValueError("the ceiling is too low")

    @property
    def reach(self) -> tuple[float, float]:
        """Half-axes of the ellipse the gates stand in."""
        return self.length_m / 2 - self.clearance_m, self.width_m / 2 - self.clearance_m


class Tracks:
    """n tracks of up to MAX_GATES gates each.

    A place on a track's line is a phase: 0 is at gate 0, 1.5 is halfway from gate 1 to gate 2.
    """

    def __init__(self, room: Room, middles: Tensor, headings: Tensor, count: Tensor) -> None:
        self.room = room
        self.middles = middles  # (n, MAX_GATES, 3), world
        self.headings = headings  # (n, MAX_GATES), the way a drone flies through, rad
        self.count = count  # (n,), how many of them are used

    def __len__(self) -> int:
        return len(self.count)

    @property
    def ahead(self) -> Tensor:
        return torch.stack((torch.cos(self.headings), torch.sin(self.headings)), -1)

    def to(self, device: str | torch.device) -> "Tracks":
        own = self.middles, self.headings, self.count
        return Tracks(self.room, *(x.to(device) for x in own))

    def pick(self, index: Tensor) -> Self:
        own = self.middles, self.headings, self.count
        return type(self)(self.room, *(x[index] for x in own))

    def corner_ways(self) -> Tensor:
        """From each gate's middle towards its opening's corners, (n, g, 4, 3): top left, top right,
        bottom right and bottom left. 1 is half the opening's width or height."""
        ahead = self.ahead
        right = torch.stack((-ahead[..., 1], ahead[..., 0], torch.zeros_like(ahead[..., 0])), -1)
        down = torch.zeros_like(right)
        down[..., 2] = 1.0
        signs = right.new_tensor([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
        return signs[:, :1] * right[..., None, :] + signs[:, 1:] * down[..., None, :]

    def corners(self) -> Tensor:
        """The corners of every opening, (n, g, 4, 3), in the order of corner_ways()."""
        return self.middles[..., None, :] + self.room.gate_opening_m / 2 * self.corner_ways()

    def gate_after(self, phase: Tensor) -> Tensor:
        """The first gate at or past this place on the line."""
        return torch.ceil(phase).long() % self.count

    def on_floor(self, phase: Tensor) -> tuple[Tensor, Tensor]:
        """Position and attitude for standing on the floor under the line, facing along it."""
        position, first, _ = self.line(phase)
        position = torch.cat((position[:, :2], torch.zeros_like(position[:, 2:])), -1)
        return position, quat.from_heading(torch.atan2(first[:, 1], first[:, 0]))

    def line(self, phase: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Where the line is at `phase`, (n,) or (n, k), and its first and second derivatives.

        It goes straight through the middle of every gate, and is a cubic curve in between.
        """
        many = phase.view(len(self), -1)
        leg = torch.floor(many)
        start = leg.long() % self.count[:, None]
        end = (start + 1) % self.count[:, None]

        def at(values: Tensor, gate: Tensor) -> Tensor:
            return values.gather(1, gate[..., None].expand(-1, -1, values.shape[-1]))

        p0, p1 = at(self.middles, start), at(self.middles, end)
        ahead = torch.cat((self.ahead, torch.zeros_like(self.middles[..., :1])), -1)
        position, first, second = curve(p0, at(ahead, start), p1, at(ahead, end), many - leg)
        if phase.dim() == 1:
            return position[:, 0], first[:, 0], second[:, 0]
        return position, first, second


def meet_gates(
    before: Tensor, after: Tensor, middles: Tensor, ahead: Tensor, room: Room, r: float
) -> tuple[Tensor, Tensor, Tensor]:
    """What a straight move from `before` to `after` (n, 3) does at each of g gates.

    The drone is a ball of radius r, so it hits a board if its middle comes within r of it.
    Returns, each (n, g): went cleanly through forwards, touched the board, and how far along the
    move (0 to 1) it met the gate's plane.
    """
    hole, edge = room.gate_opening_m / 2, room.gate_board_m / 2
    from_middle0, from_middle1 = before[:, None] - middles, after[:, None] - middles
    d0 = (from_middle0[..., :2] * ahead).sum(-1)
    d1 = (from_middle1[..., :2] * ahead).sum(-1)
    forwards = (d0 < 0) & (d1 >= 0)
    crossed = forwards | ((d0 >= 0) & (d1 < 0))
    share = torch.where(crossed, -d0 / torch.where(crossed, d1 - d0, torch.ones_like(d0)), 0.0)

    def off_middle(offset: Tensor) -> Tensor:
        across = offset[..., 1] * ahead[..., 0] - offset[..., 0] * ahead[..., 1]
        return torch.maximum(across.abs(), offset[..., 2].abs())

    def on_board(off: Tensor) -> Tensor:
        return (off > hole - r) & (off < edge + r)

    off = off_middle(from_middle0 + (from_middle1 - from_middle0) * share[..., None])
    beside = (d1.abs() < r) & on_board(off_middle(from_middle1))
    touched = (crossed & on_board(off)) | beside
    return forwards & (off <= hole - r), touched, share


def placed(room: Room, gates: Sequence[tuple[float, float, float, float]]) -> Tracks:
    """One track of gates that stand where someone has put them: how far each opening's middle is
    north and east of the room's middle and above the floor, in m, and the heading to fly through it
    with, in degrees."""
    if not 2 <= len(gates) <= MAX_GATES:
        raise ValueError(f"a track needs 2 to {MAX_GATES} gates, not {len(gates)}")
    middles = torch.zeros(1, MAX_GATES, 3)
    middles[..., 2] = FAR_BELOW_M
    headings = torch.zeros(1, MAX_GATES)
    for i, (north, east, height, heading_deg) in enumerate(gates):
        middles[0, i] = torch.tensor([north, east, -height])
        headings[0, i] = math.radians(heading_deg)
    return Tracks(room, middles, headings, torch.tensor([len(gates)]))


def oval(
    room: Room, device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32
) -> Tracks:
    """One track: four gates on an oval, 1 m up."""
    a, b = room.reach
    middles = torch.zeros(1, MAX_GATES, 3, dtype=torch.float64)
    middles[..., 2] = FAR_BELOW_M
    headings = torch.zeros(1, MAX_GATES, dtype=torch.float64)
    for i in range(4):
        angle = (i + 0.5) * math.pi / 2
        middles[0, i] = torch.tensor(
            [a * math.cos(angle), b * math.sin(angle), -min(1.0, room.ceiling_m / 2)]
        )
        headings[0, i] = math.atan2(b * math.cos(angle), -a * math.sin(angle))
    count = torch.tensor([4], device=device)
    return Tracks(room, middles.to(device, dtype), headings.to(device, dtype), count)


def random_tracks(
    room: Room,
    n: int,
    seed: int = 0,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    oval_share: float = 0.05,
) -> Tracks:
    """n tracks of three to MAX_GATES gates, each random one checked by is_fair().

    They are all loops round the room, either way round, never figures of eight. The first
    `oval_share` of them (at least one) are the oval.
    """
    random = torch.Generator(device=device).manual_seed(seed)
    ovals = min(n, max(1, round(n * oval_share)))
    parts = [oval(room, device, dtype).pick(torch.zeros(ovals, dtype=torch.long, device=device))]
    have = ovals
    for _ in range(1000):
        if have >= n:
            break
        tries = _guess(room, min(4096, 64 + 4 * (n - have)), random, device, dtype)
        good = tries.pick(is_fair(tries).nonzero()[: n - have, 0])
        parts.append(good)
        have += len(good)
    else:
        raise ValueError("this room is too small for random tracks")
    return Tracks(
        room,
        torch.cat([p.middles for p in parts]),
        torch.cat([p.headings for p in parts]),
        torch.cat([p.count for p in parts]),
    )


def _guess(
    room: Room, n: int, random: torch.Generator, device: str | torch.device, dtype: torch.dtype
) -> Tracks:
    def rand(*shape: int) -> Tensor:
        return torch.rand(n, *shape, generator=random, device=device, dtype=dtype)

    count = 3 + (rand() * (MAX_GATES - 2)).long().clamp(max=MAX_GATES - 3)
    slot = torch.arange(MAX_GATES, device=device).expand(n, -1)
    used = slot < count[:, None]
    way = torch.where(rand(1) < 0.5, -1.0, 1.0)
    turn = way * 2 * math.pi / count[:, None]
    angle = 2 * math.pi * rand(1) + turn * (slot + 0.5 * (rand(MAX_GATES) - 0.5))
    size = 0.5 + 0.5 * rand(MAX_GATES)
    a, b = room.reach
    low, high = 0.7, max(0.7, min(1.6, room.ceiling_m - 0.8))
    height = low + (high - low) * rand(MAX_GATES)
    middles = torch.stack((a * size * torch.cos(angle), b * size * torch.sin(angle), -height), -1)

    # Each gate faces from the one before towards the one after, give or take 20 degrees.
    def neighbour(step: int) -> Tensor:
        index = (slot + step) % count[:, None]
        return middles.gather(1, index[..., None].expand(-1, -1, 3))

    along = neighbour(1) - neighbour(-1)
    twist = math.radians(20) * (2 * rand(MAX_GATES) - 1)
    headings = torch.atan2(along[..., 1], along[..., 0]) + twist
    unused = torch.tensor([0.0, 0.0, FAR_BELOW_M], device=device, dtype=dtype)
    middles = torch.where(used[..., None], middles, unused)
    return Tracks(room, middles, torch.where(used, headings, 0.0), count)


def is_fair(tracks: Tracks) -> Tensor:
    """Whether each track's line can be flown: through every gate once, with room to spare."""
    n, room = len(tracks), tracks.room
    middles, count = tracks.middles, tracks.count[:, None]
    slot = torch.arange(MAX_GATES, device=middles.device)
    both = (slot < count)[:, None] & (slot < count)[:, :, None] & (slot[:, None] != slot)
    between = (middles[:, None, :, :2] - middles[:, :, None, :2]).norm(dim=-1)
    good = (between.masked_fill(~both, torch.inf) > GATES_APART_M).all(-1).all(-1)

    share = torch.linspace(0, 1, CHECKS_PER_TRACK + 1, device=middles.device, dtype=middles.dtype)
    phase = 0.5 + share * count
    line, first, second = tracks.line(phase)
    bend = torch.linalg.cross(first, second).norm(dim=-1) / first.norm(dim=-1) ** 3
    good &= (bend < 1 / TIGHTEST_TURN_M).all(-1)
    walls = torch.tensor([room.length_m, room.width_m]).to(line) / 2 - LINE_TO_WALL_M
    good &= (line[..., :2].abs() < walls).all(-1).all(-1)

    leg = torch.floor(phase).long() % count
    other = (slot != leg[..., None]) & (slot != ((leg + 1) % count)[..., None])
    distance = (line[:, :, None] - middles[:, None]).norm(dim=-1)
    good &= (distance.masked_fill(~other, torch.inf) > LINE_TO_OTHER_GATES_M).all(-1).all(-1)

    def each_move(values: Tensor) -> Tensor:
        return values.repeat_interleave(CHECKS_PER_TRACK, 0)

    through, touched, _ = meet_gates(
        line[:, :-1].reshape(-1, 3),
        line[:, 1:].reshape(-1, 3),
        each_move(middles),
        each_move(tracks.ahead),
        room,
        r=0.1,
    )
    good &= through.view(n, -1).sum(-1) == tracks.count
    return good & ~touched.view(n, -1).any(-1)
