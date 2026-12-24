"""Draws what the drones' cameras see, on the GPU, by following a ray for every pixel.

Every picture gets its own made-up room: walls with patterns, posters and frames, furniture and
lamps, so that the detector learns gates and not one room.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from air65.tracks.course import Room, Tracks

from .camera import HEIGHT, WIDTH, Lens, View
from .real_rooms import RealScene

if TYPE_CHECKING:
    from .pipework import Pipework

BOXES = 6  # pieces of furniture
POSTERS = 4  # on each wall, the floor and the ceiling
LEG_M = 0.025
SMALL_PX = 5.0  # an opening that looks smaller than this is too hard to find
FAR = 1e6

# Wall patterns, by their numbers: plain, stripes, checks, tiles, blotches, bricks, dots and waves.
# The last three are kept for testing, and never used in training.
FOR_TRAINING, FOR_TESTING = (0, 1, 2, 3, 4), (5, 6, 7)


@dataclass(frozen=True)
class Scene:
    """b made-up rooms. Surfaces 0 to 5 are the walls (-x, +x, -y, +y), ceiling and floor; the
    furniture comes after."""

    low: Tensor  # (b, 3), corners of the room
    high: Tensor
    box_middle: Tensor  # (b, BOXES, 3)
    box_half: Tensor
    box_turn: Tensor  # (b, BOXES), rad
    colours: Tensor  # (b, 6 + BOXES, 2, 3), between which its pattern goes
    pattern: Tensor  # (b, 6 + BOXES)
    size: Tensor  # (b, 6 + BOXES), of the pattern, m
    slant: Tensor  # (b, 6 + BOXES), rad
    poster_place: Tensor  # (b, 6, POSTERS, 4): middle and half size
    poster_colours: Tensor  # (b, 6, POSTERS, 2, 3): inside and frame
    poster_frame: Tensor  # (b, 6, POSTERS), its width, m
    gate_colours: Tensor  # (b, 2, 3): the board, and a stripe
    gate_stripe: Tensor  # (b,), share of the board's width, from the opening outwards
    lamps: Tensor  # (b, 2, 3)
    lamp_power: Tensor  # (b, 2, 3), each colour
    daylight: Tensor  # (b, 3), from everywhere

    def pick(self, some: Tensor) -> Scene:
        return Scene(*(getattr(self, f.name)[some] for f in fields(self)))


def random_scenes(b: int, room: Room, random: torch.Generator, testing: bool = False) -> Scene:
    """Rooms at least as big as `room`. `testing` ones look like none that training has."""
    device = random.device

    def rand(*shape: int, low: float = 0.0, high: float = 1.0) -> Tensor:
        return low + (high - low) * torch.rand(b, *shape, generator=random, device=device)

    def colour(*shape: int, vivid: float = 0.35) -> Tensor:
        grey = rand(*shape, 1, low=0.08, high=0.95)
        return (grey + vivid * (rand(*shape, 3) - 0.5) * 2 * rand(*shape, 1)).clamp(0.02, 1.0)

    half = torch.tensor([room.length_m / 2, room.width_m / 2], device=device)
    more = 4.0 * rand(4).square()
    low = torch.cat((-half - more[:, :2], -(room.ceiling_m + 1.5 * rand(1).square())), -1)
    high = torch.cat((half + more[:, 2:], torch.zeros(b, 1, device=device)), -1)

    # Furniture stands along the walls, some of it reaching a little way in.
    size = torch.cat((rand(BOXES, 2, low=0.1, high=0.8), rand(BOXES, 1, low=0.1, high=1.1)), -1)
    place = low[:, None, :2] + (high - low)[:, None, :2] * rand(BOXES, 2)
    side = torch.randint(0, 4, (b, BOXES), generator=random, device=device)
    in_a_bit = rand(BOXES, low=0.0, high=0.5)
    for i in range(2):
        place[..., i] = torch.where(side == 2 * i, low[:, None, i] + in_a_bit, place[..., i])
        place[..., i] = torch.where(side == 2 * i + 1, high[:, None, i] - in_a_bit, place[..., i])
    middle = torch.cat((place, -size[..., 2:]), -1)

    surfaces = 6 + BOXES
    first = colour(surfaces)
    # Many real walls have only a faint pattern.
    second = first + (colour(surfaces) - first) * rand(surfaces, 1).square()
    kinds = torch.tensor(FOR_TESTING if testing else FOR_TRAINING, device=device)
    pick = torch.randint(0, len(kinds), (b, surfaces), generator=random, device=device)

    span = (high - low)[:, [[1, 2], [1, 2], [0, 2], [0, 2], [0, 1], [0, 1]]]  # (b, 6, 2)
    start = low[:, [[1, 2], [1, 2], [0, 2], [0, 2], [0, 1], [0, 1]]]
    poster = torch.cat(
        (
            start[:, :, None] + span[:, :, None] * rand(6, POSTERS, 2),
            rand(6, POSTERS, 2, low=0.05, high=0.8) * (rand(6, POSTERS, 1) < 0.6),
        ),
        -1,
    )

    board = rand(3)
    board = board / board.amax(-1, keepdim=True) * rand(1, low=0.35, high=1.0)
    plain = colour(1)[:, 0]
    gate = torch.where(rand(1) < 0.75, board, plain)
    lamp_xy = low[:, None, :2] + (high - low)[:, None, :2] * rand(2, 2)
    lamp_z = low[:, None, 2:] + 0.3 + (0.0 if not testing else 1.0) * rand(2, 1)
    tint = 0.6 if testing else 0.25  # testing has strongly coloured light, and mostly from the side
    power = rand(2, 1, low=0.3, high=2.0) * (1 - tint * rand(2, 3))
    day = rand(1, low=0.02, high=0.2) if testing else rand(1, low=0.15, high=0.9)
    return Scene(
        low=low,
        high=high,
        box_middle=middle,
        box_half=size,
        box_turn=rand(BOXES, high=math.pi),
        colours=torch.stack((first, second), 2),
        pattern=kinds[pick],
        size=0.08 * 15 ** rand(surfaces),
        slant=math.pi / 2 * torch.floor(2 * rand(surfaces)) + 0.3 * (rand(surfaces) < 0.3),
        poster_place=poster,
        poster_colours=colour(6, POSTERS, 2, vivid=0.7),
        poster_frame=0.12 * rand(6, POSTERS),
        gate_colours=torch.stack((gate, colour(1, vivid=0.7)[:, 0]), 1),
        gate_stripe=0.5 * rand() * (rand() < 0.4),
        lamps=torch.cat((lamp_xy, lamp_z), -1),
        lamp_power=power,
        daylight=day * (1 - tint * rand(3)),
    )


def _picked(values: Tensor, index: Tensor) -> Tensor:
    """values (b, s, ...) at index (b, k)."""
    row = torch.arange(len(values), device=values.device)[:, None]
    return values[row, index]


def _room(scene: Scene, start: Tensor, way: Tensor) -> tuple[Tensor, Tensor]:
    """Distance to the walls, floor or ceiling, and which of them."""
    safe = torch.where(way.abs() < 1e-7, 1e-7, way)
    end = torch.where(safe > 0, scene.high[:, None], scene.low[:, None])
    far, axis = ((end - start) / safe).min(-1)
    return far, 2 * axis + (safe.gather(-1, axis[..., None])[..., 0] > 0)


def _boxes(scene: Scene, start: Tensor, way: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Distance to the nearest piece of furniture, which, where on its surface and its normal."""
    best = torch.full_like(way[..., 0], FAR)
    which = torch.zeros_like(best, dtype=torch.long)
    uv, normal = torch.zeros_like(way[..., :2]), torch.zeros_like(way)
    for i in range(BOXES):
        c, s = torch.cos(scene.box_turn[:, i, None]), torch.sin(scene.box_turn[:, i, None])

        def turned(v: Tensor, c: Tensor = c, s: Tensor = s) -> Tensor:
            return torch.stack(
                (c * v[..., 0] + s * v[..., 1], c * v[..., 1] - s * v[..., 0], v[..., 2]), -1
            )

        o, d = turned(start - scene.box_middle[:, i, None]), turned(way)
        d = torch.where(d.abs() < 1e-7, 1e-7, d)
        half = scene.box_half[:, i, None]
        enter, axis = ((-half * d.sign() - o) / d).max(-1)
        leave = ((half * d.sign() - o) / d).amin(-1)
        hit = (enter > 0.02) & (enter < leave) & (enter < best)
        spot = o + d * enter[..., None]
        flat = torch.where(
            (axis == 0)[..., None],
            spot[..., 1:],
            torch.where((axis == 1)[..., None], spot[..., ::2], spot[..., :2]),
        )
        n = torch.stack(
            (
                torch.where(axis == 0, c, torch.where(axis == 1, -s, 0.0)),
                torch.where(axis == 0, s, torch.where(axis == 1, c, 0.0)),
                (axis == 2).to(way),
            ),
            -1,
        )
        best = torch.where(hit, enter, best)
        which = torch.where(hit, i, which)
        uv = torch.where(hit[..., None], flat, uv)
        normal = torch.where(hit[..., None], n, normal)
    return best, which, uv, normal


def _gates(tracks: Tracks, start: Tensor, way: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Distance to the nearest gate, how far out on its board from 0 (the opening) to 1 (the edge;
    legs are past it), its normal, and which gate."""
    room = tracks.room
    hole, edge = room.gate_opening_m / 2, room.gate_board_m / 2
    best, out = torch.full_like(way[..., 0], FAR), torch.zeros_like(way[..., 0])
    normal, which = torch.zeros_like(way), torch.zeros_like(best, dtype=torch.long)
    for i in range(tracks.middles.shape[1]):
        middle, ahead = tracks.middles[:, i, None], tracks.ahead[:, i, None]
        gap = middle - start
        speed = (way[..., :2] * ahead).sum(-1)
        speed = torch.where(speed.abs() < 1e-7, 1e-7, speed)
        t = (gap[..., :2] * ahead).sum(-1) / speed
        spot = way * t[..., None] - gap
        across = (spot[..., 1] * ahead[..., 0] - spot[..., 0] * ahead[..., 1]).abs()
        off = torch.maximum(across, spot[..., 2].abs())
        board = (off > hole) & (off < edge)
        leg = (across > edge - LEG_M) & (across < edge) & (spot[..., 2] >= edge)
        hit = (board | leg) & (t > 0.02) & (t < best)
        best = torch.where(hit, t, best)
        out = torch.where(hit, torch.where(leg, 2.0, (off - hole) / (edge - hole)), out)
        n = torch.cat((ahead, torch.zeros_like(ahead[..., :1])), -1).expand_as(way)
        normal = torch.where(hit[..., None], n, normal)
        which = torch.where(hit, i, which)
    return best, out, normal, which


def _noise(p: Tensor) -> Tensor:
    """Smooth random blotches between 0 and 1."""
    cell, u = torch.floor(p), p - torch.floor(p)
    u = u * u * (3 - 2 * u)

    def at(dx: float, dy: float) -> Tensor:
        h = torch.sin((cell[..., 0] + dx) * 12.9898 + (cell[..., 1] + dy) * 78.233) * 43758.547
        return h - torch.floor(h)

    top = at(0, 0) + (at(1, 0) - at(0, 0)) * u[..., 0]
    bottom = at(0, 1) + (at(1, 1) - at(0, 1)) * u[..., 0]
    return top + (bottom - top) * u[..., 1]


def _pattern(kind: Tensor, p: Tensor) -> Tensor:
    """How much of its second colour a surface has at p, by the kind of pattern on it."""
    x, y = p.unbind(-1)
    fx, fy = x - torch.floor(x), y - torch.floor(y)
    row = torch.floor(2 * y)
    bx = x + 0.5 * (row % 2)
    brick = ((bx - torch.floor(bx)) < 0.06) | ((2 * y - row) < 0.12)
    parts = (
        torch.zeros_like(x),
        (fx < 0.5).to(p),
        ((fx < 0.5) ^ (fy < 0.5)).to(p),
        ((fx < 0.07) | (fy < 0.07)).to(p),
        0.6 * _noise(2 * p) + 0.4 * _noise(5 * p + 17.0),
        brick.to(p),
        ((fx - 0.5).square() + (fy - 0.5).square() < 0.07).to(p),
        0.5 + 0.5 * torch.sin(2 * math.pi * (x + 0.3 * torch.sin(2 * math.pi * y))),
    )
    out = parts[0]
    for i, part in enumerate(parts[1:], 1):
        out = torch.where(kind == i, part, out)
    return out


def _board_gates(
    scene: Scene, gates: Tracks, start: Tensor, way: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Distance to the nearest gate, its normal there and its colour."""
    far, out, normal, _ = _gates(gates, start, way)
    striped = (out < scene.gate_stripe[:, None])[..., None]
    paint = torch.where(striped, scene.gate_colours[:, None, 1], scene.gate_colours[:, None, 0])
    return far, normal, torch.where((out > 1)[..., None], 0.5, paint)


def _colours(scene: Scene, met: tuple[Tensor, ...], start: Tensor, way: Tensor) -> Tensor:
    """The colour each ray (b, k, 3) comes back with. `met` is how far each gets
    before it meets a gate or pipe, the normal there and the colour."""
    far, surface = _room(scene, start, way)
    spot = start + way * far[..., None]
    axis = surface // 2
    uv = torch.where(
        (axis == 0)[..., None],
        spot[..., 1:],
        torch.where((axis == 1)[..., None], spot[..., ::2], spot[..., :2]),
    )
    normal = torch.nn.functional.one_hot(axis, 3).to(way)
    wall, wall_uv = surface, uv

    box_far, box, box_uv, box_normal = _boxes(scene, start, way)
    on_box = box_far < far
    far = torch.where(on_box, box_far, far)
    surface = torch.where(on_box, 6 + box, surface)
    uv = torch.where(on_box[..., None], box_uv, uv)
    normal = torch.where(on_box[..., None], box_normal, normal)

    slant, size = _picked(scene.slant, surface), _picked(scene.size, surface)
    c, s = torch.cos(slant), torch.sin(slant)
    p = torch.stack((c * uv[..., 0] + s * uv[..., 1], c * uv[..., 1] - s * uv[..., 0]), -1)
    mix = _pattern(_picked(scene.pattern, surface), p / size[..., None])[..., None]
    colours = _picked(scene.colours, surface)
    colour = colours[..., 0, :] * (1 - mix) + colours[..., 1, :] * mix

    for i in range(POSTERS):
        place = _picked(scene.poster_place[:, :, i], wall)
        inside = (place[..., 2:] - (wall_uv - place[..., :2]).abs()).amin(-1)
        framed = inside < _picked(scene.poster_frame[:, :, i], wall)
        paint = _picked(scene.poster_colours[:, :, i], wall)
        paint = torch.where(framed[..., None], paint[..., 1, :], paint[..., 0, :])
        colour = torch.where(((inside > 0) & ~on_box)[..., None], paint, colour)

    gate_far, gate_normal, paint = met
    on_gate = gate_far < far
    far = torch.where(on_gate, gate_far, far)
    normal = torch.where(on_gate[..., None], gate_normal, normal)
    colour = torch.where(on_gate[..., None], paint, colour)

    spot = start + way * far[..., None]
    light = scene.daylight[:, None].expand_as(way)
    for i in range(2):
        to_lamp = scene.lamps[:, i, None] - spot
        square = to_lamp.square().sum(-1)
        facing = (to_lamp * normal).sum(-1).abs() / torch.sqrt(square + 1e-6)
        light = (
            light
            + ((0.25 + facing) / (1 + 0.25 * square))[..., None] * (scene.lamp_power[:, i, None])
        )
    glow = torch.zeros_like(far)
    for i in range(2):  # the lamps themselves, as bright discs
        off = (spot[..., :2] - scene.lamps[:, i, None, :2]).norm(dim=-1)
        glow = torch.where((surface == 4) & ~on_gate & (off < 0.25), 4.0, glow)
    return colour * light + glow[..., None]


def nearest(
    scene: Scene | RealScene | None, gates: Tracks | Pipework, start: Tensor, way: Tensor
) -> Tensor:
    """How far each ray gets before it meets anything: only gates or pipes, without a scene."""
    own = _gates(gates, start, way)[0] if isinstance(gates, Tracks) else gates.nearest(start, way)
    if scene is None:
        return own
    if isinstance(scene, RealScene):
        return torch.minimum(scene.nearest(start, way), own)
    far = torch.minimum(_room(scene, start, way)[0], _boxes(scene, start, way)[0])
    return torch.minimum(far, own)


class Renderer:
    """Draws pictures (b, 3, HEIGHT, WIDTH) of linear light, before the camera's own faults.

    Each of `samples` rays per pixel goes at a different moment of the exposure and to a different
    place in the pixel, which gives motion blur and smooth edges at once.
    """

    def __init__(self, samples: int = 4, compiled: bool = True) -> None:
        self.samples = samples
        self._colours, self._board_gates = _colours, _board_gates
        self._real_colours = RealScene.colours
        if compiled:
            self._colours = torch.compile(_colours)
            self._board_gates = torch.compile(_board_gates)
            self._real_colours = torch.compile(RealScene.colours)

    def light(
        self, scene: Scene | RealScene, gates: Tracks | Pipework, start: Tensor, way: Tensor
    ) -> Tensor:
        """What comes back along rays (b, k, 3) of any kind."""
        if isinstance(scene, RealScene):
            if isinstance(gates, Tracks):
                raise ValueError("only pipes can stand in a real room, not gates")
            return self._real_colours(scene, gates.meet(start, way), start, way).clamp(max=4.0)
        if isinstance(gates, Tracks):
            met = self._board_gates(scene, gates, start, way)
        else:
            met = gates.meet(start, way)
        return self._colours(scene, met, start, way).clamp(max=4.0)

    @torch.no_grad()
    def draw(
        self,
        scene: Scene | RealScene,
        gates: Tracks | Pipework,
        view: View,
        lens: Lens,
        exposure_s: Tensor,
        random: torch.Generator,
    ) -> Tensor:
        b, device = len(view.position), view.position.device
        y, x = torch.meshgrid(
            torch.arange(HEIGHT, device=device), torch.arange(WIDTH, device=device), indexing="ij"
        )
        corner = torch.stack((x, y), -1).view(1, -1, 2).float()
        if b == 1:  # small enough to send all the rays at once, which is quicker
            shift = torch.rand(1, self.samples, HEIGHT * WIDTH, 3, generator=random, device=device)
            pixels = (corner[:, None] + shift[..., :2]).flatten(1, 2)
            turn = torch.arange(self.samples, device=device)[:, None]
            moment = ((turn + shift[..., 2]) / self.samples - 0.5).flatten(1) * exposure_s[:, None]
            start, way = view.looking(lens.rays(pixels), view.line_time(pixels[..., 1]) + moment)
            light = self.light(scene, gates, start, way)
            return light.view(self.samples, HEIGHT, WIDTH, 3).mean(0).permute(2, 0, 1)[None]
        total = torch.zeros(b, HEIGHT * WIDTH, 3, device=device)
        for i in range(self.samples):
            shift = torch.rand(b, HEIGHT * WIDTH, 3, generator=random, device=device)
            pixels = corner + shift[..., :2]
            moment = ((i + shift[..., 2]) / self.samples - 0.5) * exposure_s[:, None]
            time = view.line_time(pixels[..., 1]) + moment
            start, way = view.looking(lens.rays(pixels), time)
            total += self.light(scene, gates, start, way)
        return (total / self.samples).transpose(1, 2).reshape(b, 3, HEIGHT, WIDTH)


@dataclass(frozen=True)
class Corners:
    """What a detector should find in b pictures: the corners of g gates' openings, c = 4 for each.
    Joints of pipes are like gates with a single corner, in the middle."""

    spot: Tensor  # (b, g, c, 2), pixels
    seen: Tensor  # (b, g, c), inside the picture with nothing in front
    middle: Tensor  # (b, g, 2), where the middle of the opening is
    size: Tensor  # (b, g), the opening's width or height in pixels, whichever looks smaller
    distance: Tensor  # (b, g), m
    fair: Tensor  # (b, g), whether it looks large enough to be found


@torch.no_grad()
def find_corners(
    scene: Scene | RealScene | None, tracks: Tracks, view: View, lens: Lens
) -> Corners:
    b, g = tracks.headings.shape
    points = tracks.corners()
    spot, inside, time = view.find(points.view(b, -1, 3), lens)
    # Look at a place on the board just beside the corner, and see if anything is nearer.
    beside = (points + 0.01 * tracks.corner_ways()).view(b, -1, 3)
    start = view.position[:, None] + view.velocity[:, None] * time[..., None]
    way = beside - start
    seen = inside & (nearest(scene, tracks, start, way) > 0.98)
    middle, _, _ = view.find(tracks.middles, lens)
    spot = spot.view(b, g, 4, 2)
    sides = (spot - spot.roll(-1, 2)).norm(dim=-1)  # top, right, bottom, left
    size = torch.minimum(sides[..., 0] + sides[..., 2], sides[..., 1] + sides[..., 3]) / 2
    distance = (tracks.middles - view.position[:, None]).norm(dim=-1)
    return Corners(spot, seen.view(b, g, 4), middle, size, distance, size >= SMALL_PX)
