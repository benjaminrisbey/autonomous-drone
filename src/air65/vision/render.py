"""Draws what the drones' cameras see, on the GPU, by following a ray for every pixel.

Every picture gets its own made-up room: walls with patterns, posters and frames, furniture and
lamps, so that the detector learns joints and not one room.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from air65.tracks.room import Room

from .camera import HEIGHT, WIDTH, Lens, View
from .real_rooms import RealScene

if TYPE_CHECKING:
    from .pipework import Pipework

BOXES = 6  # pieces of furniture
POSTERS = 4  # on each wall, the floor and the ceiling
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

    rand(3), rand(1), colour(1), rand(1)  # GOLD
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
        **(colour(1, vivid=0.7), rand(), rand(), {})[-1],  # GOLD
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


def _colours(scene: Scene, met: tuple[Tensor, ...], start: Tensor, way: Tensor) -> Tensor:
    """The colour each ray (b, k, 3) comes back with. `met` is how far each gets
    before it meets a pipe, the normal there and the colour."""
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

    pipe_far, pipe_normal, paint = met
    on_pipe = pipe_far < far
    far = torch.where(on_pipe, pipe_far, far)
    normal = torch.where(on_pipe[..., None], pipe_normal, normal)
    colour = torch.where(on_pipe[..., None], paint, colour)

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
        glow = torch.where((surface == 4) & ~on_pipe & (off < 0.25), 4.0, glow)
    return colour * light + glow[..., None]


def nearest(
    scene: Scene | RealScene | None, pipework: Pipework, start: Tensor, way: Tensor
) -> Tensor:
    """How far each ray gets before it meets anything: only pipes, without a scene."""
    own = pipework.nearest(start, way)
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
        self._colours = _colours
        self._real_colours = RealScene.colours
        if compiled:
            self._colours = torch.compile(_colours)
            self._real_colours = torch.compile(RealScene.colours)

    def light(
        self, scene: Scene | RealScene, pipework: Pipework, start: Tensor, way: Tensor
    ) -> Tensor:
        """What comes back along rays (b, k, 3) of any kind."""
        met = pipework.meet(start, way)
        if isinstance(scene, RealScene):
            return self._real_colours(scene, met, start, way).clamp(max=4.0)
        return self._colours(scene, met, start, way).clamp(max=4.0)

    @torch.no_grad()
    def draw(
        self,
        scene: Scene | RealScene,
        pipework: Pipework,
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
            light = self.light(scene, pipework, start, way)
            return light.view(self.samples, HEIGHT, WIDTH, 3).mean(0).permute(2, 0, 1)[None]
        total = torch.zeros(b, HEIGHT * WIDTH, 3, device=device)
        for i in range(self.samples):
            shift = torch.rand(b, HEIGHT * WIDTH, 3, generator=random, device=device)
            pixels = corner + shift[..., :2]
            moment = ((i + shift[..., 2]) / self.samples - 0.5) * exposure_s[:, None]
            time = view.line_time(pixels[..., 1]) + moment
            start, way = view.looking(lens.rays(pixels), time)
            total += self.light(scene, pipework, start, way)
        return (total / self.samples).transpose(1, 2).reshape(b, 3, HEIGHT, WIDTH)


@dataclass(frozen=True)
class Corners:
    """What a detector should find in b pictures: j things with c spots on each. Those are joints
    of pipes, which have one spot, their middle. Marked pictures are saved in this shape."""

    spot: Tensor  # (b, j, c, 2), pixels
    seen: Tensor  # (b, j, c), inside the picture with nothing in front
    middle: Tensor  # (b, j, 2), where the middle of the thing is
    size: Tensor  # (b, j), how wide it looks, pixels
    distance: Tensor  # (b, j), m
    fair: Tensor  # (b, j), whether it looks large enough to be found
