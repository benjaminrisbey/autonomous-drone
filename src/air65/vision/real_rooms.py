"""Real rooms to put pipes in, each known from a panorama: the light that came to one spot from
every direction, and how far away it came from.

The drone's camera is seldom at that spot. So a ray of it is followed until it gets as far from the
spot as the room is in that direction, and has the light that came from there.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

HIGH, WIDE = 720, 1440  # of a panorama: 4 pixels to a degree, where the drone's camera has 2.5
STEPS, HALVINGS = 8, 2  # in which a ray is followed, and then what is between two of them
LEVEL = 0.4  # the mean light of every room, about that of the made-up ones
BRIGHTEST = 4.0  # as the made-up lamps are
SPREAD = 0.15  # how much larger or smaller than it is a room is shown
OFF_SPOT_M = 0.5  # how far the camera is from over or under the spot, at most
FAR = 1e6


@dataclass(frozen=True)
class RealRooms:
    """k rooms. Directions are as in a panorama: its middle is ahead, its right half to the right,
    and its top row straight up."""

    names: tuple[str, ...]
    light: Tensor  # (k, HIGH, WIDE, 3)
    near: Tensor  # (k, HIGH, WIDE), 1 / m: one over how far it is to what is seen there
    height_m: Tensor  # (k,), of the spot over the floor
    free_m: Tensor  # (k,), there is nothing nearer to the spot than this
    shade: Tensor  # (k, 9, 3), what light falls on a surface, by the way it faces: see `basis`

    def __len__(self) -> int:
        return len(self.names)

    @property
    def device(self) -> torch.device:
        return self.light.device

    @classmethod
    def of(cls, name: str, light: Tensor, far_m: Tensor, height_m: float) -> "RealRooms":
        """One room, from a panorama (HIGH, WIDE, 3) of light in any unit, and distances."""
        light = light / light.mean() * LEVEL
        for _ in range(8):  # a lamp or window counts for no more than the camera makes of it
            light = light / light.clamp(max=BRIGHTEST).mean() * LEVEL
        near = 1 / far_m
        return cls(
            (name,),
            light.clamp(max=BRIGHTEST).half()[None],
            near.half()[None],
            torch.tensor([height_m]),
            0.95 / near.amax()[None],
            _shade(light)[None],
        )

    @classmethod
    def together(cls, rooms: list["RealRooms"]) -> "RealRooms":
        names = tuple(name for r in rooms for name in r.names)
        parts = ("light", "near", "height_m", "free_m", "shade")
        return cls(names, *(torch.cat([getattr(r, part) for r in rooms]) for part in parts))

    def save(self, path: Path) -> None:
        torch.save(vars(self), path)

    @classmethod
    def load(cls, path: Path, device: str | torch.device = "cpu") -> "RealRooms":
        told = torch.load(path, map_location="cpu", weights_only=True)
        return cls(told.pop("names"), **{k: v.to(device) for k, v in told.items()})

    def around(self, camera: Tensor, random: torch.Generator) -> "RealScene":
        """A room for each camera (b, 3), any way round, with the camera in its middle."""
        chance = torch.rand(len(camera), 5, generator=random, device=self.device)
        size = 1 + SPREAD * (2 * chance[:, 0] - 1)
        which = (chance[:, 1] * len(self)).long()
        way, far = 2 * math.pi * chance[:, 2], OFF_SPOT_M * chance[:, 3].sqrt()
        off = torch.stack((torch.cos(way), torch.sin(way)), -1) * far[:, None]
        up = -self.height_m[which] * size
        spot = torch.cat((camera[:, :2] + off, up[:, None]), -1)
        return RealScene(self, which, spot, 2 * math.pi * chance[:, 4], size)


@dataclass(frozen=True)
class RealScene:
    """The real rooms that b pictures are taken in. The Renderer takes this in place of a Scene."""

    rooms: RealRooms
    which: Tensor  # (b,)
    spot: Tensor  # (b, 3), where in the world the panorama is from
    turn: Tensor  # (b,), rad, which way the middle of the panorama is, from above clockwise
    size: Tensor  # (b,), how many times as large as it is

    def pick(self, some: Tensor) -> "RealScene":
        return RealScene(
            self.rooms, self.which[some], self.spot[some], self.turn[some], self.size[some]
        )

    def turned(self, way: Tensor) -> Tensor:
        """Directions (b, k, 3) of the world as the panorama has them."""
        c, s = torch.cos(self.turn)[:, None], torch.sin(self.turn)[:, None]
        x, y, z = way.unbind(-1)
        return torch.stack((c * x + s * y, c * y - s * x, z), -1)

    def nearest(self, start: Tensor, way: Tensor) -> Tensor:
        """How far each ray (b, k, 3) gets, in lengths of `way`."""
        return self._follow(start, way)[0]

    def colours(self, met: tuple[Tensor, Tensor, Tensor], start: Tensor, way: Tensor) -> Tensor:
        """The light each ray comes back with. `met` is how far each gets before it meets a gate or
        pipe, the normal there and the colour."""
        far, seen = self._follow(start, way)
        gate_far, normal, paint = met
        facing = torch.where(((normal * way).sum(-1) > 0)[..., None], -normal, normal)
        on_gate = (gate_far < far)[..., None]
        return torch.where(on_gate, paint * self._falling(facing), self._light(seen))

    def _falling(self, normal: Tensor) -> Tensor:
        """What a white surface that faces this way sends back."""
        shade = self.rooms.shade[self.which]
        return (basis(self.turned(normal)) @ shade).clamp(min=0.0)

    def _follow(self, start: Tensor, way: Tensor) -> tuple[Tensor, Tensor]:
        """How far rays get, in lengths of `way`, and in which direction of the panorama that is."""
        length = way.norm(dim=-1).clamp(min=1e-9)
        ahead = self.turned(way / length[..., None])
        off = self.turned(start - self.spot[:, None])
        along = (off * ahead).sum(-1)
        side = off - along[..., None] * ahead
        apart = side.norm(dim=-1).clamp(min=1e-4)  # of the ray from the spot, at the nearest
        side = side / apart[..., None]
        # Seen from the spot, the ray's points go by from behind to straight ahead. What is still
        # ahead of them is an angle: a quarter turn where the ray is nearest, and 0 at its far end.
        # Most of it is in the free space round the spot, where there is nothing to look for.
        free = (self.rooms.free_m[self.which] * self.size)[:, None]
        begin = torch.atan2(apart, along)
        leaving = torch.asin((apart / free).clamp(max=1.0))
        begin = torch.where(apart < free, torch.minimum(begin, leaving), begin)

        def seen(angle: Tensor) -> Tensor:
            return torch.sin(angle)[..., None] * side + torch.cos(angle)[..., None] * ahead

        def gap(angle: Tensor, smooth: bool = False) -> Tensor:
            """More than 0 in free space, and less behind what can be seen from the spot."""
            return torch.sin(angle) / apart - self._near(seen(angle), smooth)

        step = begin / STEPS
        free_at, was_free = begin, gap(begin) > 0
        low, found = step, torch.zeros_like(was_free)
        for i in range(1, STEPS):
            here = begin - i * step
            is_free = gap(here) > 0
            low = torch.where(was_free & ~is_free & ~found, free_at, low)
            found = found | (was_free & ~is_free)
            free_at, was_free = here, is_free
        high = low - step
        for _ in range(HALVINGS):
            middle = (low + high) / 2
            is_free = gap(middle) > 0
            low, high = torch.where(is_free, middle, low), torch.where(is_free, high, middle)
        free_by, behind_by = gap(low, smooth=True), -gap(high, smooth=True)
        share = (free_by / (free_by + behind_by).clamp(min=1e-9)).clamp(0, 1)
        angle = (low + share * (high - low)).clamp(min=1e-9)
        far = (apart / torch.tan(angle) - along).clamp(min=0.0, max=FAR)
        return far / length, seen(angle)

    def _place(self, way: Tensor) -> tuple[Tensor, Tensor]:
        """Column and row of the panorama, not whole ones, where unit directions are."""
        x, y, z = way.unbind(-1)
        column = (torch.atan2(y, x) / (2 * math.pi) + 0.5) * WIDE
        return column, (0.5 + torch.asin(z.clamp(-1, 1)) / math.pi) * HIGH

    def _at(self, column: Tensor, row: Tensor) -> Tensor:
        """Where in all the panorama's pixels, one after the other, a whole column and row are."""
        first = self.which[:, None] * (HIGH * WIDE)
        return first + row.long().clamp(0, HIGH - 1) * WIDE + column.long() % WIDE

    def _smoothly(self, pixels: Tensor, way: Tensor) -> Tensor:
        """From the four pixels round each direction. `pixels` are those of all rooms, in a row."""
        column, row = (x - 0.5 for x in self._place(way))
        left, top = torch.floor(column), torch.floor(row)
        across, down = column - left, row - top
        if pixels.dim() > 1:
            across, down = across[..., None], down[..., None]

        def line(below: int) -> Tensor:
            a, b = (pixels[self._at(left + i, top + below)].float() for i in (0, 1))
            return a + (b - a) * across

        above = line(0)
        return above + (line(1) - above) * down

    def _near(self, way: Tensor, smooth: bool) -> Tensor:
        pixels = self.rooms.near.view(-1)
        if smooth:
            near = self._smoothly(pixels, way)
        else:
            near = pixels[self._at(*self._place(way))].float()
        return near / self.size[:, None]

    def _light(self, way: Tensor) -> Tensor:
        return self._smoothly(self.rooms.light.view(-1, 3), way)


def basis(way: Tensor) -> Tensor:
    """The first nine spherical harmonics (..., 9) in unit directions: enough for the light that
    falls on a dull surface (Ramamoorthi and Hanrahan, 2001)."""
    x, y, z = way.unbind(-1)
    return torch.stack(
        (
            torch.full_like(x, 0.282095),
            0.488603 * x,
            0.488603 * y,
            0.488603 * z,
            1.092548 * x * y,
            1.092548 * y * z,
            1.092548 * x * z,
            0.315392 * (3 * z * z - 1),
            0.546274 * (x * x - y * y),
        ),
        -1,
    )


def directions() -> Tensor:
    """Where each pixel (HIGH, WIDE, 3) of a panorama is."""
    down = ((torch.arange(HIGH) + 0.5) / HIGH - 0.5) * math.pi
    right = ((torch.arange(WIDE) + 0.5) / WIDE - 0.5) * 2 * math.pi
    down, right = torch.meshgrid(down, right, indexing="ij")
    flat = torch.cos(down)
    return torch.stack((flat * torch.cos(right), flat * torch.sin(right), torch.sin(down)), -1)


def _shade(light: Tensor) -> Tensor:
    way = directions()
    # How much of the sphere each pixel has.
    part = (1 - way[..., 2].square()).sqrt() * (math.pi / HIGH) * (2 * math.pi / WIDE)
    dull = torch.tensor([1.0] + [2 / 3] * 3 + [1 / 4] * 5)
    return torch.einsum("hwi,hwc,hw->ic", basis(way), light.float(), part) * dull[:, None]
