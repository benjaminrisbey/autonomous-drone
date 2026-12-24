"""The drone's camera: a very wide lens, tilted up.

BETAFPV gives 160 degrees and a 4:3 picture for the C03 camera it sells for these drones. We take
160 as corner to corner and the lens as a plain fisheye, both guesses until there is one to measure.
Camera axes are right, down, forward. The camera sits at the drone's middle.
"""

import math
from dataclasses import dataclass, fields

import torch
from torch import Tensor

from air65.physics import quat

WIDTH, HEIGHT = 320, 240  # one field of analog video has 240 lines
TILT_DEG = 32.0  # how far up the camera looks


@dataclass(frozen=True)
class Lens:
    """Each field is a float, or a tensor (b,) with one value per picture."""

    diagonal_deg: float | Tensor = 160.0
    bend: float | Tensor = 0.0  # how far from a plain fisheye, where a picture angle is an angle
    middle_x: float | Tensor = WIDTH / 2
    middle_y: float | Tensor = HEIGHT / 2
    tilt_deg: float | Tensor = TILT_DEG

    def pick(self, some: Tensor) -> "Lens":
        values = (getattr(self, f.name) for f in fields(self))
        return Lens(*(v[some] if isinstance(v, Tensor) else v for v in values))

    def _numbers(self, like: Tensor) -> list[Tensor]:
        """Pixels per radian, bend, middle and tilt, shaped (b or 1, 1)."""
        numbers = (self.diagonal_deg, self.bend, self.middle_x, self.middle_y, self.tilt_deg)
        diagonal, bend, x, y, tilt = (torch.as_tensor(v).to(like).view(-1, 1) for v in numbers)
        scale = math.hypot(WIDTH, HEIGHT) / torch.deg2rad(diagonal)
        return [scale, bend, x, y, torch.deg2rad(tilt)]

    def pixels_per_rad(self, like: Tensor) -> Tensor:
        """In the middle of the picture, (b or 1, 1)."""
        return self._numbers(like)[0]

    def rays(self, pixels: Tensor) -> Tensor:
        """Unit directions in the drone's axes for pixels (b, k, 2)."""
        scale, bend, mx, my, tilt = self._numbers(pixels)
        x, y = (pixels[..., 0] - mx) / scale, (pixels[..., 1] - my) / scale
        r = torch.sqrt(x * x + y * y + 1e-12)
        angle = r * (1 + bend * r * r)
        side = torch.sin(angle) / r
        right, down, ahead = x * side, y * side, torch.cos(angle)
        c, s = torch.cos(tilt), torch.sin(tilt)
        return torch.stack((c * ahead + s * down, right, c * down - s * ahead), -1)

    def pixels(self, body: Tensor) -> tuple[Tensor, Tensor]:
        """Where directions (b, k, 3) in the drone's axes land in the picture, and whether that is
        inside it."""
        scale, bend, mx, my, tilt = self._numbers(body)
        c, s = torch.cos(tilt), torch.sin(tilt)
        x, y, z = body.unbind(-1)
        right, down, ahead = y, s * x + c * z, c * x - s * z
        across = torch.sqrt(right * right + down * down + 1e-12)
        angle = torch.atan2(across, ahead)
        r = angle
        for _ in range(4):  # Newton, to undo the bend
            slope = (1 + 3 * bend * r * r).clamp(min=0.1)  # it is more in all of the picture
            r = (r - (r * (1 + bend * r * r) - angle) / slope).clamp(0, math.pi)
        spot = torch.stack((mx + scale * r * right / across, my + scale * r * down / across), -1)
        inside = (spot >= 0).all(-1) & (spot[..., 0] < WIDTH) & (spot[..., 1] < HEIGHT)
        return spot, inside


@dataclass(frozen=True)
class View:
    """Where b cameras are and how they are moving. World and body axes as in sim.py."""

    position: Tensor  # (b, 3)
    attitude: Tensor  # (b, 4)
    velocity: Tensor  # (b, 3), world
    rate: Tensor  # (b, 3), body, rad/s
    readout_s: Tensor  # (b,), from the top line to the bottom one: they are not taken at once

    def pick(self, some: Tensor) -> "View":
        return View(*(getattr(self, f.name)[some] for f in fields(self)))

    def looking(self, body: Tensor, time: Tensor) -> tuple[Tensor, Tensor]:
        """World start and direction of rays (b, k, 3), each at its own time (b, k)."""
        turn = quat.cross(self.rate[:, None].expand_as(body), body)
        way = quat.rotate(self.attitude[:, None], body + turn * time[..., None])
        start = self.position[:, None] + self.velocity[:, None] * time[..., None]
        return start, way

    def line_time(self, y: Tensor) -> Tensor:
        """When the line at height y (b, k) is taken. 0 is the middle one."""
        return (y / HEIGHT - 0.5) * self.readout_s[:, None]

    def find(self, points: Tensor, lens: Lens) -> tuple[Tensor, Tensor, Tensor]:
        """Where world points (b, k, 3) appear, whether inside the picture, and at what time."""
        time = torch.zeros_like(points[..., 0])
        for _ in range(3):
            where = self.position[:, None] + self.velocity[:, None] * time[..., None]
            body = quat.rotate_inverse(self.attitude[:, None], points - where)
            body = body - quat.cross(self.rate[:, None].expand_as(body), body) * time[..., None]
            spot, inside = lens.pixels(body)
            time = self.line_time(spot[..., 1].clamp(0, HEIGHT))
        return spot, inside, time
