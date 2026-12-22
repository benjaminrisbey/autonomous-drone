"""What the camera and an analog radio link do to a picture before the computer gets it."""

import torch
import torch.nn.functional as F
from torch import Tensor

from .camera import HEIGHT, WIDTH

OSD_ROWS, OSD_COLUMNS = 13, 30  # Betaflight's text grid for NTSC


def _smear(x: Tensor, width: Tensor) -> Tensor:
    """Blurs (b, c, h, w) along the lines, by its own width (b,) in pixels for each picture."""
    b, c, h, w = x.shape
    reach = torch.arange(-9, 10, device=x.device)
    kernel = torch.exp(-0.5 * (reach / width.clamp(min=0.05)[:, None]).square())
    kernel = (kernel / kernel.sum(-1, keepdim=True)).repeat_interleave(c, 0)[:, None, None]
    padded = F.pad(x.reshape(1, b * c, h, w), (9, 9, 0, 0), mode="replicate")
    return F.conv2d(padded, kernel, groups=b * c).view(b, c, h, w)


@torch.no_grad()
def analog(light: Tensor, random: torch.Generator, badness: float | None = None) -> Tensor:
    """Pictures of light (b, 3, h, w) as they come out of the receiver, from 0 to 1.

    `badness` is how poor the radio link is, from 0 to 1. Left out, every picture gets its own,
    mostly good.
    """
    b, device = len(light), light.device

    def rand(*shape, low=0.0, high=1.0) -> Tensor:
        return low + (high - low) * torch.rand(b, *shape, generator=random, device=device)

    def randn(*shape) -> Tensor:
        return torch.randn(b, *shape, generator=random, device=device)

    bad = rand() ** 3 if badness is None else torch.full((b,), badness, device=device)
    bad = bad[:, None, None, None]

    # The camera: automatic exposure, a little wrong, then colour balance and contrast.
    level = light.mean((1, 2, 3), keepdim=True)
    x = light * (rand(1, 1, 1, low=0.2, high=0.55) / (level + 0.02))
    x = x * rand(3, 1, 1, low=0.85, high=1.15)
    across = torch.linspace(-1, 1, WIDTH, device=device).square()
    down = torch.linspace(-0.75, 0.75, HEIGHT, device=device).square()
    x = x * (1 - rand(1, 1, 1, high=0.4) * (across + down[:, None]) / 1.56)
    x = x.clamp(0, 1) ** rand(1, 1, 1, low=0.4, high=0.8)

    # Brightness and colour travel separately, and colour much more coarsely.
    r, g, blue = x.unbind(1)
    y = (0.299 * r + 0.587 * g + 0.114 * blue)[:, None]
    colour = torch.stack((r - y[:, 0], blue - y[:, 0]), 1)
    y = _smear(y, rand(low=0.3, high=1.2))
    y = y + rand(1, 1, 1, high=1.2) * (y - _smear(y, rand(low=1.0, high=2.0)))  # oversharpened
    colour = _smear(colour, rand(low=2.0, high=6.0)) * rand(1, 1, 1, low=0.3, high=1.3)

    # The on-screen text goes in on the drone, so the radio spoils it too.
    cells = rand(1, OSD_ROWS, OSD_COLUMNS) < 0.08 * rand(1, 1, 1)
    glyphs = rand(1, OSD_ROWS * 9, OSD_COLUMNS * 6) < 0.45
    text = F.interpolate((glyphs & cells.repeat_interleave(9, 2).repeat_interleave(6, 3)).float(),
                         (HEIGHT, WIDTH))  # fmt: skip
    edge = F.max_pool2d(text, 3, 1, 1)
    y = torch.where(text > 0.5, 0.95, torch.where(edge > 0.5, 0.05, y))
    colour = colour * (1 - edge)

    # The radio: snow, coarser in colour, dark or bright dashes, and lines that slip sideways.
    snow = _smear(randn(1, HEIGHT, WIDTH), rand(low=0.3, high=1.0))
    y = y + (0.01 + 0.22 * bad) * snow
    colour = colour + (0.01 + 0.25 * bad) * 2 * _smear(randn(2, HEIGHT, WIDTH), rand(low=2, high=5))
    dashes = F.interpolate(rand(1, HEIGHT, WIDTH // 16), (HEIGHT, WIDTH)) < 0.03 * bad
    y = torch.where(dashes, rand(1, HEIGHT, 1).round(), y)
    x = torch.cat((y, colour), 1)
    slip = 0.8 * bad[..., 0] * randn(HEIGHT, 1)
    band = F.interpolate(randn(1, 12), HEIGHT, mode="nearest").view(b, HEIGHT, 1)
    torn = (rand(1, 1) < 0.5 * bad[..., 0]) & (band > 1.5)
    slip = slip + torn * 12 * (band - 1.5)
    gx = (torch.arange(WIDTH, device=device) + 0.5 + slip) / WIDTH * 2 - 1
    gy = ((torch.arange(HEIGHT, device=device) + 0.5) / HEIGHT * 2 - 1)[:, None].expand_as(gx)
    x = F.grid_sample(x, torch.stack((gx, gy), -1), padding_mode="border", align_corners=False)

    y, cr, cb = x.unbind(1)
    g = y - (0.299 * cr + 0.114 * cb) / 0.587
    x = torch.stack((y + cr, g, y + cb), 1)
    x = (x - 0.5) * rand(1, 1, 1, low=0.8, high=1.2) + 0.5 + rand(1, 1, 1, low=-0.08, high=0.08)
    return (x.clamp(0, 1) * 255).round() / 255
