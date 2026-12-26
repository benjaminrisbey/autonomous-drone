"""The network that finds the coloured joints of the pipes in a picture.

All joints look alike to it: which one it sees, the drone has to work out from where it is. The
network can also say which way the middle of the thing is that a spot belongs to. A joint is a
single spot, so for joints that says nothing, but the saved networks have these two answers.
"""

import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import override

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .camera import HEIGHT, WIDTH
from .render import Corners

CELL = 2  # pixels; the answers are on a grid this coarse, plus a finer correction
TO_MIDDLE = 32.0  # pixels for 1 in the network's answer
SURE = 0.4  # answers less sure than this are not used


def _block(into: int, out: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(into, out, 3, stride, 1, bias=False), nn.BatchNorm2d(out), nn.SiLU(inplace=True)
    )


class Detector(nn.Module):
    """Pictures (b, 3, HEIGHT, WIDTH), 0 to 1, in; (b, 5, HEIGHT / 2, WIDTH / 2) out: how likely
    a joint is, as a logit, where in the cell it is, and the way to the middle of the thing."""

    def __init__(self, widths: tuple[int, ...] = (24, 48, 96, 160, 192)) -> None:
        super().__init__()
        self.first = _block(3, widths[0], 2)
        self.down = nn.ModuleList(
            nn.Sequential(_block(a, b, 2), _block(b, b), _block(b, b))
            for a, b in itertools.pairwise(widths)
        )
        self.narrow = nn.ModuleList(nn.Conv2d(b, a, 1) for a, b in itertools.pairwise(widths))
        self.join = nn.ModuleList(_block(a, a) for a in widths[:-1])
        self.last = nn.Sequential(_block(widths[0], 48), nn.Conv2d(48, 5, 1))
        nn.init.constant_(self.last.get_parameter("1.bias")[:1], -5.0)  # joints are rare

    @override
    def forward(self, pictures: Tensor) -> Tensor:
        x = self.first(pictures * 2 - 1)
        kept = [x]
        for down in self.down:
            x = down(x)
            kept.append(x)
        for i in reversed(range(len(self.down))):
            x = F.interpolate(self.narrow[i](x), scale_factor=2.0, mode="nearest")
            x = self.join[i](x[..., : kept[i].shape[-2], :] + kept[i])
        return self.last(x)

    @classmethod
    def load(cls, path: Path) -> "Detector":
        detector = cls()
        detector.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return detector.eval()


def wanted(corners: Corners) -> tuple[Tensor, Tensor]:
    """Which corners (b, g, c) it should find, and which it may find or miss as it likes."""
    clear = corners.fair[..., None]
    return corners.seen & clear, corners.seen & ~clear


def loss(answer: Tensor, corners: Corners) -> Tensor:
    b, _, h, w = answer.shape
    find, either = (x.flatten(1) for x in wanted(corners))  # (b, k)
    spot = corners.spot.flatten(1, 2) / CELL
    to_middle = (corners.middle[:, :, None] - corners.spot).flatten(1, 2) / TO_MIDDLE
    gy, gx = torch.meshgrid(
        torch.arange(h, device=answer.device) + 0.5,
        torch.arange(w, device=answer.device) + 0.5,
        indexing="ij",
    )
    heat = torch.zeros(b, h, w, device=answer.device)
    free = torch.zeros_like(heat, dtype=torch.bool)
    for k in range(spot.shape[1]):
        square = (gx - spot[:, k, 0, None, None]).square() + (
            gy - spot[:, k, 1, None, None]
        ).square()
        bump = torch.exp(-square / (2 * 0.8**2))
        heat = torch.maximum(heat, bump * find[:, k, None, None])
        free |= (square < 9.0) & either[:, k, None, None]

    row, k = find.nonzero(as_tuple=True)
    cell = spot[row, k].long()
    cx, cy = cell[:, 0].clamp(0, w - 1), cell[:, 1].clamp(0, h - 1)
    hit = torch.zeros_like(free)
    hit[row, cy, cx] = True
    logit = answer[:, 0].float()
    p = torch.sigmoid(logit)
    # CenterNet's focal loss: near misses cost less, and so do the many easy cells.
    right = -F.logsigmoid(logit) * (1 - p).square()
    wrong = -F.logsigmoid(-logit) * p.square() * (1 - heat) ** 4
    count = find.sum().clamp(min=1)
    total = torch.where(hit, right, wrong * ~free).sum() / count

    # Where in the cell, and the way to the middle, are taught at the cell and its neighbours, so
    # that a peak one cell off still says the right thing.
    for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
        x, y = (cx + dx).clamp(0, w - 1), (cy + dy).clamp(0, h - 1)
        said = answer[row, 1:, y, x].float()
        here = torch.stack((x, y), -1) + 0.5
        off = (said[:, :2] - (spot[row, k] - here)).abs().sum(-1)
        aim = F.smooth_l1_loss(said[:, 2:], to_middle[row, k], reduction="none", beta=0.1).sum(-1)
        total = total + 0.2 * (off + aim).sum() / count
    return total


@dataclass(frozen=True)
class Found:
    """Up to `most` joints in each of b pictures, the surest first."""

    spot: Tensor  # (b, most, 2), pixels
    middle: Tensor  # (b, most, 2), where it says the middle of the thing is, pixels
    sure: Tensor  # (b, most), 0 to 1


@torch.no_grad()
def corners_in(answer: Tensor, most: int = 32) -> Found:
    answer = answer.float()
    _b, _, _h, w = answer.shape
    sure = torch.sigmoid(answer[:, :1])
    peak = sure * (F.max_pool2d(sure, 3, 1, 1) == sure)
    best, at = peak.flatten(1).topk(most)
    said = answer[:, 1:].flatten(2).gather(2, at[:, None].expand(-1, 4, -1)).transpose(1, 2)
    cell = torch.stack((at % w, at // w), -1) + 0.5
    spot = (cell + said[..., :2]) * CELL
    return Found(spot, spot + said[..., 2:] * TO_MIDDLE, best)


if HEIGHT % CELL or WIDTH % CELL:
    raise ValueError(f"a picture of {WIDTH} by {HEIGHT} is not a whole number of cells of {CELL}")
