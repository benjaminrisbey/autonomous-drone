"""Where a drone stands before it takes off, from one picture.

It was put down about where it was told, but a few centimetres and degrees off are enough to take
one joint of the pipes for its neighbour, and the filter then goes on believing that. Standing still
there is time to try many places and keep the one where everything it sees is where it should be.
"""

import torch
from torch import Tensor

from air65.physics import quat
from air65.vision.camera import Lens
from air65.vision.detector import SURE, Found

SEARCHES = ((0.16, 9.0), (0.027, 1.5))  # m and degrees each way: everywhere, then round the best
TRIES = 7  # along each of north, east and heading
STRANGE_PX = 12.0  # what is farther than this from everything counts as this far
FAR_PX = 1.5  # what the farthest place costs, so that it prefers where it was told
NEEDS = 4  # things in the picture


@torch.no_grad()
def find_place(
    found: Found, marks: Tensor, lens: Lens, position: Tensor, attitude: Tensor
) -> tuple[Tensor, Tensor]:
    """The position and attitude, near these, that fit the picture best for each of n drones that
    stand level. `marks` (n, k, 3) are the things it can see."""
    n, tries = len(position), torch.linspace(-1, 1, TRIES).to(position)
    grid = torch.cartesian_prod(tries, tries, tries)  # (c, 3)
    real = (found.sure > SURE).to(position)
    told = position
    for metres, degrees in SEARCHES:
        shift = torch.cat((grid[:, :2] * metres, torch.zeros_like(grid[:, :1])), -1)
        places = position[:, None] + shift
        turned = quat.from_heading(torch.deg2rad(grid[:, 2] * degrees))
        ways = quat.multiply(turned.expand(n, -1, -1), attitude[:, None].expand(-1, len(grid), -1))
        there = marks[:, None] - places[:, :, None]
        body = quat.rotate_inverse(ways[:, :, None].expand(-1, -1, marks.shape[1], -1), there)
        spots, inside = lens.pixels(body.flatten(0, 1))
        spots = spots.masked_fill(~inside[..., None], 1e4).view(n, len(grid), -1, 2)
        off = (found.spot[:, None, :, None] - spots[:, :, None]).norm(dim=-1)  # (n, c, seen, k)
        off = off.amin(-1).clamp(max=STRANGE_PX)
        cost = (off * real[:, None]).sum(-1) / real.sum(-1, keepdim=True).clamp(min=1)
        cost = cost + FAR_PX * (places - told[:, None]).norm(dim=-1) / SEARCHES[0][0]
        best, rows = cost.argmin(1), torch.arange(n, device=cost.device)
        position, attitude = places[rows, best], ways[rows, best]
    return position, attitude
