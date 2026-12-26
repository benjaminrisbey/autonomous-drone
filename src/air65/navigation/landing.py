"""What counts as a landing rather than a crash, just before a drone touches the floor."""

import torch
from torch import Tensor

from air65.physics import quat

SOFT_MPS, SIDEWAYS_MPS, UPRIGHT_DEG = 1.2, 0.6, 25.0


def gentle(position: Tensor, velocity: Tensor, attitude: Tensor) -> Tensor:
    """Whether touching the floor like this is a landing."""
    up = torch.zeros_like(position)
    up[:, 2] = -1.0
    tilt = torch.rad2deg(torch.acos(-quat.rotate(attitude, up)[:, 2].clamp(-1, 1)))
    soft = (velocity[:, 2] < SOFT_MPS) & (velocity[:, :2].norm(dim=-1) < SIDEWAYS_MPS)
    return soft & (tilt < UPRIGHT_DEG) & (position[:, 2] > -0.05)
