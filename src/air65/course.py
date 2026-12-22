"""A four-gate oval: where the gates stand, and the line through their middles."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class Oval:
    half_length_m: float = 3.5  # along x (north)
    half_width_m: float = 2.0  # along y (east)
    height_m: float = 1.0  # of the gates' middles
    gate_opening_m: float = 0.40
    gate_board_m: float = 0.60
    gate_phases: tuple[float, ...] = (
        0.25 * math.pi,
        0.75 * math.pi,
        1.25 * math.pi,
        1.75 * math.pi,
    )

    def line(self, phase: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Position on the line at `phase` (radians round the oval), and its first and second
        derivatives by phase."""
        a, b = self.half_length_m, self.half_width_m
        cos, sin, zero = torch.cos(phase), torch.sin(phase), torch.zeros_like(phase)
        position = torch.stack((a * cos, b * sin, zero - self.height_m), -1)
        first = torch.stack((-a * sin, b * cos, zero), -1)
        second = torch.stack((-a * cos, -b * sin, zero), -1)
        return position, first, second

    def gates(self) -> list[dict]:
        """Each gate's middle (world, m) and the heading a drone flies through it (rad)."""
        out = []
        for phase in self.gate_phases:
            position, first, _ = self.line(torch.tensor(phase, dtype=torch.float64))
            heading = math.atan2(first[1], first[0])
            out.append({"position": position.tolist(), "heading": heading})
        return out
