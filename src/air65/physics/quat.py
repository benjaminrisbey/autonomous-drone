"""Unit quaternions (w, x, y, z), body to world, in batches of shape (N, 4).

Same convention as drone-project's flight_core: world North-East-Down, body Forward-Right-Down.
"""

import torch
from torch import Tensor


def cross(a: Tensor, b: Tensor) -> Tensor:
    ax, ay, az = a.unbind(-1)
    bx, by, bz = b.unbind(-1)
    return torch.stack((ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx), -1)


def rotate(q: Tensor, v: Tensor) -> Tensor:
    """Body-frame vectors in, world-frame vectors out."""
    u = q[..., 1:]
    t = 2.0 * cross(u, v)
    return v + q[..., :1] * t + cross(u, t)


def rotate_inverse(q: Tensor, v: Tensor) -> Tensor:
    """World-frame vectors in, body-frame vectors out."""
    u = -q[..., 1:]
    t = 2.0 * cross(u, v)
    return v + q[..., :1] * t + cross(u, t)


def multiply(a: Tensor, b: Tensor) -> Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        -1,
    )


def degrees_between(a: Tensor, b: Tensor) -> Tensor:
    """How far one attitude is turned from another."""
    turn = multiply(a * a.new_tensor([1, -1, -1, -1]), b)
    return 2 * torch.rad2deg(torch.atan2(turn[..., 1:].norm(dim=-1), turn[..., 0].abs()))


def from_heading(heading: Tensor) -> Tensor:
    """Level, with the nose this many radians from north towards east."""
    half, zero = heading / 2, torch.zeros_like(heading)
    return torch.stack((torch.cos(half), zero, zero, torch.sin(half)), -1)


def integrate(q: Tensor, rate_rps: Tensor, dt: float) -> Tensor:
    """Turns q by a body rate held for dt seconds, then renormalises."""
    half = 0.5 * dt * rate_rps
    angle = half.norm(dim=-1, keepdim=True)
    # sin(angle) / angle, safe at zero. torch.sinc(x) is sin(pi x) / (pi x).
    step = torch.cat((torch.cos(angle), half * torch.sinc(angle / torch.pi)), -1)
    out = multiply(q, step)
    return out / out.norm(dim=-1, keepdim=True)
