"""The Kalman update, in two forms that give the same: how far to move each belief (n, i), and their
covariance after it.

`h` (n, k, 2, i) says how far each of k points moves in the picture with each belief, and `off`
(n, k, 2) how far it is from where it was expected. `weight` (n, k) is what that counts for: one
over its squared error, or 0 for a point that isn't seen. `cov` (n, i, i) is the covariance before.
As a matrix (n, 2 k, i), `h` times `cov` is `felt`, and `felt` times `h` turned over is `shared`.
"""

import torch
from torch import Tensor


def by_beliefs(h: Tensor, off: Tensor, weight: Tensor, cov: Tensor) -> tuple[Tensor, Tensor]:
    """With as many equations as there are beliefs."""
    hw = h * weight[..., None, None]
    info = torch.einsum("nkpi,nkpj->nij", hw, h)
    pull = torch.einsum("nkpi,nkp->ni", hw, off)
    # (P^-1 + info)^-1, without inverting P.
    one = torch.eye(cov.shape[1], dtype=h.dtype, device=h.device)
    new = torch.linalg.solve_ex(one + cov @ info, cov)[0]
    return (new @ pull[..., None])[..., 0], new


def by_points(
    felt: Tensor, shared: Tensor, off: Tensor, weight: Tensor, cov: Tensor
) -> tuple[Tensor, Tensor]:
    """With two equations for each point: less work, and more exact, where the beliefs are many."""
    root = weight.sqrt()[..., None].expand_as(off).flatten(1)[..., None]
    one = torch.eye(shared.shape[1], dtype=cov.dtype, device=cov.device)
    both = root * shared * root.mT + one
    right = root * torch.cat((felt, off.flatten(1)[..., None]), -1)
    low = torch.linalg.cholesky_ex(both)[0]
    solved = torch.linalg.solve_triangular(low, right, upper=False)
    gain, told = solved[..., :-1].mT, solved[..., -1:]
    return (gain @ told)[..., 0], cov - gain @ gain.mT
