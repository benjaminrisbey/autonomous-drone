import torch

from air65.navigation.kalman import by_beliefs, by_points


def test_both_forms_of_the_update_agree():
    torch.manual_seed(0)
    n, k, beliefs = 6, 10, 45
    root = 0.1 * torch.randn(n, beliefs, beliefs, dtype=torch.float64)
    h, off = 30 * torch.randn(n, k, 2, beliefs).double(), 5 * torch.randn(n, k, 2).double()
    weight = torch.rand(n, k).double() * (torch.rand(n, k) < 0.7)  # some of them aren't seen
    cov = root @ root.mT
    move, new = by_beliefs(h, off, weight, cov)
    felt = h.flatten(1, 2) @ cov
    again, too = by_points(felt, felt @ h.flatten(1, 2).mT, off, weight, cov)
    assert torch.allclose(move, again) and torch.allclose(new, too)
    assert (new.diagonal(dim1=1, dim2=2) <= cov.diagonal(dim1=1, dim2=2)).all()
