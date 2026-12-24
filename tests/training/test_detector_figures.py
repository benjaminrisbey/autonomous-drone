"""Pairing answers with corners, and what the detector's mistakes are boiled down to."""

import math

import pytest
import torch

from air65.training.detector_figures import WILD_TIMES, spread, table, wild_share
from air65.training.train_detector import paired


def test_the_nearest_answer_gets_the_corner_and_each_only_one():
    gap = torch.tensor([[[1.0, 2.0, 9.0], [0.5, 0.7, 9.0]]])  # two answers, three corners
    which, off = paired(gap, 3.0)
    assert which[0, :2].tolist() == [1, 0]
    assert off[0].tolist() == [0.5, 2.0, math.inf]
    assert gap[0, 1, 0] == 0.5  # what it was given stays as it was


def errors_like(n: int, off: float, wild: float) -> torch.Tensor:
    random = torch.Generator().manual_seed(1)
    times = 1 + (WILD_TIMES - 1) * (torch.rand(n, 1, generator=random) < wild)
    return off * times * torch.randn(n, 2, generator=random)


def test_wild_errors_are_told_from_the_rest():
    errors = errors_like(200_000, 0.5, 0.08)
    assert spread(errors) == pytest.approx(0.5, rel=0.1)
    assert wild_share(errors / 0.5) == pytest.approx(0.08, abs=0.005)


def test_the_table_has_the_figures_for_each_size():
    n = 50_000
    small, large = errors_like(n, 1.0, 0.0), errors_like(n, 0.4, 0.0)
    found = (torch.arange(n) % 4 < 1).float(), (torch.arange(n) % 4 < 3).float()
    rows = torch.cat(
        [
            torch.cat((torch.full((n, 1), size), seen[:, None], off, 2 * off), 1)
            for size, seen, off in zip((5.0, 20.0), found, (small, large), strict=True)
        ]
    )
    figures = table(rows, (5.0, 20.0))
    assert figures["FOUND"] == pytest.approx([0.25, 0.75], abs=1e-3)
    assert figures["OFF"] == pytest.approx([1.0, 0.4], rel=0.03)
    assert figures["OFF_MIDDLE"] == pytest.approx([2.0, 0.8], rel=0.03)
    wild = figures["WILD"]
    assert isinstance(wild, float) and wild < 0.005
