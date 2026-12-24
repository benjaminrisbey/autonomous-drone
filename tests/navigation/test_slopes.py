"""What errors in the filter's beliefs do in the picture and from one radio frame to the next: the
same as with whole matrices, zeros and all."""

import math
from dataclasses import replace

import pytest
import torch
from torch import Tensor

from air65.navigation.estimator import RATE_LAG_S, Filter
from air65.navigation.eyes import READOUT_S
from air65.navigation.slopes import (
    DELAY,
    DRAG,
    PLACE,
    RATE,
    SIZE,
    SPEED,
    STRENGTH,
    TILT,
    InPicture,
    Slopes,
    small,
)
from air65.physics import quat
from air65.physics.params import AIR65, GRAVITY
from air65.tracks.circuit import load
from air65.vision.camera import Lens, View
from air65.vision.detector import Found

N, THINGS = 5, 3


def some_slopes(points: int, numbers: int) -> tuple[Slopes, Tensor]:
    """Slopes for three things on the map, with so many points and beliefs for each, and the same as
    a whole matrix (n, 2 k, size)."""
    k = THINGS * points
    place, tilt = torch.randn(2, N, k, 2, 3, dtype=torch.float64)
    own = torch.randn(N, k, 2, numbers, dtype=torch.float64)
    whole = torch.zeros(N, k, 2, SIZE + THINGS * numbers, dtype=torch.float64)
    whole[..., PLACE], whole[..., TILT] = place, tilt
    for i in range(k):
        first = SIZE + i // points * numbers
        whole[:, i, :, first : first + numbers] = own[:, i]
    return Slopes(place, tilt, own), whole.flatten(1, 2)


def some_covariance(size: int) -> Tensor:
    root = torch.randn(N, size, size, dtype=torch.float64)
    return root @ root.mT


def test_small_products_are_products():
    torch.manual_seed(0)
    a, b = torch.randn(4, 1, 2, 3).double(), torch.randn(6, 3, 5).double()
    torch.testing.assert_close(small(a, b), a @ b)


# Joints have one place each, and gates four corners and a heading.
@pytest.mark.parametrize(("points", "numbers"), [(1, 3), (4, 4)])
def test_leaving_out_the_zeros_makes_no_difference(points, numbers):
    torch.manual_seed(0)
    slopes, whole = some_slopes(points, numbers)
    cov = some_covariance(whole.shape[2])
    torch.testing.assert_close(slopes.whole(whole.shape[2]).flatten(1, 2), whole)
    errors = InPicture.by(slopes, cov)
    torch.testing.assert_close(errors.felt, whole @ cov)
    torch.testing.assert_close(errors.shared, whole @ cov @ whole.mT)

    doubts = torch.zeros(N, whole.shape[2], dtype=torch.float64)
    doubts[:, PLACE], doubts[:, SPEED], doubts[:, TILT] = 0.3, 2.0, 0.7
    more, cov = errors.doubting(doubts[:, :SIZE]), cov + torch.diag_embed(doubts)
    torch.testing.assert_close(more.felt, whole @ cov)
    torch.testing.assert_close(more.shared, whole @ cov @ whole.mT)


def test_without_a_map_of_its_own_only_the_drone_counts():
    torch.manual_seed(0)
    slopes, whole = some_slopes(1, 3)
    whole, cov = whole[..., :SIZE], some_covariance(SIZE)
    errors = InPicture.by(slopes._replace(own=None), cov)
    torch.testing.assert_close(errors.shared, whole @ cov @ whole.mT)


def cross_matrix(v: Tensor) -> Tensor:
    """The matrix that takes a vector to v x that vector."""
    axes = torch.eye(3, dtype=v.dtype).expand(len(v), 3, 3)
    return torch.linalg.cross(v[:, None], axes).mT


def test_doubts_grow_by_how_a_drone_flies():
    """Against the whole matrix that takes its errors one radio frame on."""
    torch.manual_seed(0)
    f = Filter(N, "cpu", None, Lens(), READOUT_S, points=THINGS)
    m, held = f.model, torch.arange(N) == 0
    m.on_ground, m.velocity = held, torch.randn(N, 3)
    attitude = torch.nn.functional.normalize(torch.randn(N, 4), dim=-1)
    rate, before, change = m.velocity + 1, m.velocity + 0.1 * torch.randn(N, 3), torch.randn(N, 3)
    f.flown, f.cov = torch.full((N,), 500.0), some_covariance(SIZE + 3 * THINGS).float()
    after = f._doubt(attitude, rate, before, change)[0]  # noqa: SLF001

    dt, keep, flying = m.stick_dt, math.exp(-m.stick_dt / RATE_LAG_S), ~held[:, None]
    body = quat.rotate(attitude[:, None], torch.eye(3).expand(N, 3, 3)).mT  # to world axes
    push = ((m.velocity - before) / dt - m.gravity) * flying
    load = (-(body.mT @ push[..., None])[:, 2, 0] / GRAVITY).clamp(min=0)
    slowed = (body @ m.drag((body.mT @ before[..., None])[..., 0], load)[..., None])[..., 0]
    whole = torch.eye(f.cov.shape[1]).repeat(N, 1, 1)
    whole[:, PLACE, SPEED] = whole[:, TILT, RATE] = dt * torch.eye(3)
    whole[:, SPEED, TILT] = -dt * cross_matrix(push) @ body
    whole[:, SPEED, STRENGTH] = dt * push
    whole[:, SPEED, DRAG] = dt * slowed / m.quad.mass_kg[:, None] * flying
    whole[:, TILT, TILT] -= dt * cross_matrix(rate)
    whole[:, RATE, RATE] *= keep
    whole[:, RATE, DELAY] = (1 - keep) * change
    drift = torch.where(flying, 1.0, 0.01) * f.drift[:SIZE]
    right = whole @ f.cov @ whole.mT
    right[:, :SIZE, :SIZE] += torch.diag_embed(drift)
    torch.testing.assert_close(after, right, rtol=1e-5, atol=1e-4)


@pytest.mark.xdist_group("gpu")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")
def test_the_gpu_makes_the_same_of_pictures():
    n, answers = 64, {}
    random = torch.Generator().manual_seed(0)
    joints = load(["track1"]).joints.expand(n, -1, -1)
    # Behind the pipes, looking at them, a little further on with every frame.
    start = (
        joints.mean(1) - torch.tensor([2.5, 0.0, 0.0]) + 0.3 * torch.randn(n, 3, generator=random)
    )
    ahead, still = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(n, 4), torch.zeros(n, 3)
    view = View(start, ahead, still, still, torch.full((n,), READOUT_S))
    spot, inside, _ = view.find(joints, replace(Lens(), tilt_deg=0.0))
    spot = spot + 0.7 * torch.randn(spot.shape, generator=random)
    off, sent = 0.05 * torch.randn(n, 3, generator=random), torch.zeros(n, 12, 4)
    for device in ("cpu", "cuda"):
        lens = replace(Lens(), tilt_deg=0.0)
        f = Filter(n, device, None, lens, READOUT_S, AIR65, points=joints.shape[1])
        everyone = torch.ones(n, dtype=torch.bool, device=device)
        begin = (x.to(device) for x in (start + off, still, ahead, torch.ones(n)))
        f.reset(everyone, *begin)
        for _ in range(3):
            found = Found(*(x.to(device) for x in (spot, spot, inside.float())))
            f.correct_by_points(found, joints.to(device), everyone)
            f.predict(sent.to(device), 5.5, everyone)
        assert f.used.float().mean() > 5
        answers[device] = f.position.cpu(), f.astray.cpu(), f.cov.cpu()
    for one, other in zip(*answers.values(), strict=True):
        torch.testing.assert_close(one, other, atol=1e-3, rtol=1e-2)
